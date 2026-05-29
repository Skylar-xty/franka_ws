#!/usr/bin/env python3
"""Run a trained LieFlows SE(3) DS (+ latent CBF) on the Franka EE in Gazebo / hardware.

Train + save the model with `scripts/se3_svf/learn_clfd_dynamics.py`
(`runs_clfd/<task>_fs<N>/model.pth`), then deploy here using the saved checkpoint.

Like `franka/test_se3/run_se3_sim.py`, this publishes a full 6-DOF target *pose*
to `cartesian_pose_impedance_controller` (PoseStamped on
`/cartesian_impedance_controller/desired_pose`), NOT a Twist: both twist
controllers in franka_interactive_controllers silently drop the angular part of
geometry_msgs/Twist, so SE(3) wrist rotation is impossible via the Twist API.
Each tick we integrate the (CBF-filtered) DS twist one `dt_lookahead` step into a
target pose via SE(3) left-composition.

Obstacle avoidance is handled inside the policy by the Reachability-V CBF; this
runner only feeds it the obstacle centre (static config or live mocap/TF) and
logs the CBF diagnostics.

Usage (from the LieFlows repo):
    cd scripts/se3_svf
    python3 -m test_lieflows.run_lieflows_sim --config test_lieflows/configs/demo.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml


def _ensure_franka_on_path() -> None:
    """Put the `franka` ROS package on sys.path. It lives in the franka_ws repo,
    separate from LieFlows. Override with the FRANKA_PKG_ROOT env var; otherwise
    a few common checkout locations are tried."""
    try:
        import franka  # noqa: F401
        return
    except ImportError:
        pass
    candidates = []
    env = os.environ.get('FRANKA_PKG_ROOT')
    if env:
        candidates.append(env)
    candidates += [
        str(Path.home() / 'franka_ws' / 'src' / 'franka'),
        str(Path.home() / 'test' / 'InvarianceNODE' / 'src' / 'franka'),
        '/home/tianyi/test/InvarianceNODE/src/franka',
        'D:/123/InvarianceNODE/src/franka',
    ]
    for c in candidates:
        if c and Path(c, 'franka', '__init__.py').is_file():
            sys.path.insert(0, c)
            return
    # Fall through: the franka import below will raise a clear error.


_ensure_franka_on_path()

try:
    import rospy
    from visualization_msgs.msg import Marker, MarkerArray
    from geometry_msgs.msg import Point, PoseStamped
except ImportError:
    print("rospy not importable. Source ~/franka_ws/devel/setup.bash first.")
    sys.exit(2)

from franka.ros_bridge import FrankaROSBridge
from franka.safety_envelope import SafetyEnvelope
from franka.eval_logger import EvalLogger
from franka.obstacle_tracker import ObstacleTracker

from .lieflows_policy import LieFlowsPolicy, SE3, _R_to_axis_angle


CONTROL_HZ = 100
EPS_CONV_POS_M = 0.015        # 1.5 cm  (override via YAML success.eps_conv_pos_m)
EPS_CONV_ROT_RAD = 0.05       # ~3 deg  (override via YAML success.eps_conv_rot_rad)
STATE_STALE_TIMEOUT = 0.05
DEFAULT_DT_LOOKAHEAD = 0.05   # s; pose target is xi*dt_lookahead ahead of current EE

# Topic the cartesian_pose_impedance_controller subscribes to.
POSE_CMD_TOPIC = '/cartesian_impedance_controller/desired_pose'


def _R_to_quat_xyzw(R: np.ndarray) -> tuple[float, float, float, float]:
    """3x3 rotation -> (x, y, z, w) quaternion. ROS Pose uses xyzw."""
    t = float(np.trace(R))
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    return float(x), float(y), float(z), float(w)


def _integrate_twist(g: np.ndarray, xi: np.ndarray, dt: float) -> np.ndarray:
    """Integrate a base-frame spatial twist one step into a target pose via
    SE(3) left-composition: H_target = exp(xi*dt) @ g. Matches the way-2 rollout
    in test_external_datasets (the correct world-frame integration for an SE(3)
    DS expressed as a spatial twist)."""
    return SE3.exp(xi * dt).as_matrix() @ g


def _publish_pose(pub, H: np.ndarray, frame_id: str = 'panda_link0') -> None:
    msg = PoseStamped()
    msg.header.stamp = rospy.Time.now()
    msg.header.frame_id = frame_id
    msg.pose.position.x = float(H[0, 3])
    msg.pose.position.y = float(H[1, 3])
    msg.pose.position.z = float(H[2, 3])
    qx, qy, qz, qw = _R_to_quat_xyzw(H[:3, :3])
    msg.pose.orientation.x = qx
    msg.pose.orientation.y = qy
    msg.pose.orientation.z = qz
    msg.pose.orientation.w = qw
    pub.publish(msg)


def _build_scene_markers(policy: LieFlowsPolicy, demo_idx_for_trace: int) -> MarkerArray:
    """Goal sphere (green) + demo line strip (gray) + obstacle sphere (red)."""
    arr = MarkerArray()
    now = rospy.Time.now()
    g_pose = policy.goal_world_pose()

    g = Marker()
    g.header.frame_id = 'panda_link0'; g.header.stamp = now
    g.ns = 'lieflows_goal'; g.id = 0
    g.type = Marker.SPHERE; g.action = Marker.ADD
    g.pose.position.x = float(g_pose[0, 3])
    g.pose.position.y = float(g_pose[1, 3])
    g.pose.position.z = float(g_pose[2, 3])
    g.pose.orientation.w = 1.0
    g.scale.x = g.scale.y = g.scale.z = 0.03
    g.color.r, g.color.g, g.color.b, g.color.a = 0.1, 1.0, 0.1, 1.0
    arr.markers.append(g)

    try:
        Hs = policy.demo_path_world(demo_idx_for_trace)
        line = Marker()
        line.header.frame_id = 'panda_link0'; line.header.stamp = now
        line.ns = 'lieflows_demo_trace'; line.id = 1
        line.type = Marker.LINE_STRIP; line.action = Marker.ADD
        line.pose.orientation.w = 1.0
        line.scale.x = 0.004
        line.color.r, line.color.g, line.color.b, line.color.a = 0.6, 0.6, 0.6, 0.8
        for H in Hs:
            p = Point(); p.x, p.y, p.z = map(float, H[:3, 3]); line.points.append(p)
        arr.markers.append(line)
    except Exception as e:
        rospy.logwarn(f"demo trace marker skipped: {e}")

    obs = policy.obstacle_world()
    if obs is not None:
        center, radius = obs
        o = Marker()
        o.header.frame_id = 'panda_link0'; o.header.stamp = now
        o.ns = 'lieflows_obstacle'; o.id = 2
        o.type = Marker.SPHERE; o.action = Marker.ADD
        o.pose.position.x = float(center[0])
        o.pose.position.y = float(center[1])
        o.pose.position.z = float(center[2])
        o.pose.orientation.w = 1.0
        o.scale.x = o.scale.y = o.scale.z = 2.0 * float(radius)   # diameter
        o.color.r, o.color.g, o.color.b, o.color.a = 0.9, 0.1, 0.1, 0.45
        arr.markers.append(o)
    return arr


def _make_obstacle_source(cfg, policy):
    """Return a zero-arg callable -> (3,) world obstacle centre (or None).

    obstacle.source: 'static' (use obstacle.xyz) | 'mocap' (TF lookup, EMA).
    'mocap' uses ObstacleTracker(mode='apriltag') which reads a TF frame in the
    base frame — point obstacle.tf_frame at your mocap-published rigid-body TF."""
    obs_cfg = cfg.get('obstacle', {}) or {}
    source = str(obs_cfg.get('source', 'static'))
    if source == 'static':
        xyz = obs_cfg.get('xyz')
        if xyz is None:
            raise ValueError("obstacle.source='static' needs obstacle.xyz")
        c = np.asarray(xyz, dtype=np.float64)
        return (lambda: c), None
    if source == 'mocap':
        _, radius = policy.obstacle_world() or (None, 0.05)
        tracker = ObstacleTracker(
            mode='apriltag', radius=float(radius),
            apriltag_frame=str(obs_cfg.get('tf_frame', 'obstacle')),
            base_frame=str(obs_cfg.get('base_frame', 'panda_link0')),
            tag_offset=(np.asarray(obs_cfg['tag_offset'], float)
                        if obs_cfg.get('tag_offset') is not None else None),
            ema_tau=float(obs_cfg.get('ema_tau', 0.05)),
            update_hz=float(obs_cfg.get('update_hz', 30.0)),
        )
        tracker.start()
        return tracker.get, tracker
    raise ValueError(f"unknown obstacle.source {source!r}")


def parse_args():
    ap = argparse.ArgumentParser(description='LieFlows SE(3) DS + latent CBF on the Franka EE')
    ap.add_argument('--config', required=True, help='YAML config path')
    ap.add_argument('--max-steps', type=int, default=None,
                    help='Override runner.max_steps from the YAML (default 9000 if unset)')
    ap.add_argument('--log-dir', default=str(Path.home() / 'franka_logs'))
    ap.add_argument('--trial-id', default=time.strftime('lieflows_%Y%m%d_%H%M%S'))
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    policy = LieFlowsPolicy(**cfg['policy'])

    rospy.init_node('test_lieflows_run', anonymous=True)
    g_pose = policy.goal_world_pose()
    rospy.loginfo(
        f"LieFlows policy ready | goal_world_xyz={g_pose[:3, 3].round(3).tolist()} "
        f"| n_demos={policy.n_demos()} | cbf={'ON' if policy.cbf_enabled() else 'off'}"
    )

    bridge = FrankaROSBridge()
    bridge.start()

    pose_pub = rospy.Publisher(POSE_CMD_TOPIC, PoseStamped,
                               queue_size=1, tcp_nodelay=True)

    runner_cfg = cfg.get('runner', {}) or {}
    dt_lookahead = float(runner_cfg.get('dt_lookahead', DEFAULT_DT_LOOKAHEAD))
    speed_scale = float(runner_cfg.get('speed_scale', 1.0))
    max_steps = (args.max_steps if args.max_steps is not None
                 else int(runner_cfg.get('max_steps', 9000)))

    succ_cfg = cfg.get('success', {}) or {}
    eps_conv_pos_m = float(succ_cfg.get('eps_conv_pos_m', EPS_CONV_POS_M))
    eps_conv_rot_rad = float(succ_cfg.get('eps_conv_rot_rad', EPS_CONV_ROT_RAD))

    # ----- obstacle source (static or mocap/TF) -----
    obstacle_get = obstacle_tracker = None
    if policy.cbf_enabled():
        obstacle_get, obstacle_tracker = _make_obstacle_source(cfg, policy)
        c0 = obstacle_get()
        if c0 is not None:
            policy.set_obstacle(c0)
            rospy.loginfo(f"[cbf] obstacle centre={np.round(c0, 3).tolist()} "
                          f"radius={policy.obstacle_world()[1]:.3f} m")
        else:
            rospy.logwarn("[cbf] obstacle pose not available yet (waiting on mocap TF)")

    demo_idx = int(cfg.get('goto', {}).get('start_demo_idx') or 0)
    scene_pub = rospy.Publisher('/lieflows_scene', MarkerArray, queue_size=1, latch=True)
    rospy.sleep(0.3)
    scene_pub.publish(_build_scene_markers(policy, demo_idx))
    rospy.Timer(rospy.Duration(1.0),
                lambda _e: scene_pub.publish(_build_scene_markers(policy, demo_idx)))

    env_cfg = cfg.get('envelope', {})
    envelope = SafetyEnvelope(
        workspace_box=tuple(map(tuple, env_cfg.get(
            'workspace_box', [[-0.5, 1.0], [-1.0, 1.0], [-0.5, 1.0]]))),
        v_max=env_cfg.get('v_max', 0.5),
        w_max=env_cfg.get('w_max', 2.0),
        deep_violation=env_cfg.get('deep_violation', -0.10),
    )

    logger = EvalLogger(
        log_dir=args.log_dir, trial_id=args.trial_id,
        meta=dict(mode='test_lieflows',
                  ckpt_path=cfg['policy']['ckpt_path'],
                  data_path=cfg['policy']['data_path'],
                  control_hz=CONTROL_HZ, dt_lookahead=dt_lookahead,
                  cbf_enabled=policy.cbf_enabled()),
    )

    try:
        snap0 = bridge.wait_for_state(timeout=10.0)
    except TimeoutError as e:
        rospy.logerr(str(e))
        bridge.stop(); sys.exit(3)
    rospy.loginfo(f"Got first state seq={snap0.seq} | "
                  f"start p={snap0.g[:3, 3].round(3).tolist()}")

    rate = rospy.Rate(CONTROL_HZ)

    # ----- Optional pre-roll to a chosen demo's start pose -----
    goto_cfg = cfg.get('goto', {}) or {}
    if goto_cfg.get('start_demo_idx') is not None:
        target_H = policy.demo_start_pose(int(goto_cfg['start_demo_idx']))
        tol_p = float(goto_cfg.get('tol_pos_m', 0.02))
        tol_r = float(goto_cfg.get('tol_rot_rad', 0.10))
        timeout_s = float(goto_cfg.get('timeout', 12.0))
        rospy.loginfo(
            f"goto-start | target p={target_H[:3, 3].round(3).tolist()} "
            f"| tol_p={tol_p} tol_r={tol_r} timeout={timeout_s}s"
        )
        if not envelope.in_workspace(target_H[:3, 3]):
            rospy.logerr(
                f"goto-start target p={target_H[:3, 3].round(3).tolist()} "
                "is outside envelope.workspace_box; refusing pre-roll. "
                "Set goal_world_xyz in the YAML to place the demo in-reach."
            )
            bridge.stop(); sys.exit(4)
        t0 = time.time(); arrived = False; p_err = r_err = float('nan')
        while not rospy.is_shutdown():
            if time.time() - t0 > timeout_s:
                rospy.logwarn(
                    f"goto-start timeout after {timeout_s:.1f}s "
                    f"(p_err={p_err:.3f}m, r_err={r_err:.3f}rad). "
                    "If r_err is large, set goal_world_rpy to a Franka-friendly "
                    "wrist pose — the DS shape is preserved."
                )
                break
            if bridge.get_age() > STATE_STALE_TIMEOUT:
                rate.sleep(); continue
            snap = bridge.get_latest_state()
            p_err = float(np.linalg.norm(snap.g[:3, 3] - target_H[:3, 3]))
            _, r_err = _R_to_axis_angle(target_H[:3, :3] @ snap.g[:3, :3].T)
            if p_err < tol_p and r_err < tol_r:
                arrived = True
                rospy.loginfo(f"goto-start arrived (p_err={p_err:.3f}, r_err={r_err:.3f})")
                break
            _publish_pose(pose_pub, target_H)
            rate.sleep()
        time.sleep(0.2)
        if not arrived:
            rospy.logwarn("Pre-roll did not fully converge — DS may still shortcut.")

    rospy.loginfo("Entering LieFlows SE(3) DS control loop"
                  + (" (CBF on)" if policy.cbf_enabled() else ""))
    step = 0
    outcome = "step_budget_exhausted"
    success = False

    while not rospy.is_shutdown() and step < max_steps:
        loop_t0 = time.perf_counter()

        if bridge.get_age() > STATE_STALE_TIMEOUT:
            rospy.logwarn_throttle(1.0, "State stale; holding last pose target")
            rate.sleep(); continue

        snap = bridge.get_latest_state()

        # Refresh the obstacle centre (mocap mode updates each tick; static is a
        # no-op constant). Skip if mocap hasn't reported a pose yet.
        if policy.cbf_enabled() and obstacle_get is not None:
            c = obstacle_get()
            if c is not None:
                policy.set_obstacle(c)

        try:
            xi, info = policy.step(snap.g)
        except Exception as e:
            rospy.logerr(f"Policy exception: {e}")
            outcome = f"policy_exception:{type(e).__name__}"
            break

        if speed_scale != 1.0:
            xi = xi * speed_scale

        xi_pub, ok, env_reason = envelope.filter(xi, snap.g[:3, 3], 1.0)
        if not ok:
            outcome = f"envelope:{env_reason}"
            break

        # Integrate the (CBF-filtered) twist one step into a pose target via
        # SE(3) left-composition (matches test_external_datasets way-2).
        H_target = _integrate_twist(snap.g, xi_pub, dt_lookahead)
        _publish_pose(pose_pub, H_target)

        if info.pos_err_m < eps_conv_pos_m and info.rot_err_rad < eps_conv_rot_rad:
            outcome = "converged"
            success = True
            break

        latency = time.perf_counter() - loop_t0
        logger.step(
            step,
            t=rospy.Time.now().to_sec(),
            g=snap.g, p=snap.g[:3, 3],
            x_hat=info.x_hat, dx_hat=info.dx_hat,
            xi_safe=xi_pub, H_target=H_target,
            pos_err_m=info.pos_err_m, rot_err_rad=info.rot_err_rad,
            chart_dist=info.chart_dist,
            cbf_active=info.cbf_active, d_obs_m=info.d_obs_m,
            cbf_V=info.V, cbf_corr=info.corr_norm,
            latency=latency,
        )

        if step % 50 == 0:
            cbf_str = ""
            if policy.cbf_enabled():
                tag = "ON " if info.cbf_active else "off"
                cbf_str = (f" | cbf={tag} d_obs={info.d_obs_m:+.3f}m "
                           f"V={info.V:+.3f} |corr|={info.corr_norm:.3f}")
            rospy.loginfo(
                f"step={step} p_err={info.pos_err_m:.3f}m "
                f"r_err={info.rot_err_rad:.3f}rad chart={info.chart_dist:.3f}"
                + cbf_str
            )

        step += 1
        rate.sleep()

    # Freeze the EE: publish the current pose so the impedance controller holds.
    snap_end = bridge.get_latest_state()
    if snap_end is not None:
        _publish_pose(pose_pub, snap_end.g)
    if obstacle_tracker is not None:
        obstacle_tracker.stop()
    bridge.stop()
    logger.set_outcome(success, outcome)
    logger.close()
    rospy.loginfo(f"Trial ended: {outcome} (success={success}, steps={step})")
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
