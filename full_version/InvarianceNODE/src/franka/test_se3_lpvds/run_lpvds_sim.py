#!/usr/bin/env python3
"""Run a trained SE(3) LPV-DS policy on the Franka EE in Gazebo (or hardware).

Train + save the model with `InvarianceNODE/se3_lpvds/main.py` (which now calls
`se3_obj.save(...)`), then deploy here using the saved `.pkl`.

Like `test_se3/run_se3_sim.py`, this publishes a full 6-DOF target *pose* to the
`cartesian_pose_impedance_controller` (PoseStamped on
`/cartesian_impedance_controller/desired_pose`), NOT a Twist: both twist
controllers in franka_interactive_controllers silently drop the angular part of
geometry_msgs/Twist, so SE(3) wrist rotation is impossible via the Twist API.
Each tick we integrate the DS twist one `dt_lookahead` step into a target pose.

Usage:
    cd ~/franka_ws/src/franka
    python3 -m test_se3_lpvds.run_lpvds_sim --config test_se3_lpvds/configs/demo.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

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

from .lpvds_policy import LpvdsPolicy, _R_to_axis_angle


CONTROL_HZ = 100
EPS_CONV_POS_M = 0.015        # 1.5 cm  (default; override via YAML success.eps_conv_pos_m)
EPS_CONV_ROT_RAD = 0.05       # ~3 deg  (default; override via YAML success.eps_conv_rot_rad)
STATE_STALE_TIMEOUT = 0.05
DEFAULT_DT_LOOKAHEAD = 0.05   # s; pose target is xi*dt_lookahead ahead of current EE

# Topic the cartesian_pose_impedance_controller subscribes to.
POSE_CMD_TOPIC = "/cartesian_impedance_controller/desired_pose"


def _integrate_twist(g: np.ndarray, xi: np.ndarray, dt: float) -> np.ndarray:
    """First-order base-frame integration of a spatial twist into a target pose.

    xi = [v, w] is the base-frame linear/angular velocity of the EE. We rotate
    the current orientation by exp(w*dt) (left-multiply, base frame) and step the
    position by v*dt — consistent with how the LPV-DS itself integrates
    (p_next = p + v*dt, q_next from omega).
    """
    v, w = xi[:3], xi[3:]
    H = np.eye(4)
    H[:3, :3] = R.from_rotvec(w * dt).as_matrix() @ g[:3, :3]
    H[:3, 3] = g[:3, 3] + v * dt
    return H


def _publish_pose(pub: rospy.Publisher, H: np.ndarray,
                  frame_id: str = "panda_link0") -> None:
    msg = PoseStamped()
    msg.header.stamp = rospy.Time.now()
    msg.header.frame_id = frame_id
    msg.pose.position.x = float(H[0, 3])
    msg.pose.position.y = float(H[1, 3])
    msg.pose.position.z = float(H[2, 3])
    qx, qy, qz, qw = R.from_matrix(H[:3, :3]).as_quat()  # scipy returns xyzw
    msg.pose.orientation.x = float(qx)
    msg.pose.orientation.y = float(qy)
    msg.pose.orientation.z = float(qz)
    msg.pose.orientation.w = float(qw)
    pub.publish(msg)


def _build_scene_markers(policy: LpvdsPolicy) -> MarkerArray:
    """Goal sphere + a line strip of the demo positions (in world frame)."""
    arr = MarkerArray()
    now = rospy.Time.now()
    g_pose = policy.goal_world_pose()

    g = Marker()
    g.header.frame_id = "panda_link0"
    g.header.stamp = now
    g.ns = "lpvds_goal"; g.id = 0
    g.type = Marker.SPHERE; g.action = Marker.ADD
    g.pose.position.x = float(g_pose[0, 3])
    g.pose.position.y = float(g_pose[1, 3])
    g.pose.position.z = float(g_pose[2, 3])
    g.pose.orientation.w = 1.0
    g.scale.x = g.scale.y = g.scale.z = 0.03
    g.color.r, g.color.g, g.color.b, g.color.a = 0.1, 1.0, 0.1, 1.0
    arr.markers.append(g)

    try:
        Xw = policy.demo_path_world()
        line = Marker()
        line.header.frame_id = "panda_link0"
        line.header.stamp = now
        line.ns = "lpvds_demo_trace"; line.id = 1
        line.type = Marker.LINE_STRIP; line.action = Marker.ADD
        line.pose.orientation.w = 1.0
        line.scale.x = 0.004
        line.color.r, line.color.g, line.color.b, line.color.a = 0.6, 0.6, 0.6, 0.8
        for xyz in Xw:
            pt = Point(); pt.x, pt.y, pt.z = map(float, xyz); line.points.append(pt)
        arr.markers.append(line)
    except Exception as e:  # demo positions not retained / odd shape — skip trace
        rospy.logwarn(f"demo trace marker skipped: {e}")
    return arr


def parse_args():
    ap = argparse.ArgumentParser(description="SE(3) LPV-DS on the Franka EE")
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="Override runner.max_steps from the YAML (default 9000 if unset)")
    ap.add_argument("--log-dir", default=str(Path.home() / "franka_logs"))
    ap.add_argument("--trial-id", default=time.strftime("lpvds_%Y%m%d_%H%M%S"))
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    policy = LpvdsPolicy(**cfg["policy"])

    rospy.init_node("test_se3_lpvds_run", anonymous=True)
    g_pose = policy.goal_world_pose()
    rospy.loginfo(
        f"LPV-DS policy ready | goal_world_xyz={g_pose[:3, 3].round(3).tolist()}"
    )

    bridge = FrankaROSBridge()
    bridge.start()

    pose_pub = rospy.Publisher(POSE_CMD_TOPIC, PoseStamped,
                               queue_size=1, tcp_nodelay=True)

    runner_cfg = cfg.get("runner", {}) or {}
    dt_lookahead = float(runner_cfg.get("dt_lookahead", DEFAULT_DT_LOOKAHEAD))
    # Per-axis DS scaling. `speed_scale` applies UNIFORMLY to linear + angular
    # parts of xi (back-compat); `v_scale` and `w_scale` further scale linear
    # vs angular independently. Use `w_scale > 1` if the wrist hits ROTATIONAL
    # stiction (small trail_rad, r_err refuses to drop) while linear motion is
    # fine. Effective scales = speed_scale * {v_scale, w_scale}.
    speed_scale = float(runner_cfg.get("speed_scale", 1.0))
    v_scale = speed_scale * float(runner_cfg.get("v_scale", 1.0))
    w_scale = speed_scale * float(runner_cfg.get("w_scale", 1.0))

    # CLI --max-steps overrides the YAML; falls back to runner.max_steps, then 9000.
    max_steps = (args.max_steps if args.max_steps is not None
                 else int(runner_cfg.get("max_steps", 9000)))

    # Convergence gate for declaring success. Configurable via the YAML
    # `success:` block; defaults preserve the original hardcoded thresholds.
    succ_cfg = cfg.get("success", {}) or {}
    eps_conv_pos_m = float(succ_cfg.get("eps_conv_pos_m", EPS_CONV_POS_M))
    eps_conv_rot_rad = float(succ_cfg.get("eps_conv_rot_rad", EPS_CONV_ROT_RAD))

    scene_pub = rospy.Publisher("/lpvds_scene", MarkerArray,
                                queue_size=1, latch=True)
    rospy.sleep(0.3)
    scene_pub.publish(_build_scene_markers(policy))
    rospy.Timer(rospy.Duration(1.0),
                lambda _e: scene_pub.publish(_build_scene_markers(policy)))

    env_cfg = cfg.get("envelope", {})
    envelope = SafetyEnvelope(
        workspace_box=tuple(map(tuple, env_cfg.get(
            "workspace_box", [[-0.5, 1.0], [-1.0, 1.0], [-0.5, 1.0]]))),
        v_max=env_cfg.get("v_max", 0.5),
        w_max=env_cfg.get("w_max", 2.0),
        deep_violation=env_cfg.get("deep_violation", -0.10),
    )

    logger = EvalLogger(
        log_dir=args.log_dir, trial_id=args.trial_id,
        meta=dict(mode="test_se3_lpvds",
                  model_path=cfg["policy"]["model_path"],
                  control_hz=CONTROL_HZ,
                  dt_lookahead=dt_lookahead,
                  speed_scale=speed_scale,
                  v_scale=v_scale, w_scale=w_scale),
    )

    try:
        snap0 = bridge.wait_for_state(timeout=10.0)
    except TimeoutError as e:
        rospy.logerr(str(e))
        bridge.stop(); sys.exit(3)
    rospy.loginfo(f"Got first state seq={snap0.seq} | "
                  f"start p={snap0.g[:3, 3].round(3).tolist()}")

    rate = rospy.Rate(CONTROL_HZ)

    # ----- Optional pre-roll to the demo start pose -----
    goto_cfg = cfg.get("goto", {}) or {}
    if goto_cfg.get("use_demo_start", True):
        target_H = policy.demo_start_pose()
        tol_p = float(goto_cfg.get("tol_pos_m", 0.02))
        tol_r = float(goto_cfg.get("tol_rot_rad", 0.10))
        timeout_s = float(goto_cfg.get("timeout", 12.0))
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
        t0 = time.time(); arrived = False; p_err = r_err = float("nan")
        while not rospy.is_shutdown():
            if time.time() - t0 > timeout_s:
                rospy.logwarn(
                    f"goto-start timeout after {timeout_s:.1f}s "
                    f"(p_err={p_err:.3f}m, r_err={r_err:.3f}rad). "
                    "If r_err is large, set goal_world_rpy in the YAML to a "
                    "Franka-friendly wrist pose — the DS shape is preserved."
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

    rospy.loginfo("Entering SE(3) LPV-DS control loop")
    step = 0
    outcome = "step_budget_exhausted"
    success = False
    # Previous-tick state for numerical differentiation of the measured pose
    # into a measured EE twist (used for the DS-vs-real reproduction metric).
    snap_prev = None
    t_prev = None

    while not rospy.is_shutdown() and step < max_steps:
        loop_t0 = time.perf_counter()

        if bridge.get_age() > STATE_STALE_TIMEOUT:
            rospy.logwarn_throttle(1.0, "State stale; holding last pose target")
            rate.sleep(); continue

        snap = bridge.get_latest_state()
        try:
            xi, info = policy.step(snap.g)
        except Exception as e:
            rospy.logerr(f"Policy exception: {e}")
            outcome = f"policy_exception:{type(e).__name__}"
            break

        # Snapshot the DS-only command (post-scaling, pre-envelope) so the
        # DS-vs-real metric reflects what the algorithm asked for, not what the
        # safety net let through. We still publish xi_pub (post-envelope).
        if v_scale != 1.0:
            xi[:3] = xi[:3] * v_scale
        if w_scale != 1.0:
            xi[3:] = xi[3:] * w_scale
        xi_ds = xi.copy()

        xi_pub, ok, env_reason = envelope.filter(xi, snap.g[:3, 3], 1.0)
        if not ok:
            outcome = f"envelope:{env_reason}"
            break

        H_target = _integrate_twist(snap.g, xi_pub, dt_lookahead)
        _publish_pose(pose_pub, H_target)

        if info.pos_err_m < eps_conv_pos_m and info.rot_err_rad < eps_conv_rot_rad:
            outcome = "converged"
            success = True
            break

        # Controller-tracking diagnostics: how far the commanded target leads
        # the measured pose, separately for position and orientation. With a
        # stiff enough controller these should stay ~ ||xi_{v,w}|| * dt_lookahead.
        # trail_rad shrinking / staying ≈ 0 while xi_w is large means rotational
        # tracking is stalling (wrist stiction); grow w_scale or K_rot.
        trail_m = float(np.linalg.norm(H_target[:3, 3] - snap.g[:3, 3]))
        _, trail_rad = _R_to_axis_angle(H_target[:3, :3] @ snap.g[:3, :3].T)
        xi_w_mag = float(np.linalg.norm(xi_pub[3:]))

        # --- DS-vs-real reproduction metric ----------------------------------
        # Numerically differentiate the measured pose between consecutive ticks
        # to recover the actual base-frame EE twist, then compare to what the
        # DS asked for (xi_ds: post-scaling, pre-envelope) AND to what was
        # actually commanded after the safety cap (xi_pub). Headline RA-L
        # metric: small {dv,dw}_ds_real => the robot is reproducing the DS;
        # large => either controller tracking failure or stiction.
        t_now = rospy.Time.now().to_sec()
        if snap_prev is not None and t_prev is not None:
            dt_meas = max(1e-6, t_now - t_prev)
            v_real = (snap.g[:3, 3] - snap_prev.g[:3, 3]) / dt_meas
            _ax, _ang = _R_to_axis_angle(snap.g[:3, :3] @ snap_prev.g[:3, :3].T)
            w_real = _ax * (_ang / dt_meas)
            dv_ds_real = float(np.linalg.norm(xi_ds[:3] - v_real))
            dw_ds_real = float(np.linalg.norm(xi_ds[3:] - w_real))
            dv_cmd_real = float(np.linalg.norm(xi_pub[:3] - v_real))
            dw_cmd_real = float(np.linalg.norm(xi_pub[3:] - w_real))
            # Reproduction ratio: 1.0 = robot moves at commanded speed,
            # 0.0 = stuck. Per axis so we can spot rotation-only stalls.
            v_repro = (float(np.linalg.norm(v_real)) /
                       max(1e-6, float(np.linalg.norm(xi_ds[:3]))))
            w_repro = (float(np.linalg.norm(w_real)) /
                       max(1e-6, float(np.linalg.norm(xi_ds[3:]))))
        else:
            v_real = np.zeros(3); w_real = np.zeros(3)
            dv_ds_real = dw_ds_real = float("nan")
            dv_cmd_real = dw_cmd_real = float("nan")
            v_repro = w_repro = float("nan")
        snap_prev = snap
        t_prev = t_now
        # ---------------------------------------------------------------------

        latency = time.perf_counter() - loop_t0
        logger.step(
            step,
            t=rospy.Time.now().to_sec(),
            g=snap.g, p=snap.g[:3, 3],
            p_demo=info.p_demo, v_demo=info.v_demo, w_demo=info.w_demo,
            xi_ds=xi_ds, xi_safe=xi_pub, H_target=H_target,
            v_real=v_real, w_real=w_real,
            dv_ds_real=dv_ds_real, dw_ds_real=dw_ds_real,
            dv_cmd_real=dv_cmd_real, dw_cmd_real=dw_cmd_real,
            v_repro=v_repro, w_repro=w_repro,
            pos_err_m=info.pos_err_m, rot_err_rad=info.rot_err_rad,
            demo_dist=info.demo_dist,
            trail_m=trail_m, trail_rad=trail_rad,
            latency=latency,
        )

        if step % 50 == 0:
            # repro=v%/w% — fraction of commanded DS speed the arm is actually
            # producing (100% = perfect reproduction; <20% = severe stiction).
            # dv/dw are the L2 differences between DS-commanded and measured EE
            # twist in base frame.
            v_pct = 100.0 * v_repro if np.isfinite(v_repro) else float("nan")
            w_pct = 100.0 * w_repro if np.isfinite(w_repro) else float("nan")
            rospy.loginfo(
                f"step={step} p_err={info.pos_err_m:.3f}m "
                f"r_err={info.rot_err_rad:.3f}rad "
                f"trail_p={trail_m:.3f}m trail_r={trail_rad:.3f}rad | "
                f"|xi_w|={xi_w_mag:.2f}rad/s "
                f"dv={dv_ds_real:.3f}m/s dw={dw_ds_real:.3f}rad/s "
                f"repro={v_pct:.0f}%/{w_pct:.0f}%"
            )

        step += 1
        rate.sleep()

    # Freeze the EE: publish the CURRENT pose as the target so the impedance
    # controller stops driving anywhere.
    snap_end = bridge.get_latest_state()
    if snap_end is not None:
        _publish_pose(pose_pub, snap_end.g)
    bridge.stop()
    logger.set_outcome(success, outcome)
    logger.close()
    rospy.loginfo(f"Trial ended: {outcome} (success={success}, steps={step})")
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
