#!/usr/bin/env python3
"""Run a trained LieFlows SE(3) DS policy on the Franka EE in Gazebo (or hardware).

Trains via `scripts/InvarianceNODE/LieFlows/scripts/se3_svf/test_external_datasets.py`,
then deploys here using the saved `model.pth`.

Usage:
    cd ~/franka_ws/src/franka
    python3 -m test_se3.run_se3_sim --config test_se3/configs/pouring.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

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

from .se3_policy import SE3Policy, SE3, _R_to_axis_angle


CONTROL_HZ = 100
EPS_CONV_POS_M = 0.015        # 1.5 cm
EPS_CONV_ROT_RAD = 0.05       # ~3 deg
STATE_STALE_TIMEOUT = 0.05
DEFAULT_DT_LOOKAHEAD = 0.05   # s; pose target is xi*dt_lookahead ahead of current EE

# Topic the cartesian_pose_impedance_controller subscribes to (see
# franka_interactive_controllers/.../cartesian_pose_impedance_controller.cpp).
POSE_CMD_TOPIC = '/cartesian_impedance_controller/desired_pose'


def _R_to_quat_xyzw(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert 3x3 rotation to (x, y, z, w) quaternion. ROS Pose uses xyzw."""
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


def _publish_pose(pub: rospy.Publisher, H: np.ndarray, frame_id: str = 'panda_link0') -> None:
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


def _build_scene_markers(policy: SE3Policy,
                         demo_idx_for_trace: int) -> MarkerArray:
    """Goal sphere + a line strip of the chosen demo (in world frame)."""
    arr = MarkerArray()
    now = rospy.Time.now()
    g_pose = policy.goal_world_pose()

    g = Marker()
    g.header.frame_id = 'panda_link0'
    g.header.stamp = now
    g.ns = 'se3_goal'; g.id = 0
    g.type = Marker.SPHERE; g.action = Marker.ADD
    g.pose.position.x = float(g_pose[0, 3])
    g.pose.position.y = float(g_pose[1, 3])
    g.pose.position.z = float(g_pose[2, 3])
    g.pose.orientation.w = 1.0
    g.scale.x = g.scale.y = g.scale.z = 0.03
    g.color.r, g.color.g, g.color.b, g.color.a = 0.1, 1.0, 0.1, 1.0
    arr.markers.append(g)

    Hs = policy.demo_path_world(demo_idx_for_trace)
    line = Marker()
    line.header.frame_id = 'panda_link0'
    line.header.stamp = now
    line.ns = 'se3_demo_trace'; line.id = 1
    line.type = Marker.LINE_STRIP; line.action = Marker.ADD
    line.pose.orientation.w = 1.0
    line.scale.x = 0.004
    line.color.r, line.color.g, line.color.b, line.color.a = 0.6, 0.6, 0.6, 0.8
    for H in Hs:
        p = Point(); p.x, p.y, p.z = map(float, H[:3, 3]); line.points.append(p)
    arr.markers.append(line)
    return arr


def parse_args():
    ap = argparse.ArgumentParser(description='LieFlows SE(3) DS in Gazebo')
    ap.add_argument('--config', required=True, help='YAML config path')
    ap.add_argument('--max-steps', type=int, default=9000)
    ap.add_argument('--log-dir', default=str(Path.home() / 'franka_logs'))
    ap.add_argument('--trial-id', default=time.strftime('se3_%Y%m%d_%H%M%S'))
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    policy = SE3Policy(**cfg['policy'])

    rospy.init_node('test_se3_run', anonymous=True)
    g_pose = policy.goal_world_pose()
    rospy.loginfo(
        f"SE(3) policy ready | goal_world_xyz={g_pose[:3, 3].tolist()} "
        f"| n_demos={policy.n_demos()}"
    )

    bridge = FrankaROSBridge()
    bridge.start()

    # Pose-target publisher for cartesian_pose_impedance_controller (6-DOF).
    # We DO NOT use bridge.publish_twist() in this runner because the twist
    # impedance controllers in franka_interactive_controllers ignore the
    # angular fields of geometry_msgs/Twist (verified in
    # cartesian_twist_impedance_controller.cpp::desiredTwistCallback) — only
    # the linear part is honored, so SE(3) rotation tracking is impossible
    # with the Twist API. We switched to PoseStamped + cartesian_pose_impedance.
    pose_pub = rospy.Publisher(POSE_CMD_TOPIC, PoseStamped,
                               queue_size=1, tcp_nodelay=True)

    dt_lookahead = float(cfg.get('runner', {}).get('dt_lookahead',
                                                   DEFAULT_DT_LOOKAHEAD))

    demo_idx = int(cfg.get('goto', {}).get('start_demo_idx') or 0)
    scene_pub = rospy.Publisher('/se3_scene', MarkerArray,
                                queue_size=1, latch=True)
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
        meta=dict(mode='test_se3',
                  ckpt_path=cfg['policy']['ckpt_path'],
                  data_path=cfg['policy']['data_path'],
                  control_hz=CONTROL_HZ),
    )

    try:
        snap0 = bridge.wait_for_state(timeout=10.0)
    except TimeoutError as e:
        rospy.logerr(str(e))
        bridge.stop(); sys.exit(3)
    rospy.loginfo(f"Got first state seq={snap0.seq} | "
                  f"start p={snap0.g[:3, 3].tolist()}")

    rate = rospy.Rate(CONTROL_HZ)

    # ----- Optional pre-roll to a chosen demo's start pose -----
    goto_cfg = cfg.get('goto', {}) or {}
    if goto_cfg.get('start_demo_idx') is not None:
        target_H = policy.demo_start_pose(int(goto_cfg['start_demo_idx']))
        tol_p = float(goto_cfg.get('tol_pos_m', 0.02))
        tol_r = float(goto_cfg.get('tol_rot_rad', 0.10))
        timeout_s = float(goto_cfg.get('timeout', 12.0))
        rospy.loginfo(
            f"goto-start | target p={target_H[:3, 3].tolist()} "
            f"| tol_p={tol_p} tol_r={tol_r} timeout={timeout_s}s"
        )
        # Envelope check on the TARGET pose, not a P-term twist: the pose
        # impedance controller will close the loop itself.
        if not envelope.in_workspace(target_H[:3, 3]):
            rospy.logerr(
                f"goto-start target p={target_H[:3, 3].round(3).tolist()} "
                "is outside envelope.workspace_box; refusing pre-roll."
            )
            bridge.stop(); sys.exit(4)
        t0 = time.time(); arrived = False; p_err = r_err = float('nan')
        while not rospy.is_shutdown():
            if time.time() - t0 > timeout_s:
                rospy.logwarn(
                    f"goto-start timeout after {timeout_s:.1f}s "
                    f"(p_err={p_err:.3f}m, r_err={r_err:.3f}rad). "
                    "If r_err is large, set goal_world_rpy in the YAML to a "
                    "Franka-friendly wrist pose (e.g. [3.14159, 0, 0] for "
                    "gripper-down) — the DS shape is preserved."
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
            # NEW: publish the target pose; the pose-impedance controller does
            # the proportional law internally with its `cartesian_stiffness_target`.
            _publish_pose(pose_pub, target_H)
            # OLD TWIST MODE (kept for reference — only works with a true 6-DOF
            # twist controller; the stock cartesian_twist_impedance_controller
            # silently drops angular.* fields, so SE(3) rotation never tracks):
            # xi = policy.goto_twist(snap.g, target_H,
            #                        k_pos=float(goto_cfg.get('k_pos', 0.6)),
            #                        k_rot=float(goto_cfg.get('k_rot', 0.6)))
            # xi_pub, ok, env_reason = envelope.filter(xi, snap.g[:3, 3], 1.0)
            # if not ok:
            #     bridge.publish_zero()
            #     rospy.logerr(f"envelope tripped during goto-start: {env_reason}")
            #     bridge.stop(); sys.exit(4)
            # bridge.publish_twist(xi_pub)
            rate.sleep()
        time.sleep(0.2)
        if not arrived:
            rospy.logwarn("Pre-roll did not fully converge — DS may still shortcut.")

    rospy.loginfo("Entering SE(3) DS control loop")
    step = 0
    outcome = "step_budget_exhausted"
    success = False

    while not rospy.is_shutdown() and step < args.max_steps:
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

        xi_pub, ok, env_reason = envelope.filter(xi, snap.g[:3, 3], 1.0)
        if not ok:
            outcome = f"envelope:{env_reason}"
            break

        # NEW (pose mode): integrate the DS twist one step into a target pose
        # and publish to cartesian_pose_impedance_controller. left-compose
        # matches test_external_datasets.py's way-2 rollout, which is the
        # correct world-frame integration for SE(3) DS.
        xi_step = xi_pub * dt_lookahead
        H_target = SE3.exp(xi_step).as_matrix() @ snap.g
        _publish_pose(pose_pub, H_target)
        # OLD TWIST MODE (kept for reference — see comment in pre-roll above):
        # bridge.publish_twist(xi_pub)

        if info.pos_err_m < EPS_CONV_POS_M and info.rot_err_rad < EPS_CONV_ROT_RAD:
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
            latency=latency,
        )

        if step % 50 == 0:
            rospy.loginfo(
                f"step={step} p_err={info.pos_err_m:.3f}m "
                f"r_err={info.rot_err_rad:.3f}rad chart={info.chart_dist:.3f}"
            )

        step += 1
        rate.sleep()

    # Freeze the EE: publish the CURRENT pose as the target so the impedance
    # controller stops driving anywhere. (Equivalent to bridge.publish_zero()
    # for twist mode, but pose-controllers latch on the last target.)
    snap_end = bridge.get_latest_state()
    if snap_end is not None:
        _publish_pose(pose_pub, snap_end.g)
    bridge.stop()
    logger.set_outcome(success, outcome)
    logger.close()
    rospy.loginfo(f"Trial ended: {outcome} (success={success}, steps={step})")
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
