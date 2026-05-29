#!/usr/bin/env python3
"""Stream a trained SE(3) LPV-DS as a 6-DOF twist to the constr_passive controller.

This is an alternative deployment path to `run_lpvds_sim` / `run_lpvds_ref`. Instead
of publishing a target *pose* to the cartesian_pose_impedance_controller, it feeds
the DS straight to the passive-DS controller in `constr_passive` (ICRA 2024
"Constrained Passive Interaction Control"), which faithfully tracks a DS velocity
field on a compliant arm and (in the constrained variants) respects self-collision
and joint limits.

Command contract (matches constr_passive/scripts/QP_pose.py):
    /passiveDS/desired_twist        geometry_msgs/Twist
        linear  = DS linear velocity v   (base frame, m/s)   -> passive-DS velocity tracking
        angular = orientation ERROR e_o  (base frame, rad)   -> soft PD (QP_pose uses gain 0.1)
    /passiveDS/desired_damp_eigval  std_msgs/Float32MultiArray
        damping eigenvalue(s); damping[0] scales the linear damping matrix. MUST be
        published or the linear force is zero.

IMPORTANT nuances of QP_pose.py this node works around:
  * The angular slot is an *orientation error*, not an angular velocity. We map the
    DS angular velocity w to an error via a one-step lookahead: e_o = sign * w * gain
    (so it points along the desired rotation and -> 0 at the attractor). The SIGN and
    GAIN must be verified on the first hardware run — wrong sign drives the wrist the
    wrong way. Start with the robot in hand / e-stop ready.
  * QP_pose skips when ||twist|| < 1e-2, so near the goal the arm just holds (fine).
  * QP_pose (control_pose.launch) currently bypasses the joint-limit/SCA QP (J^T only);
    use a constrained launch variant if you need those guarantees.

Usage (source the franka_emp_ws that has constr_passive):
    rosrun / launch  constr_passive control_pose.launch          # the controller
    python3 -m test_se3_lpvds.lpvds_passiveds_node --config test_se3_lpvds/configs/hardware.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

try:
    import rospy
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Float32MultiArray
except ImportError:
    print("rospy not importable. Source the franka_emp_ws devel/setup.bash first.")
    sys.exit(2)

from franka.ros_bridge import FrankaROSBridge
from franka.safety_envelope import SafetyEnvelope

from .lpvds_policy import LpvdsPolicy
from .run_lpvds_sim import CONTROL_HZ, EPS_CONV_POS_M, EPS_CONV_ROT_RAD, STATE_STALE_TIMEOUT

TWIST_TOPIC = "/passiveDS/desired_twist"
DAMP_TOPIC = "/passiveDS/desired_damp_eigval"


def parse_args():
    ap = argparse.ArgumentParser(
        description="Stream an SE(3) LPV-DS to the constr_passive passive-DS controller")
    ap.add_argument("--config", required=True, help="YAML config path")
    return ap.parse_args()


def _zero_twist() -> Twist:
    return Twist()  # all-zero linear+angular


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    policy = LpvdsPolicy(**cfg["policy"])

    # Optional `passiveds:` block — controls the twist->controller mapping.
    pcfg = cfg.get("passiveds", {}) or {}
    lin_damp = float(pcfg.get("linear_damping", 80.0))   # damping[0] eigenvalue
    ori_gain = float(pcfg.get("ori_error_gain", 0.5))    # scales w -> orientation error
    ori_sign = float(pcfg.get("ori_sign", 1.0))          # +1 / -1; VERIFY on hardware
    ori_err_max = float(pcfg.get("max_ori_error", 0.5))  # cap published orientation error (rad)

    succ_cfg = cfg.get("success", {}) or {}
    eps_conv_pos_m = float(succ_cfg.get("eps_conv_pos_m", EPS_CONV_POS_M))
    eps_conv_rot_rad = float(succ_cfg.get("eps_conv_rot_rad", EPS_CONV_ROT_RAD))

    rospy.init_node("lpvds_passiveds", anonymous=True)
    g_pose = policy.goal_world_pose()
    rospy.loginfo(
        f"LPV-DS -> passive-DS twist | goal_world_xyz={g_pose[:3, 3].round(3).tolist()} "
        f"| lin_damp={lin_damp} ori_gain={ori_gain} ori_sign={ori_sign:+.0f}"
    )

    bridge = FrankaROSBridge()
    bridge.start()

    tw_pub = rospy.Publisher(TWIST_TOPIC, Twist, queue_size=1, tcp_nodelay=True)
    damp_pub = rospy.Publisher(DAMP_TOPIC, Float32MultiArray, queue_size=1)

    # Optional hard safety net on the measured EE position.
    env_cfg = cfg.get("envelope", {})
    envelope = SafetyEnvelope(
        workspace_box=tuple(map(tuple, env_cfg.get(
            "workspace_box", [[-0.5, 1.0], [-1.0, 1.0], [-0.5, 1.0]]))),
        v_max=env_cfg.get("v_max", 0.5),
        w_max=env_cfg.get("w_max", 2.0),
        deep_violation=env_cfg.get("deep_violation", -0.10),
    )

    try:
        snap0 = bridge.wait_for_state(timeout=10.0)
    except TimeoutError as e:
        rospy.logerr(str(e))
        bridge.stop(); sys.exit(3)
    rospy.loginfo(f"Got first state seq={snap0.seq} | "
                  f"start p={snap0.g[:3, 3].round(3).tolist()}")

    rate = rospy.Rate(CONTROL_HZ)
    damp_msg = Float32MultiArray(data=[lin_damp] * 6)
    step = 0

    def _hold_and_exit(reason: str, success: bool):
        tw_pub.publish(_zero_twist())   # zero twist -> QP_pose holds (gravity comp)
        bridge.stop()
        rospy.loginfo(f"Trial ended: {reason} (success={success}, steps={step})")
        sys.exit(0 if success else 1)

    rospy.loginfo("Streaming SE(3) LPV-DS twist to constr_passive")
    while not rospy.is_shutdown():
        if bridge.get_age() > STATE_STALE_TIMEOUT:
            rospy.logwarn_throttle(1.0, "State stale; commanding zero twist")
            tw_pub.publish(_zero_twist())
            rate.sleep(); continue

        snap = bridge.get_latest_state()

        # Hard safety: physical arm must stay in the box.
        if not envelope.in_workspace(snap.g[:3, 3]):
            rospy.logerr(f"measured EE out_of_box p={snap.g[:3, 3].round(3).tolist()}")
            _hold_and_exit("envelope:measured_out_of_box", False)

        try:
            xi, info = policy.step(snap.g)   # passive-DS tracks the velocity FIELD at x
        except Exception as e:
            rospy.logerr(f"Policy exception: {e}")
            _hold_and_exit(f"policy_exception:{type(e).__name__}", False)

        if info.pos_err_m < eps_conv_pos_m and info.rot_err_rad < eps_conv_rot_rad:
            _hold_and_exit("converged", True)

        v = np.asarray(xi[:3], dtype=float)   # already capped to policy.v_max
        w = np.asarray(xi[3:], dtype=float)   # already capped to policy.w_max

        # Map DS angular velocity -> orientation error for QP_pose's soft PD.
        # One-step-lookahead interpretation: e_o points along the desired rotation
        # and shrinks to 0 as the DS settles (w -> 0 at the attractor).
        e_o = ori_sign * ori_gain * w
        n = float(np.linalg.norm(e_o))
        if n > ori_err_max:
            e_o = e_o * (ori_err_max / n)

        msg = Twist()
        msg.linear.x, msg.linear.y, msg.linear.z = map(float, v)
        msg.angular.x, msg.angular.y, msg.angular.z = map(float, e_o)
        tw_pub.publish(msg)
        damp_pub.publish(damp_msg)   # re-publish each tick; required for linear force

        if step % 50 == 0:
            rospy.loginfo(
                f"step={step} p_err={info.pos_err_m:.3f}m r_err={info.rot_err_rad:.3f}rad "
                f"|v|={np.linalg.norm(v):.3f} |e_o|={np.linalg.norm(e_o):.3f} "
                f"demo_dist={info.demo_dist:.3f}"
            )
        step += 1
        rate.sleep()

    _hold_and_exit("shutdown", False)


if __name__ == "__main__":
    main()
