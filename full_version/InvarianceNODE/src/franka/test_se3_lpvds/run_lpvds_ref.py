#!/usr/bin/env python3
"""Run a trained SE(3) LPV-DS policy on the Franka EE via a RUNNING REFERENCE pose.

This is the hardware-oriented sibling of `run_lpvds_sim.py`. Same model, same
config schema, same pose-impedance controller — the only difference is *how the
target pose is generated*, which is what closes the sim-to-real gap.

Why a reference pose
--------------------
`run_lpvds_sim.py` commands `target = MEASURED_pose + DS_twist * dt_lookahead`.
In Gazebo the controller snaps to that target every tick, so the measured pose
advances along the DS at full speed and it converges. On hardware the
pose-impedance controller is *compliant* — it only applies a spring force toward
a target barely ahead of where the arm already is, so the arm under-tracks, the
DS is evaluated at an off-manifold (lagged) pose and extrapolates outward, and
the EE drifts off the trajectory.

Here we instead integrate a *virtual reference pose* forward along the DS at the
control rate, independent of how well the arm keeps up, and publish THAT as the
setpoint:

    xi          = DS(reference)                 # evaluate on-manifold, at the reference
    reference   = integrate(reference, xi, dt)  # marches along the DS at commanded speed
    publish(reference)                          # arm trails the advancing setpoint

The arm lags behind the reference by whatever the compliance allows, but the
setpoint keeps moving forward, so the spring always pulls toward a point that is
genuinely advancing along the demonstrated motion. A `runner.ref_trail_max_m`
cap pauses the reference whenever the arm falls too far behind, so the setpoint
never runs away from a stuck arm.

Usage:
    cd ~/franka_ws/src/franka
    python3 -m test_se3_lpvds.run_lpvds_ref --config test_se3_lpvds/configs/hardware.yaml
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
    from visualization_msgs.msg import MarkerArray
    from geometry_msgs.msg import PoseStamped
except ImportError:
    print("rospy not importable. Source ~/franka_ws/devel/setup.bash first.")
    sys.exit(2)

from franka.ros_bridge import FrankaROSBridge
from franka.safety_envelope import SafetyEnvelope
from franka.eval_logger import EvalLogger

from .lpvds_policy import LpvdsPolicy, _R_to_axis_angle
# Reuse the shared helpers/constants so the two runners stay in lockstep.
from .run_lpvds_sim import (
    CONTROL_HZ,
    EPS_CONV_POS_M,
    EPS_CONV_ROT_RAD,
    STATE_STALE_TIMEOUT,
    POSE_CMD_TOPIC,
    _integrate_twist,
    _publish_pose,
    _build_scene_markers,
)

DEFAULT_REF_TRAIL_MAX_M = 0.08   # m; pause the reference if the arm trails further


def parse_args():
    ap = argparse.ArgumentParser(
        description="SE(3) LPV-DS on the Franka EE (running-reference variant)")
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="Override runner.max_steps from the YAML (default 9000 if unset)")
    ap.add_argument("--log-dir", default=str(Path.home() / "franka_logs"))
    ap.add_argument("--trial-id", default=time.strftime("lpvds_ref_%Y%m%d_%H%M%S"))
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    policy = LpvdsPolicy(**cfg["policy"])

    rospy.init_node("test_se3_lpvds_ref", anonymous=True)
    g_pose = policy.goal_world_pose()
    rospy.loginfo(
        f"LPV-DS policy ready (reference mode) | "
        f"goal_world_xyz={g_pose[:3, 3].round(3).tolist()}"
    )

    bridge = FrankaROSBridge()
    bridge.start()

    pose_pub = rospy.Publisher(POSE_CMD_TOPIC, PoseStamped,
                               queue_size=1, tcp_nodelay=True)

    runner_cfg = cfg.get("runner", {}) or {}
    # The reference marches at the control period (real-time DS speed). dt_lookahead
    # is intentionally NOT used here — the lead is inherent to the trailing arm.
    dt_ref = 1.0 / CONTROL_HZ
    trail_max = float(runner_cfg.get("ref_trail_max_m", DEFAULT_REF_TRAIL_MAX_M))
    # Per-axis DS scaling (matches run_lpvds_sim). speed_scale scales linear and
    # angular uniformly; v_scale / w_scale further scale them independently.
    speed_scale = float(runner_cfg.get("speed_scale", 1.0))
    v_scale = speed_scale * float(runner_cfg.get("v_scale", 1.0))
    w_scale = speed_scale * float(runner_cfg.get("w_scale", 1.0))

    # CLI --max-steps overrides the YAML; falls back to runner.max_steps, then 9000.
    max_steps = (args.max_steps if args.max_steps is not None
                 else int(runner_cfg.get("max_steps", 9000)))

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
        meta=dict(mode="test_se3_lpvds_ref",
                  model_path=cfg["policy"]["model_path"],
                  control_hz=CONTROL_HZ, ref_trail_max_m=trail_max,
                  speed_scale=speed_scale),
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
    used_pre_roll = False
    goto_cfg = cfg.get("goto", {}) or {}
    if goto_cfg.get("use_demo_start", True):
        used_pre_roll = True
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
                    f"(p_err={p_err:.3f}m, r_err={r_err:.3f}rad). The reference "
                    "starts on the demo-start pose regardless; the arm will "
                    "trail and catch up."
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
            rospy.logwarn("Pre-roll did not fully converge — reference will lead "
                          "from the demo start and the arm will trail in.")

    # ----- Reference initialization -----
    # Start the reference exactly on the demo-start pose (on-manifold) when we
    # pre-rolled; otherwise start it at the current measured pose. The arm may be
    # slightly off; it trails the reference and the trail cap keeps the gap bounded.
    if used_pre_roll:
        ref_H = policy.demo_start_pose()
    else:
        snap = bridge.wait_for_state(timeout=2.0)
        ref_H = snap.g.copy()

    rospy.loginfo("Entering SE(3) LPV-DS control loop (running reference)")
    step = 0
    outcome = "step_budget_exhausted"
    success = False

    while not rospy.is_shutdown() and step < max_steps:
        loop_t0 = time.perf_counter()

        if bridge.get_age() > STATE_STALE_TIMEOUT:
            rospy.logwarn_throttle(1.0, "State stale; holding last reference target")
            _publish_pose(pose_pub, ref_H)
            rate.sleep(); continue

        snap = bridge.get_latest_state()

        # Hard safety: the physical arm must stay inside the workspace box.
        if not envelope.in_workspace(snap.g[:3, 3]):
            outcome = f"envelope:measured_out_of_box p={snap.g[:3, 3].round(3).tolist()}"
            break

        # Convergence is judged on the MEASURED arm pose — the arm must actually
        # reach the goal, not just the reference. (LPV-DS _step is memoryless, so
        # evaluating the policy at two poses per tick has no side effects.)
        try:
            _, info_meas = policy.step(snap.g)
            xi, info_ref = policy.step(ref_H)
        except Exception as e:
            rospy.logerr(f"Policy exception: {e}")
            outcome = f"policy_exception:{type(e).__name__}"
            break

        if info_meas.pos_err_m < eps_conv_pos_m and info_meas.rot_err_rad < eps_conv_rot_rad:
            outcome = "converged"
            success = True
            break

        # Independent linear/angular DS scaling (see run_lpvds_sim).
        if v_scale != 1.0:
            xi[:3] = xi[:3] * v_scale
        if w_scale != 1.0:
            xi[3:] = xi[3:] * w_scale

        # Cap the twist (last line of defense) at the reference position.
        xi_pub, ok, env_reason = envelope.filter(xi, ref_H[:3, 3], 1.0)
        if not ok:
            # The reference itself would leave the box — a real trajectory/placement
            # problem, not arm tracking. Stop rather than drive out.
            outcome = f"envelope:reference_{env_reason}"
            break

        # Advance the reference only if the arm is keeping up; otherwise hold it
        # so the setpoint never runs away from a lagging arm.
        trail = float(np.linalg.norm(ref_H[:3, 3] - snap.g[:3, 3]))
        held = trail > trail_max
        if not held:
            ref_H = _integrate_twist(ref_H, xi_pub, dt_ref)
        _publish_pose(pose_pub, ref_H)

        latency = time.perf_counter() - loop_t0
        logger.step(
            step,
            t=rospy.Time.now().to_sec(),
            g=snap.g, p=snap.g[:3, 3],
            p_demo=info_ref.p_demo, v_demo=info_ref.v_demo, w_demo=info_ref.w_demo,
            xi_safe=xi_pub, H_target=ref_H,
            pos_err_m=info_meas.pos_err_m, rot_err_rad=info_meas.rot_err_rad,
            demo_dist=info_meas.demo_dist,
            latency=latency,
        )

        if step % 50 == 0:
            rospy.loginfo(
                f"step={step} p_err={info_meas.pos_err_m:.3f}m "
                f"r_err={info_meas.rot_err_rad:.3f}rad "
                f"demo_dist={info_meas.demo_dist:.3f} trail={trail:.3f}m"
                + ("  [ref HELD: arm catching up]" if held else "")
            )

        step += 1
        rate.sleep()

    # Freeze the EE: publish the current measured pose so the controller holds.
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
