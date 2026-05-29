#!/usr/bin/env python3
"""Run a trained LieFlows SE(3) DS (+ latent CBF) on the Franka via a RUNNING REFERENCE pose.

Hardware-oriented sibling of `run_lieflows_sim.py`. Same model, same config
schema, same pose-impedance controller — the only difference is *how the target
pose is generated*, which closes the sim-to-real gap on a compliant controller.

Why a reference pose
--------------------
`run_lieflows_sim.py` commands `target = MEASURED_pose ⊕ DS_twist*dt_lookahead`.
In Gazebo the controller snaps to that target, so the measured pose advances
along the DS at full speed. On hardware the pose-impedance controller is
*compliant*: it only pulls toward a target barely ahead of where the arm already
is, so the arm under-tracks, the DS is evaluated at a lagged (off-manifold) pose
and extrapolates, and the EE drifts off the trajectory.

Here we integrate a *virtual reference pose* forward along the DS at the control
rate, independent of how well the arm keeps up, and publish THAT as the setpoint:

    xi        = DS_cbf(reference)                 # evaluate on-manifold, at the reference
    reference = integrate(reference, xi, dt)      # marches along the DS at commanded speed
    publish(reference)                            # arm trails the advancing setpoint

A `runner.ref_trail_max_m` cap pauses the reference whenever the arm falls too
far behind, so the setpoint never runs away from a stuck arm.

CBF note (hardware)
-------------------
The DS + CBF are evaluated AT THE REFERENCE pose (so avoidance shapes the
commanded trajectory on-manifold). The arm trails the reference by up to
`ref_trail_max_m`, so to guarantee the *physical* arm clears the obstacle, set
the CBF `buffer` >= `ref_trail_max_m`. The logged `d_obs_meas` is the true
measured clearance; `cbf_*` fields are the reference-anchored CBF state.

Usage:
    cd scripts/se3_svf
    python3 -m test_lieflows.run_lieflows_ref --config test_lieflows/configs/hardware.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

# run_lieflows_sim performs the franka-path bootstrap on import.
from .run_lieflows_sim import (
    _ensure_franka_on_path,
    CONTROL_HZ,
    EPS_CONV_POS_M,
    EPS_CONV_ROT_RAD,
    STATE_STALE_TIMEOUT,
    POSE_CMD_TOPIC,
    _integrate_twist,
    _publish_pose,
    _build_scene_markers,
    _make_obstacle_source,
)

_ensure_franka_on_path()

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

from .lieflows_policy import LieFlowsPolicy, _R_to_axis_angle

DEFAULT_REF_TRAIL_MAX_M = 0.08   # m; pause the reference if the arm trails further


def parse_args():
    ap = argparse.ArgumentParser(
        description="LieFlows SE(3) DS + latent CBF on the Franka (running-reference)")
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="Override runner.max_steps from the YAML (default 9000 if unset)")
    ap.add_argument("--log-dir", default=str(Path.home() / "franka_logs"))
    ap.add_argument("--trial-id", default=time.strftime("lieflows_ref_%Y%m%d_%H%M%S"))
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    policy = LieFlowsPolicy(**cfg["policy"])

    rospy.init_node("test_lieflows_ref", anonymous=True)
    g_pose = policy.goal_world_pose()
    rospy.loginfo(
        f"LieFlows policy ready (reference mode) | "
        f"goal_world_xyz={g_pose[:3, 3].round(3).tolist()} "
        f"| cbf={'ON' if policy.cbf_enabled() else 'off'}"
    )

    bridge = FrankaROSBridge()
    bridge.start()

    pose_pub = rospy.Publisher(POSE_CMD_TOPIC, PoseStamped,
                               queue_size=1, tcp_nodelay=True)

    runner_cfg = cfg.get("runner", {}) or {}
    dt_ref = 1.0 / CONTROL_HZ
    trail_max = float(runner_cfg.get("ref_trail_max_m", DEFAULT_REF_TRAIL_MAX_M))
    speed_scale = float(runner_cfg.get("speed_scale", 1.0))
    max_steps = (args.max_steps if args.max_steps is not None
                 else int(runner_cfg.get("max_steps", 9000)))

    succ_cfg = cfg.get("success", {}) or {}
    eps_conv_pos_m = float(succ_cfg.get("eps_conv_pos_m", EPS_CONV_POS_M))
    eps_conv_rot_rad = float(succ_cfg.get("eps_conv_rot_rad", EPS_CONV_ROT_RAD))

    if policy.cbf_enabled() and trail_max > float((cfg.get('policy', {})
                                                   .get('cbf', {}) or {}).get('buffer', 0.0)):
        rospy.logwarn(
            f"[cbf] ref_trail_max_m={trail_max} exceeds cbf.buffer; the physical "
            "arm may enter the obstacle even though the reference avoids it. "
            "Raise cbf.buffer >= ref_trail_max_m for a hard guarantee."
        )

    # ----- obstacle source (static or mocap/TF) -----
    obstacle_get = obstacle_tracker = None
    if policy.cbf_enabled():
        obstacle_get, obstacle_tracker = _make_obstacle_source(cfg, policy)
        c0 = obstacle_get()
        if c0 is not None:
            policy.set_obstacle(c0)
            rospy.loginfo(f"[cbf] obstacle centre={np.round(c0, 3).tolist()} "
                          f"radius={policy.obstacle_world()[1]:.3f} m")

    demo_idx = int(cfg.get("goto", {}).get("start_demo_idx") or 0)
    scene_pub = rospy.Publisher("/lieflows_scene", MarkerArray, queue_size=1, latch=True)
    rospy.sleep(0.3)
    scene_pub.publish(_build_scene_markers(policy, demo_idx))
    rospy.Timer(rospy.Duration(1.0),
                lambda _e: scene_pub.publish(_build_scene_markers(policy, demo_idx)))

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
        meta=dict(mode="test_lieflows_ref",
                  ckpt_path=cfg["policy"]["ckpt_path"],
                  data_path=cfg["policy"]["data_path"],
                  control_hz=CONTROL_HZ, ref_trail_max_m=trail_max,
                  speed_scale=speed_scale, cbf_enabled=policy.cbf_enabled()),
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
    used_pre_roll = False
    goto_cfg = cfg.get("goto", {}) or {}
    if goto_cfg.get("start_demo_idx") is not None:
        used_pre_roll = True
        target_H = policy.demo_start_pose(int(goto_cfg["start_demo_idx"]))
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
                    "starts on the demo-start pose regardless; the arm trails in."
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

    # ----- Reference initialisation -----
    if used_pre_roll:
        ref_H = policy.demo_start_pose(int(goto_cfg["start_demo_idx"]))
    else:
        snap = bridge.wait_for_state(timeout=2.0)
        ref_H = snap.g.copy()

    rospy.loginfo("Entering LieFlows SE(3) DS control loop (running reference)"
                  + (" (CBF on)" if policy.cbf_enabled() else ""))
    step = 0
    outcome = "step_budget_exhausted"
    success = False
    goal_p = policy.H_o_world[:3, 3]
    goal_R = policy.H_o_world[:3, :3]

    while not rospy.is_shutdown() and step < max_steps:
        loop_t0 = time.perf_counter()

        if bridge.get_age() > STATE_STALE_TIMEOUT:
            rospy.logwarn_throttle(1.0, "State stale; holding last reference target")
            _publish_pose(pose_pub, ref_H)
            rate.sleep(); continue

        snap = bridge.get_latest_state()

        if not envelope.in_workspace(snap.g[:3, 3]):
            outcome = f"envelope:measured_out_of_box p={snap.g[:3, 3].round(3).tolist()}"
            break

        # Refresh obstacle (mocap mode updates each tick).
        if policy.cbf_enabled() and obstacle_get is not None:
            c = obstacle_get()
            if c is not None:
                policy.set_obstacle(c)

        # DS + CBF evaluated at the REFERENCE (on-manifold). Convergence is judged
        # on the MEASURED pose (cheap geometry vs goal — no extra forward pass).
        try:
            xi, info_ref = policy.step(ref_H)
        except Exception as e:
            rospy.logerr(f"Policy exception: {e}")
            outcome = f"policy_exception:{type(e).__name__}"
            break

        meas_p_err = float(np.linalg.norm(snap.g[:3, 3] - goal_p))
        _, meas_r_err = _R_to_axis_angle(goal_R @ snap.g[:3, :3].T)
        if meas_p_err < eps_conv_pos_m and meas_r_err < eps_conv_rot_rad:
            outcome = "converged"; success = True; break

        if speed_scale != 1.0:
            xi = xi * speed_scale

        xi_pub, ok, env_reason = envelope.filter(xi, ref_H[:3, 3], 1.0)
        if not ok:
            outcome = f"envelope:reference_{env_reason}"
            break

        # Advance the reference only if the arm is keeping up.
        trail = float(np.linalg.norm(ref_H[:3, 3] - snap.g[:3, 3]))
        held = trail > trail_max
        if not held:
            ref_H = _integrate_twist(ref_H, xi_pub, dt_ref)
        _publish_pose(pose_pub, ref_H)

        # True measured clearance to the obstacle surface (for honest logging).
        d_obs_meas = float('nan')
        obs = policy.obstacle_world()
        if obs is not None:
            center, radius = obs
            d_obs_meas = float(np.linalg.norm(snap.g[:3, 3] - center) - radius)

        latency = time.perf_counter() - loop_t0
        logger.step(
            step,
            t=rospy.Time.now().to_sec(),
            g=snap.g, p=snap.g[:3, 3],
            x_hat=info_ref.x_hat, dx_hat=info_ref.dx_hat,
            xi_safe=xi_pub, H_target=ref_H,
            pos_err_m=meas_p_err, rot_err_rad=meas_r_err,
            chart_dist=info_ref.chart_dist,
            cbf_active=info_ref.cbf_active, d_obs_ref=info_ref.d_obs_m,
            d_obs_meas=d_obs_meas, cbf_V=info_ref.V, cbf_corr=info_ref.corr_norm,
            trail=trail, latency=latency,
        )

        if step % 50 == 0:
            cbf_str = ""
            if policy.cbf_enabled():
                tag = "ON " if info_ref.cbf_active else "off"
                cbf_str = (f" | cbf={tag} d_obs_meas={d_obs_meas:+.3f}m "
                           f"V={info_ref.V:+.3f} |corr|={info_ref.corr_norm:.3f}")
            rospy.loginfo(
                f"step={step} p_err={meas_p_err:.3f}m r_err={meas_r_err:.3f}rad "
                f"trail={trail:.3f}m"
                + ("  [ref HELD]" if held else "")
                + cbf_str
            )

        step += 1
        rate.sleep()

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


if __name__ == "__main__":
    main()
