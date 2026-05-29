#!/usr/bin/env python3
"""Path A end-to-end runner: 100 Hz control loop against Gazebo (or hardware).

Reuses production runtime modules from `franka/`:
    - franka.ros_bridge.FrankaROSBridge
    - franka.safety_envelope.SafetyEnvelope
    - franka.eval_logger.EvalLogger
    - franka.se3_utils.position_error / orientation_error  (numpy helpers)

Uses Path A modules for the algorithm:
    - testA.model.SE3NeuralODE / ICNNLyapunov
    - testA.value_model.safety_filter_se3 / safety_h

Run with:
    cd ~/franka_ws/src/franka
    python3 -m testA.run_sim --goal-pose testA/checkpoints/g_star.npz \
        --obstacle-pose testA/checkpoints/p_obs.npz --method no_filter
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

try:
    import rospy
except ImportError:
    print("rospy not importable. Source ~/franka_ws/devel/setup.bash first.")
    sys.exit(2)

from franka.ros_bridge import FrankaROSBridge
from franka.safety_envelope import SafetyEnvelope
from franka.eval_logger import EvalLogger
from franka.se3_utils import position_error, orientation_error

from .model import SE3NeuralODE, ICNNLyapunov
from .value_model import safety_filter_se3


CONTROL_HZ = 100
EPS_CONV_POS = 0.03
EPS_CONV_ANG = 0.10
STATE_STALE_TIMEOUT = 0.05
DEFAULT_OBSTACLE_RADIUS = 0.04


def parse_args():
    ap = argparse.ArgumentParser(description="Path A: minimal Gazebo trial")
    ap.add_argument('--goal-pose', required=True, help='.npz with g_star (4,4)')
    ap.add_argument('--obstacle-pose', required=True, help='.npz with p_obs (3,)')
    ap.add_argument('--obstacle-radius', type=float, default=DEFAULT_OBSTACLE_RADIUS)
    ap.add_argument('--method', choices=['no_filter', 'cbf'], default='no_filter')
    ap.add_argument('--cbf-buffer', type=float, default=0.05)
    ap.add_argument('--gamma-cbf', type=float, default=1.0)
    ap.add_argument('--k-pos', type=float, default=0.6,
                    help='proportional gain on translation (1/s)')
    ap.add_argument('--k-rot', type=float, default=0.6,
                    help='proportional gain on rotation (rad/s per rad)')
    ap.add_argument('--max-steps', type=int, default=1500)
    ap.add_argument('--log-dir', default=str(Path.home() / 'franka_logs'))
    ap.add_argument('--trial-id', default=time.strftime('pathA_%Y%m%d_%H%M%S'))
    return ap.parse_args()


def main():
    args = parse_args()

    # ----- Load setup -----
    g_star_np = np.load(args.goal_pose)['g_star'].astype(np.float64)
    p_obs_np = np.load(args.obstacle_pose)['p_obs'].astype(np.float64)
    g_star = torch.from_numpy(g_star_np).float()
    p_obs = torch.from_numpy(p_obs_np).float()
    r = float(args.obstacle_radius)

    # ----- Models (no checkpoint needed for Path A) -----
    f_theta = SE3NeuralODE(k_pos=args.k_pos, k_rot=args.k_rot)
    f_theta.set_goal(g_star)
    f_theta.eval()
    V_phi = ICNNLyapunov()
    V_phi.eval()

    # ----- ROS -----
    rospy.init_node('testA_run_sim', anonymous=True)
    rospy.loginfo(f"Path A starting | method={args.method}")
    bridge = FrankaROSBridge()
    bridge.start()
    # Path A: relaxed envelope for sim. Tighten for hardware.
    envelope = SafetyEnvelope(
        workspace_box=((-0.5, 1.0), (-1.0, 1.0), (-0.5, 1.0)),
        v_max=0.5,
        w_max=2.0,
        deep_violation=-0.10,
    )

    logger = EvalLogger(
        log_dir=args.log_dir, trial_id=args.trial_id,
        meta=dict(method=args.method, mode='pathA',
                  obstacle_radius=r, control_hz=CONTROL_HZ),
    )

    # ----- Wait for first state -----
    try:
        snap0 = bridge.wait_for_state(timeout=10.0)
    except TimeoutError as e:
        rospy.logerr(str(e))
        bridge.stop()
        sys.exit(3)
    rospy.loginfo(f"Got first state seq={snap0.seq}; entering control loop")

    # ----- Loop -----
    rate = rospy.Rate(CONTROL_HZ)
    step = 0
    outcome = "step_budget_exhausted"
    success = False
    torch.set_num_threads(1)

    while not rospy.is_shutdown() and step < args.max_steps:
        loop_t0 = time.perf_counter()

        if bridge.get_age() > STATE_STALE_TIMEOUT:
            bridge.publish_zero()
            rospy.logwarn_throttle(1.0, "State stale; publishing zero")
            rate.sleep()
            continue

        snap = bridge.get_latest_state()
        g_np = snap.g
        p = g_np[:3, 3]

        try:
            g_t = torch.from_numpy(g_np).float()
            xi_safe_t, info = safety_filter_se3(
                g=g_t, g_star=g_star,
                f_theta=f_theta, V_phi=V_phi, V_theta=None,
                p_obs=p_obs, r=r,
                method=args.method,
                cbf_buffer=args.cbf_buffer,
                gamma_cbf=args.gamma_cbf,
            )
            xi_safe = xi_safe_t.numpy()
        except Exception as e:
            rospy.logerr(f"Filter exception: {e}")
            bridge.publish_zero()
            outcome = f"filter_exception:{type(e).__name__}"
            break

        xi_publishable, ok, env_reason = envelope.filter(xi_safe, p, info.h)
        if not ok:
            bridge.publish_zero()
            outcome = f"envelope:{env_reason}"
            break

        bridge.publish_twist(xi_publishable)

        pos_err = position_error(g_np, g_star_np)
        ang_err = orientation_error(g_np, g_star_np)
        if pos_err < EPS_CONV_POS and ang_err < EPS_CONV_ANG:
            outcome = "converged"
            success = True
            break

        latency = time.perf_counter() - loop_t0
        logger.step(
            step,
            t=rospy.Time.now().to_sec(),
            g=g_np, p=p, p_obs=p_obs_np,
            xi_nominal=info.xi_nominal.numpy(),
            xi_safe=xi_publishable,
            V=info.V, h=info.h,
            in_A=int(info.in_A),
            cbf_active=int(info.cbf_active),
            delta_norm=info.delta_norm,
            pos_err=pos_err, ang_err=ang_err,
            latency=latency,
        )

        if step % 50 == 0:
            rospy.loginfo(
                f"step={step} pos_err={pos_err:.3f} ang_err={ang_err:.3f} "
                f"h={info.h:.3f} cbf={int(info.cbf_active)}"
            )

        step += 1
        rate.sleep()

    bridge.publish_zero()
    bridge.stop()
    logger.set_outcome(success, outcome)
    logger.close()
    rospy.loginfo(f"Trial ended: {outcome} (success={success}, steps={step})")
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
