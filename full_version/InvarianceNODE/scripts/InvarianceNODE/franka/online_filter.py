"""100 Hz online HJB safety filter — main control loop.

Architecture:
  1. ROS bridge subscribes to FrankaState in a background thread, caches
     the latest snapshot under a lock.
  2. This module's main thread runs a fixed-rate loop at CONTROL_HZ.
  3. Per step:
       - Read latest state
       - Read latest obstacle pose
       - Compute nominal twist via f_theta(g)
       - Run safety_filter_se3 (region routing + closed-form QP)
       - Run application-layer safety envelope
       - Publish twist
       - Log

The loop keeps running until any of:
  - ROS shutdown
  - Convergence to goal (||p - p*|| < eps_conv AND orientation aligned)
  - Hard e-stop from envelope
  - Step budget exhausted

Algorithm parts (safety_filter_se3) are stubbed — this loop's structure
remains valid regardless of how the inner math is implemented.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

try:
    import rospy
    HAVE_ROS = True
except ImportError:
    HAVE_ROS = False

from .ros_bridge import FrankaROSBridge
from .obstacle_tracker import ObstacleTracker
from .safety_envelope import SafetyEnvelope
from .eval_logger import EvalLogger
from .se3_utils import position_error, orientation_error


# =============================================================================
# Defaults
# =============================================================================
CONTROL_HZ = 100
EPS_CONV_POS = 0.03           # m
EPS_CONV_ANG = 0.10           # rad
STATE_STALE_TIMEOUT = 0.05    # s -> publish zero
GC_INTERVAL_STEPS = 200


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class FilterConfig:
    stage1_path: str
    v_theta_path: Optional[str]
    goal_pose_path: str
    obstacle_mode: str = 'static'           # 'static' | 'apriltag'
    obstacle_pose_path: Optional[str] = None
    obstacle_radius: float = 0.04
    mode: str = 'supervised'                # 'supervised' | 'online'
    method: str = 'ours'                    # 'ours' | 'no_filter' | 'hand_cbf' | 'truncation'
    log_dir: str = 'results/run'
    trial_id: str = 'trial_000'
    max_steps: int = 1500
    gamma_cbf: float = 1.0
    cbf_buffer: float = 0.02
    use_clf: bool = True


# =============================================================================
# Model loading
# =============================================================================
def load_models(cfg: FilterConfig, device: str = 'cpu'):
    """Load Stage-1 (f_theta + V_phi) and optionally Stage-2 (V_theta).

    Returns (f_theta, V_phi, V_theta, g_star).
    The Stage-1/2 modules are STUBS at this point; loading is wrapped in
    try/except so the rest of the pipeline can be exercised end-to-end
    even before model.py is filled in.
    """
    from .model import SE3NeuralODE, ICNNLyapunov
    from .value_model import VTheta

    g_star = torch.from_numpy(np.load(cfg.goal_pose_path)['g_star']).float()

    try:
        ckpt1 = torch.load(cfg.stage1_path, map_location=device)
        f_theta = SE3NeuralODE(**ckpt1.get('arch', {})).to(device)
        V_phi = ICNNLyapunov(**ckpt1.get('v_arch', {})).to(device)
        f_theta.load_state_dict(ckpt1['f'])
        V_phi.load_state_dict(ckpt1['v'])
        f_theta.eval(); V_phi.eval()
        f_theta.set_goal(g_star)
    except Exception as e:
        print(f"[WARN] Stage-1 load failed (likely stub): {e}")
        f_theta, V_phi = None, None

    V_theta = None
    if cfg.v_theta_path is not None:
        try:
            ckpt2 = torch.load(cfg.v_theta_path, map_location=device)
            V_theta = VTheta(**ckpt2.get('arch', {})).to(device)
            V_theta.load_state_dict(ckpt2['v'])
            V_theta.eval()
        except Exception as e:
            print(f"[WARN] Stage-2 load failed (likely stub): {e}")

    return f_theta, V_phi, V_theta, g_star


# =============================================================================
# Per-step computation (delegates to value_model.safety_filter_se3)
# =============================================================================
def step_compute_twist(
    g: torch.Tensor,
    g_star: torch.Tensor,
    f_theta,
    V_phi,
    V_theta,
    p_obs: torch.Tensor,
    r: float,
    cfg: FilterConfig,
):
    """Returns (xi_safe_np, info_dict)."""
    from .value_model import safety_filter_se3, safety_h

    if cfg.method == 'no_filter':
        # Bypass: just nominal Stage-1 twist
        with torch.no_grad():
            xi = f_theta(None, g.unsqueeze(0)).squeeze(0).cpu().numpy()
        h = float(safety_h(g.unsqueeze(0), p_obs, r).item())
        return xi, dict(V=h, h=h, in_A=True, xi_nominal=xi,
                        delta_norm=0.0, push=0.0, cbf_active=False)

    # 'ours' | 'hand_cbf' | 'truncation' all dispatch through safety_filter_se3,
    # which switches its internal logic on the method flag (see value_model.py).
    xi_t, info = safety_filter_se3(
        g=g, g_star=g_star,
        f_theta=f_theta, V_phi=V_phi, V_theta=V_theta,
        p_obs=p_obs, r=r,
        mode=cfg.mode,
        gamma_cbf=cfg.gamma_cbf,
        cbf_buffer=cfg.cbf_buffer,
        use_clf=cfg.use_clf,
    )
    return xi_t.cpu().numpy(), {
        "V": float(info.V),
        "h": float(info.h),
        "in_A": bool(info.in_A),
        "xi_nominal": info.xi_nominal.cpu().numpy(),
        "delta_norm": float(info.delta_norm),
        "push": float(info.push),
        "cbf_active": bool(info.cbf_active),
    }


# =============================================================================
# Main loop
# =============================================================================
def run(cfg: FilterConfig) -> int:
    if not HAVE_ROS:
        print("ERROR: rospy not importable. Source your ROS workspace first.")
        return 2

    # ---- PyTorch perf knobs ----
    torch.set_num_threads(1)
    gc.disable()

    # ---- ROS init ----
    rospy.init_node('hjb_filter', anonymous=True)
    rospy.loginfo(f"HJB filter starting | method={cfg.method} mode={cfg.mode}")

    # ---- Models ----
    f_theta, V_phi, V_theta, g_star = load_models(cfg)
    g_star_np = g_star.numpy()

    # ---- ROS bridge ----
    bridge = FrankaROSBridge()
    bridge.start()

    # ---- Obstacle ----
    obstacle = ObstacleTracker(
        mode=cfg.obstacle_mode,
        radius=cfg.obstacle_radius,
        static_pose_path=cfg.obstacle_pose_path,
    )
    obstacle.start()

    # ---- Envelope + logger ----
    envelope = SafetyEnvelope()
    logger = EvalLogger(
        log_dir=cfg.log_dir,
        trial_id=cfg.trial_id,
        meta={
            "method": cfg.method,
            "mode": cfg.mode,
            "obstacle_mode": cfg.obstacle_mode,
            "obstacle_radius": cfg.obstacle_radius,
            "control_hz": CONTROL_HZ,
        },
    )

    # ---- Wait for first state ----
    try:
        snap0 = bridge.wait_for_state(timeout=10.0)
    except TimeoutError as e:
        rospy.logerr(str(e))
        bridge.stop()
        return 3
    rospy.loginfo(f"Got first state seq={snap0.seq}; entering control loop")

    # Wait for first obstacle if needed
    if cfg.obstacle_mode == 'apriltag':
        deadline = rospy.Time.now().to_sec() + 5.0
        rate0 = rospy.Rate(20)
        while not rospy.is_shutdown() and not obstacle.has_pose():
            if rospy.Time.now().to_sec() > deadline:
                rospy.logerr("AprilTag obstacle not seen within 5 s")
                bridge.stop()
                return 4
            rate0.sleep()

    # ---- Main loop ----
    rate = rospy.Rate(CONTROL_HZ)
    step = 0
    outcome = "step_budget_exhausted"
    success = False

    while not rospy.is_shutdown() and step < cfg.max_steps:
        loop_t0 = time.perf_counter()

        # 1. Watchdog
        if bridge.get_age() > STATE_STALE_TIMEOUT:
            bridge.publish_zero()
            rospy.logwarn_throttle(1.0, "State stale; publishing zero")
            rate.sleep()
            continue

        # 2. Snapshot
        snap = bridge.get_latest_state()
        g_np = snap.g
        p = g_np[:3, 3]

        # 3. Obstacle
        p_obs_np = obstacle.get()
        if p_obs_np is None:
            bridge.publish_zero()
            rospy.logwarn_throttle(1.0, "Obstacle pose unavailable")
            rate.sleep()
            continue

        # 4. Compute twist
        try:
            g_t = torch.from_numpy(g_np).float()
            p_obs_t = torch.from_numpy(p_obs_np).float()
            xi_safe, info = step_compute_twist(
                g_t, g_star, f_theta, V_phi, V_theta,
                p_obs_t, cfg.obstacle_radius, cfg
            )
        except NotImplementedError as e:
            rospy.logerr(f"Algorithm stub hit: {e}")
            bridge.publish_zero()
            outcome = "algorithm_not_implemented"
            break
        except Exception as e:
            rospy.logerr(f"Filter exception: {e}")
            bridge.publish_zero()
            outcome = f"filter_exception:{type(e).__name__}"
            break

        # 5. Envelope
        xi_publishable, ok, env_reason = envelope.filter(xi_safe, p, info["h"])
        if not ok:
            bridge.publish_zero()
            outcome = f"envelope:{env_reason}"
            break

        # 6. Publish
        bridge.publish_twist(xi_publishable)

        # 7. Convergence check
        pos_err = position_error(g_np, g_star_np)
        ang_err = orientation_error(g_np, g_star_np)
        if pos_err < EPS_CONV_POS and ang_err < EPS_CONV_ANG:
            outcome = "converged"
            success = True
            break

        # 8. Log
        latency = time.perf_counter() - loop_t0
        logger.step(
            step,
            t=rospy.Time.now().to_sec(),
            g=g_np, p=p, p_obs=p_obs_np,
            xi_nominal=info["xi_nominal"], xi_safe=xi_publishable,
            V=info["V"], h=info["h"],
            in_A=int(info["in_A"]),
            cbf_active=int(info["cbf_active"]),
            delta_norm=info["delta_norm"],
            pos_err=pos_err, ang_err=ang_err,
            latency=latency,
        )

        # 9. GC between bursts
        if step % GC_INTERVAL_STEPS == GC_INTERVAL_STEPS - 1:
            gc.collect()

        step += 1
        rate.sleep()

    # ---- Cleanup ----
    bridge.publish_zero()
    bridge.stop()
    obstacle.stop()
    logger.set_outcome(success, outcome)
    logger.close()
    rospy.loginfo(f"Trial {cfg.trial_id} ended: {outcome} (success={success}, "
                  f"steps={step})")
    return 0 if success else 1


# =============================================================================
# CLI
# =============================================================================
def parse_args():
    ap = argparse.ArgumentParser(description="100 Hz HJB safety filter for Franka")
    ap.add_argument('--stage1', required=True, help='Stage-1 checkpoint .pt')
    ap.add_argument('--v-theta', default=None, help='Stage-2 checkpoint .pt')
    ap.add_argument('--goal-pose', required=True,
                    help='.npz containing g_star (4,4)')
    ap.add_argument('--mode', choices=['supervised', 'online'],
                    default='supervised',
                    help="'supervised' uses V_theta in Region B; "
                         "'online' rolls f_theta on the fly (E2)")
    ap.add_argument('--method', default='ours',
                    choices=['ours', 'no_filter', 'hand_cbf', 'truncation'])
    ap.add_argument('--obstacle-mode', choices=['static', 'apriltag'],
                    default='static')
    ap.add_argument('--obstacle-pose', default=None,
                    help='.npz containing p_obs (3,) for static mode')
    ap.add_argument('--obstacle-radius', type=float, default=0.04)
    ap.add_argument('--log-dir', default='results/run')
    ap.add_argument('--trial-id', default='trial_000')
    ap.add_argument('--max-steps', type=int, default=1500)
    ap.add_argument('--gamma-cbf', type=float, default=1.0)
    ap.add_argument('--cbf-buffer', type=float, default=0.02)
    ap.add_argument('--no-clf', action='store_true')
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = FilterConfig(
        stage1_path=args.stage1,
        v_theta_path=args.v_theta,
        goal_pose_path=args.goal_pose,
        obstacle_mode=args.obstacle_mode,
        obstacle_pose_path=args.obstacle_pose,
        obstacle_radius=args.obstacle_radius,
        mode=args.mode,
        method=args.method,
        log_dir=args.log_dir,
        trial_id=args.trial_id,
        max_steps=args.max_steps,
        gamma_cbf=args.gamma_cbf,
        cbf_buffer=args.cbf_buffer,
        use_clf=not args.no_clf,
    )
    sys.exit(run(cfg))


if __name__ == '__main__':
    main()
