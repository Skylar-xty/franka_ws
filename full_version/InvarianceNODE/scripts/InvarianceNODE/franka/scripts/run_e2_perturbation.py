"""E2 — Human-perturbed obstacle (video money shot).

Uses ONLINE-ANALYTIC value computation in Region B (mode=online), so V
tracks the moving obstacle. AprilTag tracker provides p_obs at ~30 Hz.

This script does NOT iterate over multiple ICs automatically. Instead it
launches one filter session per (method, perturbation_pattern) and
expects a human to perform the perturbation on camera. The operator
hits Ctrl-C (or the take ends after --duration seconds).

Usage:
  python -m franka.scripts.run_e2_perturbation \
      --stage1 checkpoints/franka_stage1.pt \
      --goal-pose checkpoints/g_star.npz \
      --method ours \
      --pattern P1 \
      --take 1
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


METHODS = ['no_filter', 'hand_cbf', 'ours']
PATTERNS = ['P1_frontal', 'P2_lateral', 'P3_sustained']


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage1', required=True)
    ap.add_argument('--v-theta', default=None,
                    help="Optional; ignored when --mode=online (default for E2)")
    ap.add_argument('--goal-pose', required=True)
    ap.add_argument('--obstacle-radius', type=float, default=0.04)
    ap.add_argument('--apriltag-frame', default='obstacle_tag')
    ap.add_argument('--method', choices=METHODS, required=True)
    ap.add_argument('--pattern', choices=PATTERNS, required=True)
    ap.add_argument('--take', type=int, default=1)
    ap.add_argument('--duration', type=float, default=30.0,
                    help='seconds before auto-stop')
    ap.add_argument('--out-dir', default='results/e2_perturbation')
    ap.add_argument('--countdown', type=int, default=3,
                    help='count down before launch (camera roll)')
    return ap.parse_args()


def main():
    args = parse_args()
    trial_id = f"{args.method}_{args.pattern}_take{args.take}"
    out_dir = Path(args.out_dir) / args.method
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== E2 trial {trial_id} ===")
    print(f"  Method:   {args.method}")
    print(f"  Pattern:  {args.pattern}")
    print(f"  Duration: {args.duration} s")
    print()
    print("Pattern instructions:")
    if args.pattern == 'P1_frontal':
        print("  Slowly push the AprilTag ball straight at the EE from the front,")
        print("  hold 2 s within ~5 cm, then withdraw. Repeat once or twice.")
    elif args.pattern == 'P2_lateral':
        print("  As the EE moves toward goal, sweep the ball laterally across")
        print("  its expected path.")
    elif args.pattern == 'P3_sustained':
        print("  Press the ball slowly into the EE neighborhood and HOLD for 5+ s.")
        print("  Watch for any contour-locking or tangential drift.")

    for k in range(args.countdown, 0, -1):
        print(f"\n  Starting in {k}...", end="", flush=True)
        time.sleep(1.0)
    print(" GO\n")

    # Launch the filter in ONLINE mode (Region B re-rolls on every step)
    max_steps = int(args.duration * 100)        # 100 Hz
    cmd = [
        sys.executable, '-m', 'franka.online_filter',
        '--stage1', args.stage1,
        '--goal-pose', args.goal_pose,
        '--mode', 'online',                      # KEY DIFFERENCE FROM E1
        '--method', args.method,
        '--obstacle-mode', 'apriltag',
        '--obstacle-radius', str(args.obstacle_radius),
        '--log-dir', str(out_dir),
        '--trial-id', trial_id,
        '--max-steps', str(max_steps),
    ]
    if args.v_theta:
        cmd += ['--v-theta', args.v_theta]
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\nKeyboard interrupt; trial ended.")

    print(f"\nLogs in {out_dir}/{trial_id}_*")


if __name__ == '__main__':
    main()
