"""E3 — Wipe-on-plane with obstacle (SE(3) story figure).

Per IC, run all methods on the SAME sheet of paper using different pen
colors so the resulting traces can be compared photograph-to-photograph.

Operator workflow per IC:
  1. Place a fresh sheet, tape down corners.
  2. Verify obstacle base is in the calibrated location.
  3. For each method (loaded from --methods order):
       a. Swap pen to the color assigned to the method.
       b. Press Enter when ready.
       c. Script resets arm to IC pose, runs filter for --max-steps.
       d. Script lifts pen at end (zero twist + envelope holds pose).
  4. Photograph the sheet from the calibrated overhead camera.
  5. Move on to the next IC.

Usage:
  python -m franka.scripts.run_e3_wipe \
      --stage1 checkpoints/franka_wipe_stage1.pt \
      --v-theta checkpoints/franka_wipe_v_theta.pt \
      --goal-pose checkpoints/g_star_wipe.npz \
      --obstacle-pose checkpoints/p_obs_wipe.npz \
      --ics checkpoints/e3_ics.npz \
      --out-dir results/e3_wipe
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


METHODS = ['no_filter', 'hand_cbf', 'ours']
PEN_COLORS = {
    'no_filter': 'red',
    'hand_cbf':  'blue',
    'ours':      'green',
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage1', required=True)
    ap.add_argument('--v-theta', required=True)
    ap.add_argument('--goal-pose', required=True)
    ap.add_argument('--obstacle-pose', required=True)
    ap.add_argument('--obstacle-radius', type=float, default=0.04)
    ap.add_argument('--ics', required=True)
    ap.add_argument('--methods', nargs='+', default=METHODS)
    ap.add_argument('--out-dir', default='results/e3_wipe')
    ap.add_argument('--max-steps', type=int, default=1500)
    ap.add_argument('--reset-service', default='/move_to_g',
                    help="rosservice that drives EE to a target SE(3) pose")
    ap.add_argument('--auto', action='store_true',
                    help="Skip operator prompts (batch mode for testing)")
    return ap.parse_args()


def reset_to_g(g: np.ndarray, service: str) -> bool:
    payload = json.dumps({"g": g.flatten().tolist()})
    try:
        subprocess.run(['rosservice', 'call', '--wait', service, payload],
                       check=True, timeout=15.0)
        return True
    except Exception as e:
        print(f"  [reset] failed: {e}")
        return False


def prompt(msg: str, auto: bool) -> None:
    if auto:
        return
    input(f"\n  >>> {msg} (Enter when ready)")


def main():
    args = parse_args()

    blob = np.load(args.ics)
    g0_list = blob['g0_list']                # (N, 4, 4)
    print(f"Loaded {len(g0_list)} ICs")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sheet_log = []

    for ic_idx, g0 in enumerate(g0_list):
        print(f"\n=========== Sheet {ic_idx:02d} (IC) ===========")
        prompt("Place a fresh sheet, tape corners, verify obstacle position.",
               args.auto)
        sheet_record = {"sheet_idx": ic_idx, "trials": []}

        for method in args.methods:
            color = PEN_COLORS.get(method, "?")
            print(f"\n--- {method} (pen color: {color}) ---")
            prompt(f"Swap to {color} pen.", args.auto)

            # Reset to IC
            if not reset_to_g(g0, args.reset_service):
                continue
            time.sleep(1.0)

            trial_id = f"sheet{ic_idx:02d}_{method}"
            method_dir = out_dir / method
            method_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                sys.executable, '-m', 'franka.online_filter',
                '--stage1', args.stage1,
                '--v-theta', args.v_theta,
                '--goal-pose', args.goal_pose,
                '--mode', 'supervised',
                '--method', method,
                '--obstacle-mode', 'static',
                '--obstacle-pose', args.obstacle_pose,
                '--obstacle-radius', str(args.obstacle_radius),
                '--log-dir', str(method_dir),
                '--trial-id', trial_id,
                '--max-steps', str(args.max_steps),
            ]
            print(f"  -> {' '.join(cmd)}")
            result = subprocess.run(cmd)
            sheet_record["trials"].append({
                "method": method,
                "color": color,
                "trial_id": trial_id,
                "exit_code": result.returncode,
            })
            time.sleep(1.5)

        prompt(f"Done with sheet {ic_idx:02d}. Photograph and label.",
               args.auto)
        sheet_log.append(sheet_record)

    with open(out_dir / "sheet_log.json", 'w') as f:
        json.dump(sheet_log, f, indent=2)
    print(f"\nWrote {out_dir/'sheet_log.json'}")


if __name__ == '__main__':
    main()
