"""E1 — Static reach with obstacle (quantitative table).

For each (method, IC) pair:
  1. Reset arm to IC via pose service.
  2. Wait 1 s.
  3. Launch online_filter for this method, log to results/e1_static/<method>/<id>/.
  4. Aggregate at the end into a CSV.

Usage:
  python -m franka.scripts.run_e1_trials \
      --stage1 checkpoints/franka_stage1.pt \
      --v-theta checkpoints/franka_v_theta.pt \
      --goal-pose checkpoints/g_star.npz \
      --obstacle-pose checkpoints/p_obs.npz \
      --ics checkpoints/e1_ics.npz \
      --out-dir results/e1_static
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


METHODS = ['no_filter', 'hand_cbf', 'truncation', 'ours']


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage1', required=True)
    ap.add_argument('--v-theta', required=True)
    ap.add_argument('--goal-pose', required=True)
    ap.add_argument('--obstacle-pose', required=True)
    ap.add_argument('--obstacle-radius', type=float, default=0.04)
    ap.add_argument('--ics', required=True,
                    help='.npz containing q0_list (N, 7) joint configs')
    ap.add_argument('--out-dir', default='results/e1_static')
    ap.add_argument('--methods', nargs='+', default=METHODS,
                    choices=METHODS + ['all'])
    ap.add_argument('--max-steps', type=int, default=1000)
    ap.add_argument('--reset-service', default='/move_to_q',
                    help="rosservice that drives joints to a target q")
    ap.add_argument('--reset-timeout', type=float, default=15.0)
    ap.add_argument('--inter-trial-pause', type=float, default=2.0)
    ap.add_argument('--dry-run', action='store_true')
    return ap.parse_args()


def reset_to_q(q: np.ndarray, service: str, timeout: float) -> bool:
    """Call a ROS service to move joints to q. Adjust to your IK driver."""
    payload = json.dumps({"q": q.tolist()})
    cmd = ['rosservice', 'call', '--wait', service, payload]
    try:
        subprocess.run(cmd, check=True, timeout=timeout)
        return True
    except subprocess.TimeoutExpired:
        print(f"  [reset] timeout after {timeout}s")
        return False
    except subprocess.CalledProcessError as e:
        print(f"  [reset] service call failed: {e}")
        return False


def run_trial(args, method: str, ic_idx: int, q0: np.ndarray) -> dict:
    """Reset + run one trial, return outcome dict."""
    trial_id = f"{method}_ic{ic_idx:02d}"
    out_dir = Path(args.out_dir) / method
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {trial_id} ===")
    print(f"  IC q0: {q0.round(3).tolist()}")

    if args.dry_run:
        return {"trial_id": trial_id, "dry_run": True}

    # 1. Reset
    ok = reset_to_q(q0, args.reset_service, args.reset_timeout)
    if not ok:
        return {"trial_id": trial_id, "outcome": "reset_failed"}
    time.sleep(1.0)

    # 2. Launch the filter
    cmd = [
        sys.executable, '-m', 'franka.online_filter',
        '--stage1', args.stage1,
        '--v-theta', args.v_theta,
        '--goal-pose', args.goal_pose,
        '--mode', 'supervised',                # E1 uses supervised V_theta
        '--method', method,
        '--obstacle-mode', 'static',
        '--obstacle-pose', args.obstacle_pose,
        '--obstacle-radius', str(args.obstacle_radius),
        '--log-dir', str(out_dir),
        '--trial-id', trial_id,
        '--max-steps', str(args.max_steps),
    ]
    print(f"  -> {' '.join(cmd)}")
    result = subprocess.run(cmd)
    return {
        "trial_id": trial_id,
        "exit_code": result.returncode,
        "log_dir": str(out_dir),
    }


def aggregate(out_dir: Path) -> None:
    """Walk output dirs, compile a CSV summary."""
    rows = []
    for meta_path in sorted(out_dir.rglob("*_meta.json")):
        with open(meta_path) as f:
            meta = json.load(f)
        s = meta.get("summary", {})
        rows.append({
            "trial_id": meta["trial_id"],
            "method": meta.get("method", ""),
            "success": meta.get("success", False),
            "outcome": meta.get("outcome_reason", ""),
            "min_h": s.get("min_h", np.nan),
            "violation": s.get("violation", None),
            "n_steps": s.get("n_steps", 0),
            "latency_p99": s.get("latency_p99", np.nan),
            "region_A_fraction": s.get("region_A_fraction", np.nan),
        })
    if not rows:
        print("No trials found to aggregate.")
        return
    csv_path = out_dir / "summary.csv"
    keys = list(rows[0].keys())
    with open(csv_path, 'w') as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    print(f"\nWrote {csv_path}")


def main():
    args = parse_args()
    methods = METHODS if 'all' in args.methods else args.methods

    blob = np.load(args.ics)
    q0_list = blob['q0_list']
    print(f"Loaded {len(q0_list)} ICs")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for method in methods:
        for i, q0 in enumerate(q0_list):
            run_trial(args, method, i, q0)
            time.sleep(args.inter_trial_pause)

    aggregate(out_dir)


if __name__ == '__main__':
    main()
