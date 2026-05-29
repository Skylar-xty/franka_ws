"""
拆解 rollout: raw / CLF only / CLF+CBF, 看哪个 projection 导致绕弯。

如果 'CLF only' rollout 已经偏离 demo → V_phi 学得不对, 关 CBF 也救不回来.
如果 'CLF only' 像 demo, 但 'CLF+CBF' 偏离 → CBF 推太狠, 调小 alpha_cbf 或换 soft.
如果 'raw' 像 demo, 但 'CLF only' 偏离 → V_phi 单方面破坏 demo 对齐.

Usage:
  cd lasa/v2 && conda run -n invode python _diagnose_rollout_split.py \
      --ckpt-prefix Sshape_warped_h128_proj_a0.01_e18000_lr0.001_lp0.5_cbf1.0_no2_lph0.1_mask_wu3000_inline
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from model import WarpedICNN
from data_loader.data import load_lasa, load_lasa_raw
from stage2_train import place_obstacles, get_normalization_params
from model_safe import SafeNeuralODE


def rollout(f_theta, x0, dt=0.01, n_steps=1000, goal_norm=None, tol=0.1,
            need_grad=True):
    """Simple Euler rollout. f_theta forward must be properly configured.

    need_grad=False skips the requires_grad/enable_grad dance — use it for
    the raw mode where no projection is enabled (no autograd through V_phi
    is needed).
    """
    xs = [x0.detach().cpu().numpy().copy()]
    x = x0.clone()
    for _ in range(n_steps):
        if need_grad:
            with torch.enable_grad():
                x_in = x.detach().requires_grad_(True)
                f = f_theta(None, x_in).detach()
        else:
            with torch.no_grad():
                f = f_theta(None, x.detach())
        x = x + dt * f
        xs.append(x.detach().cpu().numpy().copy())
        if goal_norm is not None and torch.linalg.norm(x - goal_norm) < tol:
            break
    return np.stack(xs, axis=0)[:, 0, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shape', default='Sshape')
    ap.add_argument('--ckpt-prefix', required=True)
    ap.add_argument('--ckpt-dir', default='./checkpoint')
    ap.add_argument('--out-dir', default='./results')
    ap.add_argument('--obs-fracs', type=float, nargs='+', default=[0.33, 0.66])
    ap.add_argument('--obs-radius', type=float, default=0.06)
    ap.add_argument('--alpha', type=float, default=0.01)
    ap.add_argument('--alpha-cbf', type=float, default=1.0)
    ap.add_argument('--h-cap', type=float, default=float('inf'),
                    help='Bounded barrier cap (must match training value).')
    ap.add_argument('--n-rollouts', type=int, default=5)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    positions, _, goal = load_lasa(args.shape, None, use_torch=True)
    positions, goal = positions.to(device), goal.to(device)
    obstacles = place_obstacles(args.shape, None, fracs=tuple(args.obs_fracs),
                                radius_frac=args.obs_radius)
    centers = torch.tensor(np.stack([o['center'] for o in obstacles]),
                           dtype=torch.float32, device=device)
    radii = torch.tensor(np.stack([o['radius'] for o in obstacles]),
                         dtype=torch.float32, device=device)
    demos_raw, _, _, _ = load_lasa_raw(args.shape, None)
    mean, std = get_normalization_params(args.shape, None)

    f = SafeNeuralODE(hidden_dim=128).to(device)
    V = WarpedICNN(input_dim=2, hidden_dims=[128, 128]).to(device)
    f.enable_projection(V, goal, alpha=args.alpha)
    f.load_state_dict(
        torch.load(f'{args.ckpt_dir}/{args.ckpt_prefix}_ode.pt',
                   map_location=device), strict=False)
    V.load_state_dict(
        torch.load(f'{args.ckpt_dir}/{args.ckpt_prefix}_lyapunov.pt',
                   map_location=device))
    f.eval(); V.eval()

    # Pick start points: a few demo starts
    n_demos = 7
    demo_len = len(positions) // n_demos
    starts = positions[::demo_len][:args.n_rollouts]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    titles = ['Raw f̂ (no projection)',
              'CLF only',
              'CLF + CBF (current trained)']

    for ax_idx, (mode, title) in enumerate(zip(['raw', 'clf', 'clf_cbf'], titles)):
        print(f"[{ax_idx + 1}/3] mode = {mode} ...")
        ax = axes[ax_idx]
        # Configure projections
        if mode == 'raw':
            f.disable_projection()
            f.disable_cbf_projection()
            need_grad = False
        elif mode == 'clf':
            f.enable_projection(V, goal, alpha=args.alpha)
            f.disable_cbf_projection()
            need_grad = True
        else:
            f.enable_projection(V, goal, alpha=args.alpha)
            f.enable_cbf_projection(centers, radii, alpha_cbf=args.alpha_cbf,
                                    n_iter=2, h_cap=args.h_cap)
            need_grad = True

        # Plot demos
        for d in demos_raw:
            ax.plot(d[:, 0], d[:, 1], 'k-', alpha=0.18, lw=1.0)

        # Roll out from each start
        for i, x0 in enumerate(starts):
            traj_norm = rollout(f, x0.unsqueeze(0), dt=0.01, n_steps=1000,
                                goal_norm=goal.unsqueeze(0), tol=0.1,
                                need_grad=need_grad)
            print(f"    IC {i+1}/{len(starts)}: {len(traj_norm)} steps")
            traj_raw = traj_norm * std + mean
            ax.plot(traj_raw[:, 0], traj_raw[:, 1], lw=2,
                    label=f'IC {i+1}' if ax_idx == 0 else None)

        for o in obstacles:
            ax.add_patch(patches.Circle(o['center_raw'], o['radius_raw'],
                                        fill=True, fc='red', ec='darkred',
                                        alpha=0.25, lw=1.5))
        goal_raw = goal.cpu().numpy() * std + mean
        ax.plot(goal_raw[0], goal_raw[1], 'r*', ms=18,
                markeredgecolor='black', markeredgewidth=1)

        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(title, fontweight='bold')
        if ax_idx == 0:
            ax.legend(fontsize=8, loc='best')

    fig.suptitle(f'Rollout split — {args.shape} ({args.ckpt_prefix})',
                 fontsize=11)
    fig.tight_layout()
    out = Path(args.out_dir) / f'{args.ckpt_prefix}_rollout_split.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == '__main__':
    main()
