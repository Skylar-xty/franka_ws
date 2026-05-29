"""
Poster figure: rollouts overlaid on the projected vector field.

Single clean panel, raw-space coordinates, minimal annotation.
Uses the same checkpoint loader as validate.py.

Usage:
  python validate_poster.py --shape Snake --ckpt-prefix <prefix> --no-obstacles
  python validate_poster.py --shape Sshape --ckpt-prefix <prefix> \
      --obs-fracs 0.33 0.66 --obs-radius 0.08 --alpha-cbf 1.0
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

from data_loader.data import load_lasa_raw, load_lasa_numpy
from stage2_train import place_obstacles, get_normalization_params

from validate import load_v2


def make_poster_figure(shape_name='Sshape', data_dir=None,
                       checkpoint_dir='./checkpoint',
                       output_dir='./results',
                       ckpt_prefix=None, hidden_dim=128, lyap_type='warped',
                       alpha=0.01, alpha_cbf=1.0, cbf_n_iter=2,
                       obstacles_kwargs=None, no_obstacles=False,
                       dt=0.005, n_steps=2000, n_rollouts=7,
                       n_grid=28, h_cap=float('inf'),
                       out_suffix='poster', device='cpu'):
    print(f"\n{'='*60}\nPoster figure — {shape_name}\n{'='*60}")

    # ---- Load model ------------------------------------------------------
    f_theta, V_phi, ckpt_prefix = load_v2(
        shape_name, checkpoint_dir, ckpt_prefix=ckpt_prefix,
        hidden_dim=hidden_dim, lyap_type=lyap_type,
        alpha=alpha, device=device)
    print(f"  Loaded: {ckpt_prefix}")

    # ---- Data + normalization -------------------------------------------
    demos_pos_raw, _, _, goal_raw = load_lasa_raw(shape_name, data_dir)
    pos_norm, _, goal_norm = load_lasa_numpy(shape_name, data_dir)
    mean, std = get_normalization_params(shape_name, data_dir)
    goal_t = torch.tensor(goal_norm, dtype=torch.float32, device=device)

    # ---- Obstacles -------------------------------------------------------
    if no_obstacles:
        obstacles = []
    else:
        obstacles = place_obstacles(shape_name, data_dir,
                                    **(obstacles_kwargs or {}))
    print(f"  {len(obstacles)} obstacle(s).")

    # ---- Enable projection layer ----------------------------------------
    f_theta.enable_projection(V_phi, goal_t, alpha=alpha)
    if obstacles:
        c_t = torch.tensor(np.stack([o['center'] for o in obstacles]),
                           dtype=torch.float32, device=device)
        r_t = torch.tensor(np.stack([o['radius'] for o in obstacles]),
                           dtype=torch.float32, device=device)
        f_theta.enable_cbf_projection(c_t, r_t,
                                      alpha_cbf=alpha_cbf, n_iter=cbf_n_iter,
                                      h_cap=h_cap)

    # ---- Rollouts in normalized space, plotted in raw space -------------
    rollout_trajs = []
    for i in range(min(n_rollouts, len(demos_pos_raw))):
        x0_norm = (demos_pos_raw[i][0] - mean) / std
        x = x0_norm.copy()
        traj = [x.copy()]
        for _ in range(n_steps):
            x_t = torch.tensor(x, dtype=torch.float32,
                               device=device).unsqueeze(0).requires_grad_(True)
            x_dot = f_theta(None, x_t).detach().squeeze(0).cpu().numpy()
            x = x + dt * x_dot
            traj.append(x.copy())
            if np.linalg.norm(x - goal_norm) < 0.05:
                break
        rollout_trajs.append(np.array(traj))

    # ---- Grid in RAW space, framed on demos + rollouts ------------------
    all_xy_raw = [p for p in demos_pos_raw]
    all_xy_raw += [t * std + mean for t in rollout_trajs]
    pts = np.concatenate(all_xy_raw, axis=0)
    pad_x = 0.12 * (pts[:, 0].max() - pts[:, 0].min() + 1e-6)
    pad_y = 0.12 * (pts[:, 1].max() - pts[:, 1].min() + 1e-6)
    x_min, x_max = pts[:, 0].min() - pad_x, pts[:, 0].max() + pad_x
    y_min, y_max = pts[:, 1].min() - pad_y, pts[:, 1].max() + pad_y

    # n_grid scaled per axis to keep streamline density similar in x and y
    aspect = (x_max - x_min) / (y_max - y_min + 1e-6)
    nx = max(int(round(n_grid * aspect)), n_grid)
    ny = n_grid
    gx = np.linspace(x_min, x_max, nx)
    gy = np.linspace(y_min, y_max, ny)
    GX, GY = np.meshgrid(gx, gy)
    grid_raw = np.stack([GX.ravel(), GY.ravel()], axis=1)
    grid_norm = (grid_raw - mean) / std
    grid_t = torch.tensor(grid_norm, dtype=torch.float32,
                          device=device).requires_grad_(True)
    f_norm = f_theta(None, grid_t).detach().cpu().numpy()
    f_raw = f_norm * std        # dx_raw/dt = dx_norm/dt * std (per-axis)
    U = f_raw[:, 0].reshape(ny, nx)
    V = f_raw[:, 1].reshape(ny, nx)
    speed = np.sqrt(U ** 2 + V ** 2)

    # ---- Plot (raw space, wide aspect) ---------------------------------
    # Figure size auto-matches data aspect so set_aspect('equal') doesn't
    # waste canvas with side padding.
    fig_h = 6.0
    fig_w = max(fig_h * aspect * 1.05, 6.5)   # ~5% extra for margins / legend
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Vector field underneath
    strm = ax.streamplot(gx, gy, U, V, color=speed,
                         cmap='coolwarm', linewidth=1.2, arrowsize=1.2)

    # Demos: light gray (raw space)
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], color='0.55', lw=1.4, alpha=0.65)

    # Rollouts (transform back to raw space)
    cmap = plt.cm.tab10(np.linspace(0, 1, max(len(rollout_trajs), 1)))
    for i, traj in enumerate(rollout_trajs):
        traj_raw = traj * std + mean
        ax.plot(traj_raw[:, 0], traj_raw[:, 1],
                color=cmap[i], lw=2.6, alpha=0.95, zorder=4)
        ax.plot(traj_raw[0, 0], traj_raw[0, 1],
                'o', color=cmap[i], ms=9,
                mec='black', mew=1.0, zorder=5)

    # Obstacles (raw space)
    for obs in obstacles:
        circ = patches.Circle(obs['center_raw'], obs['radius_raw'],
                              fill=True, fc='red', ec='darkred',
                              lw=2, alpha=0.30, zorder=3)
        ax.add_patch(circ)

    # Goal (raw space)
    ax.plot(goal_raw[0], goal_raw[1], '*', color='gold', ms=24,
            mec='black', mew=1.5, zorder=6)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.set_title(f'Stable NODE ({shape_name})',
                 fontsize=20, fontweight='bold', pad=12)

    fig.tight_layout()

    # ---- Save -----------------------------------------------------------
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    obs_tag = ''
    if obstacles:
        r0 = float(obstacles[0]['radius_raw'])
        obs_tag = f'_obs{len(obstacles)}_r{r0:.2f}'
    user_tag = f'_{out_suffix.lstrip("_")}' if out_suffix else ''
    out = (Path(output_dir)
           / f'{ckpt_prefix}_n{n_steps}{obs_tag}{user_tag}.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Poster figure: rollouts overlaid on projected vector field')
    parser.add_argument('--shape', type=str, default='Sshape')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoint')
    parser.add_argument('--output-dir', type=str, default='./results')
    parser.add_argument('--ckpt-prefix', type=str, default=None)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--lyap-type', type=str, default='warped',
                        choices=['icnn', 'posdef', 'picnn', 'warped'])
    parser.add_argument('--alpha', type=float, default=0.01)
    parser.add_argument('--alpha-cbf', type=float, default=1.0)
    parser.add_argument('--cbf-n-iter', type=int, default=2)
    parser.add_argument('--h-cap', type=float, default=float('inf'))

    parser.add_argument('--obs-radius', type=float, default=0.08)
    parser.add_argument('--obs-fracs', type=float, nargs='+',
                        default=[1/3, 2/3])
    parser.add_argument('--obs-centers', type=float, nargs='+', default=None)
    parser.add_argument('--n-obs', type=int, default=0)
    parser.add_argument('--no-obstacles', action='store_true')

    parser.add_argument('--dt', type=float, default=0.005)
    parser.add_argument('--n-steps', type=int, default=2000)
    parser.add_argument('--n-rollouts', type=int, default=7)
    parser.add_argument('--n-grid', type=int, default=20,
                        help='Streamplot grid resolution (validate.py uses 20)')
    parser.add_argument('--out-suffix', type=str, default='poster')

    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    if args.obs_centers is not None:
        if len(args.obs_centers) % 2 != 0:
            raise ValueError("--obs-centers needs an even count of floats")
        centers = [(args.obs_centers[2*i], args.obs_centers[2*i+1])
                   for i in range(len(args.obs_centers) // 2)]
        obstacles_kwargs = dict(radius_frac=args.obs_radius,
                                centers_raw=centers)
    elif args.n_obs > 0:
        fracs = tuple((i + 1) / (args.n_obs + 1) for i in range(args.n_obs))
        obstacles_kwargs = dict(fracs=fracs, radius_frac=args.obs_radius)
    else:
        obstacles_kwargs = dict(fracs=tuple(args.obs_fracs),
                                radius_frac=args.obs_radius)

    make_poster_figure(
        shape_name=args.shape, data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        ckpt_prefix=args.ckpt_prefix, hidden_dim=args.hidden_dim,
        lyap_type=args.lyap_type,
        alpha=args.alpha, alpha_cbf=args.alpha_cbf,
        cbf_n_iter=args.cbf_n_iter,
        obstacles_kwargs=obstacles_kwargs,
        no_obstacles=args.no_obstacles,
        dt=args.dt, n_steps=args.n_steps, n_rollouts=args.n_rollouts,
        n_grid=args.n_grid, h_cap=args.h_cap,
        out_suffix=args.out_suffix, device=device)
