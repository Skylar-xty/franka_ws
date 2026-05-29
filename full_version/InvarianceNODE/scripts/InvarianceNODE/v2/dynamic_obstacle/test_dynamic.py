"""
Inference-time test: SafeNeuralODE + DynamicCBFProjector on moving obstacles.

Loads a Stage-1-v2 checkpoint trained with static (or no) obstacles, then
rolls trajectories out under a prescribed obstacle motion. Outputs:
  - {prefix}_snapshots.png   row of 5 time-slices showing trajectory + obstacle
  - {prefix}_overlay.png     single panel with obstacle "ghosts" at multiple t
  - {prefix}_h_curves.png    h(x(t), t) along each rollout (sanity: h ≥ 0)
  - {prefix}_report.json     numeric safety summary

Usage:
  python test_dynamic.py --shape Sshape \\
      --ckpt-prefix Sshape_warped_h128_proj_a0.01_e20000_lr0.001_lp0.5_cbf1.0_no1_lph0.1_hcap1.0_mask_wu2000_inline \\
      --motion circular --omega 1.5 --motion-radius 0.3 --T 8.0 --dt 0.02 \\
      --h-cap 1.0
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))   # repo: .../InvarianceNODE/lasa
sys.path.insert(0, str(HERE.parent))           # .../lasa/v2

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from model import ICNN, PosDefICNN, PICNN, WarpedICNN
from model_safe import SafeNeuralODE
from data_loader.data import load_lasa_raw
from stage2_train import place_obstacles, get_normalization_params

from dynamic_cbf import DynamicCBFProjector
from motions import FACTORY as MOTION_FACTORY


# ===========================================================================
# Rollout
# ===========================================================================
def rollout(projector, x0, T, dt, device='cpu'):
    """Forward-Euler rollout of dx/dt = projector(x, t) from x0 over [0, T].

    Returns:
        traj_norm:    (n_steps+1, n_starts, D)    states in normalized space
        obs_hist:     (n_steps+1, n_obs, D)       obstacle centers per step
        h_along:      (n_steps+1, n_starts, n_obs) raw h values along rollout
    """
    n_steps = int(np.ceil(T / dt))
    x = torch.as_tensor(x0, dtype=torch.float32, device=device).clone()
    if x.dim() == 1:
        x = x.unsqueeze(0)
    traj = [x.detach().cpu().numpy().copy()]
    obs_hist = []
    h_hist = []

    for k in range(n_steps + 1):
        t = k * dt
        c, v = projector.obs_traj_fn(t)
        obs_hist.append(np.asarray(c, dtype=np.float32).copy())
        # log h
        with torch.no_grad():
            h_now = projector.h_values(x, t).cpu().numpy()
        h_hist.append(h_now.copy())
        if k == n_steps:
            break
        # Euler step (CLF needs grad through V_phi w.r.t. x)
        x_in = x.detach().requires_grad_(True)
        f = projector(x_in, t)
        x = (x + dt * f).detach()
        traj.append(x.cpu().numpy().copy())

    return (np.stack(traj, axis=0),
            np.stack(obs_hist, axis=0),
            np.stack(h_hist, axis=0))


# ===========================================================================
# Plots
# ===========================================================================
def _draw_obs(ax, c_raw, r_raw, fc='red', ec='darkred', alpha=0.3):
    if abs(r_raw[0] - r_raw[1]) < 1e-6:
        p = patches.Circle(c_raw, r_raw[0], fc=fc, ec=ec, lw=1.5, alpha=alpha)
    else:
        p = patches.Ellipse(c_raw, 2*r_raw[0], 2*r_raw[1],
                            fc=fc, ec=ec, lw=1.5, alpha=alpha)
    ax.add_patch(p)


def plot_snapshots(traj_n, obs_n, radii_n, mean, std, demos_raw, goal_n,
                   T, label, save_path, n_snap=5):
    mean = np.asarray(mean); std = np.asarray(std)
    traj_r = traj_n * std + mean
    obs_r  = obs_n * std + mean
    radii_r = radii_n * std

    n_steps = traj_r.shape[0]
    snap_idx = np.linspace(0, n_steps - 1, n_snap).astype(int)
    times = np.linspace(0, T, n_steps)

    fig, axes = plt.subplots(1, n_snap, figsize=(4*n_snap, 4),
                             sharex=True, sharey=True)
    if n_snap == 1:
        axes = [axes]
    for ax, k in zip(axes, snap_idx):
        for pos in demos_raw:
            ax.plot(pos[:, 0], pos[:, 1], 'k-', alpha=0.15, lw=1)
        for s in range(traj_r.shape[1]):
            ax.plot(traj_r[:k+1, s, 0], traj_r[:k+1, s, 1],
                    '-', alpha=0.6, lw=1.3)
            ax.plot(traj_r[k, s, 0], traj_r[k, s, 1], 'o', ms=5)
        for j in range(obs_r.shape[1]):
            _draw_obs(ax, obs_r[k, j], radii_r[j])
        gr = goal_n * std + mean
        ax.plot(gr[0], gr[1], 'r*', ms=15, mec='black', mew=1.2)
        ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
        ax.set_title(f't = {times[k]:.2f}')

    fig.suptitle(f'Dynamic CBF rollout — {label}', fontweight='bold')
    fig.tight_layout()
    fig.savefig(save_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  Snapshots: {save_path}')


def plot_overlay(traj_n, obs_n, radii_n, mean, std, demos_raw, goal_n,
                 label, save_path, n_ghost=8):
    mean = np.asarray(mean); std = np.asarray(std)
    traj_r = traj_n * std + mean
    obs_r  = obs_n * std + mean
    radii_r = radii_n * std

    n_steps = traj_r.shape[0]
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    for pos in demos_raw:
        ax.plot(pos[:, 0], pos[:, 1], 'k-', alpha=0.12, lw=1)
    for s in range(traj_r.shape[1]):
        ax.plot(traj_r[:, s, 0], traj_r[:, s, 1], '-', alpha=0.75, lw=1.3)
        ax.plot(traj_r[0, s, 0], traj_r[0, s, 1], 'go', ms=7, mec='black')

    cmap = plt.cm.Reds
    snap_idx = np.linspace(0, n_steps - 1, n_ghost).astype(int)
    for ii, k in enumerate(snap_idx):
        col = cmap(0.25 + 0.7 * ii / max(n_ghost - 1, 1))
        a   = 0.18 + 0.45 * ii / max(n_ghost - 1, 1)
        for j in range(obs_r.shape[1]):
            _draw_obs(ax, obs_r[k, j], radii_r[j], fc=col, alpha=a)

    gr = goal_n * std + mean
    ax.plot(gr[0], gr[1], 'r*', ms=20, mec='black', mew=1.2)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
    ax.set_xlabel(r'$x_1$'); ax.set_ylabel(r'$x_2$')
    ax.set_title(f'Dynamic CBF rollout — {label}\n'
                 '(green = start, red ghosts = obstacle over time)',
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Overlay:   {save_path}')


def plot_h_curves(h_hist, T, save_path):
    """h(x(t), t) along rollouts. h_hist: (n_steps+1, n_starts, n_obs).
    Plot min over obstacles per start."""
    n_steps = h_hist.shape[0]
    times = np.linspace(0, T, n_steps)
    h_min = h_hist.min(axis=-1)              # (n_steps, n_starts)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s in range(h_min.shape[1]):
        ax.plot(times, h_min[:, s], lw=1.2, alpha=0.8,
                label=f'start {s}' if s < 5 else None)
    ax.axhline(0, color='red', ls='--', lw=1.2, label='h = 0 (boundary)')
    ax.set_xlabel('time t'); ax.set_ylabel(r'$\min_j h_j(x(t), t)$')
    ax.set_title('Per-rollout minimum barrier value (h<0 = unsafe)',
                 fontweight='bold')
    ax.grid(True, alpha=0.3)
    if h_min.shape[1] <= 8:
        ax.legend(fontsize=9, loc='best')
    fig.tight_layout()
    fig.savefig(save_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  h-curves:  {save_path}')


# ===========================================================================
# Safety report
# ===========================================================================
def safety_report(h_hist, traj_n, goal_n):
    h_min = h_hist.min(axis=-1)              # (T, S)
    rate_violation = float((h_min < 0).mean())
    per_start_min = h_min.min(axis=0)        # (S,)

    final_dist = np.linalg.norm(traj_n[-1] - goal_n[None, :], axis=1)  # (S,)

    rep = {
        'overall_step_violation_rate': rate_violation,
        'per_start_min_h':  per_start_min.tolist(),
        'min_h_anywhere':   float(per_start_min.min()),
        'mean_min_h':       float(per_start_min.mean()),
        'final_dist_to_goal': final_dist.tolist(),
        'mean_final_dist':  float(final_dist.mean()),
    }
    print('  --- safety report ---')
    print(f"  step-level h<0 rate:   {rep['overall_step_violation_rate']:.4%}")
    print(f"  worst min h:           {rep['min_h_anywhere']:+.4f}")
    print(f"  mean(min h per start): {rep['mean_min_h']:+.4f}")
    print(f"  mean final ||x-goal||: {rep['mean_final_dist']:.4f}")
    return rep


# ===========================================================================
# Main
# ===========================================================================
def main():
    p = argparse.ArgumentParser(
        description='Inference-time moving-obstacle test for v2 SafeNeuralODE.')
    # model / data
    p.add_argument('--shape', type=str, default='Sshape')
    p.add_argument('--data-dir', type=str, default=None)
    p.add_argument('--ckpt-dir', type=str,
                   default=str(HERE.parent / 'checkpoint'))
    p.add_argument('--ckpt-prefix', type=str, required=True,
                   help='Filename prefix (sans _ode.pt / _lyapunov.pt).')
    p.add_argument('--hidden-dim', type=int, default=128)
    p.add_argument('--lyap-type', type=str, default='warped',
                   choices=['icnn', 'posdef', 'picnn', 'warped'])
    # projection params
    p.add_argument('--alpha', type=float, default=0.01)
    p.add_argument('--alpha-cbf', type=float, default=1.0)
    p.add_argument('--cbf-n-iter', type=int, default=2)
    p.add_argument('--h-cap', type=float, default=float('inf'))
    # obstacle initial placement
    p.add_argument('--obs-fracs', type=float, nargs='+', default=[0.5])
    p.add_argument('--obs-radius', type=float, default=0.08)
    # motion
    p.add_argument('--motion', type=str, default='circular',
                   choices=list(MOTION_FACTORY.keys()))
    p.add_argument('--omega', type=float, default=1.5)
    p.add_argument('--motion-radius', type=float, default=0.3)
    p.add_argument('--motion-amp', type=float, default=0.3)
    p.add_argument('--motion-axis', type=int, default=0)
    p.add_argument('--motion-vel', type=float, nargs=2, default=[0.05, 0.0])
    # rollout
    p.add_argument('--T', type=float, default=8.0)
    p.add_argument('--dt', type=float, default=0.02)
    p.add_argument('--n-starts', type=int, default=7)
    p.add_argument('--results-dir', type=str, default=str(HERE / 'results'))
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)

    # ---- 1. Load model ----------------------------------------------------
    f_theta = SafeNeuralODE(hidden_dim=args.hidden_dim).to(device)
    V_classes = {'icnn': ICNN, 'posdef': PosDefICNN,
                 'picnn': PICNN, 'warped': WarpedICNN}
    V_phi = V_classes[args.lyap_type](
        input_dim=2, hidden_dims=[args.hidden_dim, args.hidden_dim]).to(device)

    ode_p  = Path(args.ckpt_dir) / f'{args.ckpt_prefix}_ode.pt'
    lyap_p = Path(args.ckpt_dir) / f'{args.ckpt_prefix}_lyapunov.pt'
    f_theta.load_state_dict(torch.load(ode_p,  map_location=device))
    V_phi.load_state_dict (torch.load(lyap_p, map_location=device))
    f_theta.eval(); V_phi.eval()
    print(f'Loaded {ode_p.name}')

    # ---- 2. Data + initial obstacle placement -----------------------------
    demos_pos_raw, demos_vel_raw, goal_raw, _ = load_lasa_raw(
        args.shape, args.data_dir)
    mean, std = get_normalization_params(args.shape, args.data_dir)
    obstacles = place_obstacles(args.shape, args.data_dir,
                                fracs=tuple(args.obs_fracs),
                                radius_frac=args.obs_radius)
    centers0_n = np.stack([np.asarray(o['center']) for o in obstacles])
    radii_n    = np.stack([np.asarray(o['radius']) for o in obstacles])
    print(f'  {len(obstacles)} obstacle(s); initial centers (norm): '
          f'{centers0_n.tolist()}')

    # ---- 3. Motion + projector --------------------------------------------
    motion_kw = {}
    if args.motion == 'linear':
        motion_kw['vel'] = args.motion_vel
    elif args.motion == 'circular':
        motion_kw.update(R=args.motion_radius, omega=args.omega)
    elif args.motion == 'oscillate':
        motion_kw.update(amp=args.motion_amp, omega=args.omega,
                         axis=args.motion_axis)
    motion_fn, label = MOTION_FACTORY[args.motion](centers0_n, **motion_kw)
    print(f'  motion: {label}')

    goal_n = (np.asarray(goal_raw) - mean) / std
    projector = DynamicCBFProjector(
        f_theta, V_phi, goal_n, motion_fn, radii_n,
        alpha=args.alpha, alpha_cbf=args.alpha_cbf,
        n_iter=args.cbf_n_iter, h_cap=args.h_cap).to(device)
    projector.eval()

    # ---- 4. Starts (first point of each demo) -----------------------------
    n_take = min(args.n_starts, len(demos_pos_raw))
    starts_raw = np.stack([d[0] for d in demos_pos_raw[:n_take]])
    starts_n   = (starts_raw - mean) / std
    print(f'  rolling out {n_take} start(s).')

    # ---- 5. Rollout -------------------------------------------------------
    traj_n, obs_hist_n, h_hist = rollout(
        projector, starts_n, args.T, args.dt, device=device)
    print(f'  traj shape    : {traj_n.shape}')
    print(f'  obs hist shape: {obs_hist_n.shape}')

    # ---- 6. Report + plots ------------------------------------------------
    rep = safety_report(h_hist, traj_n, goal_n)
    rep['args'] = vars(args)
    rep['motion_label'] = label

    out_prefix = (f'{args.shape}_dyn_{args.motion}_w{args.omega}'
                  f'_T{args.T}_dt{args.dt}_hcap{args.h_cap}'
                  f'_n{args.cbf_n_iter}'
                  f'__{args.ckpt_prefix}')
    out_prefix = out_prefix.replace('inf', 'Inf')   # filename-safe
    out_dir = Path(args.results_dir)

    plot_snapshots(traj_n, obs_hist_n, radii_n, mean, std,
                   demos_pos_raw, goal_n, args.T, label,
                   out_dir / f'{out_prefix}_snapshots.png')
    plot_overlay(traj_n, obs_hist_n, radii_n, mean, std,
                 demos_pos_raw, goal_n, label,
                 out_dir / f'{out_prefix}_overlay.png')
    plot_h_curves(h_hist, args.T, out_dir / f'{out_prefix}_h_curves.png')

    with open(out_dir / f'{out_prefix}_report.json', 'w') as fh:
        json.dump(rep, fh, indent=2, default=float)
    print(f'  report:    {out_dir / (out_prefix + "_report.json")}')
    print('Done.')


if __name__ == '__main__':
    main()
