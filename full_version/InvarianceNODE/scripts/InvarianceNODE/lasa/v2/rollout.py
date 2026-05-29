"""
Stage 1 v2 inference — direct rollout via projection layers (no Stage 2 QP).

Because v2 trained the CLF + CBF projections into the forward pass, inference
becomes: enable both projections, then Euler-step f_theta(None, x). No QP.

Three modes are compared:
  Baseline   : raw network (no projection)
  CLF only   : Lyapunov projection on  (~ original train.py mode)
  CLF + CBF  : both projections on     (v2's contribution)

Reports per-mode: trajectory, V(x_t), min_j h_j(x_t), per-obstacle violations.

Usage:
  python rollout.py --shape Angle --ckpt-prefix <v2_prefix> \\
      --obs-fracs 0.33 0.66 --obs-radius 0.08 --alpha-cbf 1.0
"""

import sys
import argparse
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

from model import ICNN, PosDefICNN, PICNN, WarpedICNN
from data_loader.data import load_lasa_raw, load_lasa_numpy
from stage2_train import place_obstacles, get_normalization_params

from model_safe import SafeNeuralODE


# ---------------------------------------------------------------------------
# Checkpoint loader (v2-aware: SafeNeuralODE + WarpedICNN/etc.)
# ---------------------------------------------------------------------------

def load_v2_models(shape_name, checkpoint_dir, ckpt_prefix=None,
                   hidden_dim=128, lyap_type='warped',
                   alpha=0.01, device='cpu'):
    """Load v2 Stage-1 checkpoints into a SafeNeuralODE + V_phi pair.

    Identical key-mapping logic as stage2_train.load_trained_models, just
    with SafeNeuralODE in place of NeuralODE. Buffers (_obs_centers,
    _obs_radii) are persistent=False, so the state_dict is compatible.
    """
    f_theta = SafeNeuralODE(hidden_dim=hidden_dim).to(device)
    V_classes = {'icnn': ICNN, 'posdef': PosDefICNN,
                 'picnn': PICNN, 'warped': WarpedICNN}
    V_phi = V_classes[lyap_type](
        input_dim=2, hidden_dims=[hidden_dim, hidden_dim]).to(device)

    if ckpt_prefix is None:
        import glob
        pattern = (f'{checkpoint_dir}/{shape_name}_{lyap_type}_h{hidden_dim}'
                   f'_*_ode.pt')
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No checkpoint matched: {pattern}")
        ckpt_prefix = Path(matches[-1]).stem.replace('_ode', '')
        print(f"  Auto-detected checkpoint: {ckpt_prefix}")

    dummy_goal = torch.zeros(2, device=device)
    f_theta.enable_projection(V_phi, dummy_goal, alpha=alpha)
    f_theta.load_state_dict(
        torch.load(f'{checkpoint_dir}/{ckpt_prefix}_ode.pt',
                   map_location=device),
        strict=False)
    V_phi.load_state_dict(
        torch.load(f'{checkpoint_dir}/{ckpt_prefix}_lyapunov.pt',
                   map_location=device))
    f_theta.disable_projection()
    f_theta.eval()
    V_phi.eval()
    return f_theta, V_phi, ckpt_prefix


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------

def euler_rollout(f_theta, V_phi, x0, goal, dt, n_steps, obstacles,
                  goal_tol=0.05, device='cpu'):
    """Single rollout under the currently-configured f_theta projection.

    Whatever projection state is on f_theta at call time is used. The caller
    is responsible for setting it (enable_projection / enable_cbf_projection).
    """
    goal_t = torch.tensor(goal, dtype=torch.float32, device=device)

    # Pre-compute obstacle tensors for h-tracking (independent of projection)
    if obstacles:
        c_arr = np.stack([o['center'] for o in obstacles])
        r_arr = np.stack([o['radius'] for o in obstacles])
    else:
        c_arr = np.zeros((0, 2)); r_arr = np.zeros((0, 2))

    traj, V_hist, h_min_hist = [x0.copy()], [], []
    n_viol_per_obs = np.zeros(max(len(obstacles), 1), dtype=int)
    x = x0.copy()

    for _ in range(n_steps):
        x_t = torch.tensor(x, dtype=torch.float32,
                           device=device).unsqueeze(0)

        # forward goes through projection if enabled (autograd needed for ∇V)
        x_t_g = x_t.detach().requires_grad_(True)
        x_dot = f_theta(None, x_t_g).detach().squeeze(0).cpu().numpy()

        with torch.no_grad():
            V_val = V_phi(x_t, goal_t.unsqueeze(0)).item()

        # h_j(x) per obstacle (in normalized space, same as place_obstacles)
        if len(obstacles) > 0:
            diff = x[None, :] - c_arr                      # (n_obs, 2)
            h_vals = ((diff / r_arr) ** 2).sum(axis=1) - 1.0  # (n_obs,)
            h_min_hist.append(float(h_vals.min()))
            for j, hv in enumerate(h_vals):
                if hv < 0:
                    n_viol_per_obs[j] += 1
        else:
            h_min_hist.append(np.inf)

        V_hist.append(V_val)
        x = x + dt * x_dot
        traj.append(x.copy())

        if np.linalg.norm(x - goal) < goal_tol:
            break

    return {
        'trajectory': np.array(traj),
        'V_history':  np.array(V_hist),
        'h_min_history': np.array(h_min_hist),
        'viol_per_obs':  n_viol_per_obs,
        'n_steps':       len(V_hist),
    }


def rollout_three_modes(f_theta, V_phi, x0, goal, dt, n_steps, obstacles,
                        alpha=0.01, alpha_cbf=1.0, n_iter=2, device='cpu',
                        h_cap=float('inf')):
    """Run one IC under {Baseline, CLF only, CLF+CBF} and return all three."""
    goal_t = torch.tensor(goal, dtype=torch.float32, device=device)

    centers_t = torch.tensor(np.stack([o['center'] for o in obstacles]),
                             dtype=torch.float32, device=device) \
        if obstacles else torch.zeros(0, 2, device=device)
    radii_t = torch.tensor(np.stack([o['radius'] for o in obstacles]),
                           dtype=torch.float32, device=device) \
        if obstacles else torch.zeros(0, 2, device=device)

    out = {}

    # Baseline — no projection
    f_theta.disable_projection()
    f_theta.disable_cbf_projection()
    out['Baseline'] = euler_rollout(f_theta, V_phi, x0, goal, dt, n_steps,
                                    obstacles, device=device)

    # CLF only
    f_theta.enable_projection(V_phi, goal_t, alpha=alpha)
    f_theta.disable_cbf_projection()
    out['CLF only'] = euler_rollout(f_theta, V_phi, x0, goal, dt, n_steps,
                                    obstacles, device=device)

    # CLF + CBF (the v2 inference path)
    if obstacles:
        f_theta.enable_cbf_projection(centers_t, radii_t,
                                      alpha_cbf=alpha_cbf, n_iter=n_iter,
                                      h_cap=h_cap)
    out['CLF + CBF'] = euler_rollout(f_theta, V_phi, x0, goal, dt, n_steps,
                                     obstacles, device=device)

    # Restore "off" state (caller may want raw f_hat)
    f_theta.disable_projection()
    f_theta.disable_cbf_projection()
    return out


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_rollouts(per_ic_results, obstacles, goal, mean, std,
                  demos_pos_raw, shape_name, dt, output_dir, prefix):
    """Plot trajectories from N ICs across 3 modes, plus V(t) and h_min(t)."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    goal_raw = goal * std + mean

    colors = {'Baseline': 'tab:blue',
              'CLF only': 'tab:orange',
              'CLF + CBF': 'tab:green'}
    styles = {
        'Baseline':  dict(linestyle='-',  lw=2.0, alpha=0.85, zorder=2),
        'CLF only':  dict(linestyle='--', lw=2.0, alpha=0.95, zorder=3),
        'CLF + CBF': dict(linestyle='-',  lw=2.5, alpha=0.85, zorder=4),
    }

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # (a) trajectories overlayed on demos + obstacles
    ax = axes[0]
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], 'k-', alpha=0.15, lw=1)
    for ic_idx, results in enumerate(per_ic_results):
        for label, res in results.items():
            traj_raw = res['trajectory'] * std + mean
            ax.plot(traj_raw[:, 0], traj_raw[:, 1],
                    color=colors[label],
                    label=label if ic_idx == 0 else None,
                    **styles[label])
            ax.plot(traj_raw[0, 0], traj_raw[0, 1], 'o',
                    color=colors[label], ms=6, zorder=5)
    for obs in obstacles:
        circ = patches.Circle(obs['center_raw'], obs['radius_raw'],
                              fill=True, fc='red', ec='darkred',
                              lw=2, alpha=0.2)
        ax.add_patch(circ)
        ax.plot(*obs['center_raw'], 'r+', ms=12, mew=2)
    ax.plot(goal_raw[0], goal_raw[1], 'r*', ms=18,
            markeredgecolor='black', markeredgewidth=1.5,
            label='Goal', zorder=6)
    ax.set_xlabel(r'$x_1$'); ax.set_ylabel(r'$x_2$')
    ax.set_title(f'{shape_name}: rollouts (no Stage 2 QP)',
                 fontweight='bold')
    ax.legend(fontsize=9); ax.set_aspect('equal'); ax.grid(True, alpha=0.3)

    # (b) Lyapunov value vs time (mean across ICs)
    ax = axes[1]
    for label in colors:
        Vs = [r[label]['V_history'] for r in per_ic_results
              if label in r]
        if not Vs: continue
        L = min(len(v) for v in Vs)
        V_mean = np.mean([v[:L] for v in Vs], axis=0)
        t = np.arange(L) * dt
        ax.semilogy(t, V_mean + 1e-10, color=colors[label],
                    label=label, **styles[label])
    ax.set_xlabel('t (s)'); ax.set_ylabel(r'$V_\phi(x)$ (log)')
    ax.set_title('Lyapunov value (mean across ICs)', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, which='both')

    # (c) min_j h_j(x_t) vs time — safety portrait
    ax = axes[2]
    for label in colors:
        hs = [r[label]['h_min_history'] for r in per_ic_results
              if label in r]
        if not hs: continue
        L = min(len(h) for h in hs)
        h_arr = np.stack([h[:L] for h in hs])
        h_mean = h_arr.mean(axis=0)
        t = np.arange(L) * dt
        # All-traj light + mean bold
        for h in h_arr:
            ax.plot(t, h, color=colors[label], lw=0.6, alpha=0.25)
        ax.plot(t, h_mean, color=colors[label], label=f'{label} (mean)',
                **styles[label])
    ax.axhline(0, color='red', ls='--', lw=1.5, label=r'$h = 0$')
    ax.set_xlabel('t (s)'); ax.set_ylabel(r'$\min_j h_j(x_t)$')
    ax.set_title('Safety margin', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    fig.suptitle(f'Stage 1 v2 inference (no Stage 2) — "{shape_name}"',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    out = Path(output_dir) / f'{prefix}_v2_rollout.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Plot saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(shape_name='Angle', data_dir=None,
        checkpoint_dir='./checkpoint', results_dir='./results',
        ckpt_prefix=None, hidden_dim=128, lyap_type='warped',
        alpha=0.01, alpha_cbf=1.0, cbf_n_iter=2,
        obs_radius=0.08, obs_fracs=(1/3, 2/3), obs_centers=None,
        no_obstacles=False,
        dt=0.005, n_steps=2000, n_ics=5,
        device='cpu', h_cap=float('inf')):

    print(f"\n{'='*70}")
    print(f"Stage 1 v2 inference — {shape_name}")
    print(f"{'='*70}")

    f_theta, V_phi, ckpt_prefix = load_v2_models(
        shape_name, checkpoint_dir, ckpt_prefix=ckpt_prefix,
        hidden_dim=hidden_dim, lyap_type=lyap_type,
        alpha=alpha, device=device)
    print(f"  Loaded: {ckpt_prefix}")

    demos_pos_raw, _, _, _ = load_lasa_raw(shape_name, data_dir)
    mean, std = get_normalization_params(shape_name, data_dir)
    _, _, goal_norm = load_lasa_numpy(shape_name, data_dir)

    if no_obstacles:
        obstacles = []
        print("  No obstacles (CLF-only comparison).")
    else:
        obstacles = place_obstacles(shape_name, data_dir,
                                    fracs=obs_fracs,
                                    radius_frac=obs_radius,
                                    centers_raw=obs_centers)
        print(f"  {len(obstacles)} obstacles.")

    # Pick n_ics initial conditions: spread across demos[0..n_ics-1] starts
    n_ics = min(n_ics, len(demos_pos_raw))
    x0_list = []
    for i in range(n_ics):
        x0_raw = demos_pos_raw[i][0]
        x0_list.append((x0_raw - mean) / std)
    print(f"  Rolling {n_ics} ICs × 3 modes...")

    per_ic_results = []
    for i, x0 in enumerate(x0_list):
        results = rollout_three_modes(
            f_theta, V_phi, x0, goal_norm, dt, n_steps, obstacles,
            alpha=alpha, alpha_cbf=alpha_cbf, n_iter=cbf_n_iter,
            device=device, h_cap=h_cap)
        per_ic_results.append(results)
        print(f"    IC {i+1}/{n_ics}: " +
              ", ".join(f"{lbl}={r['n_steps']}" for lbl, r in results.items()))

    # Aggregate metrics
    print(f"\n  {'Mode':<12} {'avg steps':>10} {'final V mean':>14} "
          f"{'min h':>10} {'total viol':>12}")
    for label in ['Baseline', 'CLF only', 'CLF + CBF']:
        all_res = [r[label] for r in per_ic_results]
        avg_steps = np.mean([r['n_steps'] for r in all_res])
        final_V = np.mean([r['V_history'][-1] for r in all_res
                           if len(r['V_history']) > 0])
        min_h = (min(r['h_min_history'].min() for r in all_res
                     if len(r['h_min_history']) > 0)
                 if obstacles else float('inf'))
        total_viol = sum(int(r['viol_per_obs'].sum()) for r in all_res)
        print(f"  {label:<12} {avg_steps:>10.1f} {final_V:>14.4f} "
              f"{min_h:>10.4f} {total_viol:>12d}")

    # Plot
    if obstacles:
        plot_rollouts(per_ic_results, obstacles, goal_norm, mean, std,
                      demos_pos_raw, shape_name, dt, results_dir,
                      prefix=ckpt_prefix)
    else:
        print("  (Skipping plot — no obstacles to visualize.)")

    return per_ic_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Stage 1 v2 inference (no Stage 2 QP)')
    parser.add_argument('--shape', type=str, default='Angle')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoint')
    parser.add_argument('--results-dir', type=str, default='./results')
    parser.add_argument('--ckpt-prefix', type=str, default=None)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--lyap-type', type=str, default='warped',
                        choices=['icnn', 'posdef', 'picnn', 'warped'])

    parser.add_argument('--alpha', type=float, default=0.01,
                        help='CLF rate used at inference (V_dot ≤ -alpha · V)')
    parser.add_argument('--alpha-cbf', type=float, default=1.0,
                        help='CBF rate used at inference')
    parser.add_argument('--cbf-n-iter', type=int, default=2)
    parser.add_argument('--h-cap', type=float, default=float('inf'),
                        help='Bounded barrier cap (default ∞ = vanilla). '
                             'Must match the value used at training time.')

    # Obstacles — must match v2 training layout for fair comparison
    parser.add_argument('--obs-radius', type=float, default=0.08)
    parser.add_argument('--obs-fracs', type=float, nargs='+',
                        default=[1/3, 2/3])
    parser.add_argument('--obs-centers', type=float, nargs='+', default=None)
    parser.add_argument('--n-obs', type=int, default=0)
    parser.add_argument('--no-obstacles', action='store_true')

    # Rollout
    parser.add_argument('--dt', type=float, default=0.005)
    parser.add_argument('--n-steps', type=int, default=2000)
    parser.add_argument('--n-ics', type=int, default=5,
                        help='Number of initial conditions to roll')

    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    if args.obs_centers is not None:
        if len(args.obs_centers) % 2 != 0:
            raise ValueError("--obs-centers needs an even count")
        obs_centers = [(args.obs_centers[2*i], args.obs_centers[2*i+1])
                       for i in range(len(args.obs_centers) // 2)]
        obs_fracs = tuple(args.obs_fracs)
    elif args.n_obs > 0:
        obs_fracs = tuple((i + 1) / (args.n_obs + 1)
                          for i in range(args.n_obs))
        obs_centers = None
    else:
        obs_fracs = tuple(args.obs_fracs)
        obs_centers = None

    run(shape_name=args.shape, data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir, results_dir=args.results_dir,
        ckpt_prefix=args.ckpt_prefix, hidden_dim=args.hidden_dim,
        lyap_type=args.lyap_type,
        alpha=args.alpha, alpha_cbf=args.alpha_cbf,
        cbf_n_iter=args.cbf_n_iter,
        obs_radius=args.obs_radius, obs_fracs=obs_fracs,
        obs_centers=obs_centers, no_obstacles=args.no_obstacles,
        dt=args.dt, n_steps=args.n_steps, n_ics=args.n_ics,
        device=device, h_cap=args.h_cap)

    print(f"\n{'='*70}\nv2 inference done.\n{'='*70}")
