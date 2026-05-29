"""
Stage 2: CBF-CLF Inference with QP Parameter Modification

Given trained f_theta (Neural ODE) and V_phi (ICNN Lyapunov):
  - Place circular obstacles along demonstration trajectories
  - At each timestep, solve a QP to modify the last layer of f_theta
  - CBF constraints ensure obstacle avoidance (safety)
  - CLF constraint ensures convergence via learned Lyapunov function (stability)
  - Compare: (1) baseline, (2) CBF-only, (3) full CBF+CLF

Implements Proposal Equation (4):
  min  ||W - W_orig||^2 + w * delta^2
  s.t. grad_h_i^T (W z + b) + alpha_i h_i(x) >= 0   (CBF: safety)
       grad_V^T   (W z + b) + c_V V(x)        <= delta (CLF: convergence)
       delta >= 0

Dependencies: cvxpy  (pip install cvxpy)
"""

import torch
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

from model import NeuralODE, ICNN
from data_loader.data import load_lasa_raw, load_lasa_numpy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_normalization_params(shape_name, data_dir=None):
    """Recompute the mean/std used by load_lasa_numpy (deterministic)."""
    demos_pos, _, _, _ = load_lasa_raw(shape_name, data_dir)
    positions = np.vstack(demos_pos)
    mean = positions.mean(axis=0)
    std = positions.std(axis=0) + 1e-8
    return mean, std


def load_trained_models(shape_name, checkpoint_dir, device='cpu'):
    """Load Stage-1 checkpoints for f_theta and V_phi."""
    f_theta = NeuralODE(hidden_dim=64).to(device)
    V_phi = ICNN(input_dim=2, hidden_dims=[64, 64]).to(device)

    ode_path = Path(checkpoint_dir) / f'{shape_name}_ode.pt'
    lyap_path = Path(checkpoint_dir) / f'{shape_name}_lyapunov.pt'

    f_theta.load_state_dict(torch.load(ode_path, map_location=device))
    V_phi.load_state_dict(torch.load(lyap_path, map_location=device))

    f_theta.eval()
    V_phi.eval()
    return f_theta, V_phi


def place_obstacles(shape_name, data_dir=None,
                    fracs=(1/3, 2/3), radius_frac=0.08):
    """
    Place circular obstacles along the first demo at given fractions.
    Returns obstacles in *normalized* coordinates (matching the trained model).

    Each obstacle: {'center': (2,), 'radius': float}
    """
    demos_pos, _, _, _ = load_lasa_raw(shape_name, data_dir)
    mean, std = get_normalization_params(shape_name, data_dir)

    ref_traj = demos_pos[0]  # raw coordinates
    all_pos = np.vstack(demos_pos)
    bbox_diag = np.linalg.norm(all_pos.max(axis=0) - all_pos.min(axis=0))
    radius_raw = radius_frac * bbox_diag

    obstacles = []
    for frac in fracs:
        idx = min(int(len(ref_traj) * frac), len(ref_traj) - 1)
        center_raw = ref_traj[idx]
        # Normalize center and radius to match trained model space
        center_norm = (center_raw - mean) / std
        radius_norm = radius_raw / np.mean(std)  # isotropic approx
        obstacles.append({'center': center_norm, 'radius': radius_norm,
                          'center_raw': center_raw, 'radius_raw': radius_raw})
    return obstacles


# ---------------------------------------------------------------------------
# Core: extract penultimate representation
# ---------------------------------------------------------------------------

def extract_penultimate(model, x_tensor):
    """Forward x through all layers except the last Linear.
    Returns z_{K-1} shape (batch, hidden_dim)."""
    layers = list(model.net.children())
    z = x_tensor
    for layer in layers[:-1]:
        z = layer(z)
    return z


# ---------------------------------------------------------------------------
# QP solver
# ---------------------------------------------------------------------------

def solve_qp(z_np, W_orig, b_orig, x_np, obstacles,
             grad_V_np=None, V_val=None,
             alpha_cbf=1.0, c_V=1.0, w_slack=100.0,
             use_cbf=True, use_clf=True):
    """
    Solve the CBF-CLF QP (Eq. 4) for modified last-layer parameters.

    Args:
        z_np:       (hidden_dim,) penultimate hidden representation
        W_orig:     (2, hidden_dim) original last-layer weight
        b_orig:     (2,) original last-layer bias
        x_np:       (2,) current state in normalized coords
        obstacles:  list of {'center': (2,), 'radius': float}
        grad_V_np:  (2,) gradient of Lyapunov function (needed if use_clf)
        V_val:      scalar Lyapunov value (needed if use_clf)
        alpha_cbf:  class-K function coefficient for CBF
        c_V:        CLF decay rate
        w_slack:    slack penalty weight
        use_cbf:    enable CBF constraints
        use_clf:    enable CLF constraint

    Returns:
        W_mod, b_mod, delta_val, feasible
    """
    hidden_dim = z_np.shape[0]

    W = cp.Variable((2, hidden_dim))
    b = cp.Variable(2)
    delta = cp.Variable()

    objective = cp.Minimize(
        cp.sum_squares(W - W_orig)
        + cp.sum_squares(b - b_orig)
        + w_slack * cp.square(delta)
    )

    constraints = [delta >= 0]

    # CBF: grad_h_i^T (W z + b) + alpha * h_i(x) >= 0
    if use_cbf:
        for obs in obstacles:
            c, r = obs['center'], obs['radius']
            h_val = float(np.sum((x_np - c) ** 2) - r ** 2)
            grad_h = 2.0 * (x_np - c)                          # (2,)
            # x_dot = W @ z + b  =>  constraint is linear in W, b
            constraints.append(
                grad_h @ (W @ z_np + b) + alpha_cbf * h_val >= 0
            )

    # CLF: grad_V^T (W z + b) + c_V * V <= delta
    if use_clf and grad_V_np is not None:
        constraints.append(
            grad_V_np @ (W @ z_np + b) + c_V * V_val <= delta
        )

    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)
    except cp.SolverError:
        prob.solve(solver=cp.SCS, verbose=False)

    if prob.status in ('optimal', 'optimal_inaccurate'):
        return W.value, b.value, float(delta.value), True
    else:
        return W_orig.copy(), b_orig.copy(), 0.0, False


# ---------------------------------------------------------------------------
# Trajectory rollout
# ---------------------------------------------------------------------------

def rollout(f_theta, V_phi, x0, goal, obstacles,
            dt=0.01, n_steps=500,
            alpha_cbf=1.0, c_V=1.0, w_slack=100.0,
            use_cbf=True, use_clf=True,
            device='cpu'):
    """
    Integrate x_dot = f_theta(x) forward with optional CBF-CLF QP.

    Args:
        f_theta:   trained Neural ODE
        V_phi:     trained ICNN Lyapunov function
        x0:        (2,) initial state (normalized)
        goal:      (2,) goal state (normalized)
        obstacles:  list of obstacle dicts
        dt:        integration timestep
        n_steps:   max integration steps
        use_cbf:   apply CBF safety constraints
        use_clf:   apply CLF convergence constraint

    Returns:
        dict with trajectory, V_history, delta_history, etc.
    """
    # Extract original last-layer params (frozen)
    last_layer = list(f_theta.net.children())[-1]
    W_orig = last_layer.weight.detach().cpu().numpy()   # (2, hidden)
    b_orig = last_layer.bias.detach().cpu().numpy()     # (2,)

    goal_t = torch.tensor(goal, dtype=torch.float32, device=device)

    traj = [x0.copy()]
    V_hist, delta_hist, W_mod_norm_hist = [], [], []
    feasible_count = 0
    x = x0.copy()

    need_qp = use_cbf or use_clf

    for step in range(n_steps):
        x_t = torch.tensor(x, dtype=torch.float32, device=device).unsqueeze(0)

        if need_qp:
            # --- penultimate representation ---
            with torch.no_grad():
                z_t = extract_penultimate(f_theta, x_t)
            z_np = z_t.squeeze(0).cpu().numpy()

            # --- V and grad_V (for CLF) ---
            if use_clf:
                x_grad = x_t.clone().requires_grad_(True)
                V = V_phi(x_grad, goal_t.unsqueeze(0))
                grad_V = torch.autograd.grad(V.sum(), x_grad)[0]
                V_val = V.item()
                grad_V_np = grad_V.squeeze(0).detach().cpu().numpy()
            else:
                # still record V for logging
                with torch.no_grad():
                    V_val = V_phi(x_t, goal_t.unsqueeze(0)).item()
                grad_V_np = None

            # --- solve QP ---
            W_mod, b_mod, delta, feasible = solve_qp(
                z_np, W_orig, b_orig, x,
                obstacles,
                grad_V_np=grad_V_np if use_clf else None,
                V_val=V_val if use_clf else None,
                alpha_cbf=alpha_cbf, c_V=c_V, w_slack=w_slack,
                use_cbf=use_cbf, use_clf=use_clf,
            )
            x_dot = W_mod @ z_np + b_mod
            feasible_count += int(feasible)
            delta_hist.append(delta)
            W_mod_norm_hist.append(np.linalg.norm(W_mod - W_orig))
        else:
            # --- baseline: no QP ---
            with torch.no_grad():
                x_dot = f_theta(None, x_t).squeeze(0).cpu().numpy()
                V_val = V_phi(x_t, goal_t.unsqueeze(0)).item()

        # Euler step
        x = x + x_dot * dt
        traj.append(x.copy())
        V_hist.append(V_val)

        # Convergence check
        if np.linalg.norm(x - goal) < 0.05:
            break

    n = len(V_hist)
    return {
        'trajectory': np.array(traj),
        'V_history': np.array(V_hist),
        'delta_history': np.array(delta_hist) if delta_hist else np.zeros(n),
        'W_mod_history': np.array(W_mod_norm_hist) if W_mod_norm_hist else np.zeros(n),
        'feasible_rate': feasible_count / max(n, 1) if need_qp else 1.0,
        'n_steps': n,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_results(results, obstacles, goal, mean, std,
                 demos_pos_raw, shape_name, output_dir):
    """
    Plot comparison of three methods + metrics.

    results: dict mapping label -> rollout output
    obstacles: list of obstacle dicts (with center_raw, radius_raw)
    goal: normalized goal (2,)
    mean, std: normalization params
    demos_pos_raw: list of raw demo trajectories
    """
    Path(output_dir).mkdir(exist_ok=True)
    goal_raw = goal * std + mean

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # ---- Panel 1: Trajectories in raw space ----
    ax = axes[0]
    # Demo trajectories (faded)
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], 'k-', alpha=0.15, linewidth=1)

    colors = {'Baseline': 'blue', 'CBF only': 'orange', 'CBF + CLF': 'green'}
    for label, res in results.items():
        traj_norm = res['trajectory']
        traj_raw = traj_norm * std + mean
        ax.plot(traj_raw[:, 0], traj_raw[:, 1], '-', color=colors[label],
                linewidth=2.5, label=label, alpha=0.9)
        ax.plot(traj_raw[0, 0], traj_raw[0, 1], 'o', color=colors[label],
                markersize=8)

    # Obstacles
    for obs in obstacles:
        circle = patches.Circle(obs['center_raw'], obs['radius_raw'],
                                fill=True, facecolor='red', edgecolor='darkred',
                                linewidth=2, alpha=0.2, zorder=3)
        ax.add_patch(circle)
        ax.plot(obs['center_raw'][0], obs['center_raw'][1],
                'r+', markersize=12, markeredgewidth=2)

    ax.plot(goal_raw[0], goal_raw[1], 'r*', markersize=18,
            markeredgecolor='black', markeredgewidth=1.5, label='Goal', zorder=5)
    ax.set_xlabel(r'$x_1$')
    ax.set_ylabel(r'$x_2$')
    ax.set_title(f'{shape_name}: Trajectories', fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # ---- Panel 2: Lyapunov V(t) ----
    ax = axes[1]
    for label, res in results.items():
        t = np.arange(len(res['V_history']))
        ax.plot(t, res['V_history'], color=colors[label],
                linewidth=2, label=label)
    ax.set_xlabel('Step')
    ax.set_ylabel(r'$V_\phi(x)$')
    ax.set_title('Lyapunov Value Over Time', fontweight='bold')
    ax.set_yscale('log')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ---- Panel 3: Parameter modification magnitude ----
    ax = axes[2]
    for label, res in results.items():
        if res['W_mod_history'].any():
            t = np.arange(len(res['W_mod_history']))
            ax.plot(t, res['W_mod_history'], color=colors[label],
                    linewidth=2, label=f'{label} (feas={res["feasible_rate"]:.0%})')
    ax.set_xlabel('Step')
    ax.set_ylabel(r'$\|\theta^* - \theta^+\|$')
    ax.set_title('QP Modification Magnitude', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.suptitle(f'Stage 2: CBF-CLF Inference — "{shape_name}"',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    out = Path(output_dir) / f'{shape_name}_stage2.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Main evaluation entry point
# ---------------------------------------------------------------------------

def eval_stage2(shape_name='Angle', data_dir=None,
                checkpoint_dir='./checkpoint', results_dir='./results',
                dt=0.01, n_steps=500,
                alpha_cbf=1.0, c_V=1.0, w_slack=100.0,
                obstacle_fracs=(1/3, 2/3), obstacle_radius_frac=0.08,
                no_obstacles=False,
                device='cpu'):
    """
    Run Stage 2 evaluation: compare baseline / CBF-only / CBF+CLF.

    Args:
        shape_name:     LASA shape name
        data_dir:       path to .mat files (auto-detected if None)
        checkpoint_dir: where Stage-1 models are saved
        results_dir:    where to save figures
        dt:             Euler step size
        n_steps:        max integration steps
        alpha_cbf:      CBF class-K coefficient
        c_V:            CLF decay rate
        w_slack:        slack variable penalty
        obstacle_fracs: fractions along first demo for obstacle centers
        obstacle_radius_frac: radius as fraction of bbox diagonal
        device:         torch device
    """
    print(f"\n{'='*70}")
    print(f"Stage 2: CBF-CLF Inference — {shape_name}")
    print(f"{'='*70}")

    # --- Load models ---
    f_theta, V_phi = load_trained_models(shape_name, checkpoint_dir, device)
    print("  Models loaded.")

    # --- Load raw data for visualization & initial conditions ---
    demos_pos_raw, _, _, goal_raw = load_lasa_raw(shape_name, data_dir)
    mean, std = get_normalization_params(shape_name, data_dir)
    _, _, goal_norm = load_lasa_numpy(shape_name, data_dir)

    # --- Place obstacles (in normalized space) ---
    if no_obstacles:
        obstacles = []
        print("  No obstacles (pure convergence test).")
    else:
        obstacles = place_obstacles(shape_name, data_dir,
                                    fracs=obstacle_fracs,
                                    radius_frac=obstacle_radius_frac)
        print(f"  {len(obstacles)} obstacles placed.")
        for i, obs in enumerate(obstacles):
            print(f"    Obstacle {i}: center_norm={obs['center']}, "
                  f"radius_norm={obs['radius']:.4f}")

    # --- Pick initial condition (start of first demo, normalized) ---
    x0_raw = demos_pos_raw[0][0]
    x0_norm = (x0_raw - mean) / std
    print(f"  x0 (norm): {x0_norm}")
    print(f"  goal (norm): {goal_norm}")

    # --- Rollout: three methods ---
    print("\n  [1/3] Baseline (no safety)...")
    res_baseline = rollout(
        f_theta, V_phi, x0_norm, goal_norm, obstacles,
        dt=dt, n_steps=n_steps,
        use_cbf=False, use_clf=False, device=device,
    )
    print(f"        {res_baseline['n_steps']} steps")

    print("  [2/3] CBF only (safety, no convergence guarantee)...")
    res_cbf = rollout(
        f_theta, V_phi, x0_norm, goal_norm, obstacles,
        dt=dt, n_steps=n_steps,
        alpha_cbf=alpha_cbf, c_V=c_V, w_slack=w_slack,
        use_cbf=True, use_clf=False, device=device,
    )
    print(f"        {res_cbf['n_steps']} steps, "
          f"QP feasibility: {res_cbf['feasible_rate']:.1%}")

    print("  [3/3] CBF + CLF (safety + convergence)...")
    res_full = rollout(
        f_theta, V_phi, x0_norm, goal_norm, obstacles,
        dt=dt, n_steps=n_steps,
        alpha_cbf=alpha_cbf, c_V=c_V, w_slack=w_slack,
        use_cbf=True, use_clf=True, device=device,
    )
    print(f"        {res_full['n_steps']} steps, "
          f"QP feasibility: {res_full['feasible_rate']:.1%}")

    # --- Metrics ---
    print(f"\n  {'Method':<15} {'Steps':>6} {'Final V':>10} "
          f"{'Feas%':>7} {'||W mod|| avg':>14}")
    for label, res in [('Baseline', res_baseline),
                       ('CBF only', res_cbf),
                       ('CBF+CLF', res_full)]:
        final_V = res['V_history'][-1] if len(res['V_history']) else float('nan')
        avg_mod = res['W_mod_history'].mean() if res['W_mod_history'].any() else 0.0
        print(f"  {label:<15} {res['n_steps']:>6} {final_V:>10.4f} "
              f"{res['feasible_rate']:>6.1%} {avg_mod:>14.6f}")

    # --- Check safety violations ---
    print("\n  Safety violations (entered obstacle):")
    for label, res in [('Baseline', res_baseline),
                       ('CBF only', res_cbf),
                       ('CBF+CLF', res_full)]:
        violations = 0
        for pt in res['trajectory']:
            for obs in obstacles:
                if np.sum((pt - obs['center']) ** 2) < obs['radius'] ** 2:
                    violations += 1
                    break
        print(f"    {label:<15}: {violations} / {len(res['trajectory'])} points")

    # --- Plot ---
    results = {
        'Baseline': res_baseline,
        'CBF only': res_cbf,
        'CBF + CLF': res_full,
    }
    plot_results(results, obstacles, goal_norm, mean, std,
                 demos_pos_raw, shape_name, results_dir)

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Stage 2: CBF-CLF Inference')
    parser.add_argument('--shape', type=str, default='Angle')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoint')
    parser.add_argument('--results-dir', type=str, default='./results')
    parser.add_argument('--dt', type=float, default=0.01)
    parser.add_argument('--n-steps', type=int, default=500)
    parser.add_argument('--alpha-cbf', type=float, default=1.0)
    parser.add_argument('--c-V', type=float, default=1.0)
    parser.add_argument('--w-slack', type=float, default=100.0)
    parser.add_argument('--obs-radius', type=float, default=0.08,
                        help='Obstacle radius as fraction of bbox diagonal')
    parser.add_argument('--obs-fracs', type=float, nargs='+', default=[1/3, 2/3],
                        help='Fractions along first demo for obstacle placement')
    parser.add_argument('--no-obstacles', action='store_true',
                        help='Run without obstacles (test pure CLF convergence)')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    eval_stage2(
        shape_name=args.shape,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        dt=args.dt, n_steps=args.n_steps,
        alpha_cbf=args.alpha_cbf, c_V=args.c_V, w_slack=args.w_slack,
        obstacle_fracs=tuple(args.obs_fracs),
        obstacle_radius_frac=args.obs_radius,
        no_obstacles=args.no_obstacles,
        device=device,
    )
