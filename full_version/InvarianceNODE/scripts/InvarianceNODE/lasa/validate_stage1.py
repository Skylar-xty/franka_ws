"""
Stage 1 Validation: verify trained Neural ODE + ICNN Lyapunov function.

Supports both penalty mode and projection mode checkpoints.

Generates a multi-panel figure:
  1. Rollout trajectories vs demo trajectories (raw space)
  2. Learned vector field (f_theta) vs data vector field
  3. ICNN Lyapunov V(x) contour + level sets
  4. V_dot along rollout (should be negative)

Usage:
  python validate_stage1.py --shape Angle
  python validate_stage1.py --shape Sshape --projection --alpha 0.01
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

from model import NeuralODE, ICNN, PosDefICNN, PICNN, WarpedICNN
from data_loader.data import load_lasa_raw, load_lasa_numpy


def validate(shape_name='Angle', data_dir=None,
             checkpoint_dir='./checkpoint', output_dir='./results',
             dt=0.005, n_steps=2000, n_rollouts=7,
             use_projection=False, alpha=0.01, hidden_dim=128,
             lyap_type='icnn', ckpt_prefix=None,
             device='cpu'):

    print(f"\n{'='*60}")
    mode = "Projection" if use_projection else "Penalty"
    print(f"Stage 1 Validation ({mode}): {shape_name}")
    print(f"{'='*60}")

    # --- Load models ---
    f_theta = NeuralODE(hidden_dim=hidden_dim).to(device)
    V_classes = {'icnn': ICNN, 'posdef': PosDefICNN, 'picnn': PICNN, 'warped': WarpedICNN}
    V_phi = V_classes[lyap_type](input_dim=2, hidden_dims=[hidden_dim, hidden_dim]).to(device)

    # Auto-detect checkpoint prefix if not provided
    if ckpt_prefix is None:
        # Try to find matching checkpoint by glob
        import glob
        pattern = f'{checkpoint_dir}/{shape_name}_{lyap_type}_h{hidden_dim}_*_ode.pt'
        matches = sorted(glob.glob(pattern))
        if matches:
            # Use the latest one
            ckpt_prefix = Path(matches[-1]).stem.replace('_ode', '')
            print(f"  Auto-detected checkpoint: {ckpt_prefix}")
        else:
            # Fallback to old naming
            ckpt_prefix = f'{shape_name}_{lyap_type}_h{hidden_dim}'
            print(f"  Using default prefix: {ckpt_prefix}")

    if use_projection:
        # Projection mode: V_phi was saved inside f_theta's state_dict
        dummy_goal = torch.zeros(2, device=device)
        f_theta.enable_projection(V_phi, dummy_goal, alpha=alpha)
        f_theta.load_state_dict(torch.load(
            f'{checkpoint_dir}/{ckpt_prefix}_ode.pt', map_location=device))
    else:
        f_theta.load_state_dict(torch.load(
            f'{checkpoint_dir}/{ckpt_prefix}_ode.pt', map_location=device))
        V_phi.load_state_dict(torch.load(
            f'{checkpoint_dir}/{ckpt_prefix}_lyapunov.pt', map_location=device))

    f_theta.eval()
    V_phi.eval()
    print("  Models loaded.")

    # --- Load data ---
    demos_pos_raw, demos_vel_raw, _, goal_raw = load_lasa_raw(shape_name, data_dir)
    pos_norm, vel_norm, goal_norm = load_lasa_numpy(shape_name, data_dir)

    all_pos_raw = np.vstack(demos_pos_raw)
    mean = all_pos_raw.mean(axis=0)
    std = all_pos_raw.std(axis=0) + 1e-8

    goal_t = torch.tensor(goal_norm, dtype=torch.float32, device=device)

    # Enable projection mode
    if use_projection:
        f_theta.enable_projection(V_phi, goal_t, alpha=alpha)

    # --- Rollout trajectories ---
    rollout_trajs = []
    for i in range(min(n_rollouts, len(demos_pos_raw))):
        x0_raw = demos_pos_raw[i][0]
        x0_norm = (x0_raw - mean) / std
        x = x0_norm.copy()
        traj = [x.copy()]
        for _ in range(n_steps):
            x_t = torch.tensor(x, dtype=torch.float32, device=device).unsqueeze(0)
            if use_projection:
                # Projection needs grad on x
                x_t = x_t.requires_grad_(True)
                x_dot = f_theta(None, x_t).squeeze(0).detach().cpu().numpy()
            else:
                with torch.no_grad():
                    x_dot = f_theta(None, x_t).squeeze(0).cpu().numpy()
            x = x + x_dot * dt
            traj.append(x.copy())
            if np.linalg.norm(x - goal_norm) < 0.05:
                break
        rollout_trajs.append(np.array(traj))

    # --- Learned vector field on grid ---
    margin = 0.5
    x_min, x_max = pos_norm[:, 0].min() - margin, pos_norm[:, 0].max() + margin
    y_min, y_max = pos_norm[:, 1].min() - margin, pos_norm[:, 1].max() + margin
    n_grid = 20
    gx = np.linspace(x_min, x_max, n_grid)
    gy = np.linspace(y_min, y_max, n_grid)
    grid_x, grid_y = np.meshgrid(gx, gy)
    grid_pts = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)

    grid_t = torch.tensor(grid_pts, dtype=torch.float32, device=device)
    if use_projection:
        grid_t = grid_t.requires_grad_(True)
        grid_vel = f_theta(None, grid_t).detach().cpu().numpy()
    else:
        with torch.no_grad():
            grid_vel = f_theta(None, grid_t).cpu().numpy()

    U = grid_vel[:, 0].reshape(n_grid, n_grid)
    V_field = grid_vel[:, 1].reshape(n_grid, n_grid)

    # --- Correction magnitude on grid (projection mode) ---
    corr_grid = None
    U_raw, V_raw = None, None
    if use_projection:
        grid_t2 = torch.tensor(grid_pts, dtype=torch.float32, device=device)
        grid_t2 = grid_t2.requires_grad_(True)
        f_hat_grid = f_theta.net(grid_t2)
        Vx_grid = V_phi(grid_t2, goal_t)
        gV_grid = torch.autograd.grad(Vx_grid.sum(), grid_t2, create_graph=False)[0]
        gV_dot_f = (gV_grid * f_hat_grid).sum(dim=1, keepdim=True)
        gV_norm_sq = (gV_grid ** 2).sum(dim=1, keepdim=True)
        correction = gV_grid * F.relu(gV_dot_f + alpha * Vx_grid) / (gV_norm_sq + 1e-8)
        corr_mag = correction.detach().cpu().numpy()
        corr_grid = np.linalg.norm(corr_mag, axis=1).reshape(n_grid, n_grid)

        f_hat_np = f_hat_grid.detach().cpu().numpy()
        U_raw = f_hat_np[:, 0].reshape(n_grid, n_grid)
        V_raw = f_hat_np[:, 1].reshape(n_grid, n_grid)

        mean_corr = corr_grid.mean()
        max_corr = corr_grid.max()
        print(f"  Correction ||Δf||: mean={mean_corr:.4f}, max={max_corr:.4f}")

    # --- Lyapunov contour ---
    n_contour = 60
    cx = np.linspace(x_min, x_max, n_contour)
    cy = np.linspace(y_min, y_max, n_contour)
    CX, CY = np.meshgrid(cx, cy)
    contour_pts = np.stack([CX.ravel(), CY.ravel()], axis=1)

    with torch.no_grad():
        ct = torch.tensor(contour_pts, dtype=torch.float32, device=device)
        V_vals = V_phi(ct, goal_t.unsqueeze(0).expand(len(ct), -1))
        V_grid = V_vals.squeeze(-1).cpu().numpy().reshape(n_contour, n_contour)

    # --- V along rollout ---
    V_along_rollouts = []
    for traj in rollout_trajs:
        V_list = []
        for pt in traj:
            pt_t = torch.tensor(pt, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                v = V_phi(pt_t, goal_t.unsqueeze(0)).item()
            V_list.append(v)
        V_along_rollouts.append(np.array(V_list))

    # --- Task loss on data ---
    pos_t = torch.tensor(pos_norm, dtype=torch.float32, device=device)
    vel_t = torch.tensor(vel_norm, dtype=torch.float32, device=device)
    if use_projection:
        pos_t_grad = pos_t.requires_grad_(True)
        vel_pred = f_theta(None, pos_t_grad).detach()
    else:
        with torch.no_grad():
            vel_pred = f_theta(None, pos_t)
    task_mse = ((vel_pred - vel_t) ** 2).mean().item()
    print(f"  Task MSE on data: {task_mse:.6f}")

    # --- Lyapunov violation rate ---
    # For projection mode, check V_dot + alpha*V <= 0
    # For penalty mode, check V_dot <= 0
    x_check = torch.tensor(pos_norm, dtype=torch.float32, device=device).requires_grad_(True)
    V_check = V_phi(x_check, goal_t.unsqueeze(0).expand(len(x_check), -1))
    grad_V = torch.autograd.grad(V_check.sum(), x_check, create_graph=False)[0]

    if use_projection:
        # Use raw f_hat to check what projection would do
        with torch.no_grad():
            fx_raw = f_theta.net(pos_t)
        raw_viol = (grad_V.detach() * fx_raw).sum(dim=-1) + alpha * V_check.detach().squeeze()
        # After projection: min(raw_viol, 0) — should always be <= 0
        after_proj = raw_viol - torch.relu(raw_viol)
        violation_rate = (after_proj > 1e-4).float().mean().item()
        print(f"  Lyapunov violation rate (proj, V_dot + alpha*V > 0): {violation_rate:.1%}")
        # Also report raw violation (before projection)
        raw_vr = (raw_viol > 0).float().mean().item()
        print(f"  Raw violation rate (before projection): {raw_vr:.1%}")
    else:
        with torch.no_grad():
            x_dot_check = f_theta(None, x_check)
        V_dot = (grad_V * x_dot_check).sum(dim=-1)
        violation_rate = (V_dot > 0).float().mean().item()
        print(f"  Lyapunov violation rate (V_dot > 0): {violation_rate:.1%}")

    # --- Convergence stats ---
    for i, traj in enumerate(rollout_trajs):
        final_dist = np.linalg.norm(traj[-1] - goal_norm)
        print(f"  Rollout {i}: {len(traj)} steps, final dist to goal: {final_dist:.4f}")

    # ===== PLOT =====
    n_cols = 3 if use_projection else 2
    fig, axes = plt.subplots(2, n_cols, figsize=(8 * n_cols, 12))
    colors_rollout = plt.cm.Set1(np.linspace(0, 0.8, len(rollout_trajs)))

    # --- Panel 1: Trajectories ---
    ax = axes[0, 0]
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], 'k-', alpha=0.2, linewidth=1)
    for i, traj in enumerate(rollout_trajs):
        traj_raw = traj * std + mean
        ax.plot(traj_raw[:, 0], traj_raw[:, 1], '-', color=colors_rollout[i],
                linewidth=2, label=f'Rollout {i}', alpha=0.8)
        ax.plot(traj_raw[0, 0], traj_raw[0, 1], 'o', color=colors_rollout[i], markersize=6)
    ax.plot(goal_raw[0], goal_raw[1], 'r*', markersize=18,
            markeredgecolor='black', markeredgewidth=1.5, label='Goal', zorder=5)
    ax.set_xlabel(r'$x_1$')
    ax.set_ylabel(r'$x_2$')
    ax.set_title(f'{shape_name}: Rollout vs Demo (raw space)', fontweight='bold')
    ax.legend(fontsize=7, loc='best')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # --- Panel 2: Learned vector field ---
    ax = axes[0, 1]
    speed = np.sqrt(U**2 + V_field**2)
    ax.streamplot(gx, gy, U, V_field, color=speed, cmap='coolwarm',
                  linewidth=1.2, arrowsize=1.2)
    ax.scatter(pos_norm[:, 0], pos_norm[:, 1], c='black', s=1, alpha=0.1)
    ax.plot(goal_norm[0], goal_norm[1], 'r*', markersize=18,
            markeredgecolor='black', markeredgewidth=1.5)
    ax.set_xlabel(r'$x_1$ (norm)')
    ax.set_ylabel(r'$x_2$ (norm)')
    title_vf = r'Projected $f(x)$' if use_projection else r'Learned $f_\theta(x)$'
    ax.set_title(f'{title_vf} Vector Field', fontweight='bold')
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)

    # --- Panel 3: Lyapunov contour ---
    ax = axes[1, 0]
    levels = np.linspace(0, np.percentile(V_grid, 95), 25)
    cf = ax.contourf(CX, CY, V_grid, levels=levels, cmap='YlOrRd', alpha=0.8)
    ax.contour(CX, CY, V_grid, levels=levels, colors='black', linewidths=0.3, alpha=0.5)
    for traj in rollout_trajs:
        ax.plot(traj[:, 0], traj[:, 1], 'b-', linewidth=1.5, alpha=0.5)
    ax.plot(goal_norm[0], goal_norm[1], 'r*', markersize=18,
            markeredgecolor='black', markeredgewidth=1.5)
    ax.set_xlabel(r'$x_1$ (norm)')
    ax.set_ylabel(r'$x_2$ (norm)')
    ax.set_title(f'{lyap_type} Lyapunov ' + r'$V_\phi(x)$ Contour', fontweight='bold')
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)
    plt.colorbar(cf, ax=ax, label=r'$V_\phi(x)$')

    # --- Panel 4: V(t) along rollouts ---
    ax = axes[1, 1]
    for i, V_hist in enumerate(V_along_rollouts):
        t = np.arange(len(V_hist)) * dt
        ax.plot(t, V_hist, color=colors_rollout[i], linewidth=1.5,
                label=f'Rollout {i}', alpha=0.8)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel(r'$V_\phi(x(t))$')
    ax.set_title(r'Lyapunov Value Along Rollout (should decrease)', fontweight='bold')
    ax.legend(fontsize=7, loc='best')
    ax.grid(True, alpha=0.3)

    # --- Panel 5 & 6: Projection diagnostics (projection mode only) ---
    if use_projection:
        # Panel 5: raw f_hat vector field (before projection)
        ax = axes[0, 2]
        speed_raw = np.sqrt(U_raw**2 + V_raw**2)
        ax.streamplot(gx, gy, U_raw, V_raw, color=speed_raw, cmap='coolwarm',
                      linewidth=1.2, arrowsize=1.2)
        ax.scatter(pos_norm[:, 0], pos_norm[:, 1], c='black', s=1, alpha=0.1)
        ax.plot(goal_norm[0], goal_norm[1], 'r*', markersize=18,
                markeredgecolor='black', markeredgewidth=1.5)
        ax.set_xlabel(r'$x_1$ (norm)')
        ax.set_ylabel(r'$x_2$ (norm)')
        ax.set_title(r'Raw $\hat{f}(x)$ (before projection)', fontweight='bold')
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, alpha=0.3)

        # Panel 6: correction magnitude heatmap
        ax = axes[1, 2]
        n_heat = 40
        hx = np.linspace(x_min, x_max, n_heat)
        hy = np.linspace(y_min, y_max, n_heat)
        HX, HY = np.meshgrid(hx, hy)
        heat_pts = torch.tensor(
            np.stack([HX.ravel(), HY.ravel()], axis=1),
            dtype=torch.float32, device=device).requires_grad_(True)
        f_hat_h = f_theta.net(heat_pts)
        Vx_h = V_phi(heat_pts, goal_t)
        gV_h = torch.autograd.grad(Vx_h.sum(), heat_pts, create_graph=False)[0]
        gVf_h = (gV_h * f_hat_h).sum(dim=1, keepdim=True)
        gVn_h = (gV_h ** 2).sum(dim=1, keepdim=True)
        corr_h = gV_h * F.relu(gVf_h + alpha * Vx_h) / (gVn_h + 1e-8)
        corr_heat = corr_h.detach().cpu().numpy()
        corr_heat = np.linalg.norm(corr_heat, axis=1).reshape(n_heat, n_heat)
        cf2 = ax.pcolormesh(HX, HY, corr_heat, cmap='hot_r', shading='auto')
        ax.contour(HX, HY, corr_heat, levels=8, colors='black', linewidths=0.4, alpha=0.5)
        for traj in rollout_trajs:
            ax.plot(traj[:, 0], traj[:, 1], 'c-', linewidth=1.2, alpha=0.5)
        ax.plot(goal_norm[0], goal_norm[1], 'r*', markersize=18,
                markeredgecolor='black', markeredgewidth=1.5)
        ax.set_xlabel(r'$x_1$ (norm)')
        ax.set_ylabel(r'$x_2$ (norm)')
        ax.set_title(r'Correction $\|\Delta f\|$ (should be small)', fontweight='bold')
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, alpha=0.3)
        plt.colorbar(cf2, ax=ax, label=r'$\|\Delta f\|$')

    fig.suptitle(f'Stage 1 Validation ({mode}) — "{shape_name}"  |  '
                 f'Task MSE={task_mse:.6f}  |  Lyap violation={violation_rate:.1%}',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()

    Path(output_dir).mkdir(exist_ok=True)
    out = Path(output_dir) / f'{ckpt_prefix}_n{n_steps}_stage1_validation.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Saved: {out}")
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stage 1 Validation')
    parser.add_argument('--shape', type=str, default='Angle')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoint')
    parser.add_argument('--output-dir', type=str, default='./results')
    parser.add_argument('--dt', type=float, default=0.005)
    parser.add_argument('--n-steps', type=int, default=2000)
    parser.add_argument('--hidden-dim', type=int, default=128)

    # Projection mode
    parser.add_argument('--projection', action='store_true',
                        help='Use projection-based model (must match training mode)')
    parser.add_argument('--alpha', type=float, default=0.01,
                        help='Lyapunov decay rate for projection mode')
    parser.add_argument('--lyap-type', type=str, default='icnn',
                        choices=['icnn', 'posdef', 'picnn', 'warped'],
                        help='Lyapunov function type (must match training)')
    parser.add_argument('--ckpt-prefix', type=str, default=None,
                        help='Exact checkpoint prefix (auto-detected if omitted)')

    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    validate(
        shape_name=args.shape,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        dt=args.dt, n_steps=args.n_steps,
        use_projection=args.projection,
        alpha=args.alpha,
        hidden_dim=args.hidden_dim,
        lyap_type=args.lyap_type,
        ckpt_prefix=args.ckpt_prefix,
        device=device,
    )
