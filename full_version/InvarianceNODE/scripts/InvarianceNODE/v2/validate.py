"""
Stage 1 v2 validation — 6-panel diagnostic figure mirroring
lasa/validate_stage1.py, adapted for SafeNeuralODE (CLF + CBF projection).

Panels:
  (0,0)  Rollouts vs demos in raw space (+ obstacles drawn when present)
  (0,1)  Projected vector field f_theta(x)  — what the rollout actually sees
  (0,2)  Raw vector field  hat f(x)         — bypassing both projections
  (1,0)  Lyapunov contour V_phi(x) with rollouts overlayed
  (1,1)  V_phi along rollouts                — should monotonically decrease
  (1,2)  Total correction magnitude heatmap  — ||f_proj - f_raw|| over the
         workspace; small everywhere means the projection is near-identity
         (i.e. f_hat naturally satisfies CLF + CBF on the data manifold).

When obstacles are given, every spatial panel also draws the obstacle
boundary and the safety h=0 contour; the correction map captures both
CLF and CBF corrections (combined, since v2 applies them sequentially).

Usage:
  python validate.py --shape Sshape --ckpt-prefix <prefix>          # CLF only
  python validate.py --shape BendedLine --ckpt-prefix <prefix> \\
      --obs-fracs 0.33 0.66 --obs-radius 0.08 --alpha-cbf 1.0       # with CBF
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

from model import ICNN, PosDefICNN, PICNN, WarpedICNN
from data_loader.data import load_lasa_raw, load_lasa_numpy
from stage2_train import place_obstacles, get_normalization_params

from model_safe import SafeNeuralODE


# ---------------------------------------------------------------------------
def load_v2(shape_name, checkpoint_dir, ckpt_prefix=None,
            hidden_dim=128, lyap_type='warped', alpha=0.01, device='cpu'):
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
def validate(shape_name='Sshape', data_dir=None,
             checkpoint_dir='./checkpoint', output_dir='./results',
             ckpt_prefix=None, hidden_dim=128, lyap_type='warped',
             alpha=0.01, alpha_cbf=1.0, cbf_n_iter=2,
             obstacles_kwargs=None, no_obstacles=False,
             dt=0.005, n_steps=2000, n_rollouts=7,
             out_suffix='', device='cpu', h_cap=float('inf')):

    print(f"\n{'='*60}\nStage 1 v2 validation — {shape_name}\n{'='*60}")

    f_theta, V_phi, ckpt_prefix = load_v2(
        shape_name, checkpoint_dir, ckpt_prefix=ckpt_prefix,
        hidden_dim=hidden_dim, lyap_type=lyap_type,
        alpha=alpha, device=device)
    print(f"  Loaded: {ckpt_prefix}")

    # Data + normalization
    demos_pos_raw, _, _, goal_raw = load_lasa_raw(shape_name, data_dir)
    pos_norm, vel_norm, goal_norm = load_lasa_numpy(shape_name, data_dir)
    mean, std = get_normalization_params(shape_name, data_dir)
    goal_t = torch.tensor(goal_norm, dtype=torch.float32, device=device)

    # Obstacles
    if no_obstacles:
        obstacles = []
    else:
        obstacles = place_obstacles(shape_name, data_dir,
                                    **(obstacles_kwargs or {}))
    print(f"  {len(obstacles)} obstacle(s).")

    # Enable projections matching the (intended) inference path
    f_theta.enable_projection(V_phi, goal_t, alpha=alpha)
    if obstacles:
        c_t = torch.tensor(np.stack([o['center'] for o in obstacles]),
                           dtype=torch.float32, device=device)
        r_t = torch.tensor(np.stack([o['radius'] for o in obstacles]),
                           dtype=torch.float32, device=device)
        f_theta.enable_cbf_projection(c_t, r_t,
                                      alpha_cbf=alpha_cbf, n_iter=cbf_n_iter,
                                      h_cap=h_cap)

    # ---- Rollouts (Euler under projected forward) ----
    rollout_trajs = []
    for i in range(min(n_rollouts, len(demos_pos_raw))):
        x0 = (demos_pos_raw[i][0] - mean) / std
        x = x0.copy()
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

    # ---- Grids for vector fields and contours ----
    margin = 0.5
    x_min = pos_norm[:, 0].min() - margin
    x_max = pos_norm[:, 0].max() + margin
    y_min = pos_norm[:, 1].min() - margin
    y_max = pos_norm[:, 1].max() + margin
    n_grid = 20
    gx = np.linspace(x_min, x_max, n_grid)
    gy = np.linspace(y_min, y_max, n_grid)
    GX, GY = np.meshgrid(gx, gy)
    grid_pts = np.stack([GX.ravel(), GY.ravel()], axis=1)
    grid_t = torch.tensor(grid_pts, dtype=torch.float32, device=device)

    # Projected field (CLF + CBF if enabled)
    grid_t_g = grid_t.requires_grad_(True)
    f_proj = f_theta(None, grid_t_g).detach().cpu().numpy()
    U_p = f_proj[:, 0].reshape(n_grid, n_grid)
    V_p = f_proj[:, 1].reshape(n_grid, n_grid)

    # Raw f_hat (no projection at all)
    with torch.no_grad():
        f_raw = f_theta.net(grid_t).cpu().numpy()
    U_r = f_raw[:, 0].reshape(n_grid, n_grid)
    V_r = f_raw[:, 1].reshape(n_grid, n_grid)

    # Combined correction magnitude on a finer grid
    n_heat = 40
    hx = np.linspace(x_min, x_max, n_heat)
    hy = np.linspace(y_min, y_max, n_heat)
    HX, HY = np.meshgrid(hx, hy)
    heat_pts_t = torch.tensor(
        np.stack([HX.ravel(), HY.ravel()], axis=1),
        dtype=torch.float32, device=device).requires_grad_(True)
    f_proj_h = f_theta(None, heat_pts_t).detach().cpu().numpy()
    with torch.no_grad():
        f_raw_h = f_theta.net(heat_pts_t).cpu().numpy()
    corr_mag = np.linalg.norm(f_proj_h - f_raw_h, axis=1).reshape(n_heat, n_heat)

    # Lyapunov contour
    n_contour = 60
    cx = np.linspace(x_min, x_max, n_contour)
    cy = np.linspace(y_min, y_max, n_contour)
    CX, CY = np.meshgrid(cx, cy)
    with torch.no_grad():
        ct = torch.tensor(np.stack([CX.ravel(), CY.ravel()], axis=1),
                          dtype=torch.float32, device=device)
        V_grid = V_phi(ct, goal_t.unsqueeze(0).expand(len(ct), -1))
        V_grid = V_grid.squeeze(-1).cpu().numpy().reshape(n_contour, n_contour)

    # h-contour (only if obstacles)
    if obstacles:
        n_h = n_contour
        ct_np = np.stack([CX.ravel(), CY.ravel()], axis=1)
        h_min = np.full(len(ct_np), np.inf)
        for o in obstacles:
            diff = ct_np - o['center']
            r = np.asarray(o['radius'])
            h_obs = ((diff / r) ** 2).sum(axis=1) - 1.0
            h_min = np.minimum(h_min, h_obs)
        H_grid = h_min.reshape(n_h, n_h)
    else:
        H_grid = None

    # V along rollouts
    V_along = []
    for traj in rollout_trajs:
        with torch.no_grad():
            tt = torch.tensor(traj, dtype=torch.float32, device=device)
            V_along.append(
                V_phi(tt, goal_t.unsqueeze(0).expand(len(tt), -1))
                .squeeze(-1).cpu().numpy())

    # Task MSE on data
    pos_t = torch.tensor(pos_norm, dtype=torch.float32, device=device)
    vel_t = torch.tensor(vel_norm, dtype=torch.float32, device=device)
    pos_t_g = pos_t.detach().requires_grad_(True)
    vel_pred = f_theta(None, pos_t_g).detach()
    task_mse = ((vel_pred - vel_t) ** 2).mean().item()

    # Raw CLF violation diagnostics
    x_check = pos_t.detach().requires_grad_(True)
    V_check = V_phi(x_check, goal_t.unsqueeze(0).expand(len(x_check), -1))
    gV = torch.autograd.grad(V_check.sum(), x_check, create_graph=False)[0]
    with torch.no_grad():
        f_raw_data = f_theta.net(pos_t)
        raw_viol = (gV * f_raw_data).sum(dim=-1) + alpha * V_check.squeeze()
        raw_vr = (raw_viol > 1e-2).float().mean().item()
        raw_mag = raw_viol.clamp(min=0).mean().item()

    # CBF post-projection sanity (should be ~0)
    cbf_vr = (f_theta.cbf_violation_rate(pos_t)
              if obstacles else 0.0)

    print(f"  Task MSE          : {task_mse:.6f}")
    print(f"  CLF raw viol rate : {raw_vr:.1%}  (mag={raw_mag:.4f})")
    if obstacles:
        print(f"  CBF post-proj viol: {cbf_vr:.1%}  (target: 0%)")

    # ---- 6-panel figure ----
    fig, axes = plt.subplots(2, 3, figsize=(24, 14))
    cmap_traj = plt.cm.Set1(np.linspace(0, 0.8, len(rollout_trajs)))

    # ----- (0,0) Trajectories in raw space -----
    ax = axes[0, 0]
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], 'k-', alpha=0.2, lw=1)
    for i, traj in enumerate(rollout_trajs):
        traj_raw = traj * std + mean
        ax.plot(traj_raw[:, 0], traj_raw[:, 1], '-',
                color=cmap_traj[i], lw=2, label=f'IC {i}', alpha=0.85)
        ax.plot(traj_raw[0, 0], traj_raw[0, 1], 'o',
                color=cmap_traj[i], ms=7)
    for obs in obstacles:
        circ = patches.Circle(obs['center_raw'], obs['radius_raw'],
                              fill=True, fc='red', ec='darkred',
                              lw=2, alpha=0.25)
        ax.add_patch(circ)
        ax.plot(*obs['center_raw'], 'r+', ms=12, mew=2)
    ax.plot(goal_raw[0], goal_raw[1], 'r*', ms=20,
            markeredgecolor='black', markeredgewidth=1.5,
            label='Goal', zorder=5)
    ax.set_xlabel(r'$x_1$'); ax.set_ylabel(r'$x_2$')
    ax.set_title(f'{shape_name}: Rollout vs Demo (raw)', fontweight='bold')
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    # ----- (0,1) Projected vector field -----
    ax = axes[0, 1]
    speed_p = np.sqrt(U_p ** 2 + V_p ** 2)
    ax.streamplot(gx, gy, U_p, V_p, color=speed_p,
                  cmap='coolwarm', linewidth=1.2, arrowsize=1.2)
    ax.scatter(pos_norm[:, 0], pos_norm[:, 1], c='k', s=1, alpha=0.1)
    if obstacles:
        for c, r in [(o['center'], o['radius']) for o in obstacles]:
            theta = np.linspace(0, 2 * np.pi, 80)
            ax.plot(c[0] + r[0] * np.cos(theta),
                    c[1] + r[1] * np.sin(theta),
                    'r-', lw=2, alpha=0.85)
    ax.plot(goal_norm[0], goal_norm[1], 'r*', ms=18,
            markeredgecolor='black', markeredgewidth=1.5)
    title = (r'Projected $f_\theta$ (CLF+CBF)' if obstacles
             else r'Projected $f_\theta$ (CLF only)')
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel(r'$x_1$ (norm)'); ax.set_ylabel(r'$x_2$ (norm)')
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)

    # ----- (0,2) Raw vector field -----
    ax = axes[0, 2]
    speed_r = np.sqrt(U_r ** 2 + V_r ** 2)
    ax.streamplot(gx, gy, U_r, V_r, color=speed_r,
                  cmap='coolwarm', linewidth=1.2, arrowsize=1.2)
    ax.scatter(pos_norm[:, 0], pos_norm[:, 1], c='k', s=1, alpha=0.1)
    ax.plot(goal_norm[0], goal_norm[1], 'r*', ms=18,
            markeredgecolor='black', markeredgewidth=1.5)
    ax.set_title(r'Raw $\hat{f}(x)$ (no projection)', fontweight='bold')
    ax.set_xlabel(r'$x_1$ (norm)'); ax.set_ylabel(r'$x_2$ (norm)')
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)

    # ----- (1,0) Lyapunov contour + h=0 overlay -----
    ax = axes[1, 0]
    levels = np.linspace(0, np.percentile(V_grid, 95), 25)
    cf = ax.contourf(CX, CY, V_grid, levels=levels, cmap='YlOrRd', alpha=0.85)
    ax.contour(CX, CY, V_grid, levels=levels,
               colors='black', linewidths=0.3, alpha=0.5)
    if H_grid is not None:
        ax.contour(CX, CY, H_grid, levels=[0],
                   colors='red', linewidths=2.0)
    for traj in rollout_trajs:
        ax.plot(traj[:, 0], traj[:, 1], 'b-', lw=1.5, alpha=0.6)
    ax.plot(goal_norm[0], goal_norm[1], 'r*', ms=18,
            markeredgecolor='black', markeredgewidth=1.5)
    ax.set_title(f'{lyap_type} Lyapunov ' + r'$V_\phi(x)$' +
                 (' (red = $h=0$)' if obstacles else ''),
                 fontweight='bold')
    ax.set_xlabel(r'$x_1$ (norm)'); ax.set_ylabel(r'$x_2$ (norm)')
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)
    plt.colorbar(cf, ax=ax, label=r'$V_\phi(x)$')

    # ----- (1,1) V along rollouts -----
    ax = axes[1, 1]
    for i, V_hist in enumerate(V_along):
        t = np.arange(len(V_hist)) * dt
        ax.plot(t, V_hist, color=cmap_traj[i], lw=1.6,
                label=f'IC {i}', alpha=0.85)
    ax.set_xlabel('Time (s)'); ax.set_ylabel(r'$V_\phi(x(t))$')
    ax.set_title(r'$V_\phi$ along rollout (should decrease)',
                 fontweight='bold')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # ----- (1,2) Combined correction magnitude -----
    ax = axes[1, 2]
    cf2 = ax.pcolormesh(HX, HY, corr_mag, cmap='hot_r', shading='auto')
    ax.contour(HX, HY, corr_mag, levels=8,
               colors='black', linewidths=0.4, alpha=0.5)
    if H_grid is not None:
        ax.contour(CX, CY, H_grid, levels=[0],
                   colors='cyan', linewidths=2.0)
    for traj in rollout_trajs:
        ax.plot(traj[:, 0], traj[:, 1], 'c-', lw=1.0, alpha=0.6)
    ax.plot(goal_norm[0], goal_norm[1], 'r*', ms=18,
            markeredgecolor='black', markeredgewidth=1.5)
    ax.set_title(r'Total correction $\|f_{\text{proj}} - \hat f\|$ '
                 r'(should be small)', fontweight='bold')
    ax.set_xlabel(r'$x_1$ (norm)'); ax.set_ylabel(r'$x_2$ (norm)')
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)
    plt.colorbar(cf2, ax=ax, label=r'$\|\Delta f\|$')

    title_extra = (f'  |  CBF post-proj={cbf_vr:.1%}'
                   if obstacles else '')
    fig.suptitle(
        f'Stage 1 v2 validation — "{shape_name}"  |  '
        f'Task MSE={task_mse:.6f}  |  '
        f'CLF raw viol={raw_vr:.1%} (mag={raw_mag:.4f}){title_extra}',
        fontsize=13, fontweight='bold')
    fig.tight_layout()

    # Build a unique filename so a no-obstacles run (training-time) and a
    # zero-shot CBF rollout against the SAME checkpoint don't clobber each
    # other. Encodes obstacle count + radius (when present) and any caller
    # tag from --out-suffix.
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    obs_tag = ''
    if obstacles:
        # Use first obstacle's raw radius as a representative scalar
        r0 = float(obstacles[0]['radius_raw'])
        obs_tag = f'_obs{len(obstacles)}_r{r0:.2f}_acbf{alpha_cbf}'
    user_tag = f'_{out_suffix.lstrip("_")}' if out_suffix else ''
    out = (Path(output_dir)
           / f'{ckpt_prefix}_n{n_steps}{obs_tag}{user_tag}_v2_validation.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Stage 1 v2 validation (6-panel diagnostic figure)')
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
    parser.add_argument('--h-cap', type=float, default=float('inf'),
                        help='Bounded barrier cap (default ∞ = vanilla). '
                             'Should match the value used at training time.')

    parser.add_argument('--obs-radius', type=float, default=0.08)
    parser.add_argument('--obs-fracs', type=float, nargs='+',
                        default=[1/3, 2/3])
    parser.add_argument('--obs-centers', type=float, nargs='+', default=None)
    parser.add_argument('--n-obs', type=int, default=0)
    parser.add_argument('--no-obstacles', action='store_true')

    parser.add_argument('--dt', type=float, default=0.005)
    parser.add_argument('--n-steps', type=int, default=2000)
    parser.add_argument('--n-rollouts', type=int, default=7)
    parser.add_argument('--out-suffix', type=str, default='',
                        help='Tag appended to output filename, e.g. '
                             '"zeroshot" or "test1". Useful when running '
                             'multiple obstacle configs against the same '
                             'checkpoint without overwriting earlier figs.')

    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # Resolve obstacles_kwargs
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

    validate(shape_name=args.shape, data_dir=args.data_dir,
             checkpoint_dir=args.checkpoint_dir,
             output_dir=args.output_dir,
             ckpt_prefix=args.ckpt_prefix, hidden_dim=args.hidden_dim,
             lyap_type=args.lyap_type,
             alpha=args.alpha, alpha_cbf=args.alpha_cbf,
             cbf_n_iter=args.cbf_n_iter,
             obstacles_kwargs=obstacles_kwargs,
             no_obstacles=args.no_obstacles,
             dt=args.dt, n_steps=args.n_steps, n_rollouts=args.n_rollouts,
             out_suffix=args.out_suffix, device=device, h_cap=args.h_cap)
