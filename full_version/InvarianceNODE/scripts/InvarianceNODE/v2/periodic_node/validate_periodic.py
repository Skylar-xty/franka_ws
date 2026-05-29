"""
6-panel validation figure for phase-conditioned NeuralODE, mirroring the v2
inline validate.py layout adapted for periodic systems:

  (0,0)  Rollouts vs demos in x-space, with learned cycle gamma_theta(phi)
         overlaid; obstacles drawn if present.
  (0,1)  Projected vector field f_proj(x, phi_ref) at a reference phase.
  (0,2)  Raw vector field f_hat(x, phi_ref) — bypasses projection.
  (1,0)  Lyapunov contour V(x, phi_ref) with rollouts overlaid.
  (1,1)  V(x(t), phi(t)) along each rollout — should decrease while system
         phase-locks onto the cycle; floor near zero once locked.
  (1,2)  min_phi ||x(t) - gamma(phi)|| along each rollout — direct measure
         of phase-locking (decreasing = converging onto cycle).

Header reports Task MSE on demo + CLF raw violation rate.
"""
import sys
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))   # lasa/

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from model import WarpedICNN

from model_periodic import (
    LimitCycleFourier, PhaseConditionedNet,
    PhaseLockedLyapunov, PhaseConditionedProjector,
)
from data_periodic import FACTORY


# ===========================================================================
def load(ckpt_path, device):
    payload = torch.load(ckpt_path, map_location=device)
    args_d = payload['args']
    D = 2
    f_net = PhaseConditionedNet(dim=D, hidden_dim=args_d['hidden_dim']).to(device)
    gamma = LimitCycleFourier(dim=D, K=args_d['K']).to(device)
    V_warp = WarpedICNN(input_dim=D,
                        hidden_dims=[args_d['hidden_dim'],
                                     args_d['hidden_dim']]).to(device)
    f_net.load_state_dict(payload['f_net'])
    gamma.load_state_dict(payload['gamma'])
    V_warp.load_state_dict(payload['V_warp'])
    V_lock = PhaseLockedLyapunov(V_warp, gamma).to(device)
    f_net.eval(); gamma.eval(); V_warp.eval()
    return f_net, gamma, V_lock, payload['omega_0'], args_d


# ===========================================================================
def rollout(proj, x0, phi0, T, dt, device):
    """Forward Euler in joint (x, phi) space."""
    n_steps = int(np.ceil(T / dt))
    x = torch.as_tensor(x0, dtype=torch.float32, device=device).clone()
    phi = torch.as_tensor(phi0, dtype=torch.float32, device=device).clone()
    if x.dim() == 1:
        x = x.unsqueeze(0)
        phi = phi.view(-1)
    if phi.dim() == 0:
        phi = phi.expand(x.shape[0]).clone()

    traj = [x.detach().cpu().numpy().copy()]
    phis = [phi.detach().cpu().numpy().copy()]
    omega_0 = proj.omega_0
    for k in range(n_steps):
        x_in   = x.detach().requires_grad_(True)
        phi_in = phi.detach().requires_grad_(True)
        f = proj(x_in, phi_in)
        x   = (x + dt * f).detach()
        phi = (phi + dt * omega_0).detach() % (2 * np.pi)
        traj.append(x.cpu().numpy().copy())
        phis.append(phi.cpu().numpy().copy())
    return np.stack(traj, axis=0), np.stack(phis, axis=0)


# ===========================================================================
def closest_phi_distance(traj, phis, gamma, n_phi_grid=400):
    """For each rollout point, return min_phi ||x - gamma(phi)|| (true cycle
    distance). traj: (T, S, D), phis: (T, S). Returns (T, S)."""
    device = next(gamma.parameters()).device
    with torch.no_grad():
        phi_grid = torch.linspace(0, 2 * np.pi, n_phi_grid,
                                  device=device, dtype=torch.float32)
        g_pts = gamma(phi_grid).cpu().numpy()                    # (G, D)
    T, S, D = traj.shape
    dists = np.zeros((T, S))
    for s in range(S):
        for k in range(T):
            d = np.linalg.norm(traj[k, s][None, :] - g_pts, axis=1)
            dists[k, s] = d.min()
    return dists


def V_along(traj, phis, V_lock, device):
    """V_lock(x(t), phi(t)) along each rollout. (T, S) numpy."""
    T, S, D = traj.shape
    out = np.zeros((T, S))
    with torch.no_grad():
        for s in range(S):
            x_t   = torch.tensor(traj[:, s], dtype=torch.float32, device=device)
            phi_t = torch.tensor(phis[:, s], dtype=torch.float32, device=device)
            V = V_lock(x_t, phi_t).squeeze(-1).cpu().numpy()
            out[:, s] = V
    return out


# ===========================================================================
def make_validation_figure(f_net, gamma, V_lock, proj, omega_0,
                           x_demo, phi_demo, xdot_demo,
                           rollouts, phis, demos_pos_raw,
                           obstacles, label, save_path,
                           phi_ref=np.pi / 2, alpha=0.05):
    """6-panel matching v2 style."""
    device = next(f_net.parameters()).device

    # ---- Task MSE + CLF raw violation diagnostics ------------------------
    pos_t  = torch.tensor(x_demo,    dtype=torch.float32, device=device)
    vel_t  = torch.tensor(xdot_demo, dtype=torch.float32, device=device)
    phi_t  = torch.tensor(phi_demo,  dtype=torch.float32, device=device)
    pos_g = pos_t.detach().requires_grad_(True)
    phi_g = phi_t.detach().requires_grad_(True)
    f_proj_demo = proj(pos_g, phi_g).detach()
    task_mse = ((f_proj_demo - vel_t) ** 2).mean().item()

    # CLF raw violation: -- on raw f_hat at demos --
    pos_g2 = pos_t.detach().requires_grad_(True)
    phi_g2 = phi_t.detach().requires_grad_(True)
    Vxp = V_lock(pos_g2, phi_g2)
    if Vxp.dim() == 1:
        Vxp = Vxp.unsqueeze(-1)
    gV_x, gV_phi = torch.autograd.grad(
        Vxp.sum(), (pos_g2, phi_g2), create_graph=False, retain_graph=False)
    with torch.no_grad():
        f_raw_demo = f_net(pos_t, phi_t)
        raw_viol = ((gV_x * f_raw_demo).sum(dim=-1)
                    + omega_0 * gV_phi
                    + alpha * Vxp.squeeze(-1))
        raw_vr  = (raw_viol > 1e-2).float().mean().item()
        raw_mag = raw_viol.clamp(min=0).mean().item()

    # ---- Grid for vector field + contour panels --------------------------
    margin = 0.5
    x_min = x_demo[:, 0].min() - margin; x_max = x_demo[:, 0].max() + margin
    y_min = x_demo[:, 1].min() - margin; y_max = x_demo[:, 1].max() + margin

    n_grid = 22
    gx = np.linspace(x_min, x_max, n_grid)
    gy = np.linspace(y_min, y_max, n_grid)
    GX, GY = np.meshgrid(gx, gy)
    grid = np.stack([GX.ravel(), GY.ravel()], axis=1)

    # f at phi_ref
    grid_t = torch.tensor(grid, dtype=torch.float32,
                          device=device).requires_grad_(True)
    phi_ref_t = torch.full((grid.shape[0],), float(phi_ref),
                           device=device, dtype=torch.float32,
                           requires_grad=True)
    f_proj_grid = proj(grid_t, phi_ref_t).detach().cpu().numpy()
    with torch.no_grad():
        f_raw_grid = f_net(torch.tensor(grid, dtype=torch.float32,
                                         device=device),
                           torch.full((grid.shape[0],), float(phi_ref),
                                      device=device,
                                      dtype=torch.float32)).cpu().numpy()
    UP = f_proj_grid[:, 0].reshape(n_grid, n_grid)
    VP = f_proj_grid[:, 1].reshape(n_grid, n_grid)
    UR = f_raw_grid[:, 0].reshape(n_grid, n_grid)
    VR = f_raw_grid[:, 1].reshape(n_grid, n_grid)

    # V contour at phi_ref
    n_c = 60
    cx = np.linspace(x_min, x_max, n_c); cy = np.linspace(y_min, y_max, n_c)
    CX, CY = np.meshgrid(cx, cy)
    with torch.no_grad():
        ct = torch.tensor(np.stack([CX.ravel(), CY.ravel()], axis=1),
                          dtype=torch.float32, device=device)
        phi_c = torch.full((ct.shape[0],), float(phi_ref),
                           device=device, dtype=torch.float32)
        Vgrid = V_lock(ct, phi_c).squeeze(-1).cpu().numpy().reshape(n_c, n_c)

    # gamma curve (full)
    with torch.no_grad():
        phi_full = torch.linspace(0, 2 * np.pi, 400, device=device)
        g_curve = gamma(phi_full).cpu().numpy()
        g_at_ref = gamma(torch.tensor([phi_ref], device=device)).cpu().numpy()

    # V and dist-to-cycle along rollouts
    V_curve = V_along(rollouts, phis, V_lock, device)
    d_curve = closest_phi_distance(rollouts, phis, gamma)

    # ---- Plot -------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(22, 13))
    title = (f'Periodic NODE validation — {label}  |  '
             f'Task MSE={task_mse:.4f}  |  '
             f'CLF raw viol={raw_vr:.1%} (mag={raw_mag:.3f})  |  '
             f'phi_ref={phi_ref:.2f} rad')
    fig.suptitle(title, fontsize=14, fontweight='bold')

    n_roll = rollouts.shape[1]
    cmap_roll = plt.cm.Set1(np.linspace(0, 0.85, n_roll))

    # (0,0) — Rollouts vs demos + gamma
    ax = axes[0, 0]
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], 'k-', alpha=0.18, lw=1)
    ax.plot(g_curve[:, 0], g_curve[:, 1], 'r-', lw=2.5, alpha=0.7,
            label=r'$\gamma_\theta(\phi)$')
    for s in range(n_roll):
        ax.plot(rollouts[:, s, 0], rollouts[:, s, 1], '-',
                color=cmap_roll[s], lw=1.6, alpha=0.85,
                label=f'IC {s}' if s < 6 else None)
        ax.plot(rollouts[0, s, 0], rollouts[0, s, 1], 'o',
                color=cmap_roll[s], ms=7, mec='black')
        ax.plot(rollouts[-1, s, 0], rollouts[-1, s, 1], '^',
                color=cmap_roll[s], ms=7, mec='black')
    if obstacles:
        for c, r in obstacles:
            if abs(r[0] - r[1]) < 1e-6:
                p = patches.Circle(c, r[0], fc='red', ec='darkred',
                                   lw=1.5, alpha=0.3)
            else:
                p = patches.Ellipse(c, 2*r[0], 2*r[1], fc='red',
                                    ec='darkred', lw=1.5, alpha=0.3)
            ax.add_patch(p)
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
    ax.set_xlabel(r'$x_1$'); ax.set_ylabel(r'$x_2$')
    ax.set_title('Rollouts vs Demos (circle markers = start, triangles = end)',
                 fontweight='bold')
    ax.legend(fontsize=8, loc='best')

    # (0,1) — Projected field at phi_ref
    ax = axes[0, 1]
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], 'k-', alpha=0.15, lw=0.8)
    mag_p = np.sqrt(UP ** 2 + VP ** 2) + 1e-12
    ax.streamplot(GX, GY, UP, VP, color=mag_p, cmap='viridis',
                  density=1.4, linewidth=1.0, arrowsize=1.0)
    ax.plot(g_curve[:, 0], g_curve[:, 1], 'r-', lw=2, alpha=0.7)
    ax.plot(g_at_ref[0, 0], g_at_ref[0, 1], 'r*', ms=18, mec='black',
            label=fr'$\gamma(\phi={phi_ref:.2f})$')
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
    ax.set_title(r'Projected $f_\theta(x, \phi_{\rm ref})$  (CLF + CBF)',
                 fontweight='bold')
    ax.legend(fontsize=9, loc='best')

    # (0,2) — Raw field at phi_ref
    ax = axes[0, 2]
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], 'k-', alpha=0.15, lw=0.8)
    mag_r = np.sqrt(UR ** 2 + VR ** 2) + 1e-12
    ax.streamplot(GX, GY, UR, VR, color=mag_r, cmap='Reds',
                  density=1.4, linewidth=1.0, arrowsize=1.0)
    ax.plot(g_curve[:, 0], g_curve[:, 1], 'r-', lw=2, alpha=0.7)
    ax.plot(g_at_ref[0, 0], g_at_ref[0, 1], 'r*', ms=18, mec='black')
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
    ax.set_title(r'Raw $\hat f(x, \phi_{\rm ref})$  (no projection)',
                 fontweight='bold')

    # (1,0) — V contour at phi_ref + rollouts
    ax = axes[1, 0]
    cf = ax.contourf(CX, CY, Vgrid, levels=25, cmap='YlOrRd', alpha=0.9)
    ax.contour(CX, CY, Vgrid, levels=12, colors='black', alpha=0.3,
               linewidths=0.5)
    cb = plt.colorbar(cf, ax=ax, fraction=0.045, pad=0.04)
    cb.set_label(r'$V_\phi(x, \phi_{\rm ref})$')
    ax.plot(g_curve[:, 0], g_curve[:, 1], 'b-', lw=2, alpha=0.6)
    ax.plot(g_at_ref[0, 0], g_at_ref[0, 1], 'b*', ms=18, mec='black')
    for s in range(n_roll):
        ax.plot(rollouts[:, s, 0], rollouts[:, s, 1], '-',
                color=cmap_roll[s], lw=1.4, alpha=0.85)
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.2)
    ax.set_title(r'Phase-locked Lyapunov $V(x, \phi_{\rm ref})$',
                 fontweight='bold')

    # (1,1) — V along rollouts vs time
    ax = axes[1, 1]
    n_steps = V_curve.shape[0]
    times = np.arange(n_steps)
    for s in range(n_roll):
        ax.plot(times, V_curve[:, s] + 1e-12, '-',
                color=cmap_roll[s], lw=1.3, alpha=0.85,
                label=f'IC {s}' if s < 6 else None)
    ax.set_yscale('log')
    ax.set_xlabel('rollout step'); ax.set_ylabel(r'$V(x(t), \phi(t))$')
    ax.set_title('Phase-locked Lyapunov along rollouts\n'
                 '(decreasing → phase-locking)', fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    if n_roll <= 8:
        ax.legend(fontsize=8, loc='best')

    # (1,2) — min distance to cycle along rollouts
    ax = axes[1, 2]
    for s in range(n_roll):
        ax.plot(times, d_curve[:, s] + 1e-12, '-',
                color=cmap_roll[s], lw=1.3, alpha=0.85,
                label=f'IC {s}' if s < 6 else None)
    ax.set_yscale('log')
    ax.set_xlabel('rollout step')
    ax.set_ylabel(r'$\min_\phi \, \|x(t) - \gamma_\theta(\phi)\|$')
    ax.set_title('Distance to learned cycle\n'
                 '(decreasing → on-cycle convergence)', fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    if n_roll <= 8:
        ax.legend(fontsize=8, loc='best')

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved: {save_path}')


# ===========================================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--T',  type=float, default=30.0)
    p.add_argument('--dt', type=float, default=0.05)
    p.add_argument('--n-starts', type=int, default=8)
    p.add_argument('--start-radius-scale', type=float, default=1.4,
                   help='Sample starts from circle of this scale * data radius.')
    p.add_argument('--phi-ref', type=float, default=np.pi / 2,
                   help='Reference phase for the field/Lyapunov panels.')
    p.add_argument('--phi-offset', type=float, default=0.0,
                   help='Constant phase offset added to spread of initial phis. '
                        'Set 0 to align phi0 with start angle (default).')
    p.add_argument('--results-dir', type=str, default=str(HERE / 'results'))
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    f_net, gamma, V_lock, omega_0, train_args = load(args.ckpt, device)
    print(f'Loaded {Path(args.ckpt).name}, omega_0={omega_0:.4f}')

    # Re-generate demo
    factory = FACTORY[train_args['shape']]
    factory_kw = dict(n_per_cycle=train_args['n_per_cycle'],
                      n_cycles=train_args['n_cycles'],
                      x_noise=train_args['x_noise'],
                      v_noise=train_args['v_noise'],
                      seed=train_args['seed'],
                      omega_0=train_args['omega'])
    if train_args['shape'] in ('ellipse', 'figure8'):
        factory_kw.update(a=train_args['a'], b=train_args['b'])
    elif train_args['shape'] == 'circle':
        factory_kw.update(radius=train_args['radius'])
    elif train_args['shape'] == 'lemniscate':
        factory_kw.update(a=train_args['a'])
    x_np, xdot_np, phi_np, _, label = factory(**factory_kw)

    # Obstacles
    centers_t = None; radii_t = None; obstacles_for_plot = None
    if train_args.get('obs_centers') and not train_args.get('no_obstacles'):
        D = x_np.shape[-1]
        ctr = np.asarray(train_args['obs_centers']).reshape(-1, D)
        rad = np.broadcast_to(np.asarray(train_args['obs_radii']).reshape(-1, 1),
                              (ctr.shape[0], D))
        centers_t = torch.tensor(ctr, dtype=torch.float32, device=device)
        radii_t   = torch.tensor(rad, dtype=torch.float32, device=device)
        obstacles_for_plot = list(zip(ctr.tolist(), rad.tolist()))

    proj = PhaseConditionedProjector(
        f_net, gamma, V_lock, omega_0,
        obs_centers=centers_t, obs_radii=radii_t,
        alpha=train_args['alpha'], alpha_cbf=train_args['alpha_cbf'],
        n_iter=train_args['cbf_n_iter'],
        h_cap=train_args['h_cap']).to(device)

    # Sample starts on a larger circle around the data
    cx = x_np.mean(axis=0)
    rmax = np.linalg.norm(x_np - cx, axis=1).max()
    R0 = args.start_radius_scale * rmax
    angles = np.linspace(0, 2 * np.pi, args.n_starts, endpoint=False)
    starts = cx + R0 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    # Spread initial phases over [0, 2pi) so each rollout phase-locks to a
    # *different* point on the cycle. With phi0=zeros, all rollouts share
    # phi(t) and end up at the same gamma(phi(t)) — looks like collapse but
    # is in fact correct phase-locking. Spreading phi0 reveals the cycle.
    phis0 = (angles + args.phi_offset) % (2 * np.pi)
    print(f'  rolling out {args.n_starts} starts from R={R0:.3f} circle, '
          f'spread phi0 in [0, 2pi)')

    rollouts, phis = rollout(proj, starts, phis0, args.T, args.dt, device)
    print(f'  rollouts shape = {rollouts.shape}')

    # demos in "raw" space (here just x_np itself; no LASA normalization for synthetic)
    demos_pos_raw = [x_np]

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    out = Path(args.results_dir) / (Path(args.ckpt).stem + '_validation.png')
    make_validation_figure(
        f_net, gamma, V_lock, proj, omega_0,
        x_np, phi_np, xdot_np,
        rollouts, phis, demos_pos_raw,
        obstacles_for_plot, label, out,
        phi_ref=args.phi_ref, alpha=train_args['alpha'])


if __name__ == '__main__':
    main()
