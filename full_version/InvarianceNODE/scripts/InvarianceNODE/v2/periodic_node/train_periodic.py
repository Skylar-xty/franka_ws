"""
Joint training of (f_theta, gamma_theta, V_phi) on periodic demonstrations.

Loss
----
    L_task    = ||f_proj(x, phi) - xdot_demo||^2                       (with proj)
    L_gamma   = ||gamma_theta(phi_demo) - x_demo||^2                   (limit cycle fit)
    L_proj^V  = ||correction_CLF(f_hat(x, phi))||^2                    (CLF penalty)
    L_proj^h  = ||correction_CBF(f_hat(x))||^2                         (CBF penalty)

CLF correction uses the phase-locked slack
    s = omega_0 * dV/dphi + alpha * V

CBF is unchanged from v2 (ellipsoidal h on x-space).

Usage
-----
  python train_periodic.py --shape circle --n-cycles 3 --x-noise 0.05 \
      --K 8 --hidden-dim 128 --omega 1.0 \
      --n-epochs 8000 --lr 1e-3 \
      --alpha 0.05 --lambda-proj 0.5 --lambda-gamma 1.0 \
      --no-obstacles
"""
import os
import sys
import json
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))   # lasa/

import numpy as np
import torch
import torch.nn.functional as F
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
def tangent_copy_loss(f_net, gamma, x_off, phi_off, omega_0, beta=1.5):
    """Off-cycle supervision: at sampled (x, phi) pairs (with phi sampled
    independently of x in [0, 2pi)), penalize the raw network output against
    the analytic phase-locked closed-form field

        f*(x, phi) = omega_0 * gamma'(phi) - beta * (x - gamma(phi))

    This is the *ideal* projected behavior the CLF projection is trying to
    realize: tangent term gamma'(phi) drives the cycle motion; -beta*(x-gamma)
    pulls x toward gamma(phi) at rate beta. Training f_hat to match this
    everywhere makes the CLF projection a near-identity at deployment.

    Critically, phi_off is the *input* phase (matches what the projector and
    rollout pass to f_net), NOT phi_nearest(x). Using phi_nearest creates a
    target that contradicts what the CLF projection enforces at runtime.

    beta should be ~ alpha/2 to ~ alpha (CLF radial decay rate near gamma).
    """
    g_at_phi  = gamma(phi_off)                       # (n_off, D)
    gp_at_phi = gamma.derivative(phi_off)            # (n_off, D)
    target = omega_0 * gp_at_phi - beta * (x_off - g_at_phi)
    f_hat = f_net(x_off, phi_off)
    return ((f_hat - target) ** 2).sum(dim=-1).mean()


def correction_loss_clf_phase(f_net, V_lock, x, phi, omega_0, alpha,
                              mask_active=False):
    """L_pV with phase-locked slack."""
    x = x.detach().requires_grad_(True)
    phi = phi.detach().requires_grad_(True)
    f_hat = f_net(x, phi)
    Vxp = V_lock(x, phi)
    if Vxp.dim() == 1:
        Vxp = Vxp.unsqueeze(-1)
    gV_x, gV_phi = torch.autograd.grad(
        Vxp.sum(), (x, phi), create_graph=True, retain_graph=True)
    slack = omega_0 * gV_phi.unsqueeze(-1) + alpha * Vxp
    gV_dot_f = (gV_x * f_hat).sum(dim=-1, keepdim=True)
    gV_norm_sq = (gV_x ** 2).sum(dim=-1, keepdim=True)
    viol = F.relu(gV_dot_f + slack)
    corr = gV_x * viol / (gV_norm_sq + 1e-8)
    sq = (corr ** 2).sum(dim=-1)
    if mask_active:
        n_act = (viol.squeeze(-1) > 0).float().sum().clamp(min=1.0)
        return sq.sum() / n_act
    return sq.mean()


def correction_loss_cbf(f_net, x, phi, centers, radii, alpha_cbf,
                        h_cap=float('inf'), h_min=-0.2, mask_active=False):
    """L_pH with x-space CBF, copying v2/train_inline structure."""
    x = x.detach()
    phi = phi.detach()
    f_hat = f_net(x, phi)
    diff = x.unsqueeze(1) - centers.unsqueeze(0)
    r = radii.unsqueeze(0)
    h_raw = ((diff / r) ** 2).sum(dim=2) - 1.0
    gh = 2.0 * diff / (r ** 2)
    if h_cap != float('inf'):
        inside = (h_raw <= h_cap).float()
        h_vals = torch.minimum(h_raw, torch.full_like(h_raw, h_cap))
        gh = gh * inside.unsqueeze(-1)
    else:
        h_vals = h_raw
    gh_norm_sq = (gh ** 2).sum(dim=2).clamp(min=1e-8)
    gh_dot_f = (gh * f_hat.unsqueeze(1)).sum(dim=2)
    viol = F.relu(-(gh_dot_f + alpha_cbf * h_vals))
    corr_sq = (viol ** 2) / gh_norm_sq
    if h_min is not None:
        keep = (h_vals > h_min).float()
        corr_sq = corr_sq * keep
        viol = viol * keep
    per_pt = corr_sq.sum(dim=1)
    if mask_active:
        active = (viol.sum(dim=1) > 0).float()
        return per_pt.sum() / active.sum().clamp(min=1.0)
    return per_pt.mean()


# ===========================================================================
def train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')

    # --- 1. Data ----------------------------------------------------------
    factory = FACTORY[args.shape]
    factory_kw = dict(n_per_cycle=args.n_per_cycle, n_cycles=args.n_cycles,
                      x_noise=args.x_noise, v_noise=args.v_noise,
                      seed=args.seed, omega_0=args.omega)
    if args.shape in ('ellipse', 'figure8'):
        factory_kw.update(a=args.a, b=args.b)
    elif args.shape in ('circle',):
        factory_kw.update(radius=args.radius)
    elif args.shape == 'lemniscate':
        factory_kw.update(a=args.a)
    x_np, xdot_np, phi_np, omega_0, label = factory(**factory_kw)
    print(f'Data: {label}, shape x={x_np.shape}, omega_0={omega_0:.4f}')

    x       = torch.tensor(x_np,    dtype=torch.float32, device=device)
    xdot    = torch.tensor(xdot_np, dtype=torch.float32, device=device)
    phi     = torch.tensor(phi_np,  dtype=torch.float32, device=device)
    D = x.shape[-1]

    # Optional obstacles in x-space
    if args.obs_centers is not None:
        ctr = np.asarray(args.obs_centers).reshape(-1, D)
        rad = np.broadcast_to(np.asarray(args.obs_radii).reshape(-1, 1),
                              (ctr.shape[0], D))
        centers_t = torch.tensor(ctr, dtype=torch.float32, device=device)
        radii_t   = torch.tensor(rad, dtype=torch.float32, device=device)
        has_obs = True
        print(f'  obstacles: {ctr.tolist()}, r={rad[:, 0].tolist()}')
    else:
        centers_t = None; radii_t = None; has_obs = False
        print('  no obstacles')

    # --- 2. Networks ------------------------------------------------------
    f_net  = PhaseConditionedNet(dim=D, hidden_dim=args.hidden_dim).to(device)
    gamma  = LimitCycleFourier(dim=D, K=args.K).to(device)
    V_warp = WarpedICNN(input_dim=D,
                        hidden_dims=[args.hidden_dim, args.hidden_dim]).to(device)
    V_lock = PhaseLockedLyapunov(V_warp, gamma).to(device)

    proj = PhaseConditionedProjector(
        f_net, gamma, V_lock, omega_0,
        obs_centers=centers_t, obs_radii=radii_t,
        alpha=args.alpha, alpha_cbf=args.alpha_cbf,
        n_iter=args.cbf_n_iter, h_cap=args.h_cap).to(device)

    params = (list(f_net.parameters()) + list(gamma.parameters())
              + list(V_warp.parameters()))
    opt = torch.optim.Adam(params, lr=args.lr)

    # --- 3. Output naming + dirs -----------------------------------------
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = (f'{args.shape}_K{args.K}_h{args.hidden_dim}'
              f'_omega{omega_0:.3f}_e{args.n_epochs}_lr{args.lr}'
              f'_a{args.alpha}_lp{args.lambda_proj}_lg{args.lambda_gamma}')
    if has_obs:
        prefix += f'_no{centers_t.shape[0]}_acbf{args.alpha_cbf}'
        if args.lambda_cbf_proj > 0:
            prefix += f'_lph{args.lambda_cbf_proj}'

    # --- 4. Training loop -------------------------------------------------
    history = dict(epoch=[], L_task=[], L_gamma=[], L_proj_V=[], L_proj_H=[],
                   L_tan=[], L_total=[])
    best_L = float('inf'); best_ep = -1
    plateau_count = 0  # for early stopping
    last_best = float('inf')

    # off-cycle sample box
    x_min = x[:, 0].min().item(); x_max = x[:, 0].max().item()
    y_min = x[:, 1].min().item(); y_max = x[:, 1].max().item()
    margin = 0.5 * max(x_max - x_min, y_max - y_min)
    box = torch.tensor([[x_min - margin, y_min - margin],
                        [x_max + margin, y_max + margin]], device=device)

    for epoch in range(args.n_epochs):
        opt.zero_grad()

        # Task — projected forward
        x_g = x.detach().requires_grad_(True)
        phi_g = phi.detach().requires_grad_(True)
        f_proj = proj(x_g, phi_g)
        L_task = ((f_proj - xdot) ** 2).mean()

        # Limit cycle fit
        L_gamma = ((gamma(phi) - x) ** 2).mean()

        # CLF penalty (phase-aware)
        L_pV = torch.tensor(0.0, device=device)
        if args.lambda_proj > 0:
            L_pV = correction_loss_clf_phase(
                f_net, V_lock, x, phi, omega_0, args.alpha,
                mask_active=args.mask_active)

        # CBF penalty (only on demo points if obstacles active)
        L_pH = torch.tensor(0.0, device=device)
        if has_obs and args.lambda_cbf_proj > 0:
            L_pH = correction_loss_cbf(
                f_net, x, phi, centers_t, radii_t,
                args.alpha_cbf, h_cap=args.h_cap,
                h_min=args.cbf_penalty_h_min,
                mask_active=args.mask_active)

        # Off-cycle supervision: target f* = omega_0*gamma'(phi) - beta*(x-gamma(phi))
        # Critically, phi_off is sampled independently (NOT phi_nearest(x)) so the
        # target matches what the CLF projection enforces at the same input (x, phi).
        L_tan = torch.tensor(0.0, device=device)
        if args.lambda_tangent_copy > 0:
            n_off = args.n_off_demo
            x_off = (torch.rand(n_off, D, device=device)
                     * (box[1] - box[0]) + box[0])
            phi_off = torch.rand(n_off, device=device) * (2 * np.pi)
            beta = args.tangent_beta if args.tangent_beta > 0 else args.alpha
            L_tan = tangent_copy_loss(f_net, gamma, x_off, phi_off,
                                      omega_0, beta=beta)

        loss = (L_task
                + args.lambda_gamma * L_gamma
                + args.lambda_proj  * L_pV
                + args.lambda_cbf_proj * L_pH
                + args.lambda_tangent_copy * L_tan)
        loss.backward()
        opt.step()

        history['epoch'].append(epoch)
        history['L_task'].append(L_task.item())
        history['L_gamma'].append(L_gamma.item())
        history['L_proj_V'].append(L_pV.item())
        history['L_proj_H'].append(L_pH.item())
        history['L_tan'].append(L_tan.item())
        history['L_total'].append(loss.item())

        if loss.item() < best_L:
            best_L = loss.item(); best_ep = epoch
            torch.save({'f_net': f_net.state_dict(),
                        'gamma': gamma.state_dict(),
                        'V_warp': V_warp.state_dict(),
                        'omega_0': omega_0,
                        'args': vars(args)},
                       save_dir / f'{prefix}.pt')

        if epoch % 100 == 0:
            extra = (f' L_tan={L_tan.item():.5f}'
                     if args.lambda_tangent_copy > 0 else '')
            print(f'ep {epoch:5d}  L_task={L_task.item():.6f} '
                  f'L_gamma={L_gamma.item():.6f} '
                  f'L_pV={L_pV.item():.4f} L_pH={L_pH.item():.4f}{extra}')

        # Early stopping: best_L hasn't improved by `tol` over `patience` checks
        if args.early_stop and (epoch + 1) % args.early_stop_check == 0:
            improvement = (last_best - best_L) / max(abs(last_best), 1e-8)
            if improvement < args.early_stop_tol:
                plateau_count += 1
                if plateau_count >= args.early_stop_patience:
                    print(f'  [early stop] no improvement > {args.early_stop_tol} '
                          f'for {args.early_stop_patience} '
                          f'x {args.early_stop_check} epochs. Best at ep {best_ep}.')
                    break
            else:
                plateau_count = 0
            last_best = best_L

    print(f'best L_total = {best_L:.6f} @ ep {best_ep}')

    # --- 5. Plots --------------------------------------------------------
    plot_history(history, results_dir / f'{prefix}_curves.png', label)
    plot_field(f_net, gamma, V_lock, omega_0, x_np, phi_np,
               centers_t, radii_t,
               results_dir / f'{prefix}_field.png',
               args.alpha, args.alpha_cbf, args.cbf_n_iter, args.h_cap, label,
               proj=proj)

    # save report
    rep = dict(prefix=prefix, best_L=best_L, best_ep=best_ep,
               omega_0=omega_0, label=label, args=vars(args))
    with open(results_dir / f'{prefix}_report.json', 'w') as fh:
        json.dump(rep, fh, indent=2, default=float)
    print(f'  saved: {save_dir / (prefix + ".pt")}')
    print(f'  saved: {results_dir / (prefix + "_curves.png")}')
    print(f'  saved: {results_dir / (prefix + "_field.png")}')


# ===========================================================================
# Plots
# ===========================================================================
def plot_history(h, save_path, label):
    ep = np.array(h['epoch'])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].semilogy(ep, np.array(h['L_task']) + 1e-12, label='L_task')
    ax[0].semilogy(ep, np.array(h['L_gamma']) + 1e-12, label='L_gamma')
    if any(h['L_proj_V']):
        ax[0].semilogy(ep, np.array(h['L_proj_V']) + 1e-12, label='L_proj_V')
    if any(h['L_proj_H']):
        ax[0].semilogy(ep, np.array(h['L_proj_H']) + 1e-12, label='L_proj_H')
    if 'L_tan' in h and any(h['L_tan']):
        ax[0].semilogy(ep, np.array(h['L_tan']) + 1e-12, label='L_tan')
    ax[0].semilogy(ep, h['L_total'], '--', label='L_total', lw=1)
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss (log)')
    ax[0].grid(True, alpha=0.3); ax[0].legend(fontsize=9)
    ax[0].set_title(f'Periodic NODE training — {label}', fontweight='bold')

    ax[1].plot(ep, h['L_task'], lw=1.5)
    ax[1].set_xlabel('epoch'); ax[1].set_ylabel('L_task')
    ax[1].grid(True, alpha=0.3); ax[1].set_title('Task MSE')

    fig.tight_layout()
    fig.savefig(save_path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def plot_field(f_net, gamma, V_lock, omega_0, x_np, phi_np,
               centers_t, radii_t, save_path,
               alpha, alpha_cbf, n_iter, h_cap, label, proj=None):
    """Quiver of projected vector field at a representative phase grid."""
    device = next(f_net.parameters()).device
    margin = 0.2 * (x_np.max(axis=0) - x_np.min(axis=0) + 1e-6)
    xs = np.linspace(x_np[:, 0].min() - margin[0],
                     x_np[:, 0].max() + margin[0], 30)
    ys = np.linspace(x_np[:, 1].min() - margin[1],
                     x_np[:, 1].max() + margin[1], 30)
    XX, YY = np.meshgrid(xs, ys)
    grid = np.stack([XX.ravel(), YY.ravel()], axis=1)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharex=True, sharey=True)
    phases_to_plot = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
    for ax, p0 in zip(axes, phases_to_plot):
        x_t = torch.tensor(grid, dtype=torch.float32, device=device,
                           requires_grad=True)
        phi_t = torch.full((grid.shape[0],), float(p0), device=device,
                           dtype=torch.float32, requires_grad=True)
        if proj is not None:
            f = proj(x_t, phi_t).detach().cpu().numpy()
        else:
            f = f_net(x_t, phi_t).detach().cpu().numpy()
        mag = np.linalg.norm(f, axis=1) + 1e-12
        ax.quiver(grid[:, 0], grid[:, 1],
                  f[:, 0] / mag, f[:, 1] / mag, mag,
                  cmap='viridis', scale=25, width=0.003, alpha=0.85)
        # gamma curve
        with torch.no_grad():
            phi_grid = torch.linspace(0, 2 * np.pi, 200, device=device)
            g_curve = gamma(phi_grid).cpu().numpy()
            g_at_p0 = gamma(torch.tensor([p0], device=device)).cpu().numpy()
        ax.plot(g_curve[:, 0], g_curve[:, 1], 'r-', lw=2, alpha=0.6,
                label='γ(ϕ)')
        ax.plot(g_at_p0[0, 0], g_at_p0[0, 1], 'r*', ms=15, mec='black',
                label=f'γ(ϕ={p0:.2f})')
        # demo
        ax.plot(x_np[:, 0], x_np[:, 1], 'k.', ms=2, alpha=0.2)
        # obstacles
        if centers_t is not None:
            for c, r in zip(centers_t.cpu().numpy(), radii_t.cpu().numpy()):
                if abs(r[0] - r[1]) < 1e-6:
                    p = patches.Circle(c, r[0], fc='red', ec='darkred',
                                       lw=1.5, alpha=0.25)
                else:
                    p = patches.Ellipse(c, 2*r[0], 2*r[1], fc='red',
                                        ec='darkred', lw=1.5, alpha=0.25)
                ax.add_patch(p)
        ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
        ax.set_title(f'ϕ = {p0:.2f}', fontweight='bold')
        if ax is axes[0]:
            ax.legend(fontsize=8, loc='best')

    fig.suptitle(f'Phase-conditioned projected field — {label}',
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(save_path, dpi=140, bbox_inches='tight')
    plt.close(fig)


# ===========================================================================
def main():
    p = argparse.ArgumentParser(description='Train phase-conditioned NeuralODE.')
    # data
    p.add_argument('--shape', type=str, default='circle',
                   choices=list(FACTORY.keys()))
    p.add_argument('--n-per-cycle', type=int, default=200)
    p.add_argument('--n-cycles',    type=int, default=3)
    p.add_argument('--x-noise',     type=float, default=0.02)
    p.add_argument('--v-noise',     type=float, default=0.0)
    p.add_argument('--seed',        type=int, default=0)
    p.add_argument('--omega',       type=float, default=1.0,
                   help='Phase rate omega_0 (rad / time-unit).')
    p.add_argument('--radius', type=float, default=1.0)
    p.add_argument('--a', type=float, default=1.0)
    p.add_argument('--b', type=float, default=0.5)
    # network
    p.add_argument('--K',          type=int, default=8,
                   help='Order of Fourier limit cycle.')
    p.add_argument('--hidden-dim', type=int, default=128)
    # training
    p.add_argument('--n-epochs', type=int, default=8000)
    p.add_argument('--lr',       type=float, default=1e-3)
    # CLF/CBF
    p.add_argument('--alpha',          type=float, default=0.05)
    p.add_argument('--alpha-cbf',      type=float, default=1.0)
    p.add_argument('--cbf-n-iter',     type=int,   default=2)
    p.add_argument('--h-cap',          type=float, default=float('inf'))
    p.add_argument('--lambda-gamma',   type=float, default=1.0)
    p.add_argument('--lambda-proj',    type=float, default=0.5)
    p.add_argument('--lambda-cbf-proj',type=float, default=0.0)
    p.add_argument('--mask-active',    action='store_true')
    p.add_argument('--cbf-penalty-h-min', type=float, default=-0.2)
    # Tangent-copy: off-cycle direction supervision
    p.add_argument('--lambda-tangent-copy', type=float, default=0.0,
                   help='Weight of off-cycle supervision loss. >0 forces f_theta '
                        '(x, phi) to match the analytic phase-locked closed-form '
                        'field omega_0*gamma_prime(phi) - beta*(x-gamma(phi)). '
                        'Try 0.5–2.0.')
    p.add_argument('--n-off-demo',     type=int, default=512)
    p.add_argument('--tangent-beta',   type=float, default=0.0,
                   help='Radial-pull rate beta in the off-cycle target. '
                        '0 = use alpha; otherwise set explicitly. Typical range '
                        '0.5*alpha to 2.0*alpha.')
    # Early stopping
    p.add_argument('--early-stop',          action='store_true')
    p.add_argument('--early-stop-tol',      type=float, default=1e-3,
                   help='Relative improvement threshold below which we count a '
                        'plateau (default 0.1%%).')
    p.add_argument('--early-stop-check',    type=int, default=200,
                   help='Check for plateau every N epochs.')
    p.add_argument('--early-stop-patience', type=int, default=5,
                   help='Stop after this many consecutive plateau checks.')
    # obstacles
    p.add_argument('--obs-centers', type=float, nargs='+', default=None,
                   help='Flat list, e.g. --obs-centers 0.5 0.0 -0.3 0.4')
    p.add_argument('--obs-radii',   type=float, nargs='+', default=[0.15],
                   help='Per-obstacle radius (broadcast over axes).')
    p.add_argument('--no-obstacles', action='store_true',
                   help='Force zero obstacles.')
    # io
    p.add_argument('--save-dir',    type=str, default=str(HERE / 'checkpoint'))
    p.add_argument('--results-dir', type=str, default=str(HERE / 'results'))
    args = p.parse_args()

    if args.no_obstacles:
        args.obs_centers = None
    train(args)


if __name__ == '__main__':
    main()
