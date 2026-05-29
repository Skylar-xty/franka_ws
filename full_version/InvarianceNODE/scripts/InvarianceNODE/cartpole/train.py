"""
Stage 1 Training for CartPole: Joint Neural ODE + ICNN Lyapunov Function.

Mirror of lasa/train.py adapted to 4D cartpole state [p, θ, ṗ, θ̇].

Supports:
  - Penalty mode:     L_task + λ·L_Lyap, where L_Lyap = ReLU(∇V·f + κV).mean()
  - Projection mode:  L_task only; projection layer guarantees V̇ ≤ -α·V.

Usage:
    python train.py --projection --lyap-type warped --n-epochs 3000
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model import NeuralODE, LYAP_CLASSES
from data import load_cartpole


def train_stage1(positions, velocities, goal,
                 state_dim=4,
                 n_epochs=3000, lr=1e-3, lambda_lyap=0.1, kappa=1.0,
                 adaptive_lambda=True,
                 use_projection=False, alpha=0.01,
                 hidden_dim=128, lyap_type='warped',
                 smooth_v=0.0, scale_fx=False,
                 lambda_proj=0.0, n_off_demo=512,
                 state_margin=0.3,
                 device='cpu'):
    """Train f_theta and V_phi jointly. Returns (f_theta, V_phi, history)."""
    if not isinstance(positions, torch.Tensor):
        positions = torch.tensor(positions, dtype=torch.float32, device=device)
    if not isinstance(velocities, torch.Tensor):
        velocities = torch.tensor(velocities, dtype=torch.float32, device=device)
    if not isinstance(goal, torch.Tensor):
        goal = torch.tensor(goal, dtype=torch.float32, device=device)

    f_theta = NeuralODE(state_dim=state_dim, hidden_dim=hidden_dim).to(device)
    V_cls = LYAP_CLASSES[lyap_type]
    V_phi = V_cls(input_dim=state_dim,
                  hidden_dims=[hidden_dim, hidden_dim]).to(device)

    if use_projection:
        f_theta.enable_projection(V_phi, goal, alpha=alpha, scale_fx=scale_fx)
        optimizer = torch.optim.Adam(f_theta.parameters(), lr=lr)
    else:
        optimizer = torch.optim.Adam(
            list(f_theta.parameters()) + list(V_phi.parameters()), lr=lr)

    current_lambda = lambda_lyap
    history = {'epoch': [], 'L_task': [], 'L_lyap': [], 'L_total': [],
               'violation_rate': [], 'lambda': []}

    # Off-demo sampling box (for L_proj): slight margin around observed states
    pos_min = positions.min(dim=0).values - state_margin
    pos_max = positions.max(dim=0).values + state_margin

    for epoch in range(n_epochs):
        optimizer.zero_grad()

        if use_projection:
            x = positions.detach().requires_grad_(True)
            x_dot_pred = f_theta(None, x)
            L_task = ((x_dot_pred - velocities) ** 2).mean()

            L_smooth = torch.tensor(0.0, device=device)
            if smooth_v > 0:
                V_SCALE = 0.01
                succ_x = (positions + V_SCALE * velocities).detach().requires_grad_(True)
                V_now = V_phi(positions.detach().requires_grad_(True), goal)
                V_succ = V_phi(succ_x, goal)
                L_smooth = (V_succ - V_now.detach()).clamp(min=0).mean()

            L_proj_val = torch.tensor(0.0, device=device)
            if lambda_proj > 0:
                def correction_sq(pts):
                    pts = pts.detach().requires_grad_(True)
                    f_hat = f_theta.net(pts)
                    Vx = V_phi(pts, goal)
                    gV = torch.autograd.grad(Vx.sum(), pts, create_graph=True)[0]
                    gV_dot_f = (gV * f_hat).sum(dim=1, keepdim=True)
                    gV_norm_sq = (gV ** 2).sum(dim=1, keepdim=True)
                    correction = gV * F.relu(gV_dot_f + alpha * Vx) / (gV_norm_sq + 1e-8)
                    return (correction ** 2).sum(dim=-1).mean()

                L_proj_demo = correction_sq(positions)
                x_off = pos_min + (pos_max - pos_min) * torch.rand(
                    n_off_demo, state_dim, device=device)
                L_proj_off = correction_sq(x_off)
                L_proj_val = L_proj_demo + L_proj_off

            loss = L_task + smooth_v * L_smooth + lambda_proj * L_proj_val
            loss.backward()
            optimizer.step()

            # Monitor pre-projection violation
            x_mon = positions.detach().requires_grad_(True)
            Vx_mon = V_phi(x_mon, goal)
            gV_mon = torch.autograd.grad(Vx_mon.sum(), x_mon, create_graph=False)[0]
            with torch.no_grad():
                fx_raw = f_theta.net(positions)
                raw_viol = (gV_mon * fx_raw).sum(dim=1) + alpha * Vx_mon.squeeze()
                after_proj = raw_viol - F.relu(raw_viol)
                vr = (after_proj > 1e-4).float().mean().item()

            history['epoch'].append(epoch)
            history['L_task'].append(L_task.item())
            history['L_lyap'].append(L_smooth.item())
            history['L_total'].append(loss.item())
            history['violation_rate'].append(vr)
            history['lambda'].append(smooth_v)

            if epoch % 100 == 0:
                extras = ""
                if smooth_v > 0:
                    extras += f", L_smooth={L_smooth.item():.6f}"
                if lambda_proj > 0:
                    extras += f", L_proj={L_proj_val.item():.6f}"
                print(f"Epoch {epoch:5d}: L_task={L_task.item():.6f}, "
                      f"viol={vr:.1%}{extras}")

        else:
            # Penalty mode
            x_dot_pred = f_theta(None, positions)
            L_task = ((x_dot_pred - velocities) ** 2).mean()

            x_lyap = positions.detach().requires_grad_(True)
            V = V_phi(x_lyap, goal)
            grad_V = torch.autograd.grad(V.sum(), x_lyap, create_graph=True)[0]
            x_dot = f_theta(None, x_lyap)
            V_dot = (grad_V * x_dot).sum(dim=-1, keepdim=True)

            violations = V_dot + kappa * V
            L_lyap = F.relu(violations).mean()

            if adaptive_lambda:
                vr_soft = (violations > 0).float().mean().item()
                warmup_done = epoch > n_epochs // 5
                if not warmup_done and vr_soft < 0.3:
                    current_lambda *= 0.999
                elif warmup_done and vr_soft > 0.1:
                    current_lambda *= 1.001
                current_lambda = max(0.01, min(current_lambda, 10.0))

            loss = L_task + current_lambda * L_lyap
            loss.backward()
            optimizer.step()

            vr = (violations.detach() > 0).float().mean().item()
            history['epoch'].append(epoch)
            history['L_task'].append(L_task.item())
            history['L_lyap'].append(L_lyap.item())
            history['L_total'].append(loss.item())
            history['violation_rate'].append(vr)
            history['lambda'].append(current_lambda)

            if epoch % 100 == 0:
                print(f"Epoch {epoch:5d}: L_task={L_task.item():.6f}, "
                      f"L_lyap={L_lyap.item():.6f}, "
                      f"λ={current_lambda:.4f}, viol={vr:.1%}")

    if use_projection:
        f_theta.disable_projection()

    return f_theta, V_phi, history


def plot_training_history(history, output_dir, prefix):
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    epochs = np.array(history['epoch'])
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.semilogy(epochs, history['L_task'], label=r'$L_{\mathrm{task}}$', lw=1.5)
    ax.semilogy(epochs, history['L_lyap'], label=r'$L_{\mathrm{Lyap}}$', lw=1.5)
    ax.semilogy(epochs, history['L_total'], label=r'$L_{\mathrm{total}}$',
                lw=1.5, ls='--')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss (log)')
    ax.set_title('Training Losses', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(epochs, history['L_task'], color='tab:blue', lw=1.5)
    ax.set_xlabel('Epoch'); ax.set_ylabel(r'$L_{\mathrm{task}}$')
    ax.set_title('Task Loss (MSE)', fontweight='bold')
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(epochs, np.array(history['violation_rate']) * 100,
            color='tab:red', lw=1.5)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Violation Rate (%)')
    ax.set_title(r'Lyapunov Violation ($\dot V + \kappa V > 0$)', fontweight='bold')
    ax.set_ylim(-2, 105)
    ax.axhline(y=0, color='green', ls='--', alpha=0.5, label='Target: 0%')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(epochs, history['lambda'], color='tab:purple', lw=1.5)
    ax.set_xlabel('Epoch'); ax.set_ylabel(r'$\lambda$')
    ax.set_title('Lambda / smooth_v', fontweight='bold')
    ax.grid(True, alpha=0.3)

    fig.suptitle(f'Stage 1 Training — CartPole ({prefix})',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    out = Path(output_dir) / f'{prefix}_training_curves.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Training curves saved: {out}")


def rollout_eval(f_theta, V_phi, goal, x0_norm, n_steps=500, dt=0.01, device='cpu'):
    """Integrate the learned ODE from x0 (normalized) with Euler; return traj, V."""
    f_theta.eval()
    traj = [x0_norm.copy()]
    Vs = []
    x = torch.tensor(x0_norm, dtype=torch.float32, device=device).unsqueeze(0)
    goal_t = goal.unsqueeze(0) if goal.dim() == 1 else goal
    for _ in range(n_steps):
        with torch.no_grad():
            x_dot = f_theta(None, x)
            V = V_phi(x, goal_t).item()
        x = x + x_dot * dt
        traj.append(x.squeeze(0).cpu().numpy().copy())
        Vs.append(V)
    return np.array(traj), np.array(Vs)


def plot_rollout(traj, Vs, goal_norm, norm_std, output_dir, prefix):
    """Plot 4D rollout: state time series + Lyapunov value."""
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    # Un-normalize back to physical units for readability
    traj_phys = traj * norm_std
    labels = [r'$p$ (m)', r'$\theta$ (rad)', r'$\dot p$ (m/s)', r'$\dot\theta$ (rad/s)']

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    t = np.arange(len(traj_phys))
    for i in range(4):
        ax = axes[i // 2, i % 2]
        ax.plot(t, traj_phys[:, i], lw=1.5, color=f'C{i}')
        ax.axhline(0, color='r', ls='--', alpha=0.5, label='goal')
        ax.set_xlabel('Step'); ax.set_ylabel(labels[i])
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[0, 2]
    ax.semilogy(np.arange(len(Vs)), Vs + 1e-12, color='tab:purple', lw=1.5)
    ax.set_xlabel('Step'); ax.set_ylabel(r'$V_\phi(x)$ (log)')
    ax.set_title('Lyapunov Value', fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')

    # Phase plot: p vs theta
    ax = axes[1, 2]
    ax.plot(traj_phys[:, 0], traj_phys[:, 1], lw=1.5)
    ax.plot(traj_phys[0, 0], traj_phys[0, 1], 'go', ms=8, label='start')
    ax.plot(0, 0, 'r*', ms=12, label='goal')
    ax.set_xlabel('p (m)'); ax.set_ylabel(r'$\theta$ (rad)')
    ax.set_title('Phase plot (p, θ)', fontweight='bold')
    ax.grid(True, alpha=0.3); ax.legend()

    fig.suptitle(f'Stage 1 rollout — CartPole ({prefix})',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    out = Path(output_dir) / f'{prefix}_rollout.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Rollout plot saved: {out}")


def train_cartpole(npz_path=None,
                   n_epochs=3000, lr=1e-3, lambda_lyap=0.1, kappa=1.0,
                   adaptive_lambda=True,
                   use_projection=False, alpha=0.01, hidden_dim=128,
                   lyap_type='warped', smooth_v=0.0, scale_fx=False,
                   lambda_proj=0.0, n_off_demo=512,
                   device='cpu',
                   save_dir='./checkpoint', results_dir='./results'):
    mode = "Projection" if use_projection else "Penalty"
    print(f"\n{'='*70}")
    print(f"Stage 1 — CartPole — {mode} mode, Lyap={lyap_type}, "
          f"hidden={hidden_dim}, device={device}")
    print(f"{'='*70}")

    d = load_cartpole(npz_path=npz_path, normalize=True, use_torch=True)
    positions = d['positions'].to(device)
    velocities = d['velocities'].to(device)
    goal = d['goal'].to(device)
    state_dim = d['state_dim']

    print(f"Data: {positions.shape[0]} samples, state_dim={state_dim}")
    print(f"Goal (normalized): {goal.cpu().numpy()}")
    print(f"Normalization std: {d['norm_std']}")
    print(f"  p_max={d['p_max']}, θ_max={d['theta_max']}, "
          f"u_max={d['u_max']}, dt={d['dt']}")

    f_theta, V_phi, history = train_stage1(
        positions, velocities, goal,
        state_dim=state_dim,
        n_epochs=n_epochs, lr=lr, lambda_lyap=lambda_lyap, kappa=kappa,
        adaptive_lambda=adaptive_lambda,
        use_projection=use_projection, alpha=alpha, hidden_dim=hidden_dim,
        lyap_type=lyap_type, smooth_v=smooth_v, scale_fx=scale_fx,
        lambda_proj=lambda_proj, n_off_demo=n_off_demo,
        device=device,
    )

    mode_str = f'proj_a{alpha}' if use_projection else f'pen_l{lambda_lyap}_k{kappa}'
    prefix = f'cartpole_{lyap_type}_h{hidden_dim}_{mode_str}_e{n_epochs}_lr{lr}'
    if smooth_v > 0:   prefix += f'_sv{smooth_v}'
    if lambda_proj > 0: prefix += f'_lp{lambda_proj}'

    Path(save_dir).mkdir(exist_ok=True, parents=True)
    torch.save(f_theta.state_dict(), f'{save_dir}/{prefix}_ode.pt')
    torch.save(V_phi.state_dict(),   f'{save_dir}/{prefix}_lyapunov.pt')
    # Save the normalization std so Stage 2 / rollout can recover physical units
    np.savez(f'{save_dir}/{prefix}_meta.npz',
             norm_std=d['norm_std'], goal=d['goal'].cpu().numpy(),
             p_max=d['p_max'], theta_max=d['theta_max'],
             u_max=d['u_max'], dt=d['dt'], state_dim=state_dim)
    print(f"\n✓ Checkpoint: {save_dir}/{prefix}_*.pt")

    plot_training_history(history, results_dir, prefix)

    # Quick rollout sanity check from a realistic initial condition
    x0_norm = np.array([0.3, 0.08, 0.0, 0.0]) / d['norm_std']
    traj, Vs = rollout_eval(f_theta, V_phi, goal, x0_norm,
                            n_steps=500, dt=float(d['dt']), device=device)
    plot_rollout(traj, Vs, d['goal'].cpu().numpy(), d['norm_std'],
                 results_dir, prefix)

    return f_theta, V_phi, prefix


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Stage 1: Neural ODE + ICNN training for CartPole')
    parser.add_argument('--npz-path', type=str, default=None,
                        help='Path to cartpole_data.npz (default: ./cartpole_data.npz)')
    parser.add_argument('--n-epochs', type=int, default=3000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--save-dir', type=str, default='./checkpoint')
    parser.add_argument('--results-dir', type=str, default='./results')

    # Projection mode
    parser.add_argument('--projection', action='store_true',
                        help='Use projection-based stability (recommended)')
    parser.add_argument('--alpha', type=float, default=0.01)
    parser.add_argument('--lyap-type', type=str, default='warped',
                        choices=list(LYAP_CLASSES.keys()))
    parser.add_argument('--smooth-v', type=float, default=0.0)
    parser.add_argument('--scale-fx', action='store_true')
    parser.add_argument('--lambda-proj', type=float, default=0.0,
                        help='Penalty on ||f_proj - f_hat||² (try 0.1-0.5)')
    parser.add_argument('--n-off-demo', type=int, default=512)

    # Penalty mode
    parser.add_argument('--lambda-lyap', type=float, default=0.1)
    parser.add_argument('--kappa', type=float, default=1.0)
    parser.add_argument('--no-adaptive-lambda', action='store_true')

    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    train_cartpole(
        npz_path=args.npz_path,
        n_epochs=args.n_epochs, lr=args.lr,
        lambda_lyap=args.lambda_lyap, kappa=args.kappa,
        adaptive_lambda=not args.no_adaptive_lambda,
        use_projection=args.projection, alpha=args.alpha,
        hidden_dim=args.hidden_dim, lyap_type=args.lyap_type,
        smooth_v=args.smooth_v, scale_fx=args.scale_fx,
        lambda_proj=args.lambda_proj, n_off_demo=args.n_off_demo,
        device=device, save_dir=args.save_dir, results_dir=args.results_dir,
    )
    print(f"\n{'='*70}\nTraining complete.\n{'='*70}")
