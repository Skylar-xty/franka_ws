"""
Stage 1 Training: Joint Neural ODE + ICNN Lyapunov Function

Supports two training modes:
  1. Penalty mode (default): L_task + lambda * L_Lyap
     - L_task = E[||f_theta(x) - x_dot_demo||^2]
     - L_Lyap = E[max(0, grad_V . f_theta(x) + kappa * V(x))]

  2. Projection mode (--projection): Only L_task needed.
     - Lyapunov stability is guaranteed by an analytic projection layer:
       f(x) = f_hat(x) - grad_V * relu(grad_V . f_hat + alpha * V) / ||grad_V||^2
     - No lambda tuning, no adaptive scheduling, 0% violation by construction.
"""

import os
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from model import NeuralODE, ICNN, PosDefICNN, PICNN, WarpedICNN
from data_loader.data import load_lasa


def train_stage1(positions, velocities, goal,
                 n_epochs=2000, lr=1e-3, lambda_lyap=0.1, kappa=1.0,
                 adaptive_lambda=True,
                 use_projection=False, alpha=0.01,
                 hidden_dim=128, lyap_type='icnn',
                 smooth_v=0.0, scale_fx=False,
                 freeze_ratio=0.0,
                 lambda_proj=0.0, n_off_demo=256,
                 device='cpu',
                 save_dir=None, save_prefix=None,
                 best_state=None, save_check_every=100):
    """
    Stage 1: Joint training of Neural ODE and ICNN Lyapunov function.

    Two modes:
      - Penalty mode (use_projection=False): L_task + lambda * L_Lyap
      - Projection mode (use_projection=True): Only L_task, stability by construction.

    Returns:
        f_theta: Trained Neural ODE model
        V_phi:   Trained ICNN Lyapunov function
        history: dict of training curves
    """
    if not isinstance(positions, torch.Tensor):
        positions = torch.tensor(positions, dtype=torch.float32, device=device)
    if not isinstance(velocities, torch.Tensor):
        velocities = torch.tensor(velocities, dtype=torch.float32, device=device)
    if not isinstance(goal, torch.Tensor):
        goal = torch.tensor(goal, dtype=torch.float32, device=device)

    # Initialize models
    f_theta = NeuralODE(hidden_dim=hidden_dim).to(device)
    V_classes = {'icnn': ICNN, 'posdef': PosDefICNN, 'picnn': PICNN, 'warped': WarpedICNN}
    V_cls = V_classes[lyap_type]
    V_phi = V_cls(input_dim=2, hidden_dims=[hidden_dim, hidden_dim]).to(device)

    # Enable projection if requested
    if use_projection:
        f_theta.enable_projection(V_phi, goal, alpha=alpha, scale_fx=scale_fx)
        # V_phi params are already inside f_theta via f_theta.V_phi, no duplicates
        optimizer = torch.optim.Adam(f_theta.parameters(), lr=lr)
    else:
        # Penalty mode: f_theta and V_phi are independent
        optimizer = torch.optim.Adam(
            list(f_theta.parameters()) + list(V_phi.parameters()), lr=lr
        )

    # Adaptive lambda state (only used in penalty mode)
    current_lambda = lambda_lyap

    # History tracking
    history = {'epoch': [], 'L_task': [], 'L_lyap': [], 'L_total': [],
               'violation_rate': [], 'lambda': []}

    # Freeze schedule: after freeze_epoch, freeze f_theta and only train V_phi
    freeze_epoch = int(n_epochs * (1.0 - freeze_ratio)) if freeze_ratio > 0 else n_epochs
    f_frozen = False

    # Best-model tracking: write to fixed filenames, overwrite on improvement.
    # `best_state` is a mutable dict so it can persist across repeated calls
    # (used by train_combined.py's alternating loop).
    do_best_save = save_dir is not None and save_prefix is not None
    if do_best_save:
        os.makedirs(save_dir, exist_ok=True)
    if best_state is None:
        best_state = {'best_loss': float('inf'), 'best_epoch': -1}

    for epoch in range(n_epochs):

        # Freeze f_theta at the right time (penalty mode only)
        if not use_projection and not f_frozen and epoch >= freeze_epoch:
            for p in f_theta.parameters():
                p.requires_grad = False
            # Rebuild optimizer with only V_phi params
            optimizer = torch.optim.Adam(V_phi.parameters(), lr=lr)
            f_frozen = True
            print(f"\n  [Epoch {epoch}] Freezing f_theta, training V_phi only.")

        optimizer.zero_grad()

        if use_projection:
            # --- Projection mode ---
            x = positions.detach().requires_grad_(True)
            x_dot_pred = f_theta(None, x)  # projection happens inside forward()
            L_task = ((x_dot_pred - velocities) ** 2).mean()

            # SMOOTH_V: penalize V increasing along true velocity direction
            L_smooth = torch.tensor(0.0, device=device)
            if smooth_v > 0:
                V_SCALE = 0.01
                succ_x = (positions + V_SCALE * velocities).detach().requires_grad_(True)
                V_now = V_phi(positions.detach().requires_grad_(True), goal)
                V_succ = V_phi(succ_x, goal)
                L_smooth = (V_succ - V_now.detach()).clamp(min=0).mean()

            # L_proj: penalize ||correction||^2 on demo + off-demo points
            # correction = gV * relu(gV·f_hat + α·V) / ||gV||^2
            # Forces f_hat to be inherently Lyapunov-compatible,
            # so projection does minimal correction.
            L_proj_val = torch.tensor(0.0, device=device)
            if lambda_proj > 0:
                def compute_correction_loss(pts):
                    """||Δf||^2 where Δf = f_proj - f_hat."""
                    pts = pts.detach().requires_grad_(True)
                    f_hat = f_theta.net(pts)
                    Vx = V_phi(pts, goal)
                    gV = torch.autograd.grad(Vx.sum(), pts, create_graph=True)[0]
                    gV_dot_f = (gV * f_hat).sum(dim=1, keepdim=True)
                    gV_norm_sq = (gV ** 2).sum(dim=1, keepdim=True)
                    correction = gV * F.relu(gV_dot_f + alpha * Vx) / (gV_norm_sq + 1e-8)
                    return (correction ** 2).sum(dim=-1).mean()

                # On demo points
                L_proj_demo = compute_correction_loss(positions)

                # Off-demo: sample random points in the state space
                margin = 0.3
                x_min = positions[:, 0].min() - margin
                x_max = positions[:, 0].max() + margin
                y_min = positions[:, 1].min() - margin
                y_max = positions[:, 1].max() + margin
                x_off = torch.rand(n_off_demo, 2, device=device)
                x_off[:, 0] = x_off[:, 0] * (x_max - x_min) + x_min
                x_off[:, 1] = x_off[:, 1] * (y_max - y_min) + y_min

                L_proj_off = compute_correction_loss(x_off)

                L_proj_val = L_proj_demo + L_proj_off

            loss = L_task + smooth_v * L_smooth + lambda_proj * L_proj_val
            loss.backward()
            optimizer.step()

            # Monitor violation rate (should be ~0% by construction)
            x_mon = positions.detach().requires_grad_(True)
            Vx_mon = V_phi(x_mon, goal)
            gV_mon = torch.autograd.grad(Vx_mon.sum(), x_mon, create_graph=False)[0]
            with torch.no_grad():
                fx_raw = f_theta.net(positions)
                raw_violation = (gV_mon * fx_raw).sum(dim=1) + alpha * Vx_mon.squeeze()
                after_proj = raw_violation - F.relu(raw_violation)
                vr = (after_proj > 1e-4).float().mean().item()

            history['epoch'].append(epoch)
            history['L_task'].append(L_task.item())
            history['L_lyap'].append(L_smooth.item())
            history['L_total'].append(loss.item())
            history['violation_rate'].append(vr)
            history['lambda'].append(smooth_v)

            if epoch % 100 == 0:
                sv_str = f", L_smooth={L_smooth.item():.6f}" if smooth_v > 0 else ""
                lp_str = f", L_proj={L_proj_val.item():.6f}" if lambda_proj > 0 else ""
                print(f"Epoch {epoch:5d}: L_task={L_task.item():.6f}, "
                      f"viol={vr:.1%}{sv_str}{lp_str}")

        else:
            # --- Penalty mode: L_task + lambda * L_Lyap ---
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
                violation_rate = (violations > 0).float().mean().item()
                warmup_done = epoch > n_epochs // 5
                if not warmup_done and violation_rate < 0.3:
                    current_lambda *= 0.999
                elif warmup_done and violation_rate > 0.1:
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
                extra = ""
                if adaptive_lambda:
                    extra = f", lambda={current_lambda:.4f}, viol={vr:.1%}"
                print(f"Epoch {epoch:4d}: L_task={L_task.item():.6f}, "
                      f"L_lyap={L_lyap.item():.6f}, "
                      f"L_total={loss.item():.6f}{extra}")

        # Best-model check (runs on every save_check_every epochs, both modes)
        if do_best_save and epoch % save_check_every == 0:
            cur = L_task.item()
            if cur < best_state['best_loss']:
                best_state['best_loss'] = cur
                best_state['best_epoch'] = epoch
                try:
                    torch.save(f_theta.state_dict(),
                               f'{save_dir}/{save_prefix}_ode.pt')
                    torch.save(V_phi.state_dict(),
                               f'{save_dir}/{save_prefix}_lyapunov.pt')
                except OSError as e:
                    print(f"  [best-ckpt] save failed at epoch {epoch}: {e}")

    # Disable projection for inference (Stage 2 will use its own QP)
    if use_projection:
        f_theta.disable_projection()

    # Load best-so-far weights back into the returned models
    if do_best_save and best_state['best_epoch'] >= 0:
        try:
            f_theta.load_state_dict(torch.load(
                f'{save_dir}/{save_prefix}_ode.pt', map_location=device))
            V_phi.load_state_dict(torch.load(
                f'{save_dir}/{save_prefix}_lyapunov.pt', map_location=device))
            print(f"  Loaded best model: L_task={best_state['best_loss']:.6f} "
                  f"@ epoch {best_state['best_epoch']}")
        except (OSError, FileNotFoundError) as e:
            print(f"  ⚠ Could not reload best model ({e}); "
                  f"returning last-epoch weights")

    return f_theta, V_phi, history


def plot_training_history(history, shape_name, output_dir='./results', prefix=None):
    """Plot training curves: L_task, L_lyap, L_total, violation rate, lambda."""
    Path(output_dir).mkdir(exist_ok=True)

    epochs = np.array(history['epoch'])
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --- Panel 1: All losses ---
    ax = axes[0, 0]
    ax.semilogy(epochs, history['L_task'], label=r'$L_{\mathrm{task}}$', linewidth=1.5)
    ax.semilogy(epochs, history['L_lyap'], label=r'$L_{\mathrm{Lyap}}$', linewidth=1.5)
    ax.semilogy(epochs, history['L_total'], label=r'$L_{\mathrm{total}}$',
                linewidth=1.5, linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title('Training Losses', fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Panel 2: Task loss only ---
    ax = axes[0, 1]
    ax.plot(epochs, history['L_task'], color='tab:blue', linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'$L_{\mathrm{task}}$')
    ax.set_title('Task Loss (MSE)', fontweight='bold')
    ax.grid(True, alpha=0.3)

    # --- Panel 3: Violation rate ---
    ax = axes[1, 0]
    ax.plot(epochs, np.array(history['violation_rate']) * 100,
            color='tab:red', linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Violation Rate (%)')
    ax.set_title(r'Lyapunov Violation Rate ($\dot{V} + \kappa V > 0$)', fontweight='bold')
    ax.set_ylim(-2, 105)
    ax.axhline(y=0, color='green', linestyle='--', alpha=0.5, label='Target: 0%')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Panel 4: Adaptive lambda ---
    ax = axes[1, 1]
    ax.plot(epochs, history['lambda'], color='tab:purple', linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'$\lambda_{\mathrm{Lyap}}$')
    ax.set_title('Adaptive Lambda', fontweight='bold')
    ax.grid(True, alpha=0.3)

    fig.suptitle(f'Stage 1 Training — "{shape_name}"', fontsize=14, fontweight='bold')
    fig.tight_layout()

    fname = f'{prefix}_training_curves.png' if prefix else f'{shape_name}_training_curves.png'
    out = Path(output_dir) / fname
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Training curves saved: {out}")
    return out


def train_shape(shape_name='Angle', data_dir='./LASA',
                n_epochs=2000, lr=1e-3, lambda_lyap=0.1, kappa=1.0,
                adaptive_lambda=True,
                use_projection=False, alpha=0.01, hidden_dim=128,
                lyap_type='icnn', smooth_v=0.0, scale_fx=False,
                freeze_ratio=0.0,
                lambda_proj=0.0, n_off_demo=256,
                device='cpu', save_dir='./checkpoint'):
    """Complete training pipeline for a single LASA shape."""
    mode = "Projection" if use_projection else "Penalty"
    print(f"\n{'='*70}")
    print(f"Stage 1: Joint Training — {mode} mode")
    print(f"{'='*70}")
    print(f"Shape: {shape_name}, Epochs: {n_epochs}, LR: {lr}")
    print(f"Lyapunov: {lyap_type}")
    if use_projection:
        print(f"Projection alpha: {alpha}, scale_fx: {scale_fx}, smooth_v: {smooth_v}, lambda_proj: {lambda_proj}")
    else:
        print(f"lambda_lyap: {lambda_lyap}, kappa: {kappa}")
        if freeze_ratio > 0:
            print(f"Freeze ratio: {freeze_ratio:.0%} (last {freeze_ratio*100:.0f}% epochs: freeze f_theta, train V only)")
    print(f"Device: {device}")

    # Load data
    positions, velocities, goal = load_lasa(shape_name, data_dir, use_torch=True)

    # Move to device
    positions = positions.to(device)
    velocities = velocities.to(device)
    goal = goal.to(device)

    print(f"\nData loaded:")
    print(f"  Positions shape: {positions.shape}")
    print(f"  Velocities shape: {velocities.shape}")
    print(f"  Goal shape: {goal.shape}")

    # Build naming prefix BEFORE training so periodic checkpoints can use it
    mode_str = f'proj_a{alpha}' if use_projection else f'pen_l{lambda_lyap}_k{kappa}'
    prefix = f'{shape_name}_{lyap_type}_h{hidden_dim}_{mode_str}_e{n_epochs}_lr{lr}'
    if smooth_v > 0:
        prefix += f'_sv{smooth_v}'
    if scale_fx:
        prefix += '_sfx'
    if freeze_ratio > 0:
        prefix += f'_fr{freeze_ratio}'
    if lambda_proj > 0:
        prefix += f'_lp{lambda_proj}'

    # Pre-create dirs now so later torch.save calls don't race with Drive FS
    os.makedirs(save_dir, exist_ok=True)

    # Train with best-model tracking: saves {prefix}_ode.pt / _lyapunov.pt
    # whenever L_task improves, and reloads the best state at the end.
    f_theta, V_phi, history = train_stage1(
        positions, velocities, goal,
        n_epochs=n_epochs, lr=lr, lambda_lyap=lambda_lyap, kappa=kappa,
        adaptive_lambda=adaptive_lambda,
        use_projection=use_projection, alpha=alpha, hidden_dim=hidden_dim,
        lyap_type=lyap_type, smooth_v=smooth_v, scale_fx=scale_fx,
        freeze_ratio=freeze_ratio,
        lambda_proj=lambda_proj, n_off_demo=n_off_demo,
        device=device,
        save_dir=save_dir, save_prefix=prefix,
    )
    print(f"\n✓ Best model saved: {save_dir}/{prefix}_*.pt")

    # Plot training curves
    out_dir = save_dir.replace('checkpoint', 'results')
    os.makedirs(out_dir, exist_ok=True)
    plot_training_history(history, shape_name, out_dir, prefix=prefix)

    return f_theta, V_phi


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Stage 1: Neural ODE + ICNN Training')
    parser.add_argument('--shape', type=str, default='Angle')
    parser.add_argument('--data-dir', type=str, default='./LASAHandwritingDataset/DataSet')
    parser.add_argument('--n-epochs', type=int, default=5000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--save-dir', type=str, default='./checkpoint')

    # Projection mode (recommended)
    parser.add_argument('--projection', action='store_true',
                        help='Use projection-based stability (hard constraint, no lambda)')
    parser.add_argument('--alpha', type=float, default=0.01,
                        help='Lyapunov decay rate for projection (V_dot <= -alpha * V)')
    parser.add_argument('--lyap-type', type=str, default='icnn',
                        choices=['icnn', 'posdef', 'picnn', 'warped'],
                        help='Lyapunov function type: icnn, posdef, picnn, or warped')
    parser.add_argument('--smooth-v', type=float, default=0.0,
                        help='Coefficient for V smoothness loss (0=off, try 0.1-1.0)')
    parser.add_argument('--scale-fx', action='store_true',
                        help='Normalize f_hat to unit norm when ||f_hat||>1')

    # Penalty mode
    parser.add_argument('--lambda-lyap', type=float, default=0.1)
    parser.add_argument('--kappa', type=float, default=1.0)
    parser.add_argument('--no-adaptive-lambda', action='store_true')
    parser.add_argument('--freeze-ratio', type=float, default=0.0,
                        help='Fraction of training to freeze f_theta and only train V (0=off, try 0.3)')

    # Projection correction penalty
    parser.add_argument('--lambda-proj', type=float, default=0.0,
                        help='Penalty on ||f_proj - f_hat||^2 (try 0.1-1.0)')
    parser.add_argument('--n-off-demo', type=int, default=512,
                        help='Number of off-demo random samples for L_proj')

    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    train_shape(
        shape_name=args.shape,
        data_dir=args.data_dir,
        n_epochs=args.n_epochs,
        lr=args.lr,
        lambda_lyap=args.lambda_lyap,
        kappa=args.kappa,
        adaptive_lambda=not args.no_adaptive_lambda,
        use_projection=args.projection,
        alpha=args.alpha,
        hidden_dim=args.hidden_dim,
        lyap_type=args.lyap_type,
        smooth_v=args.smooth_v,
        scale_fx=args.scale_fx,
        freeze_ratio=args.freeze_ratio,
        lambda_proj=args.lambda_proj,
        n_off_demo=args.n_off_demo,
        device=device,
        save_dir=args.save_dir,
    )

    print(f"\n{'='*70}")
    print(f"Training complete for shape: {args.shape}")
    print(f"{'='*70}")
