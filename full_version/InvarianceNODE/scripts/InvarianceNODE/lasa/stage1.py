"""
Stage 1: Joint Neural ODE + ICNN Lyapunov training with CLF projection.

Mirrors lasa/v2/train_inline.py minus all obstacle / CBF handling — only
the DS-imitation half (CLF projection by construction) is kept here.

Mechanisms enforced through training:
  1.  Forward CLF projection (architecture-level):
        f_proj = π_CLF(f_hat) = f_hat − ∇V·ReLU(∇V·f_hat + α·V) / ‖∇V‖²
      The forward pass satisfies ∇V·f + α·V ≤ 0 by construction.
  2.  CLF correction penalty L_pV (loss-level):
        L_pV = ‖π_CLF(f_hat) - f_hat‖²  on demo + tube samples
      Soft pressure on the raw network so projection is near-identity.
  3.  k-NN velocity-copy penalty L_vc (Tier-3):
        L_vc = Σ_off w_i · ‖f_hat(x_i) - v_demo(x_nn(x_i))‖²
      with w_i = exp(-d²/σ²). Forces f_hat on the demo tube to align with
      nearby demo velocities (eliminates "shortcut" rollouts that bypass
      the demo geometry).

Total loss:
    L = L_task + smooth_v · L_smooth + λ_V · L_pV + λ_vc · L_vc

Off-demo sampling for L_pV / L_vc:
  - Vanilla: uniform over the demo bounding box (off_demo_tube_radius=∞).
  - Tube:    rejection sampling — keep only points within `tube_radius`
             of the demo set (avoids supervising V_φ on regions demos
             never visit, fixes Sshape watershed-routing failures).

Penalty-shaping knobs:
  - penalty_mask_active:  average L_pV only over points where the
                          projection actually fires (constraint violated).
  - penalty_warmup_epochs: linearly ramp λ_V from 0 → full so f_hat
                          fits demo first, then becomes projection-friendly.

Checkpoint naming (compatible with stage2_value*.py auto-glob):
    {shape}_{lyap}_h{hidden}_proj_a{alpha}_e{epochs}_lr{lr}
        [_sv{smooth_v}][_sfx][_lp{lambda_proj}]
        [_tube{tube_radius}][_vc{lambda_vel_copy}]
        [_mask][_wu{warmup_epochs}]_inline

Stage 2 (obstacle / CBF / safety filter) lives in stage2_value*.py and
reads the raw f_hat from the checkpoint produced here.
"""

import os
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import ICNN, PosDefICNN, PICNN, WarpedICNN, NeuralODE
from data_loader.data import load_lasa


# ===========================================================================
# Training
# ===========================================================================

def train_stage1_inline(positions, velocities, goal,
                        n_epochs=2000, lr=1e-3, alpha=0.01,
                        hidden_dim=128, lyap_type="warped",
                        smooth_v=0.0, scale_fx=False,
                        lambda_proj=0.0, n_off_demo=256, device="cpu",
                        save_dir=None, save_prefix=None,
                        best_state=None, save_check_every=100,
                        penalty_mask_active=False,
                        penalty_warmup_epochs=0,
                        off_demo_tube_radius=float("inf"),
                        lambda_vel_copy=0.0,
                        vel_copy_sigma=None):
    """Joint Stage-1 training: imitation + CLF projection by construction.

    No data modification: every (x_i, v_demo_i) pair participates in
    L_task as-is. The forward CLF projection is always on; L_pV and L_vc
    shape the raw f_hat so the projection becomes near-identity on the
    data manifold.
    """
    if not isinstance(positions, torch.Tensor):
        positions = torch.tensor(positions, dtype=torch.float32, device=device)
    if not isinstance(velocities, torch.Tensor):
        velocities = torch.tensor(velocities, dtype=torch.float32, device=device)
    if not isinstance(goal, torch.Tensor):
        goal = torch.tensor(goal, dtype=torch.float32, device=device)

    f_theta = NeuralODE(hidden_dim=hidden_dim).to(device)
    V_classes = {"icnn": ICNN, "posdef": PosDefICNN,
                 "picnn": PICNN, "warped": WarpedICNN}
    V_phi = V_classes[lyap_type](
        input_dim=2, hidden_dims=[hidden_dim, hidden_dim]).to(device)

    # CLF projection always on (this is what makes it Stage 1 v2).
    f_theta.enable_projection(V_phi, goal, alpha=alpha, scale_fx=scale_fx)
    print(f"  CLF projection enabled (alpha={alpha}, lyap={lyap_type})")

    optimizer = torch.optim.Adam(f_theta.parameters(), lr=lr)

    # Default σ for velocity-copy kernel: half the tube radius if finite,
    # else 0.3 (reasonable demo-neighbourhood scale in normalized space).
    if vel_copy_sigma is None:
        if off_demo_tube_radius == float("inf"):
            vel_copy_sigma = 0.3
        else:
            vel_copy_sigma = 0.5 * off_demo_tube_radius

    print(f"  Demo points used for L_task: {len(positions)} "
          f"(no filtering, no velocity remapping)")

    history = {"epoch": [], "L_task": [], "L_smooth": [], "L_proj": [],
               "L_vel_copy": [], "L_total": [],
               "clf_viol_rate": [], "clf_viol_mag": []}

    do_best_save = save_dir is not None and save_prefix is not None
    if do_best_save:
        os.makedirs(save_dir, exist_ok=True)
    if best_state is None:
        best_state = {"best_loss": float("inf"), "best_epoch": -1}

    for epoch in range(n_epochs):
        optimizer.zero_grad()

        # --- Task loss: projected output vs. UNMODIFIED demo velocity -------
        x = positions.detach().requires_grad_(True)
        x_dot_pred = f_theta(None, x)
        L_task = ((x_dot_pred - velocities) ** 2).mean()

        # --- Lyapunov smoothness (V should not increase along demo v) ------
        L_smooth = torch.tensor(0.0, device=device)
        if smooth_v > 0:
            V_SCALE = 0.01
            succ_x = (positions + V_SCALE * velocities).detach() \
                .requires_grad_(True)
            V_now = V_phi(positions.detach().requires_grad_(True), goal)
            V_succ = V_phi(succ_x, goal)
            L_smooth = (V_succ - V_now.detach()).clamp(min=0).mean()

        # --- Off-demo sampling (reused by L_proj^V and L_vel_copy) ---------
        x_off = None
        if (lambda_proj > 0) or (lambda_vel_copy > 0):
            margin = 0.3
            x_min = positions[:, 0].min() - margin
            x_max = positions[:, 0].max() + margin
            y_min = positions[:, 1].min() - margin
            y_max = positions[:, 1].max() + margin
            if off_demo_tube_radius == float("inf"):
                # Vanilla: uniform over demo bounding box.
                x_off = torch.rand(n_off_demo, 2, device=device)
                x_off[:, 0] = x_off[:, 0] * (x_max - x_min) + x_min
                x_off[:, 1] = x_off[:, 1] * (y_max - y_min) + y_min
            else:
                # Tube-around-demo via rejection sampling: oversample over
                # the box, keep only points within `tube_radius` of any
                # demo point. Restricts L_pV supervision to the
                # neighbourhood demos actually traverse.
                over_n = max(4 * n_off_demo, n_off_demo + 64)
                over = torch.rand(over_n, 2, device=device)
                over[:, 0] = over[:, 0] * (x_max - x_min) + x_min
                over[:, 1] = over[:, 1] * (y_max - y_min) + y_min
                d2 = ((over.unsqueeze(1) - positions.unsqueeze(0)) ** 2) \
                    .sum(dim=-1).min(dim=1).values
                keep = d2 < (off_demo_tube_radius ** 2)
                x_off = over[keep][:n_off_demo]
                if x_off.shape[0] < n_off_demo:
                    n_pad = n_off_demo - x_off.shape[0]
                    idx = torch.randint(0, len(positions), (n_pad,),
                                        device=device)
                    x_off = torch.cat([x_off, positions[idx]], dim=0)

        # --- CLF correction penalty (soft) ----------------------------------
        L_proj_val = torch.tensor(0.0, device=device)
        if lambda_proj > 0:
            def correction_loss_clf(pts):
                pts = pts.detach().requires_grad_(True)
                f_hat = f_theta.net(pts)
                Vx = V_phi(pts, goal)
                gV = torch.autograd.grad(Vx.sum(), pts, create_graph=True)[0]
                gV_dot_f = (gV * f_hat).sum(dim=1, keepdim=True)
                gV_norm_sq = (gV ** 2).sum(dim=1, keepdim=True)
                viol = F.relu(gV_dot_f + alpha * Vx)
                corr = gV * viol / (gV_norm_sq + 1e-8)
                sq = (corr ** 2).sum(dim=-1)
                if penalty_mask_active:
                    n_active = (viol.squeeze(-1) > 0).float() \
                        .sum().clamp(min=1.0)
                    return sq.sum() / n_active
                return sq.mean()

            L_proj_val = correction_loss_clf(positions) \
                + correction_loss_clf(x_off)

        # --- k-NN velocity-copy penalty (Tier-3: directional supervision) --
        # At each tube sample x, find the nearest demo point x_nn and its
        # velocity v_nn. Penalize raw f_hat(x) against v_nn, weighted by
        # exp(-d²/σ²) so contributions decay smoothly with distance.
        L_vel_copy_val = torch.tensor(0.0, device=device)
        if lambda_vel_copy > 0 and x_off is not None:
            d2_full = ((x_off.unsqueeze(1) - positions.unsqueeze(0)) ** 2) \
                .sum(dim=-1)
            nn_d2, nn_idx = d2_full.min(dim=1)
            v_nn = velocities[nn_idx]
            w = torch.exp(-nn_d2 / (vel_copy_sigma ** 2))
            f_hat_off = f_theta.net(x_off)
            sq_err = ((f_hat_off - v_nn) ** 2).sum(dim=-1)
            L_vel_copy_val = (w * sq_err).sum() / (w.sum() + 1e-8)

        # Warmup: linearly ramp λ_V from 0 → full over the first
        # `penalty_warmup_epochs`, then hold at 1.0. 0 disables warmup.
        if penalty_warmup_epochs > 0:
            warmup_t = min(1.0, (epoch + 1) / penalty_warmup_epochs)
        else:
            warmup_t = 1.0
        lambda_proj_eff = lambda_proj * warmup_t

        loss = (L_task + smooth_v * L_smooth
                + lambda_proj_eff * L_proj_val
                + lambda_vel_copy * L_vel_copy_val)
        loss.backward()
        optimizer.step()

        # --- Diagnostics: CLF violation on raw f_hat (pre-projection) ------
        VIOL_TOL = 1e-2
        x_mon = positions.detach().requires_grad_(True)
        Vx_mon = V_phi(x_mon, goal)
        gV_mon = torch.autograd.grad(Vx_mon.sum(), x_mon,
                                     create_graph=False)[0]
        with torch.no_grad():
            fx_raw = f_theta.net(positions)
            raw_viol = (gV_mon * fx_raw).sum(dim=1) + alpha * Vx_mon.squeeze()
            clf_vr = (raw_viol > VIOL_TOL).float().mean().item()
            clf_mag = raw_viol.clamp(min=0).mean().item()

        history["epoch"].append(epoch)
        history["L_task"].append(L_task.item())
        history["L_smooth"].append(L_smooth.item())
        history["L_proj"].append(L_proj_val.item())
        history["L_vel_copy"].append(L_vel_copy_val.item())
        history["L_total"].append(loss.item())
        history["clf_viol_rate"].append(clf_vr)
        history["clf_viol_mag"].append(clf_mag)

        if epoch % 100 == 0:
            extra = []
            if smooth_v > 0:
                extra.append(f"L_smth={L_smooth.item():.4f}")
            if lambda_proj > 0:
                extra.append(f"L_pV={L_proj_val.item():.4f}")
            if lambda_vel_copy > 0:
                extra.append(f"L_vc={L_vel_copy_val.item():.4f}")
            if penalty_warmup_epochs > 0 and epoch < penalty_warmup_epochs:
                extra.append(f"wu={warmup_t:.2f}")
            extra_s = (", " + ", ".join(extra)) if extra else ""
            print(f"Epoch {epoch:5d}: L_task={L_task.item():.6f}, "
                  f"clf_vr={clf_vr:.1%} (mag={clf_mag:.4f}){extra_s}")

        if do_best_save and epoch % save_check_every == 0:
            cur = L_task.item()
            if cur < best_state["best_loss"]:
                best_state["best_loss"] = cur
                best_state["best_epoch"] = epoch
                try:
                    torch.save(f_theta.state_dict(),
                               f"{save_dir}/{save_prefix}_ode.pt")
                    torch.save(V_phi.state_dict(),
                               f"{save_dir}/{save_prefix}_lyapunov.pt")
                except OSError as e:
                    print(f"  [best-ckpt] save failed at epoch {epoch}: {e}")

    f_theta.disable_projection()

    if do_best_save and best_state["best_epoch"] >= 0:
        try:
            f_theta.load_state_dict(torch.load(
                f"{save_dir}/{save_prefix}_ode.pt", map_location=device))
            V_phi.load_state_dict(torch.load(
                f"{save_dir}/{save_prefix}_lyapunov.pt", map_location=device))
            print(f"  Loaded best model: L_task={best_state['best_loss']:.6f}"
                  f" @ epoch {best_state['best_epoch']}")
        except (OSError, FileNotFoundError) as e:
            print(f"  [warn] Could not reload best model ({e})")

    return f_theta, V_phi, history


# ===========================================================================
# Plots
# ===========================================================================

def plot_training_history_inline(history, shape_name, output_dir, prefix=None):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    epochs = np.array(history["epoch"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. All losses (log)
    ax = axes[0, 0]
    ax.semilogy(epochs, np.array(history["L_task"]) + 1e-12,
                label=r"$L_{\mathrm{task}}$", lw=1.5)
    if any(history["L_smooth"]):
        ax.semilogy(epochs, np.array(history["L_smooth"]) + 1e-12,
                    label=r"$L_{\mathrm{smooth}}$", lw=1.2)
    if any(history["L_proj"]):
        ax.semilogy(epochs, np.array(history["L_proj"]) + 1e-12,
                    label=r"$L_{\mathrm{proj}}^V$", lw=1.2)
    if any(history["L_vel_copy"]):
        ax.semilogy(epochs, np.array(history["L_vel_copy"]) + 1e-12,
                    label=r"$L_{\mathrm{vc}}$", lw=1.2,
                    color="tab:purple")
    ax.semilogy(epochs, history["L_total"], "--",
                label=r"$L_{\mathrm{total}}$", lw=1)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (log)")
    ax.set_title("Training losses", fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # 2. Task loss (linear)
    ax = axes[0, 1]
    ax.plot(epochs, history["L_task"], color="tab:blue", lw=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"$L_{\mathrm{task}}$")
    ax.set_title("Task MSE", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # 3. CLF raw violation: rate (left) + magnitude (right twin axis)
    ax = axes[1, 0]
    ax.plot(epochs, np.array(history["clf_viol_rate"]) * 100,
            color="tab:orange", lw=1.5,
            label=r"rate (% of pts, tol=$10^{-2}$)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("rate (%)", color="tab:orange")
    ax.tick_params(axis="y", labelcolor="tab:orange")
    ax.set_ylim(-2, 105)
    ax.axhline(0, color="green", ls="--", alpha=0.5)
    ax2 = ax.twinx()
    ax2.semilogy(epochs, np.array(history["clf_viol_mag"]) + 1e-12,
                 color="tab:red", lw=1.5, label="mean magnitude")
    ax2.set_ylabel(r"mean $(\dot V + \alpha V)_+$ (log)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax.set_title("CLF raw-field violation (pre-projection)",
                 fontweight="bold")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines],
              fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)

    # 4. Velocity-copy loss linear (when enabled), else hide
    ax = axes[1, 1]
    if any(history["L_vel_copy"]):
        ax.plot(epochs, history["L_vel_copy"],
                color="tab:purple", lw=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"$L_{\mathrm{vc}}$")
        ax.set_title("Velocity-copy loss (linear)",
                     fontweight="bold")
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, r"$L_{\mathrm{vc}}$ disabled "
                          r"($\lambda_{\mathrm{vc}} = 0$)",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=12, color="grey")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f'Stage 1 INLINE (no obstacles) — "{shape_name}"',
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fname = (f"{prefix}_training_curves.png" if prefix
             else f"{shape_name}_inline_training_curves.png")
    out = Path(output_dir) / fname
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Training curves saved: {out}")


# ===========================================================================
# Pipeline
# ===========================================================================

def train_shape_inline(shape_name="Sshape", data_dir=None,
                       n_epochs=2000, lr=1e-3, alpha=0.01,
                       hidden_dim=128, lyap_type="warped",
                       smooth_v=0.0, scale_fx=False,
                       lambda_proj=0.0, n_off_demo=256,
                       save_dir="./checkpoint", results_dir="./results",
                       device="cpu",
                       penalty_mask_active=False,
                       penalty_warmup_epochs=0,
                       off_demo_tube_radius=float("inf"),
                       lambda_vel_copy=0.0,
                       vel_copy_sigma=None):

    print(f"\n{'=' * 70}")
    print(f"Stage 1 INLINE (no obstacles) — {shape_name}")
    print(f"{'=' * 70}")
    print(f"alpha={alpha}, lr={lr}, lyap={lyap_type}")
    print(f"penalty knobs: lp={lambda_proj}, mask_active={penalty_mask_active}, "
          f"warmup_epochs={penalty_warmup_epochs}, "
          f"tube={off_demo_tube_radius}, vc={lambda_vel_copy}")

    positions, velocities, goal = load_lasa(shape_name, data_dir,
                                            use_torch=True)
    positions = positions.to(device)
    velocities = velocities.to(device)
    goal = goal.to(device)
    print(f"\nData: positions {tuple(positions.shape)}, "
          f"velocities {tuple(velocities.shape)}")

    # Naming: keeps the v2/train_inline.py convention, with the '_inline'
    # marker so outputs do not collide with older train.py checkpoints.
    prefix = (f"{shape_name}_{lyap_type}_h{hidden_dim}_"
              f"proj_a{alpha}_e{n_epochs}_lr{lr}")
    if smooth_v > 0:
        prefix += f"_sv{smooth_v}"
    if scale_fx:
        prefix += "_sfx"
    if lambda_proj > 0:
        prefix += f"_lp{lambda_proj}"
    if off_demo_tube_radius != float("inf"):
        prefix += f"_tube{off_demo_tube_radius}"
    if lambda_vel_copy > 0:
        prefix += f"_vc{lambda_vel_copy}"
    if penalty_mask_active:
        prefix += "_mask"
    if penalty_warmup_epochs > 0:
        prefix += f"_wu{penalty_warmup_epochs}"
    prefix += "_inline"

    os.makedirs(save_dir, exist_ok=True)

    f_theta, V_phi, history = train_stage1_inline(
        positions, velocities, goal,
        n_epochs=n_epochs, lr=lr, alpha=alpha,
        hidden_dim=hidden_dim, lyap_type=lyap_type,
        smooth_v=smooth_v, scale_fx=scale_fx,
        lambda_proj=lambda_proj, n_off_demo=n_off_demo, device=device,
        save_dir=save_dir, save_prefix=prefix,
        penalty_mask_active=penalty_mask_active,
        penalty_warmup_epochs=penalty_warmup_epochs,
        off_demo_tube_radius=off_demo_tube_radius,
        lambda_vel_copy=lambda_vel_copy,
        vel_copy_sigma=vel_copy_sigma)
    print(f"\n[OK] Best model: {save_dir}/{prefix}_*.pt")

    Path(results_dir).mkdir(parents=True, exist_ok=True)
    plot_training_history_inline(history, shape_name, results_dir,
                                 prefix=prefix)

    return f_theta, V_phi


# ===========================================================================
# CLI
# ===========================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 1 INLINE training (CLF only, no obstacle handling)")
    parser.add_argument("--shape", type=str, default="Sshape")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--n-epochs", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--save-dir", type=str, default="./checkpoint")
    parser.add_argument("--results-dir", type=str, default="./results")

    parser.add_argument("--alpha", type=float, default=0.01,
                        help="CLF decay rate (V_dot ≤ -alpha · V)")
    parser.add_argument("--lyap-type", type=str, default="warped",
                        choices=["icnn", "posdef", "picnn", "warped"])
    parser.add_argument("--smooth-v", type=float, default=0.0)
    parser.add_argument("--scale-fx", action="store_true")
    parser.add_argument("--lambda-proj", type=float, default=0.5)
    parser.add_argument("--n-off-demo", type=int, default=512)

    # Penalty-shaping knobs (Tier 1 + Tier 2 from train_inline.py).
    parser.add_argument("--penalty-mask-active", action="store_true",
                        help="Average L_pV only over points where the "
                        "projection is active (constraint violated).")
    parser.add_argument("--penalty-warmup-epochs", type=int, default=0,
                        help="Linearly ramp λ_V from 0 to full over the "
                        "first N epochs (0 = no warmup).")

    # Tube-around-demo sampling for L_proj^V.
    parser.add_argument("--off-demo-tube-radius", type=float,
                        default=float("inf"),
                        help="Tube radius (in normalized space) around "
                        "demos for L_proj^V off-demo sampling. ∞ = uniform "
                        "over demo bounding box (vanilla). Finite (e.g. "
                        "0.5) restricts supervision to a tube around demos.")

    # Tier-3: k-NN velocity-copy supervision.
    parser.add_argument("--lambda-vel-copy", type=float, default=0.0,
                        help="Weight of the k-NN velocity-copy penalty "
                        "(0 = off). Try 0.1–1.0 to enforce demo-direction "
                        "alignment in the tube.")
    parser.add_argument("--vel-copy-sigma", type=float, default=None,
                        help="Gaussian kernel width σ for velocity-copy "
                        "weighting (default: tube_radius/2 if finite, "
                        "else 0.3).")

    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    train_shape_inline(
        shape_name=args.shape, data_dir=args.data_dir,
        n_epochs=args.n_epochs, lr=args.lr, alpha=args.alpha,
        hidden_dim=args.hidden_dim, lyap_type=args.lyap_type,
        smooth_v=args.smooth_v, scale_fx=args.scale_fx,
        lambda_proj=args.lambda_proj,
        n_off_demo=args.n_off_demo,
        save_dir=args.save_dir, results_dir=args.results_dir,
        device=device,
        penalty_mask_active=args.penalty_mask_active,
        penalty_warmup_epochs=args.penalty_warmup_epochs,
        off_demo_tube_radius=args.off_demo_tube_radius,
        lambda_vel_copy=args.lambda_vel_copy,
        vel_copy_sigma=args.vel_copy_sigma)

    print(f"\n{'=' * 70}")
    print("Stage 1 INLINE done.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
