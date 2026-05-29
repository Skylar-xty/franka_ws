"""
Stage 1 v2 — INLINE-ONLY CBF training (no data modification).

Strict variant of train.py: CBF constraints are added to the network
*through training mechanisms only*. The demo data is NOT pre-modified in any
way:
  - No tangent / target-velocity projection (the v_target trick is removed)
  - No demo-filter that drops points inside obstacles
  - L_task always compares projected output against the original demo
    velocity v_demo, regardless of whether x_i is inside or outside any
    obstacle.

CBF enters the training loop through three orthogonal training-time
mechanisms:

  1.  Forward projection (architecture-level, hard mode only):
        f_proj = π_CBF(π_CLF(f̂))
      The forward pass is enforced to satisfy ∇h·f + α·h ≥ 0 by analytic
      projection. The network learns to produce f̂ such that f_proj ≈ v_demo
      under L_task.

  2.  CBF correction penalty L_pH (loss-level):
        L_pH = ||π_CBF(f̂) - f̂||²  on demo + near-obstacle samples
      Soft pressure on the raw network to be CBF-compatible, so the
      projection becomes a near-identity operation.

  3.  CLF correction penalty L_pV (loss-level, inherited from train.py).

Hard vs soft mode follows the same convention as train.py:
  --cbf-mode hard:  forward projection on  + L_pH penalty.
  --cbf-mode soft:  forward projection off + L_pH penalty only;
                    inference (rollout.py / validate.py) re-enables it.

Naming: outputs are tagged `_inline` to keep them separate from train.py
checkpoints.

Usage:
  python train_inline.py --shape Sshape --obs-fracs 0.33 0.66 --obs-radius 0.06 \
      --alpha-cbf 1.0 --cbf-mode hard --lambda-cbf-proj 0.1 --lambda-proj 0.5 \
      --lr 0.002 --n-epochs 16000 --smooth-v 0
"""

import os
import sys
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from model import ICNN, PosDefICNN, PICNN, WarpedICNN
from data_loader.data import load_lasa, load_lasa_raw
from stage2_train import place_obstacles, get_normalization_params

from model_safe import SafeNeuralODE


# ---------------------------------------------------------------------------
# Stage 1 inline training
# ---------------------------------------------------------------------------

def train_stage1_inline(positions, velocities, goal, obstacles,
                        n_epochs=2000, lr=1e-3,
                        alpha=0.01, alpha_cbf=1.0, cbf_n_iter=2,
                        hidden_dim=128, lyap_type='warped',
                        smooth_v=0.0, scale_fx=False,
                        lambda_proj=0.0, lambda_cbf_proj=0.0,
                        cbf_mode='hard',
                        n_off_demo=256, device='cpu',
                        save_dir=None, save_prefix=None,
                        best_state=None, save_check_every=100,
                        cbf_penalty_box_scale=1.2,
                        penalty_mask_active=False,
                        penalty_warmup_epochs=0,
                        cbf_penalty_h_min=-0.2,
                        h_cap=float('inf'),
                        off_demo_tube_radius=float('inf'),
                        lambda_vel_copy=0.0,
                        vel_copy_sigma=None):
    """Joint Stage-1 training where CBF is enforced ONLY through training
    mechanisms (forward projection + L_pH / L_pV penalties).

    Total loss (v_demo is the unmodified ground-truth velocity):
      L = ‖f_proj(x_i) - v_demo(x_i)‖²        # task
        + smooth_v · ReLU(V(x+εv) - V(x))      # Lyapunov smoothness
        + λ_V(t) · ‖Δf_CLF(f̂)‖²               # CLF correction penalty
        + λ_H(t) · ‖Δf_CBF(f̂)‖²               # CBF correction penalty

    Penalty-shaping knobs (Tier 1 + Tier 2 from method discussion):
      cbf_penalty_box_scale:  side-length of the box (in obstacle radii)
                              from which off-demo points are sampled for
                              L_pH. Old default 2.5 covers a region 5× the
                              obstacle, which makes the penalty distort
                              raw f_θ far from any obstacle. 1.2 keeps the
                              penalty pressure close to the boundary.
      penalty_mask_active:    If True, L_pV and L_pH are averaged only over
                              points where the projection is actually
                              active (constraint violated, ReLU > 0). Avoids
                              the loss being diluted by many zero-contribution
                              points and gives the optimizer a cleaner signal.
      penalty_warmup_epochs:  Linearly ramp λ_V and λ_H from 0 to their full
                              values over the first `penalty_warmup_epochs`
                              epochs. 0 disables warmup (full λ from epoch 0).
                              Helps f_θ first fit demo before being pushed
                              to also be projection-friendly.
    """
    if not isinstance(positions, torch.Tensor):
        positions = torch.tensor(positions, dtype=torch.float32, device=device)
    if not isinstance(velocities, torch.Tensor):
        velocities = torch.tensor(velocities, dtype=torch.float32, device=device)
    if not isinstance(goal, torch.Tensor):
        goal = torch.tensor(goal, dtype=torch.float32, device=device)

    # Obstacle tensors (used by forward projection + penalty)
    if obstacles:
        centers_np = np.stack([np.asarray(o['center']) for o in obstacles])
        radii_np   = np.stack([np.asarray(o['radius']) for o in obstacles])
        centers_t = torch.tensor(centers_np, dtype=torch.float32, device=device)
        radii_t   = torch.tensor(radii_np,   dtype=torch.float32, device=device)
    else:
        centers_t = torch.zeros(0, 2, device=device)
        radii_t   = torch.zeros(0, 2, device=device)

    f_theta = SafeNeuralODE(hidden_dim=hidden_dim).to(device)
    V_classes = {'icnn': ICNN, 'posdef': PosDefICNN,
                 'picnn': PICNN, 'warped': WarpedICNN}
    V_phi = V_classes[lyap_type](
        input_dim=2, hidden_dims=[hidden_dim, hidden_dim]).to(device)

    # CLF projection always on (this is what makes it Stage 1 v2).
    f_theta.enable_projection(V_phi, goal, alpha=alpha, scale_fx=scale_fx)

    if obstacles and cbf_mode == 'hard':
        f_theta.enable_cbf_projection(centers_t, radii_t,
                                      alpha_cbf=alpha_cbf, n_iter=cbf_n_iter,
                                      h_cap=h_cap)
        cap_str = (f", h_cap={h_cap}" if h_cap != float('inf')
                   else ", h_cap=inf (vanilla)")
        print(f"  CBF projection ENABLED in forward (hard mode): "
              f"{len(obstacles)} obs, alpha_cbf={alpha_cbf}, "
              f"n_iter={cbf_n_iter}{cap_str}")
    elif obstacles and cbf_mode == 'soft':
        print(f"  CBF projection DISABLED in forward (soft mode); "
              f"penalty-only via lambda_cbf_proj={lambda_cbf_proj}.")
    else:
        print("  No obstacles → no CBF projection.")

    optimizer = torch.optim.Adam(f_theta.parameters(), lr=lr)

    # NOTE: no demo filtering, no v_target projection.
    # All N demo (x_i, v_demo_i) pairs participate in L_task as-is — even
    # those inside an obstacle. The CBF projection (in hard mode) will
    # deflect f at those points, which produces a large L_task residual
    # there; this is exactly the "training-time conflict" the network has
    # to resolve through the f̂ + V_phi parameters.
    print(f"  Demo points used for L_task: {len(positions)} "
          f"(no filtering, no velocity remapping)")

    # Default σ for velocity-copy kernel: half the tube radius if finite,
    # else a fixed ~0.3 (a reasonable demo-neighbourhood scale in normalized
    # space).
    if vel_copy_sigma is None:
        if off_demo_tube_radius == float('inf'):
            vel_copy_sigma = 0.3
        else:
            vel_copy_sigma = 0.5 * off_demo_tube_radius

    history = {'epoch': [], 'L_task': [], 'L_smooth': [], 'L_proj': [],
               'L_cbf_proj': [], 'L_vel_copy': [], 'L_total': [],
               'clf_viol_rate': [], 'clf_viol_mag': [], 'cbf_viol_rate': []}

    do_best_save = save_dir is not None and save_prefix is not None
    if do_best_save:
        os.makedirs(save_dir, exist_ok=True)
    if best_state is None:
        best_state = {'best_loss': float('inf'), 'best_epoch': -1}

    for epoch in range(n_epochs):
        optimizer.zero_grad()

        # --- Task loss: projected output vs. UNMODIFIED demo velocity -------
        x = positions.detach().requires_grad_(True)
        x_dot_pred = f_theta(None, x)             # CLF (+ CBF if hard) projected
        L_task = ((x_dot_pred - velocities) ** 2).mean()

        # --- Lyapunov smoothness (V should not increase along true demo v) --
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
            if off_demo_tube_radius == float('inf'):
                # vanilla: uniform over the demo bounding box
                x_off = torch.rand(n_off_demo, 2, device=device)
                x_off[:, 0] = x_off[:, 0] * (x_max - x_min) + x_min
                x_off[:, 1] = x_off[:, 1] * (y_max - y_min) + y_min
            else:
                # tube-around-demo via rejection sampling: oversample uniform
                # over the box, keep only points within `tube_radius` of any
                # demo point. This restricts L_proj^V supervision to the
                # neighbourhood that demos actually traverse, so V_φ is not
                # shaped on the obstacle's "no-man's-land" side (the cause of
                # the Sshape watershed-routing failure).
                over_n = max(4 * n_off_demo, n_off_demo + 64)
                over = torch.rand(over_n, 2, device=device)
                over[:, 0] = over[:, 0] * (x_max - x_min) + x_min
                over[:, 1] = over[:, 1] * (y_max - y_min) + y_min
                # min squared distance from each oversample point to demos
                # over: (over_n, 2), positions: (N_demo, 2)
                d2 = ((over.unsqueeze(1) - positions.unsqueeze(0)) ** 2) \
                       .sum(dim=-1).min(dim=1).values            # (over_n,)
                keep = d2 < (off_demo_tube_radius ** 2)
                x_off = over[keep][:n_off_demo]
                # If rejection took too many out (rare for sane radii),
                # pad with random demo points so the penalty term has stable
                # batch size epoch-to-epoch.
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
                viol = F.relu(gV_dot_f + alpha * Vx)              # (n, 1)
                corr = gV * viol / (gV_norm_sq + 1e-8)
                sq = (corr ** 2).sum(dim=-1)                       # (n,)
                if penalty_mask_active:
                    n_active = (viol.squeeze(-1) > 0).float() \
                                                     .sum().clamp(min=1.0)
                    return sq.sum() / n_active
                return sq.mean()

            L_proj_val = correction_loss_clf(positions) \
                       + correction_loss_clf(x_off)

        # --- k-NN velocity-copy penalty (Tier-3: directional supervision) ---
        # At each tube sample x, find the nearest demo point x_nn and its
        # velocity v_nn. Penalize the raw network's output at x against v_nn,
        # weighted by a Gaussian kernel exp(-d² / σ²) so contributions decay
        # smoothly with distance. Supplements the CLF-feasibility-only
        # supervision of L_proj^V with an explicit *direction* signal,
        # forcing f̂(x) on the tube to align with nearby demo velocities and
        # eliminating "shortcut" rollouts that bypass the demo geometry.
        L_vel_copy_val = torch.tensor(0.0, device=device)
        if lambda_vel_copy > 0 and x_off is not None:
            # pairwise (n_off, N_demo) squared distances
            d2_full = ((x_off.unsqueeze(1) - positions.unsqueeze(0)) ** 2) \
                          .sum(dim=-1)                              # (n_off, N)
            nn_d2, nn_idx = d2_full.min(dim=1)                      # (n_off,), (n_off,)
            v_nn = velocities[nn_idx]                               # (n_off, 2)
            w = torch.exp(-nn_d2 / (vel_copy_sigma ** 2))           # (n_off,)
            f_hat_off = f_theta.net(x_off)                          # (n_off, 2)
            sq_err = ((f_hat_off - v_nn) ** 2).sum(dim=-1)          # (n_off,)
            # Weight-normalized mean: focuses contribution near demos.
            # +1e-8 avoids div-by-zero when all weights collapse (rare).
            L_vel_copy_val = (w * sq_err).sum() / (w.sum() + 1e-8)

        # --- CBF correction penalty (soft) ----------------------------------
        L_cbf_proj_val = torch.tensor(0.0, device=device)
        if lambda_cbf_proj > 0 and obstacles:
            def correction_loss_cbf(pts):
                pts = pts.detach()
                f_hat = f_theta.net(pts)
                diff = pts.unsqueeze(1) - centers_t.unsqueeze(0)
                r = radii_t.unsqueeze(0)
                h_raw = ((diff / r) ** 2).sum(dim=2) - 1.0
                gh = 2.0 * diff / (r ** 2)
                # Match the bounded barrier used by the forward projection:
                # past the cap, h̃ = h_cap and ∇h̃ = 0, so the penalty is
                # also identically zero outside {h ≤ h_cap}.
                if h_cap != float('inf'):
                    inside = (h_raw <= h_cap).float()              # (n,no)
                    h_vals = torch.minimum(
                        h_raw, torch.full_like(h_raw, h_cap))
                    gh = gh * inside.unsqueeze(-1)
                else:
                    h_vals = h_raw
                gh_norm_sq = (gh ** 2).sum(dim=2).clamp(min=1e-8)
                gh_dot_f = (gh * f_hat.unsqueeze(1)).sum(dim=2)
                viol = F.relu(-(gh_dot_f + alpha_cbf * h_vals))    # (n,no)
                corr_sq = (viol ** 2) / gh_norm_sq                  # (n,no)
                # Drop deep-interior contributions: ‖∇h‖² → 0 near the
                # obstacle centre (h ≈ -1) and corr² blows up to ~1/eps,
                # which dominates the mean even from a single outlier.
                # Penalty is meant to shape f̂ on the demo distribution
                # (outside / near-boundary), not deep interior, so drop
                # any (point, obs) pair with h_j < cbf_penalty_h_min.
                if cbf_penalty_h_min is not None:
                    keep = (h_vals > cbf_penalty_h_min).float()    # (n,no)
                    corr_sq = corr_sq * keep
                    viol_for_mask = viol * keep
                else:
                    viol_for_mask = viol
                per_pt = corr_sq.sum(dim=1)                          # (n,)
                if penalty_mask_active:
                    active_pt = (viol_for_mask.sum(dim=1) > 0).float()
                    n_active = active_pt.sum().clamp(min=1.0)
                    return per_pt.sum() / n_active
                return per_pt.mean()

            n_per = max(64, n_off_demo // max(len(obstacles), 1))
            samples = []
            for c, r in zip(centers_t, radii_t):
                box = cbf_penalty_box_scale * r
                pts = (torch.rand(n_per, 2, device=device) * 2 - 1) * box + c
                samples.append(pts)
            x_obs = torch.cat(samples, dim=0)
            L_cbf_proj_val = correction_loss_cbf(positions) \
                           + correction_loss_cbf(x_obs)

        # Warmup: linearly ramp penalties from 0 to full over the first
        # `penalty_warmup_epochs`, then hold at 1.0. 0 disables warmup.
        if penalty_warmup_epochs > 0:
            warmup_t = min(1.0, (epoch + 1) / penalty_warmup_epochs)
        else:
            warmup_t = 1.0
        lambda_proj_eff     = lambda_proj     * warmup_t
        lambda_cbf_proj_eff = lambda_cbf_proj * warmup_t

        loss = (L_task + smooth_v * L_smooth
                + lambda_proj_eff * L_proj_val
                + lambda_cbf_proj_eff * L_cbf_proj_val
                + lambda_vel_copy * L_vel_copy_val)
        loss.backward()
        optimizer.step()

        # --- Diagnostics ----------------------------------------------------
        VIOL_TOL = 1e-2
        x_mon = positions.detach().requires_grad_(True)
        Vx_mon = V_phi(x_mon, goal)
        gV_mon = torch.autograd.grad(Vx_mon.sum(), x_mon,
                                     create_graph=False)[0]
        with torch.no_grad():
            fx_raw = f_theta.net(positions)
            raw_viol = (gV_mon * fx_raw).sum(dim=1) + alpha * Vx_mon.squeeze()
            clf_vr  = (raw_viol > VIOL_TOL).float().mean().item()
            clf_mag = raw_viol.clamp(min=0).mean().item()
        cbf_vr = (f_theta.cbf_violation_rate(positions)
                  if obstacles else 0.0)

        history['epoch'].append(epoch)
        history['L_task'].append(L_task.item())
        history['L_smooth'].append(L_smooth.item())
        history['L_proj'].append(L_proj_val.item())
        history['L_cbf_proj'].append(L_cbf_proj_val.item())
        history['L_vel_copy'].append(L_vel_copy_val.item())
        history['L_total'].append(loss.item())
        history['clf_viol_rate'].append(clf_vr)
        history['clf_viol_mag'].append(clf_mag)
        history['cbf_viol_rate'].append(cbf_vr)

        if epoch % 100 == 0:
            extra = []
            if smooth_v > 0:        extra.append(f"L_smth={L_smooth.item():.4f}")
            if lambda_proj > 0:     extra.append(f"L_pV={L_proj_val.item():.4f}")
            if lambda_cbf_proj > 0: extra.append(f"L_pH={L_cbf_proj_val.item():.4f}")
            if lambda_vel_copy > 0: extra.append(f"L_vc={L_vel_copy_val.item():.4f}")
            if obstacles:           extra.append(f"cbf_vr={cbf_vr:.1%}")
            if penalty_warmup_epochs > 0 and epoch < penalty_warmup_epochs:
                extra.append(f"wu={warmup_t:.2f}")
            extra_s = (", " + ", ".join(extra)) if extra else ""
            print(f"Epoch {epoch:5d}: L_task={L_task.item():.6f}, "
                  f"clf_vr={clf_vr:.1%} (mag={clf_mag:.4f}){extra_s}")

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

    f_theta.disable_projection()
    f_theta.disable_cbf_projection()

    history['best_epoch'] = best_state['best_epoch']
    history['best_loss'] = best_state['best_loss']
    if do_best_save and best_state['best_epoch'] >= 0:
        try:
            f_theta.load_state_dict(torch.load(
                f'{save_dir}/{save_prefix}_ode.pt', map_location=device))
            V_phi.load_state_dict(torch.load(
                f'{save_dir}/{save_prefix}_lyapunov.pt', map_location=device))
            print(f"  Loaded best model: L_task={best_state['best_loss']:.6f}"
                  f" @ epoch {best_state['best_epoch']}")
        except (OSError, FileNotFoundError) as e:
            print(f"  [warn] Could not reload best model ({e})")

    return f_theta, V_phi, history


# ---------------------------------------------------------------------------
# Plots (kept self-contained — no cross-file imports)
# ---------------------------------------------------------------------------

def plot_training_history_inline(history, shape_name, output_dir, prefix=None):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    epochs = np.array(history['epoch'])
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. All losses (log)
    ax = axes[0, 0]
    ax.semilogy(epochs, np.array(history['L_task']) + 1e-12,
                label=r'$L_{\mathrm{task}}$', lw=1.5)
    if any(history['L_smooth']):
        ax.semilogy(epochs, np.array(history['L_smooth']) + 1e-12,
                    label=r'$L_{\mathrm{smooth}}$', lw=1.2)
    if any(history['L_proj']):
        ax.semilogy(epochs, np.array(history['L_proj']) + 1e-12,
                    label=r'$L_{\mathrm{proj}}^V$', lw=1.2)
    if any(history['L_cbf_proj']):
        ax.semilogy(epochs, np.array(history['L_cbf_proj']) + 1e-12,
                    label=r'$L_{\mathrm{proj}}^h$', lw=1.5,
                    color='tab:red')
    ax.semilogy(epochs, history['L_total'], '--',
                label=r'$L_{\mathrm{total}}$', lw=1)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss (log)')
    ax.set_title('Training losses', fontweight='bold')
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)

    # 2. Task loss linear
    ax = axes[0, 1]
    ax.plot(epochs, history['L_task'], color='tab:blue', lw=1.5)
    ax.set_xlabel('Epoch'); ax.set_ylabel(r'$L_{\mathrm{task}}$')
    ax.set_title('Task MSE', fontweight='bold')
    ax.grid(True, alpha=0.3)

    # 3. CLF raw violation: rate (left axis) + magnitude (right axis)
    ax = axes[1, 0]
    ax.plot(epochs, np.array(history['clf_viol_rate']) * 100,
            color='tab:orange', lw=1.5,
            label=r'rate (% of pts, tol=$10^{-2}$)')
    ax.set_xlabel('Epoch'); ax.set_ylabel('rate (%)', color='tab:orange')
    ax.tick_params(axis='y', labelcolor='tab:orange')
    ax.set_ylim(-2, 105)
    ax.axhline(0, color='green', ls='--', alpha=0.5)
    ax2 = ax.twinx()
    ax2.semilogy(epochs, np.array(history['clf_viol_mag']) + 1e-12,
                 color='tab:red', lw=1.5, label='mean magnitude')
    ax2.set_ylabel(r'mean $(\dot V + \alpha V)_+$ (log)', color='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:red')
    ax.set_title('CLF raw-field violation (pre-projection)', fontweight='bold')
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines],
              fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)

    # 4. CBF post-projection violation rate (sanity, ~0)
    ax = axes[1, 1]
    ax.plot(epochs, np.array(history['cbf_viol_rate']) * 100,
            color='tab:red', lw=1.5, label='CBF post-proj viol')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Post-projection viol (%)')
    ax.set_ylim(-2, 20)
    ax.axhline(0, color='green', ls='--', alpha=0.5,
               label='Target: 0% by construction')
    ax.set_title('CBF violation after projection (sanity)',
                 fontweight='bold')
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)

    fig.suptitle(f'Stage 1 v2 INLINE (no data mod) — "{shape_name}"',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    fname = (f'{prefix}_training_curves.png' if prefix
             else f'{shape_name}_inline_training_curves.png')
    out = Path(output_dir) / fname
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Training curves saved: {out}")


def plot_safety_field_inline(f_theta, V_phi, goal, obstacles, mean, std,
                             demos_pos_raw, shape_name, output_dir, prefix,
                             alpha_cbf=1.0, alpha=0.01, cbf_n_iter=2,
                             h_cap=float('inf')):
    """Vector field with CLF + CBF projection ON, in raw space."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    all_pos = np.vstack(demos_pos_raw)
    margin_x = 0.15 * (all_pos[:, 0].max() - all_pos[:, 0].min() + 1e-6)
    margin_y = 0.15 * (all_pos[:, 1].max() - all_pos[:, 1].min() + 1e-6)
    xs = np.linspace(all_pos[:, 0].min() - margin_x,
                     all_pos[:, 0].max() + margin_x, 30)
    ys = np.linspace(all_pos[:, 1].min() - margin_y,
                     all_pos[:, 1].max() + margin_y, 30)
    XX, YY = np.meshgrid(xs, ys)
    grid_raw = np.stack([XX.ravel(), YY.ravel()], axis=1)
    grid_norm = (grid_raw - mean) / std

    device = next(f_theta.parameters()).device
    f_theta.enable_projection(V_phi,
                              torch.tensor(goal, dtype=torch.float32,
                                           device=device),
                              alpha=alpha)
    if obstacles:
        centers = torch.tensor(np.stack([o['center'] for o in obstacles]),
                               dtype=torch.float32, device=device)
        radii   = torch.tensor(np.stack([o['radius'] for o in obstacles]),
                               dtype=torch.float32, device=device)
        f_theta.enable_cbf_projection(centers, radii,
                                      alpha_cbf=alpha_cbf, n_iter=cbf_n_iter,
                                      h_cap=h_cap)

    x_t = torch.tensor(grid_norm, dtype=torch.float32, device=device,
                       requires_grad=True)
    f_proj = f_theta(None, x_t).detach().cpu().numpy()
    f_proj_raw = f_proj * std

    f_theta.disable_projection()
    f_theta.disable_cbf_projection()

    fig, ax = plt.subplots(figsize=(8, 8))
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], 'k-', alpha=0.2, lw=1)
    mag = np.linalg.norm(f_proj_raw, axis=1) + 1e-12
    ax.quiver(grid_raw[:, 0], grid_raw[:, 1],
              f_proj_raw[:, 0] / mag, f_proj_raw[:, 1] / mag,
              mag, cmap='viridis', scale=25, width=0.003, alpha=0.85)

    for obs in obstacles:
        circ = patches.Circle(obs['center_raw'], obs['radius_raw'],
                              fill=True, fc='red', ec='darkred',
                              lw=2, alpha=0.25)
        ax.add_patch(circ)
        ax.plot(*obs['center_raw'], 'r+', ms=12, mew=2)

    goal_raw = goal * std + mean
    ax.plot(goal_raw[0], goal_raw[1], 'r*', ms=20,
            markeredgecolor='black', markeredgewidth=1.5)

    ax.set_xlabel(r'$x_1$'); ax.set_ylabel(r'$x_2$')
    ax.set_title(f'Stage 1 v2 INLINE — projected $f_\\theta$ '
                 f'({len(obstacles)} obs)', fontweight='bold')
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)

    out = Path(output_dir) / f'{prefix}_safety_field.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Safety field plot saved: {out}")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def train_shape_inline(shape_name='Angle', data_dir=None,
                       n_epochs=2000, lr=1e-3,
                       alpha=0.01, alpha_cbf=1.0, cbf_n_iter=2,
                       cbf_mode='hard',
                       hidden_dim=128, lyap_type='warped',
                       smooth_v=0.0, scale_fx=False,
                       lambda_proj=0.0, lambda_cbf_proj=0.0,
                       n_off_demo=256,
                       obs_radius=0.08, obs_fracs=(1/3, 2/3),
                       obs_centers=None, no_obstacles=False,
                       save_dir='./checkpoint', results_dir='./results',
                       device='cpu',
                       cbf_penalty_box_scale=1.2,
                       penalty_mask_active=False,
                       penalty_warmup_epochs=0,
                       cbf_penalty_h_min=-0.2,
                       h_cap=float('inf'),
                       off_demo_tube_radius=float('inf'),
                       lambda_vel_copy=0.0,
                       vel_copy_sigma=None):

    print(f"\n{'='*70}")
    print(f"Stage 1 v2 INLINE (no data mod) — {shape_name}")
    print(f"{'='*70}")
    print(f"alpha={alpha}, alpha_cbf={alpha_cbf}, n_iter={cbf_n_iter}, "
          f"cbf_mode={cbf_mode}, h_cap={h_cap}, "
          f"off_demo_tube_radius={off_demo_tube_radius}, "
          f"lambda_vel_copy={lambda_vel_copy}")
    print(f"penalty knobs: box_scale={cbf_penalty_box_scale}, "
          f"mask_active={penalty_mask_active}, "
          f"warmup_epochs={penalty_warmup_epochs}, "
          f"h_min={cbf_penalty_h_min}")

    positions, velocities, goal = load_lasa(shape_name, data_dir, use_torch=True)
    positions  = positions.to(device)
    velocities = velocities.to(device)
    goal       = goal.to(device)
    print(f"\nData: positions {tuple(positions.shape)}, "
          f"velocities {tuple(velocities.shape)}")

    if no_obstacles:
        obstacles = []
        print("  --no-obstacles set; CLF only.")
    else:
        obstacles = place_obstacles(shape_name, data_dir,
                                    fracs=obs_fracs, radius_frac=obs_radius,
                                    centers_raw=obs_centers)
        src = "manual centers" if obs_centers is not None else f"fracs={obs_fracs}"
        print(f"  {len(obstacles)} obstacles placed ({src}).")
        for i, o in enumerate(obstacles):
            print(f"    obs {i+1}: center_raw=({o['center_raw'][0]:.2f}, "
                  f"{o['center_raw'][1]:.2f}), r_raw={o['radius_raw']:.3f}")

    # Naming: '_inline' marker so output files don't collide with train.py.
    prefix = (f'{shape_name}_{lyap_type}_h{hidden_dim}_'
              f'proj_a{alpha}_e{n_epochs}_lr{lr}')
    if smooth_v > 0:        prefix += f'_sv{smooth_v}'
    if scale_fx:            prefix += '_sfx'
    if lambda_proj > 0:     prefix += f'_lp{lambda_proj}'
    if off_demo_tube_radius != float('inf'):
        prefix += f'_tube{off_demo_tube_radius}'
    if lambda_vel_copy > 0:
        prefix += f'_vc{lambda_vel_copy}'
    if obstacles:
        prefix += f'_cbf{alpha_cbf}_no{len(obstacles)}'
        if cbf_mode == 'soft':
            prefix += '_soft'
        if lambda_cbf_proj > 0:
            prefix += f'_lph{lambda_cbf_proj}'
        if abs(cbf_penalty_box_scale - 1.2) > 1e-6:
            prefix += f'_bs{cbf_penalty_box_scale}'
        if h_cap != float('inf'):
            prefix += f'_hcap{h_cap}'
    if penalty_mask_active:
        prefix += '_mask'
    if penalty_warmup_epochs > 0:
        prefix += f'_wu{penalty_warmup_epochs}'
    prefix += '_inline'

    os.makedirs(save_dir, exist_ok=True)

    f_theta, V_phi, history = train_stage1_inline(
        positions, velocities, goal, obstacles,
        n_epochs=n_epochs, lr=lr,
        alpha=alpha, alpha_cbf=alpha_cbf, cbf_n_iter=cbf_n_iter,
        cbf_mode=cbf_mode,
        hidden_dim=hidden_dim, lyap_type=lyap_type,
        smooth_v=smooth_v, scale_fx=scale_fx,
        lambda_proj=lambda_proj, lambda_cbf_proj=lambda_cbf_proj,
        n_off_demo=n_off_demo, device=device,
        save_dir=save_dir, save_prefix=prefix,
        cbf_penalty_box_scale=cbf_penalty_box_scale,
        penalty_mask_active=penalty_mask_active,
        penalty_warmup_epochs=penalty_warmup_epochs,
        cbf_penalty_h_min=cbf_penalty_h_min,
        h_cap=h_cap,
        off_demo_tube_radius=off_demo_tube_radius,
        lambda_vel_copy=lambda_vel_copy,
        vel_copy_sigma=vel_copy_sigma)
    be = history.get('best_epoch', -1)
    bl = history.get('best_loss', float('nan'))
    if be >= 0:
        print(f"\n[OK] Best model @ epoch {be} (L_task={bl:.6f}): "
              f"{save_dir}/{prefix}_*.pt")
    else:
        print(f"\n[OK] Best model: {save_dir}/{prefix}_*.pt")

    Path(results_dir).mkdir(parents=True, exist_ok=True)
    plot_training_history_inline(history, shape_name, results_dir,
                                 prefix=prefix)

    if obstacles:
        demos_pos_raw, _, _, _ = load_lasa_raw(shape_name, data_dir)
        mean, std = get_normalization_params(shape_name, data_dir)
        goal_norm = (goal.detach().cpu().numpy()
                     if isinstance(goal, torch.Tensor) else np.asarray(goal))
        plot_safety_field_inline(f_theta, V_phi, goal_norm, obstacles,
                                 mean, std, demos_pos_raw, shape_name,
                                 results_dir, prefix,
                                 alpha_cbf=alpha_cbf, alpha=alpha,
                                 cbf_n_iter=cbf_n_iter, h_cap=h_cap)

    return f_theta, V_phi


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Stage 1 v2 INLINE training (no data modification, '
                    'CBF enforced only via forward projection + L_pH).')
    parser.add_argument('--shape', type=str, default='Sshape')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--n-epochs', type=int, default=20000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--save-dir', type=str, default='./checkpoint')
    parser.add_argument('--results-dir', type=str, default='./results')

    parser.add_argument('--alpha', type=float, default=0.01)
    parser.add_argument('--lyap-type', type=str, default='warped',
                        choices=['icnn', 'posdef', 'picnn', 'warped'])
    parser.add_argument('--smooth-v', type=float, default=0.0)
    parser.add_argument('--scale-fx', action='store_true')
    parser.add_argument('--lambda-proj', type=float, default=0.0)
    parser.add_argument('--n-off-demo', type=int, default=512)

    parser.add_argument('--alpha-cbf', type=float, default=1.0)
    parser.add_argument('--cbf-n-iter', type=int, default=2)
    parser.add_argument('--lambda-cbf-proj', type=float, default=0.0)
    parser.add_argument('--cbf-mode', type=str, default='hard',
                        choices=['hard', 'soft'])

    parser.add_argument('--obs-radius', type=float, default=0.08)
    parser.add_argument('--obs-fracs', type=float, nargs='+',
                        default=[1/3, 2/3])
    parser.add_argument('--obs-centers', type=float, nargs='+', default=None)
    parser.add_argument('--n-obs', type=int, default=0)
    parser.add_argument('--no-obstacles', action='store_true')

    # ---- Tier 1 + Tier 2 penalty-shaping knobs --------------------------
    # Tier 1(a): keep the L_pH off-demo sampling close to the obstacle
    # boundary so penalty pressure does not distort raw f_θ in wide regions
    # of state space. 1.2 = sample inside a box of side 2.4·r centred on
    # the obstacle. Old default (2.5) covers a 5·r box → far too wide.
    parser.add_argument('--cbf-penalty-box-scale', type=float, default=1.2,
                        help='Half-side of the L_pH off-demo sampling box, '
                             'in units of obstacle radius (default 1.2).')
    # Tier 1(b): only count points where the projection actually fires
    # (constraint violated, ReLU > 0) when averaging L_pV / L_pH. Stops
    # the loss from being diluted by silent-zero points.
    parser.add_argument('--penalty-mask-active', action='store_true',
                        help='Average L_pV / L_pH only over points where the '
                             'projection is active (constraint violated).')
    # Tier 2: linear warmup of λ_V and λ_H so f_θ first fits demo before
    # being pushed to also be projection-friendly. Helps the optimizer
    # escape the inconsistent-supervision regime in the early epochs.
    parser.add_argument('--penalty-warmup-epochs', type=int, default=0,
                        help='Linearly ramp λ_V and λ_H from 0 to full '
                             'over the first N epochs (0 = no warmup).')
    # Drop deep-interior contributions from L_pH. ‖∇h‖² → 0 near the
    # obstacle centre (h ≈ -1) and corr² ~ 1/eps blows up the mean from
    # a single outlier. Penalty is meant to shape f̂ near the boundary,
    # so any (point, obs) with h < this threshold is excluded.
    parser.add_argument('--cbf-penalty-h-min', type=float, default=-0.2,
                        help='Drop (point, obs) pairs from L_pH where '
                             'h < this value. Avoids singular ‖∇h‖ near '
                             'obstacle centre. Set to -2.0 to disable.')
    # Method ②: bounded barrier. Cap h at h_cap (and zero ∇h past the cap)
    # so the CBF projection is identically zero outside {h ≤ h_cap}, i.e.
    # beyond a distance √(1+h_cap)·r around the obstacle. Use a positive
    # finite value (e.g. 1, 3, 8) to localize the CBF; default ∞ keeps
    # vanilla unbounded h. Applied consistently in forward projection,
    # CBF-violation diagnostic, and the L_pH soft penalty.
    parser.add_argument('--h-cap', type=float, default=float('inf'),
                        help='Saturation cap for the barrier h (default ∞ = '
                             'vanilla unbounded). Finite c > 0 makes the CBF '
                             'strictly local: zero outside dist √(1+c)·r '
                             'around the obstacle. Try 1.0 (≈1.4r), 3.0 '
                             '(≈2r), 8.0 (≈3r).')
    # Tube-around-demo sampling for the L_proj^V penalty.
    # Default ∞ keeps the original "uniform over demo bounding box" behavior.
    # A finite tube radius (in normalized space) restricts CLF off-demo
    # sampling to points within that distance of any demo, so V_φ is *not*
    # supervised on the obstacle's no-man's-land side. This fixes the
    # Sshape watershed-routing failure (one rollout drifts to the wrong
    # side of the obstacle) by removing the spurious "free-form V shape"
    # signal in regions demos never visit. Implementation: rejection
    # sampling — oversample 4× inside the demo box, keep only points within
    # `tube_radius` of the demo point set.
    parser.add_argument('--off-demo-tube-radius', type=float,
                        default=float('inf'),
                        help='Tube radius (in normalized space) around demos '
                             'for L_proj^V off-demo sampling. Default ∞ = '
                             'uniform over demo bounding box (vanilla). '
                             'Finite value (e.g. 0.5) restricts supervision '
                             'to a tube around demos, fixing Sshape-style '
                             'V-on-no-mans-land routing failures.')
    # Tier-3: k-NN velocity-copy supervision in tube. At each off-demo
    # sample x, find the nearest demo point x_nn, and penalize the raw
    # network output against v_demo(x_nn) with a Gaussian-distance weight.
    # Supplements L_proj^V's CLF-feasibility-only signal with an explicit
    # demo-direction signal, eliminating "shortcut" rollouts that bypass
    # the demo geometry. Reuses the off-demo samples from L_proj^V (so
    # works best with a finite --off-demo-tube-radius).
    parser.add_argument('--lambda-vel-copy', type=float, default=0.0,
                        help='Weight of the k-NN velocity-copy penalty '
                             '(default 0 = off). Try 0.1–1.0 to enforce '
                             'demo-direction alignment in the tube.')
    parser.add_argument('--vel-copy-sigma', type=float, default=None,
                        help='Gaussian kernel width σ for velocity-copy '
                             'weighting (default: tube_radius/2 if tube is '
                             'finite, else 0.3).')

    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    if args.obs_centers is not None:
        if len(args.obs_centers) % 2 != 0:
            raise ValueError("--obs-centers needs an even count of floats")
        obs_centers = [(args.obs_centers[2*i], args.obs_centers[2*i+1])
                       for i in range(len(args.obs_centers) // 2)]
        obs_fracs = tuple(args.obs_fracs)
    elif args.n_obs > 0:
        obs_fracs = tuple((i + 1) / (args.n_obs + 1) for i in range(args.n_obs))
        obs_centers = None
    else:
        obs_fracs = tuple(args.obs_fracs)
        obs_centers = None

    train_shape_inline(
        shape_name=args.shape, data_dir=args.data_dir,
        n_epochs=args.n_epochs, lr=args.lr,
        alpha=args.alpha, alpha_cbf=args.alpha_cbf,
        cbf_n_iter=args.cbf_n_iter,
        cbf_mode=args.cbf_mode,
        hidden_dim=args.hidden_dim, lyap_type=args.lyap_type,
        smooth_v=args.smooth_v, scale_fx=args.scale_fx,
        lambda_proj=args.lambda_proj,
        lambda_cbf_proj=args.lambda_cbf_proj,
        n_off_demo=args.n_off_demo,
        obs_radius=args.obs_radius, obs_fracs=obs_fracs,
        obs_centers=obs_centers, no_obstacles=args.no_obstacles,
        save_dir=args.save_dir, results_dir=args.results_dir,
        device=device,
        cbf_penalty_box_scale=args.cbf_penalty_box_scale,
        penalty_mask_active=args.penalty_mask_active,
        penalty_warmup_epochs=args.penalty_warmup_epochs,
        cbf_penalty_h_min=args.cbf_penalty_h_min,
        h_cap=args.h_cap,
        off_demo_tube_radius=args.off_demo_tube_radius,
        lambda_vel_copy=args.lambda_vel_copy,
        vel_copy_sigma=args.vel_copy_sigma)

    print(f"\n{'='*70}")
    print("Stage 1 v2 INLINE done.")
    print(f"{'='*70}")
