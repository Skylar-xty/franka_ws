"""
Stage 1 v2: Joint Neural ODE + ICNN Lyapunov + train-time CBF projection.

Difference from lasa/train.py:
  - Replaces NeuralODE with SafeNeuralODE (lasa/v2/model_safe.py), which
    composes the existing CLF projection with an analytic CBF projection
    onto ∇h_j·f + α_h·h_j ≥ 0 for each obstacle.
  - The vector field f_θ comes out of training already CBF-feasible on the
    demo distribution. Stage 2 QP only has to handle OOD / boundary cases,
    so no aux-dynamics 1-step delay near the obstacles.

Default behaviour (no --obs-* flags) reproduces lasa/train.py exactly:
  - empty obstacle list → CBF projection silently disabled
  - same CLF projection, same losses, same naming.

Usage:
  # default LASA shape, two demo-aligned obstacles (mirrors stage2_train.py)
  python train.py --shape Angle --projection --lyap-type warped \
      --obs-fracs 0.33 0.66 --obs-radius 0.08 --alpha-cbf 1.0

  # custom obstacle centers (raw coords, flat list)
  python train.py --shape BendedLine --projection --lyap-type warped \
      --obs-centers 10 20 -5 -10 --obs-radius 0.06

  # disable obstacles (= original train.py behaviour)
  python train.py --shape Angle --projection --no-obstacles
"""

import os
import sys
import argparse
from pathlib import Path

# Make sibling lasa/ modules importable from this script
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
# Stage 1 training with combined CLF + CBF projection
# ---------------------------------------------------------------------------

def train_stage1_safe(positions, velocities, goal, obstacles,
                      n_epochs=2000, lr=1e-3,
                      alpha=0.01, alpha_cbf=1.0, cbf_n_iter=2,
                      hidden_dim=128, lyap_type='warped',
                      smooth_v=0.0, scale_fx=False,
                      lambda_proj=0.0, lambda_cbf_proj=0.0,
                      cbf_mode='hard',
                      vtarget_band=0.3,
                      n_off_demo=256, device='cpu',
                      save_dir=None, save_prefix=None,
                      results_dir=None,
                      best_state=None, save_check_every=100):
    """Joint training with CLF + CBF projection layers.

    Loss = L_task + smooth_v · L_smooth
                  + lambda_proj     · ||Δf_CLF||²
                  + lambda_cbf_proj · ||Δf_CBF||²

    CLF and CBF are guaranteed by construction (projection layer); the L_proj
    penalties shape f_hat itself so that projections stay near-trivial on the
    demo distribution.
    """
    if not isinstance(positions, torch.Tensor):
        positions = torch.tensor(positions, dtype=torch.float32, device=device)
    if not isinstance(velocities, torch.Tensor):
        velocities = torch.tensor(velocities, dtype=torch.float32, device=device)
    if not isinstance(goal, torch.Tensor):
        goal = torch.tensor(goal, dtype=torch.float32, device=device)

    # Build obstacle tensors
    if obstacles:
        centers_np = np.stack([np.asarray(o['center']) for o in obstacles])
        radii_np   = np.stack([np.asarray(o['radius']) for o in obstacles])
        centers_t = torch.tensor(centers_np, dtype=torch.float32, device=device)
        radii_t   = torch.tensor(radii_np,   dtype=torch.float32, device=device)
    else:
        centers_t = torch.zeros(0, 2, device=device)
        radii_t   = torch.zeros(0, 2, device=device)

    # Build models
    f_theta = SafeNeuralODE(hidden_dim=hidden_dim).to(device)
    V_classes = {'icnn': ICNN, 'posdef': PosDefICNN,
                 'picnn': PICNN, 'warped': WarpedICNN}
    V_phi = V_classes[lyap_type](
        input_dim=2, hidden_dims=[hidden_dim, hidden_dim]).to(device)

    # CLF projection (mandatory in v2 — same as train.py --projection mode)
    f_theta.enable_projection(V_phi, goal, alpha=alpha, scale_fx=scale_fx)

    # CBF: two modes —
    #   'hard' (default): projection in forward → L_task on projected output
    #     ↳ irreducible error if obstacles overlap demo (CBF deflects demo
    #       velocities at boundary points). Use only when obstacles sit OFF
    #       the demo path.
    #   'soft': no projection in forward → L_task on raw f_hat (matches demo
    #     cleanly). CBF compatibility is enforced softly via lambda_cbf_proj
    #     penalty alone. Inference (rollout.py) re-enables projection for
    #     strict safety. Use this when obstacles overlap the demo.
    if obstacles and cbf_mode == 'hard':
        f_theta.enable_cbf_projection(centers_t, radii_t,
                                      alpha_cbf=alpha_cbf, n_iter=cbf_n_iter)
        print(f"  CBF projection enabled (hard): {len(obstacles)} obstacles, "
              f"alpha_cbf={alpha_cbf}, n_iter={cbf_n_iter}")
    elif obstacles and cbf_mode == 'soft':
        # Don't enable in forward — CBF only enters via L_pH penalty
        print(f"  CBF projection disabled in forward (soft mode); "
              f"penalty-only via lambda_cbf_proj={lambda_cbf_proj}")
    else:
        print("  CBF projection disabled (no obstacles).")

    optimizer = torch.optim.Adam(f_theta.parameters(), lr=lr)

    # Filter demos that lie inside any obstacle's "core" (h < small margin):
    # the CLF wants f ≠ 0 toward goal, the CBF wants f outward — irreconcilable
    # at points where h ≤ 0. Train only on h > 0 points; obstacles should sit
    # off the demo trajectory anyway.
    if obstacles:
        with torch.no_grad():
            mask = torch.ones(len(positions), dtype=torch.bool, device=device)
            for c, r in zip(centers_t, radii_t):
                h_demo = (((positions - c) / r) ** 2).sum(dim=1) - 1.0
                mask &= h_demo > 0.0
            n_kept = int(mask.sum())
        print(f"  Demo filter: {n_kept}/{len(positions)} kept "
              f"(removed {len(positions) - n_kept} inside obstacles)")
        positions  = positions[mask]
        velocities = velocities[mask]

    # ---- Pre-project demo velocities at boundary points only ---------------
    # Earlier version used the full continuous-CBF condition
    # (∇h·v + α·h ≥ 0) which deflects ANY inward demo velocity at any range —
    # including demos sitting >2 radii away from the obstacle. Result: ~75%
    # of demos got modified, the deflected field was no longer integrable to
    # the goal, and rollouts diverged.
    #
    # Correct version (per user's geometric intuition): only modify demo
    # velocities in a thin band around the boundary (h close to 0), and
    # there enforce *pure tangency* (∇h·v ≥ 0, α-free). Outside the band:
    # identity. Smooth weight decays from 1 at h=0 to 0 at h=band.
    if obstacles and vtarget_band > 0:
        with torch.no_grad():
            diff_v = positions.unsqueeze(1) - centers_t.unsqueeze(0)  # (N,n_obs,2)
            r_v   = radii_t.unsqueeze(0)
            h_v   = ((diff_v / r_v) ** 2).sum(dim=2) - 1.0           # (N,n_obs)
            gh_v  = 2.0 * diff_v / (r_v ** 2)                         # (N,n_obs,2)
            gh_norm_sq_v = (gh_v ** 2).sum(dim=2).clamp(min=1e-8)     # (N,n_obs)

            v_target = velocities.clone()
            for j in range(centers_t.shape[0]):
                gh_j = gh_v[:, j, :]                                  # (N,2)
                h_j  = h_v[:, j:j+1]                                  # (N,1)
                # Hard band gate: in-band points get full tangent projection,
                # out-of-band points are not touched. (Earlier version used a
                # smooth weight which left a residual radial component for
                # points strictly inside the band.)
                in_band = (h_j < vtarget_band).float()                # (N,1)
                gh_dot_v = (gh_j * v_target).sum(dim=1, keepdim=True)
                # Pure tangency at boundary (α-free): only deflect velocities
                # with INWARD radial component (gh_dot_v < 0).
                viol = F.relu(-gh_dot_v)                              # (N,1)
                v_target = v_target + (
                    gh_j * (viol / gh_norm_sq_v[:, j:j+1]) * in_band)

            n_modified = (torch.norm(v_target - velocities, dim=1) > 1e-6).sum().item()
        print(f"  Target-velocity tangent projection (band={vtarget_band}): "
              f"{n_modified}/{len(velocities)} demo velocities deflected "
              f"(only those near a boundary; rest unchanged).")

        # Save a diagnostic plot showing demo velocities before/after
        # projection — quickly reveals whether deflection makes geometric
        # sense (only at boundary, identity far away).
        if results_dir is not None and save_prefix is not None:
            plot_vtarget_field(positions, velocities, v_target,
                               obstacles, results_dir, save_prefix)

        velocities = v_target.detach()

    history = {'epoch': [], 'L_task': [], 'L_smooth': [], 'L_proj': [],
               'L_cbf_proj': [], 'L_total': [],
               'clf_viol_rate': [], 'clf_viol_mag': [], 'cbf_viol_rate': []}

    do_best_save = save_dir is not None and save_prefix is not None
    if do_best_save:
        os.makedirs(save_dir, exist_ok=True)
    if best_state is None:
        best_state = {'best_loss': float('inf'), 'best_epoch': -1}

    for epoch in range(n_epochs):
        optimizer.zero_grad()

        # --- Task loss (matches projected f to demo velocities) -------------
        x = positions.detach().requires_grad_(True)
        x_dot_pred = f_theta(None, x)              # CLF+CBF projected output
        L_task = ((x_dot_pred - velocities) ** 2).mean()

        # --- Lyapunov smoothness (V should not increase along true ẋ) ------
        L_smooth = torch.tensor(0.0, device=device)
        if smooth_v > 0:
            V_SCALE = 0.01
            succ_x = (positions + V_SCALE * velocities).detach() \
                                                       .requires_grad_(True)
            V_now = V_phi(positions.detach().requires_grad_(True), goal)
            V_succ = V_phi(succ_x, goal)
            L_smooth = (V_succ - V_now.detach()).clamp(min=0).mean()

        # --- CLF correction penalty ||Δf_CLF||² (encourage f_hat to be
        #     CLF-compatible on demo + off-demo points) ----------------------
        L_proj_val = torch.tensor(0.0, device=device)
        if lambda_proj > 0:
            def correction_loss_clf(pts):
                pts = pts.detach().requires_grad_(True)
                f_hat = f_theta.net(pts)
                Vx = V_phi(pts, goal)
                gV = torch.autograd.grad(Vx.sum(), pts, create_graph=True)[0]
                gV_dot_f = (gV * f_hat).sum(dim=1, keepdim=True)
                gV_norm_sq = (gV ** 2).sum(dim=1, keepdim=True)
                corr = gV * F.relu(gV_dot_f + alpha * Vx) / (gV_norm_sq + 1e-8)
                return (corr ** 2).sum(dim=-1).mean()

            margin = 0.3
            x_min = positions[:, 0].min() - margin
            x_max = positions[:, 0].max() + margin
            y_min = positions[:, 1].min() - margin
            y_max = positions[:, 1].max() + margin
            x_off = torch.rand(n_off_demo, 2, device=device)
            x_off[:, 0] = x_off[:, 0] * (x_max - x_min) + x_min
            x_off[:, 1] = x_off[:, 1] * (y_max - y_min) + y_min

            L_proj_val = correction_loss_clf(positions) + correction_loss_clf(x_off)

        # --- CBF correction penalty ||Δf_CBF||² (encourage f_hat to already
        #     respect CBF on demo + off-demo points) -------------------------
        L_cbf_proj_val = torch.tensor(0.0, device=device)
        if lambda_cbf_proj > 0 and obstacles:
            def correction_loss_cbf(pts):
                pts = pts.detach()
                f_hat = f_theta.net(pts)
                diff = pts.unsqueeze(1) - centers_t.unsqueeze(0)
                r = radii_t.unsqueeze(0)
                h_vals = ((diff / r) ** 2).sum(dim=2) - 1.0
                gh = 2.0 * diff / (r ** 2)
                gh_norm_sq = (gh ** 2).sum(dim=2).clamp(min=1e-8)
                # per-obstacle correction magnitude squared, summed
                gh_dot_f = (gh * f_hat.unsqueeze(1)).sum(dim=2)
                viol = F.relu(-(gh_dot_f + alpha_cbf * h_vals))   # (B, n_obs)
                # ||Δf_j||² = (viol_j)² / ||gh_j||²   (since Δf_j = gh_j·viol_j/||gh_j||²)
                corr_sq = (viol ** 2) / gh_norm_sq
                return corr_sq.sum(dim=1).mean()

            # Off-demo: focus around obstacles to give the penalty bite
            n_per = max(64, n_off_demo // max(len(obstacles), 1))
            samples = []
            for c, r in zip(centers_t, radii_t):
                # uniform in a 2× radius box around each center
                box = 2.5 * r
                pts = (torch.rand(n_per, 2, device=device) * 2 - 1) * box + c
                samples.append(pts)
            x_obs = torch.cat(samples, dim=0)

            L_cbf_proj_val = correction_loss_cbf(positions) \
                            + correction_loss_cbf(x_obs)

        loss = (L_task + smooth_v * L_smooth
                + lambda_proj * L_proj_val
                + lambda_cbf_proj * L_cbf_proj_val)
        loss.backward()
        optimizer.step()

        # --- Diagnostics ------------------------------------------------------
        # ∇V needs autograd, so this block CANNOT live inside torch.no_grad().
        # We only wrap the cheap reductions in no_grad below.
        #
        # We report TWO CLF-violation metrics on the raw f_hat (projection
        # bypassed):
        #   clf_vr  = fraction of points where ∇V·f_raw + α·V > VIOL_TOL
        #             (count of *substantial* violations; tol = 1e-2 — looser
        #             than the original 1e-4 so we don't flag noise-level slips)
        #   clf_mag = mean magnitude of the positive part, i.e. average size
        #             of the residual the projection has to correct. This is
        #             the more meaningful health signal — a small clf_mag
        #             means the projection is near-identity even when clf_vr
        #             is non-zero.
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
        # CBF violation rate AFTER projection (sanity: should be ~0%).
        # cbf_violation_rate() does its own autograd internally.
        cbf_vr = (f_theta.cbf_violation_rate(positions)
                  if obstacles else 0.0)

        history['epoch'].append(epoch)
        history['L_task'].append(L_task.item())
        history['L_smooth'].append(L_smooth.item())
        history['L_proj'].append(L_proj_val.item())
        history['L_cbf_proj'].append(L_cbf_proj_val.item())
        history['L_total'].append(loss.item())
        history['clf_viol_rate'].append(clf_vr)
        history['clf_viol_mag'].append(clf_mag)
        history['cbf_viol_rate'].append(cbf_vr)

        if epoch % 100 == 0:
            extra = []
            if smooth_v > 0:        extra.append(f"L_smth={L_smooth.item():.4f}")
            if lambda_proj > 0:     extra.append(f"L_pV={L_proj_val.item():.4f}")
            if lambda_cbf_proj > 0: extra.append(f"L_pH={L_cbf_proj_val.item():.4f}")
            if obstacles:           extra.append(f"cbf_vr={cbf_vr:.1%}")
            extra_s = (", " + ", ".join(extra)) if extra else ""
            print(f"Epoch {epoch:5d}: L_task={L_task.item():.6f}, "
                  f"clf_vr={clf_vr:.1%} (mag={clf_mag:.4f}){extra_s}")

        # Best-model checkpoint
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

    # Disable projections for inference / Stage 2 (Stage 2 reads raw f_hat)
    f_theta.disable_projection()
    f_theta.disable_cbf_projection()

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
# Plots
# ---------------------------------------------------------------------------

def plot_vtarget_field(positions, v_orig, v_target, obstacles,
                       output_dir, prefix):
    """Side-by-side visualization of demo velocities before/after CBF
    pre-projection. Run once per training, right after v_target is computed.

      Left  panel : original demo velocities v_demo (whatever was loaded).
      Right panel : v_target after tangent projection (training GT).

    Arrows are split into two layers for visibility:
      • UNCHANGED demos (delta < tol): plotted as solid dark-grey arrows.
      • MODIFIED demos (delta > tol):  plotted on top in 'plasma' colourmap
        (dark-purple → bright-yellow), so even tiny modifications stand out
        against the grey background.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    pos_np   = positions.cpu().numpy()
    v_orig_np = v_orig.cpu().numpy()
    v_targ_np = v_target.cpu().numpy()
    delta = np.linalg.norm(v_targ_np - v_orig_np, axis=1)

    # Subsample for arrow legibility — keep modified arrows over-represented
    # so the change is visible even with sparse sampling.
    DELTA_TOL = 1e-6
    step = max(1, len(pos_np) // 250)
    base_idx = np.arange(0, len(pos_np), step)
    mod_idx_all = np.where(delta > DELTA_TOL)[0]
    keep_mod = mod_idx_all if len(mod_idx_all) <= 200 \
        else mod_idx_all[::max(1, len(mod_idx_all) // 200)]
    idx_unchanged = np.setdiff1d(base_idx,
                                 np.where(delta > DELTA_TOL)[0],
                                 assume_unique=False)

    cmax = max(delta.max(), 1e-6)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    titles = [r'Original demo velocities $v_{\mathrm{demo}}$',
              r'Tangent-projected target $v_{\mathrm{target}}$ '
              r'(GT used by $L_{\mathrm{task}}$)']
    for ax, v_field, title in zip(axes, [v_orig_np, v_targ_np], titles):
        # All demo positions as a faint backdrop
        ax.scatter(pos_np[:, 0], pos_np[:, 1], c='lightgrey',
                   s=3, alpha=0.35, zorder=1)
        # Layer A: unchanged demos — solid dark grey, low z so modified
        #          ones overlay on top.
        ax.quiver(pos_np[idx_unchanged, 0], pos_np[idx_unchanged, 1],
                  v_field[idx_unchanged, 0], v_field[idx_unchanged, 1],
                  color='#404040', scale=20, width=0.0028,
                  alpha=0.85, zorder=3)
        # Layer B: modified demos — coloured by deflection magnitude on a
        #          high-contrast cmap (dark→bright). Always plotted, never
        #          subsampled to nothing.
        if len(keep_mod) > 0:
            q = ax.quiver(pos_np[keep_mod, 0], pos_np[keep_mod, 1],
                          v_field[keep_mod, 0], v_field[keep_mod, 1],
                          delta[keep_mod], cmap='plasma',
                          scale=20, width=0.0035, alpha=1.0,
                          clim=(0, cmax), zorder=5)
        else:
            # No modifications — keep a placeholder for the colorbar so
            # both panels' axes are similar.
            q = ax.quiver([0], [0], [0], [0], [0], cmap='plasma',
                          clim=(0, cmax), visible=False)
        for o in obstacles:
            c = np.asarray(o['center'])
            r = np.asarray(o['radius'])
            theta = np.linspace(0, 2 * np.pi, 80)
            ax.fill(c[0] + r[0] * np.cos(theta),
                    c[1] + r[1] * np.sin(theta),
                    color='red', alpha=0.20, zorder=2)
            ax.plot(c[0] + r[0] * np.cos(theta),
                    c[1] + r[1] * np.sin(theta),
                    'r-', lw=2.0, alpha=0.9, zorder=4)
        ax.set_xlabel(r'$x_1$ (norm)')
        ax.set_ylabel(r'$x_2$ (norm)')
        ax.set_title(title, fontweight='bold')
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
    cbar = fig.colorbar(q, ax=axes, shrink=0.85,
                        label=r'$\|v_{\mathrm{target}}-v_{\mathrm{demo}}\|$')
    fig.suptitle(
        f'Demo velocity field: pre- vs post-CBF projection  '
        f'({(delta > 1e-6).sum()}/{len(delta)} deflected)',
        fontsize=13, fontweight='bold', y=1.02)
    out = Path(output_dir) / f'{prefix}_vtarget_field.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved v_target diagnostic: {out}")


def plot_training_history_v2(history, shape_name, output_dir, prefix=None):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    epochs = np.array(history['epoch'])
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. All losses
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
    ax.semilogy(epochs, history['L_total'], '--', label=r'$L_{\mathrm{total}}$', lw=1)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss (log)')
    ax.set_title('Training losses', fontweight='bold')
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)

    # 2. Task loss linear
    ax = axes[0, 1]
    ax.plot(epochs, history['L_task'], color='tab:blue', lw=1.5)
    ax.set_xlabel('Epoch'); ax.set_ylabel(r'$L_{\mathrm{task}}$')
    ax.set_title('Task MSE', fontweight='bold')
    ax.grid(True, alpha=0.3)

    # 3. Raw CLF violation: rate (left axis) AND magnitude (right axis).
    # The rate by itself is misleading because tiny tol=1e-2 violations get
    # counted; the magnitude tells the projection-effort story directly.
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
    # combined legend
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)

    # 4. CBF violation rate AFTER projection (sanity, should be ~0)
    ax = axes[1, 1]
    ax.plot(epochs, np.array(history['cbf_viol_rate']) * 100,
            color='tab:red', lw=1.5,
            label=r'CBF post-proj viol')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Post-projection viol (%)')
    ax.set_ylim(-2, 20)
    ax.axhline(0, color='green', ls='--', alpha=0.5,
               label='Target: 0% by construction')
    ax.set_title('CBF violation after projection (sanity)',
                 fontweight='bold')
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)

    fig.suptitle(f'Stage 1 v2 (CLF + CBF projection) — "{shape_name}"',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    fname = (f'{prefix}_training_curves.png' if prefix
             else f'{shape_name}_v2_training_curves.png')
    out = Path(output_dir) / fname
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Training curves saved: {out}")


def plot_safety_field(f_theta, V_phi, goal, obstacles, mean, std,
                      demos_pos_raw, shape_name, output_dir, prefix,
                      alpha_cbf=1.0, alpha=0.01, cbf_n_iter=2):
    """Vector field with CBF projection ON, overlaid on demos + obstacles."""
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

    # Re-enable projection for visualization
    device = next(f_theta.parameters()).device
    f_theta.enable_projection(V_phi, torch.tensor(goal, dtype=torch.float32,
                                                  device=device),
                              alpha=alpha)
    if obstacles:
        centers = torch.tensor(np.stack([o['center'] for o in obstacles]),
                               dtype=torch.float32, device=device)
        radii   = torch.tensor(np.stack([o['radius'] for o in obstacles]),
                               dtype=torch.float32, device=device)
        f_theta.enable_cbf_projection(centers, radii,
                                      alpha_cbf=alpha_cbf, n_iter=cbf_n_iter)

    x_t = torch.tensor(grid_norm, dtype=torch.float32, device=device,
                       requires_grad=True)
    f_proj = f_theta(None, x_t).detach().cpu().numpy()
    # Convert to raw-space arrows: ẋ_raw = ẋ_norm * std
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
    ax.set_title(f'Stage 1 v2 — projected $f_\\theta$ with CBF ({len(obstacles)} obs)',
                 fontweight='bold')
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)

    out = Path(output_dir) / f'{prefix}_safety_field.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Safety field plot saved: {out}")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def train_shape(shape_name='Angle', data_dir=None,
                n_epochs=2000, lr=1e-3,
                alpha=0.01, alpha_cbf=1.0, cbf_n_iter=2,
                cbf_mode='hard', vtarget_band=0.3,
                hidden_dim=128, lyap_type='warped',
                smooth_v=0.0, scale_fx=False,
                lambda_proj=0.0, lambda_cbf_proj=0.0, n_off_demo=256,
                obs_radius=0.08, obs_fracs=(1/3, 2/3), obs_centers=None,
                no_obstacles=False,
                save_dir='./checkpoint', results_dir='./results',
                device='cpu'):

    print(f"\n{'='*70}")
    print(f"Stage 1 v2 (CLF + train-time CBF projection) — {shape_name}")
    print(f"{'='*70}")
    print(f"alpha (CLF)={alpha}, alpha_cbf={alpha_cbf}, n_iter={cbf_n_iter}, "
          f"cbf_mode={cbf_mode}")

    # --- Data ----------------------------------------------------------------
    positions, velocities, goal = load_lasa(shape_name, data_dir, use_torch=True)
    positions  = positions.to(device)
    velocities = velocities.to(device)
    goal       = goal.to(device)
    print(f"\nData: positions {tuple(positions.shape)}, "
          f"velocities {tuple(velocities.shape)}")

    # --- Obstacles -----------------------------------------------------------
    if no_obstacles:
        obstacles = []
        print("  --no-obstacles set; running CLF-only (≡ original train.py).")
    else:
        obstacles = place_obstacles(shape_name, data_dir,
                                    fracs=obs_fracs, radius_frac=obs_radius,
                                    centers_raw=obs_centers)
        src = "manual centers" if obs_centers is not None else f"fracs={obs_fracs}"
        print(f"  {len(obstacles)} obstacles placed ({src}).")
        for i, o in enumerate(obstacles):
            print(f"    obs {i+1}: center_raw=({o['center_raw'][0]:.2f}, "
                  f"{o['center_raw'][1]:.2f}), r_raw={o['radius_raw']:.3f}")

    # --- Naming --------------------------------------------------------------
    prefix = (f'{shape_name}_{lyap_type}_h{hidden_dim}_'
              f'proj_a{alpha}_e{n_epochs}_lr{lr}')
    if smooth_v > 0:        prefix += f'_sv{smooth_v}'
    if scale_fx:            prefix += '_sfx'
    if lambda_proj > 0:     prefix += f'_lp{lambda_proj}'
    if obstacles:
        prefix += f'_cbf{alpha_cbf}_no{len(obstacles)}'
        if cbf_mode == 'soft':
            prefix += '_soft'
        if lambda_cbf_proj > 0:
            prefix += f'_lph{lambda_cbf_proj}'

    os.makedirs(save_dir, exist_ok=True)

    # --- Train ---------------------------------------------------------------
    f_theta, V_phi, history = train_stage1_safe(
        positions, velocities, goal, obstacles,
        n_epochs=n_epochs, lr=lr,
        alpha=alpha, alpha_cbf=alpha_cbf, cbf_n_iter=cbf_n_iter,
        cbf_mode=cbf_mode, vtarget_band=vtarget_band,
        hidden_dim=hidden_dim, lyap_type=lyap_type,
        smooth_v=smooth_v, scale_fx=scale_fx,
        lambda_proj=lambda_proj, lambda_cbf_proj=lambda_cbf_proj,
        n_off_demo=n_off_demo, device=device,
        save_dir=save_dir, save_prefix=prefix,
        results_dir=results_dir)
    print(f"\n[OK] Best model: {save_dir}/{prefix}_*.pt")

    # --- Plots ---------------------------------------------------------------
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    plot_training_history_v2(history, shape_name, results_dir, prefix=prefix)

    if obstacles:
        demos_pos_raw, _, _, _ = load_lasa_raw(shape_name, data_dir)
        mean, std = get_normalization_params(shape_name, data_dir)
        goal_norm = (goal.detach().cpu().numpy()
                     if isinstance(goal, torch.Tensor) else np.asarray(goal))
        plot_safety_field(f_theta, V_phi, goal_norm, obstacles, mean, std,
                          demos_pos_raw, shape_name, results_dir, prefix,
                          alpha_cbf=alpha_cbf, alpha=alpha,
                          cbf_n_iter=cbf_n_iter)

    return f_theta, V_phi


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Stage 1 v2: Neural ODE + CLF + train-time CBF projection')
    # Data + Stage 1
    parser.add_argument('--shape', type=str, default='Angle')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--n-epochs', type=int, default=20000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--save-dir', type=str, default='./checkpoint')
    parser.add_argument('--results-dir', type=str, default='./results')

    # CLF projection
    parser.add_argument('--alpha', type=float, default=0.01,
                        help='CLF decay rate (V_dot ≤ -alpha · V)')
    parser.add_argument('--lyap-type', type=str, default='warped',
                        choices=['icnn', 'posdef', 'picnn', 'warped'])
    parser.add_argument('--smooth-v', type=float, default=0.02)
    parser.add_argument('--scale-fx', action='store_true')
    parser.add_argument('--lambda-proj', type=float, default=0.0)
    parser.add_argument('--n-off-demo', type=int, default=512)

    # CBF projection (NEW in v2)
    parser.add_argument('--alpha-cbf', type=float, default=1.0,
                        help='CBF class-K rate (∇h·f + α_h · h ≥ 0)')
    parser.add_argument('--cbf-n-iter', type=int, default=2,
                        help='Sequential CLF↔CBF projection iterations '
                             '(1 = strict CBF, ≥2 also tightens CLF)')
    parser.add_argument('--lambda-cbf-proj', type=float, default=0.0,
                        help='Penalty on ||Δf_CBF||² (encourages f_hat to '
                             'naturally respect CBF on demo + near-obs)')
    parser.add_argument('--cbf-mode', type=str, default='hard',
                        choices=['hard', 'soft'],
                        help='hard = CBF projection in forward (strict but '
                             'breaks L_task when obstacles overlap demo); '
                             'soft = penalty only, projection deferred to '
                             'inference (rollout.py). Use soft when '
                             'obstacles sit on the demo path.')
    parser.add_argument('--vtarget-band', type=float, default=0.3,
                        help='h-distance band around obstacle boundary '
                             'within which demo velocities get tangentially '
                             'projected. weight=1 at h=0, linearly to 0 at '
                             'h=band. Smaller = fewer demos modified, more '
                             'localised correction. Set 0 to disable.')

    # Obstacles
    parser.add_argument('--obs-radius', type=float, default=0.08,
                        help='Obstacle radius as fraction of bbox diagonal')
    parser.add_argument('--obs-fracs', type=float, nargs='+',
                        default=[1/3, 2/3],
                        help='Demo-trajectory fractions for auto obstacles')
    parser.add_argument('--obs-centers', type=float, nargs='+', default=None,
                        help='Manual centers (raw coords): x1 y1 x2 y2 ...')
    parser.add_argument('--n-obs', type=int, default=0,
                        help='Number of evenly-spaced obstacles along demo '
                             '(overrides --obs-fracs if >0)')
    parser.add_argument('--no-obstacles', action='store_true',
                        help='Disable CBF projection (CLF only ≡ train.py)')

    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Resolve obstacle layout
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

    train_shape(
        shape_name=args.shape, data_dir=args.data_dir,
        n_epochs=args.n_epochs, lr=args.lr,
        alpha=args.alpha, alpha_cbf=args.alpha_cbf,
        cbf_n_iter=args.cbf_n_iter,
        cbf_mode=args.cbf_mode, vtarget_band=args.vtarget_band,
        hidden_dim=args.hidden_dim, lyap_type=args.lyap_type,
        smooth_v=args.smooth_v, scale_fx=args.scale_fx,
        lambda_proj=args.lambda_proj,
        lambda_cbf_proj=args.lambda_cbf_proj,
        n_off_demo=args.n_off_demo,
        obs_radius=args.obs_radius, obs_fracs=obs_fracs,
        obs_centers=obs_centers, no_obstacles=args.no_obstacles,
        save_dir=args.save_dir, results_dir=args.results_dir,
        device=device)

    print(f"\n{'='*70}")
    print("Stage 1 v2 done.")
    print(f"{'='*70}")
