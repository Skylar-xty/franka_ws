"""
Stage 2 (HJB Method, supervised reformulation):
  1. Estimate empirical α, κ from Stage-1 rollouts.
  2. Compute Lyapunov-shadow threshold c* = V_ICNN(x_critical).
  3. Generate (x, V_target) pairs offline:
       - Region A (V_ICNN(x) < c*):  V_target = h(x)            (closed form)
       - Region B (V_ICNN(x) ≥ c*):  V_target = min_τ h(φ_τ(x))  (rollout)
  4. Train V_θ via plain MSE on Region B samples.
  5. At inference, route per-state through Region A (closed-form) or
     Region B (V_θ), then project f_θ so ∇V·f_θ ≥ 0.

Per safe_stable_neural_odes_method_new.pdf §1.4–1.6.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from data_loader.data import load_lasa_numpy, load_lasa_raw
from model import ICNN, PICNN, NeuralODE, PosDefICNN, WarpedICNN
from value_model import (V_Net, compute_c_star, compute_critical_point,
                         region_a_value_and_grad, safety_filter, safety_h)


# -----------------------------------------------------------------------------
# Stage-1 loading (same as before)
# -----------------------------------------------------------------------------
def load_stage1(shape, ckpt_dir, hidden_dim, lyap_type, ckpt_prefix=None,
                alpha=0.01, device="cpu"):
    f_theta = NeuralODE(hidden_dim=hidden_dim).to(device)
    V_classes = {"icnn": ICNN, "posdef": PosDefICNN,
                 "picnn": PICNN, "warped": WarpedICNN}
    V_phi = V_classes[lyap_type](
        input_dim=2, hidden_dims=[hidden_dim, hidden_dim]).to(device)

    if ckpt_prefix is None:
        import glob
        pat = f"{ckpt_dir}/{shape}_{lyap_type}_h{hidden_dim}_*_ode.pt"
        matches = sorted(glob.glob(pat))
        if not matches:
            raise FileNotFoundError(f"No Stage-1 checkpoint matching {pat}")
        ckpt_prefix = Path(matches[-1]).stem.replace("_ode", "")
        print(f"  Auto-detected Stage-1 ckpt: {ckpt_prefix}")

    dummy_goal = torch.zeros(2, device=device)
    f_theta.enable_projection(V_phi, dummy_goal, alpha=alpha)
    f_theta.load_state_dict(torch.load(
        f"{ckpt_dir}/{ckpt_prefix}_ode.pt", map_location=device))
    V_phi.load_state_dict(torch.load(
        f"{ckpt_dir}/{ckpt_prefix}_lyapunov.pt", map_location=device))

    for p in f_theta.parameters():
        p.requires_grad = False
    for p in V_phi.parameters():
        p.requires_grad = False
    f_theta.eval()
    V_phi.eval()
    return f_theta, V_phi, ckpt_prefix


def update_projection_goal(f_theta, goal):
    f_theta._goal = goal


# -----------------------------------------------------------------------------
# 1. Empirical α / κ estimation (HJB §1.11 #4)
# -----------------------------------------------------------------------------
def _rollout_one(f_theta, x0, x_star, dt, n_steps, eps_stop, device):
    """Roll out projected f_θ from x0 until ‖x − x*‖ < eps_stop or n_steps."""
    x = x0.clone().to(device)
    traj = [x.clone()]
    for _ in range(n_steps):
        x_t = x.unsqueeze(0).requires_grad_(True)
        with torch.enable_grad():
            x_dot = f_theta(None, x_t).squeeze(0).detach()
        x = x + x_dot * dt
        traj.append(x.clone())
        if (x - x_star).norm() < eps_stop:
            break
    return torch.stack(traj, dim=0)


def estimate_alpha_empirical(f_theta, V_ICNN, x_star, demos_pos_norm,
                              dt=0.005, T_fit=10.0, eps_stop=0.01,
                              fallback_alpha=None, device="cpu"):
    """Empirical α from log V_ICNN slope along rollouts from demo ICs.

    By Stage-1 construction V̇_ICNN ≤ −α V_ICNN, so
        log V_ICNN(x(t)) − log V_ICNN(x_0) ≤ −α t
    along any projected-mode trajectory.  Empirical slope of log V_ICNN over
    time gives a tight α — works even when ‖x − x*‖ isn't monotone (LASA
    shapes loop, but V_ICNN is monotone by construction).

    Pools fits across the first few demo ICs and returns the median.
    """
    update_projection_goal(f_theta, x_star)
    n_steps = int(T_fit / dt)
    alphas = []

    for x0_np in demos_pos_norm[:5]:
        x0 = torch.tensor(x0_np, dtype=torch.float32, device=device)
        # Track x and V_ICNN(x) along the rollout
        x = x0.clone()
        V_vals = []
        for _ in range(n_steps):
            with torch.no_grad():
                v = V_ICNN(x.unsqueeze(0),
                           x_star.unsqueeze(0)).squeeze().item()
            V_vals.append(v)
            x_t = x.unsqueeze(0).requires_grad_(True)
            with torch.enable_grad():
                x_dot = f_theta(None, x_t).squeeze(0).detach()
            x = x + x_dot * dt
            if (x - x_star).norm() < eps_stop:
                break

        V_vals = np.asarray(V_vals)
        T = len(V_vals)
        if T < 20:
            continue
        # Fit on the decaying portion: from start through where V crosses
        # V[0]/100 (or end of trajectory if it never gets that low). Avoids
        # the late-time plateau where x stalls and slope sign flips from
        # tiny numerical wiggles.
        V_thresh = max(V_vals[0] * 0.01, 1e-6)
        decay_end = int(np.searchsorted(-V_vals, -V_thresh))   # first idx ≤ thresh
        if decay_end < 10:
            decay_end = T  # never crosses thresh — use whole trajectory
        Vt = V_vals[:decay_end]
        tt = np.arange(decay_end) * dt
        mask = Vt > 1e-6
        if mask.sum() < 10:
            continue
        slope, _ = np.polyfit(tt[mask], np.log(Vt[mask]), 1)
        a = -slope          # log V_ICNN slope is −α directly
        if a > 0:
            alphas.append(a)

    if len(alphas) < 2:
        if fallback_alpha is not None:
            print(f"  ⚠ α estimation unreliable ({len(alphas)} valid fits); "
                  f"falling back to α = {fallback_alpha}")
            return float(fallback_alpha)
        return 0.1
    return float(np.median(alphas))


def estimate_kappa(V_ICNN, x_star, x_lo, x_hi, n=4000, device="cpu"):
    """Empirical κ = √(c₂/c₁) where c₁‖x − x*‖² ≤ V_ICNN(x) ≤ c₂‖x − x*‖²."""
    span = x_hi - x_lo
    x = torch.rand(n, x_lo.numel(), device=device) * span + x_lo
    diff = x - x_star
    d2 = (diff * diff).sum(dim=-1).clamp_min(1e-8)
    with torch.no_grad():
        V = V_ICNN(x, x_star.unsqueeze(0).expand_as(x)).squeeze(-1)
    ratio = V / d2
    c1 = ratio.min().item()
    c2 = ratio.max().item()
    kappa = float(np.sqrt(max(c2, 1e-8) / max(c1, 1e-8)))
    return kappa, c1, c2


def compute_T_max(x0, x_star, alpha, kappa, eps_conv, T_cap=20.0):
    """T_*(x_0) = (2/α) log(κ ‖x_0 − x*‖ / ε_conv).  Capped at T_cap seconds."""
    d = (x0 - x_star).norm().item() if torch.is_tensor(x0) \
        else float(np.linalg.norm(x0 - x_star.cpu().numpy()))
    if d <= eps_conv:
        return 0.0
    T = (2.0 / alpha) * np.log(kappa * d / eps_conv)
    return float(min(max(T, 0.0), T_cap))


# -----------------------------------------------------------------------------
# 2. Training-data generation (HJB §1.5.2)
# -----------------------------------------------------------------------------
def generate_training_data(f_theta, V_ICNN, x_star, x_obs, r, c_star,
                            alpha, kappa, eps_conv, n_samples,
                            x_lo, x_hi, dt=0.005, T_cap=20.0,
                            batch_rollout=128, device="cpu"):
    """Sample x_0, return (X, V_target, in_A) tensors.

    Region A samples: V_target = h(x_0) (vectorized, no integration).
    Region B samples: integrate projected f_θ for T_max(x_0); V_target =
                      min_τ h(φ_τ(x_0)).  Vectorized in batches of size
                      `batch_rollout` for speed.
    """
    update_projection_goal(f_theta, x_star)
    span = x_hi - x_lo
    X = torch.rand(n_samples, x_lo.numel(), device=device) * span + x_lo

    with torch.no_grad():
        c_x = V_ICNN(X, x_star.unsqueeze(0).expand_as(X)).squeeze(-1)
    in_A = c_x < c_star
    n_A = int(in_A.sum())
    n_B = n_samples - n_A
    print(f"  Region A: {n_A}/{n_samples} ({100*n_A/n_samples:.1f}%)  "
          f"— closed-form V = h")
    print(f"  Region B: {n_B}/{n_samples} ({100*n_B/n_samples:.1f}%)  "
          f"— rollout V_target")

    V_target = torch.empty(n_samples, device=device)

    # Region A: V = h(x), no rollout
    if n_A > 0:
        V_target[in_A] = safety_h(X[in_A], x_obs, r)

    # Region B: rollout in mini-batches
    if n_B > 0:
        idx_B = torch.where(~in_A)[0]
        # Per-sample T_max → max over the batch sets the lockstep horizon.
        d = (X[idx_B] - x_star).norm(dim=-1)
        T_max_per = (2.0 / alpha) * np.log(
            (kappa * d.cpu().numpy()) / max(eps_conv, 1e-12))
        T_max_per = np.clip(T_max_per, 0.0, T_cap)
        n_steps_per = np.maximum(1, np.ceil(T_max_per / dt).astype(int))
        n_steps_max_global = int(np.max(n_steps_per))
        print(f"  Region B rollout horizon: max {n_steps_max_global} steps "
              f"({n_steps_max_global * dt:.2f}s)")

        t_start = time.time()
        ptr = 0
        while ptr < n_B:
            batch_idx = idx_B[ptr:ptr + batch_rollout]
            x = X[batch_idx].clone()
            B = x.shape[0]
            n_steps_b = int(np.max(n_steps_per[ptr:ptr + batch_rollout]))

            # Initial h
            h_min = safety_h(x, x_obs, r)         # (B,)

            for _ in range(n_steps_b):
                x_t = x.requires_grad_(True)
                with torch.enable_grad():
                    x_dot = f_theta(None, x_t).detach()
                x = x.detach() + x_dot * dt
                h_now = safety_h(x, x_obs, r)
                h_min = torch.minimum(h_min, h_now)

            V_target[batch_idx] = h_min
            ptr += batch_rollout
            if ptr % (batch_rollout * 4) == 0 or ptr >= n_B:
                pct = 100 * ptr / n_B
                eta = (time.time() - t_start) / max(ptr, 1) * (n_B - ptr)
                print(f"    Region B rollouts: {ptr}/{n_B} ({pct:.0f}%)  "
                      f"eta {eta:.0f}s")

        print(f"  Region B done in {time.time() - t_start:.1f}s")

    return X.detach(), V_target.detach(), in_A.detach()


# -----------------------------------------------------------------------------
# 3. Supervised training (HJB §1.5.4)
# -----------------------------------------------------------------------------
def train_supervised(V_net, X_train, V_train, X_val, V_val,
                     n_epochs=200, batch=512, lr=1e-3,
                     weight_decay=1e-4, log_every=10,
                     sobolev_weight=0.0, sobolev_eps=0.02,
                     curvature_weight=0.0, device="cpu"):
    """Plain MSE training with cosine LR decay and best-val checkpointing.

    Region A samples are also in the dataset (their targets are h(x), still a
    valid value); the network learns the unified function across both
    regions.

    Why best-val checkpointing matters here: the safety filter uses ∇V_θ, not
    V_θ.  Long training keeps train MSE dropping toward 0 while val MSE
    plateaus — a clear overfit.  The overfit V_θ has noisy gradients (it has
    fitted Euler-integration noise in the rollout targets), and ∇V noise
    breaks the projection at inference time even though sign accuracy looks
    great.  Keep the lowest-val-MSE checkpoint and ignore later epochs.
    """
    import copy
    opt = torch.optim.Adam(V_net.parameters(), lr=lr,
                            weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_epochs, eta_min=lr * 0.01)
    n = X_train.shape[0]
    history = {"epoch": [], "L_train": [], "L_val": [],
               "L_sobolev": [], "L_curv": [], "sign_acc": [], "lr": []}
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    use_sobolev = sobolev_weight > 0.0
    use_curv = curvature_weight > 0.0
    if use_sobolev:
        print(f"  Sobolev penalty ON: weight={sobolev_weight}, "
              f"eps={sobolev_eps}")
    if use_curv:
        print(f"  Curvature penalty ON (Hessian Frobenius²): "
              f"weight={curvature_weight}")
    t0 = time.time()
    for epoch in range(n_epochs):
        # Shuffle
        perm = torch.randperm(n, device=device)
        L_acc, S_acc, C_acc, n_acc = 0.0, 0.0, 0.0, 0
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            xb, yb = X_train[idx], V_train[idx]
            if use_sobolev or use_curv:
                xb_g = xb.detach().requires_grad_(True)
                yp = V_net(xb_g)
                mse = F.mse_loss(yp, yb)
                loss = mse
                if use_sobolev:
                    # λ · E[ ‖∇V(x) − ∇V(x+ε·η)‖² ]   (η ~ N(0,I))
                    g1 = torch.autograd.grad(yp.sum(), xb_g,
                                             create_graph=True)[0]
                    xb2 = xb_g + sobolev_eps * torch.randn_like(xb_g)
                    g2 = torch.autograd.grad(V_net(xb2).sum(), xb2,
                                             create_graph=True)[0]
                    sob = ((g1 - g2) ** 2).sum(dim=-1).mean()
                    loss = loss + sobolev_weight * sob
                    S_acc += sob.item() * xb.shape[0]
                if use_curv:
                    # λ · E[ ‖∇²V‖²_F ]  — exact Hessian Frobenius², no ε.
                    # For state_dim=D: D extra backward passes per batch.
                    if not use_sobolev:
                        g1 = torch.autograd.grad(yp.sum(), xb_g,
                                                 create_graph=True)[0]
                    fro_sq = 0.0
                    D = xb_g.shape[-1]
                    for j in range(D):
                        gj = torch.autograd.grad(
                            g1[:, j].sum(), xb_g, create_graph=True,
                            retain_graph=True)[0]
                        fro_sq = fro_sq + (gj ** 2).sum(dim=-1)
                    curv = fro_sq.mean()
                    loss = loss + curvature_weight * curv
                    C_acc += curv.item() * xb.shape[0]
            else:
                yp = V_net(xb)
                mse = F.mse_loss(yp, yb)
                loss = mse
            opt.zero_grad()
            loss.backward()
            opt.step()
            L_acc += mse.item() * xb.shape[0]
            n_acc += xb.shape[0]
        L_train = L_acc / n_acc
        L_sob_train = (S_acc / n_acc) if use_sobolev else 0.0
        L_curv_train = (C_acc / n_acc) if use_curv else 0.0
        sched.step()

        with torch.no_grad():
            yv_pred = V_net(X_val)
            L_val = F.mse_loss(yv_pred, V_val).item()
            sign_acc = ((yv_pred > 0) == (V_val > 0)).float().mean().item()
        cur_lr = opt.param_groups[0]["lr"]

        # Best-val checkpoint
        if L_val < best_val:
            best_val = L_val
            best_epoch = epoch
            best_state = copy.deepcopy(V_net.state_dict())

        if epoch % log_every == 0 or epoch == n_epochs - 1:
            history["epoch"].append(epoch)
            history["L_train"].append(L_train)
            history["L_val"].append(L_val)
            history["L_sobolev"].append(L_sob_train)
            history["L_curv"].append(L_curv_train)
            history["sign_acc"].append(sign_acc)
            history["lr"].append(cur_lr)
            sob_str = f"  L_sob={L_sob_train:.5f}" if use_sobolev else ""
            cur_str = f"  L_curv={L_curv_train:.5f}" if use_curv else ""
            print(f"  ep {epoch:4d}: L_train={L_train:.5f}  "
                  f"L_val={L_val:.5f}{sob_str}{cur_str}  "
                  f"sign_acc={100*sign_acc:.1f}%  lr={cur_lr:.2e}")

    # Restore best-val state for inference
    if best_state is not None:
        V_net.load_state_dict(best_state)
        print(f"  Restored best-val checkpoint from epoch {best_epoch} "
              f"(val MSE = {best_val:.5f})")
    print(f"  Supervised training done in {time.time() - t0:.1f}s")
    return history


# -----------------------------------------------------------------------------
# 4. Inference rollout (region-routed safety filter)
# -----------------------------------------------------------------------------
def rollout_filtered(f_theta, V_net, V_ICNN, x0, x_star_t, x_obs_t, r_t,
                     c_star, dt=0.005, n_steps=2000, device="cpu",
                     filtered=True, gamma_cbf=1.0, slack_w=1e3,
                     c_V=0.5, w_clf=100.0, use_clf=True,
                     cbf_buffer=0.1):
    update_projection_goal(f_theta, x_star_t)

    x_obs_np = x_obs_t.cpu().numpy()
    r_np = r_t.cpu().numpy()
    x_star_np = x_star_t.cpu().numpy()

    x = x0.copy()
    traj = [x.copy()]
    V_hist, s_hist, h_hist, in_A_hist, delta_hist, filt_count = [], [], [], [], [], 0

    for step in range(n_steps):
        x_t = torch.tensor(x, dtype=torch.float32, device=device).unsqueeze(0)
        if filtered:
            u, delta, V_val, s_raw, in_A = safety_filter(
                f_theta, V_net, V_ICNN, x_t, x_obs_t, r_t, c_star, x_star_t,
                gamma_cbf=gamma_cbf, slack_w=slack_w,
                c_V=c_V, w_clf=w_clf, use_clf=use_clf,
                cbf_buffer=cbf_buffer)
            x_dot = u.squeeze(0).cpu().numpy()
            V_hist.append(V_val.item())
            s_hist.append(s_raw.item())
            in_A_hist.append(bool(in_A.item()))
            delta_hist.append(float(delta.squeeze(0).norm().item()))
            # Filter "active" = projection actually changed u (margin < 0)
            if s_raw.item() + gamma_cbf * V_val.item() < 0:
                filt_count += 1
        else:
            x_t_grad = x_t.requires_grad_(True)
            with torch.enable_grad():
                x_dot = f_theta(None, x_t_grad).squeeze(0).detach().cpu().numpy()
            with torch.no_grad():
                # Same region routing for logging consistency
                c_x = V_ICNN(x_t.detach(),
                             x_star_t.unsqueeze(0)).item()
                in_A_step = c_x < c_star
                if in_A_step:
                    V_val = float(np.linalg.norm((x - x_obs_np) / r_np) - 1.0)
                else:
                    V_val = V_net(x_t.detach()).item()
            V_hist.append(V_val)
            s_hist.append(0.0)
            in_A_hist.append(in_A_step)
            delta_hist.append(0.0)

        h_hist.append(float(np.linalg.norm((x - x_obs_np) / r_np) - 1.0))
        x = x + x_dot * dt
        traj.append(x.copy())
        if np.linalg.norm(x - x_star_np) < 0.05:
            break

    return {
        "trajectory": np.array(traj),
        "V_history": np.array(V_hist),
        "s_history": np.array(s_hist),
        "h_history": np.array(h_hist),
        "in_A_history": np.array(in_A_hist),
        "delta_norm_history": np.array(delta_hist),
        "n_steps": len(V_hist),
        "filter_active_rate": filt_count / max(len(V_hist), 1),
    }


# -----------------------------------------------------------------------------
# 5. Visualization (Region A + Region B composed)
# -----------------------------------------------------------------------------
def composed_value_field(V_net, V_ICNN, x_star, x_obs, r, c_star,
                          x_lo, x_hi, n=120, device="cpu"):
    """V on a grid: closed-form Region A + learned V_θ in Region B."""
    gx = torch.linspace(x_lo[0].item(), x_hi[0].item(), n, device=device)
    gy = torch.linspace(x_lo[1].item(), x_hi[1].item(), n, device=device)
    GX, GY = torch.meshgrid(gx, gy, indexing="xy")
    pts = torch.stack([GX.ravel(), GY.ravel()], dim=-1)

    with torch.no_grad():
        c_pts = V_ICNN(pts, x_star.unsqueeze(0).expand_as(pts)).squeeze(-1)
        in_A = c_pts < c_star
        V_a = safety_h(pts, x_obs, r)
        V_b = V_net(pts)
        V = torch.where(in_A, V_a, V_b)

    return (GX.cpu().numpy(), GY.cpu().numpy(),
            V.cpu().numpy().reshape(n, n),
            in_A.cpu().numpy().reshape(n, n),
            c_pts.cpu().numpy().reshape(n, n))


def plot_results(results, x_obs_norm, r_vec_norm, obs_radius_raw,
                  V_net, V_ICNN, x_star_t, x_obs_t, r_t, c_star,
                  x_star_np, mean, std,
                  demos_pos_raw, x_lo, x_hi,
                  shape_name, output_dir, prefix,
                  history=None, val_metrics=None, device="cpu"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    goal_raw = x_star_np * std + mean
    obs_raw = x_obs_norm * std + mean

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    # Per-IC colors; linestyle distinguishes baseline vs filtered.
    n_ic = max(len(rl) for rl in results.values())
    if n_ic <= 10:
        ic_colors = [plt.cm.tab10(i) for i in range(n_ic)]
    else:
        ic_colors = [plt.cm.viridis(i / max(n_ic - 1, 1)) for i in range(n_ic)]
    linestyles = {"baseline": "--", "filtered": "-"}
    linewidths = {"baseline": 1.4, "filtered": 1.9}

    from matplotlib.lines import Line2D
    legend_handles = (
        [Line2D([0], [0], color=ic_colors[k], lw=2, label=f"IC {k}")
         for k in range(n_ic)]
        + [Line2D([0], [0], color="k", lw=2, ls="-",  label="filtered"),
           Line2D([0], [0], color="k", lw=2, ls="--", label="baseline")]
    )

    # (0,0) Trajectories in raw space — per-IC color
    ax = axes[0, 0]
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], "k-", alpha=0.15, lw=1)
    for label, res_list in results.items():
        for k, res in enumerate(res_list):
            traj_raw = res["trajectory"] * std + mean
            ax.plot(traj_raw[:, 0], traj_raw[:, 1],
                    linestyle=linestyles[label], color=ic_colors[k],
                    lw=linewidths[label], alpha=0.85)
            ax.plot(traj_raw[0, 0], traj_raw[0, 1], "o",
                    color=ic_colors[k], ms=6)
    circ = patches.Circle(obs_raw, obs_radius_raw, fill=True, facecolor="red",
                          edgecolor="darkred", lw=2, alpha=0.2)
    ax.add_patch(circ)
    ax.plot(obs_raw[0], obs_raw[1], "r+", ms=12, mew=2)
    ax.plot(goal_raw[0], goal_raw[1], "r*", ms=18,
            markeredgecolor="black", markeredgewidth=1.5)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title(f"{shape_name}: V-filtered vs baseline", fontweight="bold")
    ax.legend(handles=legend_handles, fontsize=8, loc="best", ncol=2)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

    # (0,1) Composed V field with Region A/B boundary
    ax = axes[0, 1]
    GX, GY, V_grid, in_A_grid, _ = composed_value_field(
        V_net, V_ICNN, x_star_t, x_obs_t, r_t, c_star,
        x_lo, x_hi, n=120, device=device)
    levels = np.linspace(np.percentile(V_grid, 2),
                         np.percentile(V_grid, 98), 30)
    cf = ax.contourf(GX, GY, V_grid, levels=levels, cmap="RdYlGn",
                     extend="both")
    ax.contour(GX, GY, V_grid, levels=[0], colors="black", linewidths=1.8)
    # Region A/B boundary (V_ICNN = c*)
    ax.contour(GX, GY, in_A_grid.astype(float), levels=[0.5],
               colors="cyan", linewidths=1.5, linestyles="--")
    for label, res_list in results.items():
        for k, res in enumerate(res_list):
            ax.plot(res["trajectory"][:, 0], res["trajectory"][:, 1],
                    linestyle=linestyles[label], color=ic_colors[k],
                    lw=linewidths[label], alpha=0.85)
    obs_ell = patches.Ellipse(x_obs_norm, 2 * r_vec_norm[0], 2 * r_vec_norm[1],
                              fill=False, edgecolor="black", lw=2, ls="--")
    ax.add_patch(obs_ell)
    ax.plot(x_star_np[0], x_star_np[1], "k*", ms=14)
    ax.set_xlabel(r"$x_1$ (norm)")
    ax.set_ylabel(r"$x_2$ (norm)")
    ax.set_title(r"Composed $V$  "
                 r"(black: $V=0$,  cyan dashed: Region A/B boundary)",
                 fontweight="bold")
    ax.legend(handles=legend_handles, fontsize=8, loc="best", ncol=2)
    ax.set_aspect("equal")
    plt.colorbar(cf, ax=ax)

    # (0,2) V_θ-only field (Region B network output everywhere)
    ax = axes[0, 2]
    pts = torch.stack([torch.from_numpy(GX.ravel()).float(),
                        torch.from_numpy(GY.ravel()).float()],
                       dim=-1).to(device)
    with torch.no_grad():
        V_b_grid = V_net(pts).cpu().numpy().reshape(GX.shape)
    cf2 = ax.contourf(GX, GY, V_b_grid, levels=30, cmap="viridis")
    ax.contour(GX, GY, in_A_grid.astype(float), levels=[0.5],
               colors="white", linewidths=1.5, linestyles="--")
    ax.add_patch(patches.Ellipse(
        x_obs_norm, 2 * r_vec_norm[0], 2 * r_vec_norm[1],
        fill=False, edgecolor="white", lw=2, ls="--"))
    ax.plot(x_star_np[0], x_star_np[1], "w*", ms=14)
    ax.set_xlabel(r"$x_1$ (norm)")
    ax.set_ylabel(r"$x_2$ (norm)")
    ax.set_title(r"Raw $V_\theta(x)$ network output (incl. Region A)",
                 fontweight="bold")
    ax.set_aspect("equal")
    plt.colorbar(cf2, ax=ax)

    # (1,0) V along each rollout — per-IC color, baseline dashed / filtered solid
    ax = axes[1, 0]
    for label, res_list in results.items():
        for k, res in enumerate(res_list):
            ax.plot(res["V_history"],
                    linestyle=linestyles[label], color=ic_colors[k],
                    lw=linewidths[label], alpha=0.85)
    ax.axhline(0, color="red", ls=":", lw=1.2)
    ax.set_xlabel("step")
    ax.set_ylabel(r"$V(x_t)$")
    ax.set_title(r"$V$ along each rollout", fontweight="bold")
    ax.legend(handles=legend_handles, fontsize=8, loc="best", ncol=2)
    ax.grid(alpha=0.3)

    # (1,1) safety h along each rollout
    ax = axes[1, 1]
    for label, res_list in results.items():
        for k, res in enumerate(res_list):
            ax.plot(res["h_history"],
                    linestyle=linestyles[label], color=ic_colors[k],
                    lw=linewidths[label], alpha=0.85)
    ax.axhline(0, color="red", ls=":", lw=1.2)
    ax.set_xlabel("step")
    ax.set_ylabel(r"$h(x_t)$")
    ax.set_title("Safety distance along each rollout", fontweight="bold")
    ax.legend(handles=legend_handles, fontsize=8, loc="best", ncol=2)
    ax.grid(alpha=0.3)

    # (1,2) Training curves
    ax = axes[1, 2]
    if history is not None:
        ax.semilogy(history["epoch"], history["L_train"], label="train MSE")
        ax.semilogy(history["epoch"], history["L_val"], label="val MSE")
        ax.set_xlabel("epoch")
        ax.set_ylabel("MSE (log)")
        ax.set_title("V_θ supervised training", fontweight="bold")
        ax.legend()
        ax.grid(alpha=0.3, which="both")
        if val_metrics is not None:
            ax.text(0.02, 0.02,
                    f"final val MSE: {val_metrics['mse']:.4f}\n"
                    f"sign accuracy: {100*val_metrics['sign_acc']:.1f}%",
                    transform=ax.transAxes, fontsize=10,
                    verticalalignment="bottom",
                    bbox=dict(facecolor="white", alpha=0.8))

    fig.suptitle(f"Stage-2 (HJB, supervised) — {shape_name}    prefix={prefix}",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = Path(output_dir) / f"{prefix}_stage2_value.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# -----------------------------------------------------------------------------
# 5b. CBF-only ablation plot
# -----------------------------------------------------------------------------
def plot_cbf_only(res_base_list, res_cbf_list,
                  x_obs_norm, r_vec_norm, obs_radius_raw,
                  x_star_np, mean, std,
                  demos_pos_raw,
                  shape_name, output_dir, prefix):
    """Standalone trajectory + h(t) figure for the CLF-removed (CBF-only) rollouts.

    Each IC contributes two lines in matching color: baseline (dashed) and
    CBF-only (solid).  No CLF constraint is applied — safety projection uses
    only ∇V_θ from the HJB-trained value function.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    goal_raw = x_star_np * std + mean
    obs_raw = x_obs_norm * std + mean

    n_ic = max(len(res_base_list), len(res_cbf_list))
    ic_colors = ([plt.cm.tab10(i) for i in range(n_ic)] if n_ic <= 10
                 else [plt.cm.viridis(i / max(n_ic - 1, 1)) for i in range(n_ic)])
    from matplotlib.lines import Line2D
    legend_handles = (
        [Line2D([0], [0], color=ic_colors[k], lw=2, label=f"IC {k}")
         for k in range(n_ic)]
        + [Line2D([0], [0], color="k", lw=2, ls="-",  label="cbf-only"),
           Line2D([0], [0], color="k", lw=2, ls="--", label="baseline")]
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Trajectories in raw space
    ax = axes[0]
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], "k-", alpha=0.15, lw=1)
    for series, ls, lw in [(res_base_list, "--", 1.4),
                            (res_cbf_list,  "-",  1.9)]:
        for k, res in enumerate(series):
            traj_raw = res["trajectory"] * std + mean
            ax.plot(traj_raw[:, 0], traj_raw[:, 1],
                    linestyle=ls, color=ic_colors[k], lw=lw, alpha=0.85)
            ax.plot(traj_raw[0, 0], traj_raw[0, 1], "o",
                    color=ic_colors[k], ms=6)
    circ = patches.Circle(obs_raw, obs_radius_raw, fill=True, facecolor="red",
                          edgecolor="darkred", lw=2, alpha=0.2)
    ax.add_patch(circ)
    ax.plot(obs_raw[0], obs_raw[1], "r+", ms=12, mew=2)
    ax.plot(goal_raw[0], goal_raw[1], "r*", ms=18,
            markeredgecolor="black", markeredgewidth=1.5)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title(f"{shape_name}: CBF-only (CLF removed) vs baseline",
                 fontweight="bold")
    ax.legend(handles=legend_handles, fontsize=8, loc="best", ncol=2)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

    # h(t) along each rollout
    ax = axes[1]
    for series, ls, lw in [(res_base_list, "--", 1.4),
                            (res_cbf_list,  "-",  1.9)]:
        for k, res in enumerate(series):
            ax.plot(res["h_history"],
                    linestyle=ls, color=ic_colors[k], lw=lw, alpha=0.85)
    ax.axhline(0, color="red", ls=":", lw=1.2)
    ax.set_xlabel("step")
    ax.set_ylabel(r"$h(x_t)$")
    ax.set_title("Safety distance along each rollout (CBF-only)",
                 fontweight="bold")
    ax.legend(handles=legend_handles, fontsize=8, loc="best", ncol=2)
    ax.grid(alpha=0.3)

    fig.suptitle(f"Stage-2 ablation — CBF-only safety filter "
                 f"(no CLF) — {shape_name}    prefix={prefix}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = Path(output_dir) / f"{prefix}_stage2_cbf_only.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# -----------------------------------------------------------------------------
# 5c. 3D plot: CBF projection magnitude along the CBF-only rollouts
# -----------------------------------------------------------------------------
def plot_cbf_delta_3d(res_cbf_list,
                      x_obs_norm, r_vec_norm, obs_radius_raw,
                      x_star_np, mean, std,
                      shape_name, output_dir, prefix):
    """3D curve per IC: (x1, x2, ‖δ‖) along the CBF-only rollout.

    Height = ‖u − f‖ at each step, i.e. how much the safety projection moved
    the commanded velocity off the unfiltered f_θ direction.  Zero where the
    filter was inactive (V ≥ cbf_buffer).
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers projection)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    goal_raw = x_star_np * std + mean
    obs_raw = x_obs_norm * std + mean

    n_ic = len(res_cbf_list)
    ic_colors = ([plt.cm.tab10(i) for i in range(n_ic)] if n_ic <= 10
                 else [plt.cm.viridis(i / max(n_ic - 1, 1)) for i in range(n_ic)])

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")

    z_max = 0.0
    for k, res in enumerate(res_cbf_list):
        traj_raw = res["trajectory"] * std + mean
        d = res["delta_norm_history"]
        # trajectory has n_steps+1 points; delta_norm has n_steps. Pair by step.
        n = min(len(traj_raw), len(d))
        ax.plot(traj_raw[:n, 0], traj_raw[:n, 1], d[:n],
                color=ic_colors[k], lw=2.0, alpha=0.9, label=f"IC {k}")
        ax.scatter(traj_raw[0, 0], traj_raw[0, 1], d[0] if n > 0 else 0.0,
                   color=ic_colors[k], s=30, depthshade=False)
        if n > 0:
            z_max = max(z_max, float(d[:n].max()))

    # Obstacle disk + goal at z=0 for spatial reference.
    theta = np.linspace(0, 2 * np.pi, 80)
    ox = obs_raw[0] + obs_radius_raw * np.cos(theta)
    oy = obs_raw[1] + obs_radius_raw * np.sin(theta)
    ax.plot(ox, oy, np.zeros_like(ox), color="darkred", lw=1.5, alpha=0.7)
    ax.scatter([obs_raw[0]], [obs_raw[1]], [0.0],
               color="red", marker="+", s=120)
    ax.scatter([goal_raw[0]], [goal_raw[1]], [0.0],
               color="red", marker="*", s=180,
               edgecolors="black", linewidths=1.0)

    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_zlabel(r"$\|\delta\| = \|u - f\|$")
    ax.set_title(f"{shape_name}: CBF projection magnitude along CBF-only "
                 f"rollouts", fontweight="bold")
    if z_max > 0:
        ax.set_zlim(0, z_max * 1.1)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    out = Path(output_dir) / f"{prefix}_stage2_cbf_delta_3d.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# -----------------------------------------------------------------------------
# 5d. 2×1 3D plot: composed V surface + V along CBF-only trajectories
# -----------------------------------------------------------------------------
def plot_cbf_value_3d(res_cbf_list, V_net, V_ICNN,
                       x_star_t, x_obs_t, r_t, c_star,
                       x_lo, x_hi,
                       shape_name, output_dir, prefix, device="cpu"):
    """2×1 figure (rows): top = composed V(x) as a 3D surface with CBF-only
    trajectories overlaid at z = V(x_t); bottom = the same trajectories in
    (x_1, x_2, V) space without the surface, for clarity.
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    GX, GY, V_grid, _, _ = composed_value_field(
        V_net, V_ICNN, x_star_t, x_obs_t, r_t, c_star,
        x_lo, x_hi, n=80, device=device)

    n_ic = len(res_cbf_list)
    ic_colors = ([plt.cm.tab10(i) for i in range(n_ic)] if n_ic <= 10
                 else [plt.cm.viridis(i / max(n_ic - 1, 1)) for i in range(n_ic)])

    fig = plt.figure(figsize=(11, 14))

    # Top: V surface + trajectory overlays
    ax_top = fig.add_subplot(2, 1, 1, projection="3d")
    ax_top.plot_surface(GX, GY, V_grid, cmap="RdYlGn",
                        alpha=0.55, linewidth=0, antialiased=True,
                        rstride=2, cstride=2)
    for k, res in enumerate(res_cbf_list):
        traj = res["trajectory"]
        Vh = res["V_history"]
        n = min(len(traj), len(Vh))
        ax_top.plot(traj[:n, 0], traj[:n, 1], Vh[:n],
                    color=ic_colors[k], lw=2.0, alpha=0.95, label=f"IC {k}")
        ax_top.scatter(traj[0, 0], traj[0, 1], Vh[0] if n > 0 else 0.0,
                       color=ic_colors[k], s=30, depthshade=False)
    ax_top.set_xlabel(r"$x_1$ (norm)")
    ax_top.set_ylabel(r"$x_2$ (norm)")
    ax_top.set_zlabel(r"$V(x)$")
    ax_top.set_title(f"{shape_name}: composed $V$ surface + CBF-only "
                     f"trajectories", fontweight="bold")
    ax_top.legend(fontsize=8, loc="best")

    # Bottom: trajectories alone in (x1, x2, V)
    ax_bot = fig.add_subplot(2, 1, 2, projection="3d")
    z_max = 0.0
    for k, res in enumerate(res_cbf_list):
        traj = res["trajectory"]
        Vh = res["V_history"]
        n = min(len(traj), len(Vh))
        ax_bot.plot(traj[:n, 0], traj[:n, 1], Vh[:n],
                    color=ic_colors[k], lw=2.0, alpha=0.95, label=f"IC {k}")
        ax_bot.scatter(traj[0, 0], traj[0, 1], Vh[0] if n > 0 else 0.0,
                       color=ic_colors[k], s=30, depthshade=False)
        if n > 0:
            z_max = max(z_max, float(np.abs(Vh[:n]).max()))
    # V = 0 reference plane (obstacle boundary in value space)
    if n_ic > 0:
        x_min, x_max = x_lo[0].item(), x_hi[0].item()
        y_min, y_max = x_lo[1].item(), x_hi[1].item()
        xx, yy = np.meshgrid([x_min, x_max], [y_min, y_max])
        ax_bot.plot_surface(xx, yy, np.zeros_like(xx),
                            color="red", alpha=0.10, linewidth=0)
    ax_bot.set_xlabel(r"$x_1$ (norm)")
    ax_bot.set_ylabel(r"$x_2$ (norm)")
    ax_bot.set_zlabel(r"$V(x_t)$")
    ax_bot.set_title(r"$V$ along CBF-only trajectories "
                     r"(red plane: $V=0$ obstacle boundary)",
                     fontweight="bold")
    ax_bot.legend(fontsize=8, loc="best")

    fig.tight_layout()
    out = Path(output_dir) / f"{prefix}_stage2_cbf_value_3d.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# -----------------------------------------------------------------------------
# 6. Main
# -----------------------------------------------------------------------------
def run(shape, data_dir, ckpt_dir, results_dir,
        hidden_dim, lyap_type, ckpt_prefix, stage1_alpha,
        n_samples, n_epochs, batch, lr, val_frac,
        eps_conv, alpha_override, kappa_override, dt,
        n_steps, obs_center_raw, obs_radius_raw,
        cache_data, activation, gamma_cbf, slack_w,
        c_V, w_clf, use_clf, cbf_buffer,
        sobolev_weight, sobolev_eps, curvature_weight, device):

    print(f"\n{'='*70}\nStage 2 (HJB, supervised) — {shape}\n{'='*70}")

    f_theta, V_phi, ckpt_prefix = load_stage1(
        shape, ckpt_dir, hidden_dim, lyap_type, ckpt_prefix=ckpt_prefix,
        alpha=stage1_alpha, device=device)
    print(f"  Stage-1 loaded ({lyap_type}, h={hidden_dim}).")

    demos_pos_raw, _, _, _ = load_lasa_raw(shape, data_dir)
    pos_norm, _, goal_norm = load_lasa_numpy(shape, data_dir)
    all_pos = np.vstack(demos_pos_raw)
    mean = all_pos.mean(axis=0)
    std = all_pos.std(axis=0) + 1e-8

    # Tensors
    x_star_t = torch.tensor(goal_norm, dtype=torch.float32, device=device)
    pos_t = torch.tensor(pos_norm, dtype=torch.float32, device=device)
    margin = 0.5
    x_lo = torch.tensor(
        [pos_t[:, 0].min() - margin, pos_t[:, 1].min() - margin], device=device)
    x_hi = torch.tensor(
        [pos_t[:, 0].max() + margin, pos_t[:, 1].max() + margin], device=device)

    # Obstacle (raw → normalized)
    obs_raw = np.asarray(obs_center_raw, dtype=np.float64)
    x_obs_norm_np = (obs_raw - mean) / std
    r_vec_norm = np.asarray(obs_radius_raw / std, dtype=np.float64)
    x_obs_t = torch.tensor(x_obs_norm_np, dtype=torch.float32, device=device)
    r_t = torch.tensor(r_vec_norm, dtype=torch.float32, device=device)
    print(f"  Obstacle (raw):  center={obs_raw}, radius={obs_radius_raw}")
    print(f"  In norm space:   center={x_obs_norm_np}, r_vec={r_vec_norm}")

    # --- α / κ estimation ---
    print(f"\n  --- Estimating α, κ from Stage-1 ---")
    if alpha_override is not None:
        alpha_emp = alpha_override
        print(f"  α (override): {alpha_emp:.4f}")
    else:
        alpha_emp = estimate_alpha_empirical(
            f_theta, V_phi, x_star_t, pos_norm, dt=dt,
            fallback_alpha=stage1_alpha, device=device)
        # Sanity-check: empirical should be ≥ theoretical (faster convergence
        # than the conservative GES bound).  If smaller, fit is unreliable.
        if alpha_emp < stage1_alpha:
            print(f"  ⚠ α empirical ({alpha_emp:.4f}) < theoretical "
                  f"({stage1_alpha}); using theoretical")
            alpha_emp = stage1_alpha
        print(f"  α empirical: {alpha_emp:.4f}  "
              f"(theoretical α from Stage-1: {stage1_alpha})")

    if kappa_override is not None:
        kappa = kappa_override
        c1 = c2 = float("nan")
        print(f"  κ (override): {kappa:.4f}")
    else:
        kappa, c1, c2 = estimate_kappa(
            V_phi, x_star_t, x_lo, x_hi, n=4000, device=device)
        print(f"  κ empirical: {kappa:.4f}  (c1={c1:.4f}, c2={c2:.4f})")

    # --- Region threshold c* ---
    x_critical = compute_critical_point(x_star_t, x_obs_t, r_t)
    c_star = compute_c_star(V_phi, x_critical, x_star_t)
    print(f"  x_critical (norm): {x_critical.tolist()}")
    print(f"  c* = V_ICNN(x_critical) = {c_star:.4f}")

    # --- Training data (cache to disk) ---
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    cache_path = (Path(results_dir) /
                  f"{ckpt_prefix}_traindata_n{n_samples}"
                  f"_obs{obs_raw[0]:.1f}_{obs_raw[1]:.1f}"
                  f"_r{obs_radius_raw}.pt")
    if cache_data and cache_path.exists():
        print(f"\n  Loading cached training data: {cache_path}")
        blob = torch.load(cache_path, map_location=device)
        X, Vt, in_A_mask = blob["X"], blob["V_target"], blob["in_A"]
    else:
        print(f"\n  --- Generating training data (n={n_samples}) ---")
        X, Vt, in_A_mask = generate_training_data(
            f_theta, V_phi, x_star_t, x_obs_t, r_t, c_star,
            alpha_emp, kappa, eps_conv, n_samples,
            x_lo, x_hi, dt=dt, device=device)
        torch.save({"X": X, "V_target": Vt, "in_A": in_A_mask}, cache_path)
        print(f"  Cached training data → {cache_path}")

    # 80/20 split
    perm = torch.randperm(X.shape[0], device=device)
    n_val = int(val_frac * X.shape[0])
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    X_train, V_train = X[tr_idx], Vt[tr_idx]
    X_val, V_val = X[val_idx], Vt[val_idx]
    print(f"  Train: {len(tr_idx)},  Val: {len(val_idx)}")

    # --- Train V_θ ---
    print(f"\n  --- Training V_θ (supervised MSE, activation={activation}) ---")
    V_net = V_Net(state_dim=2, hidden=512, depth=2,
                  activation=activation, omega_0=30.0).to(device)
    history = train_supervised(V_net, X_train, V_train, X_val, V_val,
                                n_epochs=n_epochs, batch=batch, lr=lr,
                                sobolev_weight=sobolev_weight,
                                sobolev_eps=sobolev_eps,
                                curvature_weight=curvature_weight,
                                device=device)

    # Final val metrics
    with torch.no_grad():
        yp = V_net(X_val)
        val_mse = F.mse_loss(yp, V_val).item()
        val_sign = ((yp > 0) == (V_val > 0)).float().mean().item()
    val_metrics = {"mse": val_mse, "sign_acc": val_sign}

    ckpt_path = Path(results_dir) / f"{ckpt_prefix}_value_net.pt"
    torch.save({
        "V_net": V_net.state_dict(),
        "alpha_emp": alpha_emp, "kappa": kappa, "c_star": c_star,
        "x_obs_norm": x_obs_norm_np, "r_vec_norm": r_vec_norm,
        "obs_center_raw": obs_raw, "obs_radius_raw": obs_radius_raw,
        "val_metrics": val_metrics,
    }, ckpt_path)
    print(f"  Saved V_θ → {ckpt_path}")

    # --- Inference rollouts: one per demo IC ---
    n_rollouts = min(len(demos_pos_raw), 7)
    print(f"\n  --- Inference rollouts ({n_rollouts} ICs from demo starts) ---")
    res_base_list, res_filt_list, res_cbf_list = [], [], []
    print(f"  γ_cbf = {gamma_cbf},  slack_w = {slack_w},  "
          f"use_clf = {use_clf},  c_V = {c_V},  w_clf = {w_clf},  "
          f"cbf_buffer = {cbf_buffer}")
    for i in range(n_rollouts):
        x0_raw = demos_pos_raw[i][0]
        x0_norm = (x0_raw - mean) / std
        rb = rollout_filtered(
            f_theta, V_net, V_phi, x0_norm, x_star_t, x_obs_t, r_t, c_star,
            dt=dt, n_steps=n_steps, device=device, filtered=False,
            gamma_cbf=gamma_cbf, slack_w=slack_w,
            c_V=c_V, w_clf=w_clf, use_clf=use_clf,
            cbf_buffer=cbf_buffer)
        rf = rollout_filtered(
            f_theta, V_net, V_phi, x0_norm, x_star_t, x_obs_t, r_t, c_star,
            dt=dt, n_steps=n_steps, device=device, filtered=True,
            gamma_cbf=gamma_cbf, slack_w=slack_w,
            c_V=c_V, w_clf=w_clf, use_clf=use_clf,
            cbf_buffer=cbf_buffer)
        # CBF-only ablation: same V_θ, same gates, but CLF constraint dropped.
        rc = rollout_filtered(
            f_theta, V_net, V_phi, x0_norm, x_star_t, x_obs_t, r_t, c_star,
            dt=dt, n_steps=n_steps, device=device, filtered=True,
            gamma_cbf=gamma_cbf, slack_w=slack_w,
            c_V=c_V, w_clf=w_clf, use_clf=False,
            cbf_buffer=cbf_buffer)
        res_base_list.append(rb)
        res_filt_list.append(rf)
        res_cbf_list.append(rc)
        print(f"  IC {i}: baseline {rb['n_steps']:>4d} steps  min_h={rb['h_history'].min():+.3f}  |  "
              f"filtered {rf['n_steps']:>4d} steps  min_h={rf['h_history'].min():+.3f}  "
              f"filter {rf['filter_active_rate']:.0%}  RegionA {rf['in_A_history'].mean():.0%}  |  "
              f"cbf-only {rc['n_steps']:>4d} steps  min_h={rc['h_history'].min():+.3f}  "
              f"filter {rc['filter_active_rate']:.0%}")

    # Aggregate stats
    n_base_safe = sum(1 for r in res_base_list if r["h_history"].min() >= 0)
    n_filt_safe = sum(1 for r in res_filt_list if r["h_history"].min() >= 0)
    n_cbf_safe  = sum(1 for r in res_cbf_list  if r["h_history"].min() >= 0)
    print(f"\n  Summary: baseline safe {n_base_safe}/{n_rollouts}, "
          f"filtered safe {n_filt_safe}/{n_rollouts}, "
          f"cbf-only safe {n_cbf_safe}/{n_rollouts}")

    # --- Plot ---
    plot_results({"baseline": res_base_list, "filtered": res_filt_list},
                 x_obs_norm_np, r_vec_norm, obs_radius_raw,
                 V_net, V_phi, x_star_t, x_obs_t, r_t, c_star,
                 goal_norm, mean, std, demos_pos_raw, x_lo, x_hi,
                 shape, results_dir, ckpt_prefix,
                 history=history, val_metrics=val_metrics, device=device)

    # CBF-only ablation plot (CLF dropped, ∇V_θ-only safety projection).
    plot_cbf_only(res_base_list, res_cbf_list,
                  x_obs_norm_np, r_vec_norm, obs_radius_raw,
                  goal_norm, mean, std, demos_pos_raw,
                  shape, results_dir, ckpt_prefix)

    # 3D plot: projection magnitude ‖δ‖ along the CBF-only trajectories.
    plot_cbf_delta_3d(res_cbf_list,
                      x_obs_norm_np, r_vec_norm, obs_radius_raw,
                      goal_norm, mean, std,
                      shape, results_dir, ckpt_prefix)

    # 2×1 3D plot: composed V surface + V along CBF-only trajectories.
    plot_cbf_value_3d(res_cbf_list, V_net, V_phi,
                      x_star_t, x_obs_t, r_t, c_star,
                      x_lo, x_hi,
                      shape, results_dir, ckpt_prefix, device=device)


def parse_args():
    p = argparse.ArgumentParser(
        description="Stage-2 HJB (supervised reformulation): "
                    "Lyapunov-shadow decomposition + rollout-MSE training.")
    p.add_argument("--shape", default="Sshape")
    p.add_argument("--data-dir", default="./LASAHandwritingDataset/DataSet")
    p.add_argument("--checkpoint-dir", default="./checkpoint")
    p.add_argument("--results-dir", default="./results_value")

    # Stage-1 architecture (must match training)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--lyap-type", default="warped",
                   choices=["icnn", "posdef", "picnn", "warped"])
    p.add_argument("--ckpt-prefix", default=None)
    p.add_argument("--stage1-alpha", type=float, default=0.01)

    # Training-data generation
    p.add_argument("--n-samples", type=int, default=10000)
    p.add_argument("--eps-conv", type=float, default=0.05,
                   help="convergence threshold ε in T_max formula")
    p.add_argument("--alpha-empirical", type=float, default=None,
                   help="override empirical α (default: estimate from rollouts)")
    p.add_argument("--kappa", type=float, default=None,
                   help="override κ (default: estimate from V_ICNN samples)")
    p.add_argument("--no-cache", action="store_true",
                   help="regenerate training data even if cache file exists")

    # Supervised training
    p.add_argument("--n-epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--activation", default="relu",
                   choices=["relu", "sine", "tanh"],
                   help="V_θ activation (default: relu).  sine = SIREN.")
    p.add_argument("--sobolev-weight", type=float, default=0.0,
                   help="Sobolev penalty weight λ on E[‖∇V(x)−∇V(x+ε·η)‖²]. "
                        "0 disables the penalty (default).  Try 1e-3 to 1e-2.")
    p.add_argument("--sobolev-eps", type=float, default=0.02,
                   help="Finite-diff step ε for the Sobolev penalty.  "
                        "Default 0.02 (in normalized state coords).")
    p.add_argument("--curvature-weight", type=float, default=0.0,
                   help="Curvature penalty weight λ on E[‖∇²V‖²_F] (exact "
                        "Hessian Frobenius², no ε scaling).  0 disables "
                        "(default).  Try 1e-4 to 1e-2.  Stronger and more "
                        "reliable than --sobolev-weight; one extra backward "
                        "per state dimension.")

    # Inference
    p.add_argument("--dt", type=float, default=0.005)
    p.add_argument("--n-steps", type=int, default=2000)
    p.add_argument("--gamma-cbf", type=float, default=1.0,
                   help="CBF relaxation rate.  0 = strict ∇V·u≥0 (may freeze "
                        "trajectories); 1.0 default; larger = more permissive.")
    p.add_argument("--slack-w", type=float, default=1e3,
                   help="Slack penalty weight in the safety QP.  Large = "
                        "strict (no slack); 1e3 default; smaller = more "
                        "regularized projection at local minima of V.")
    p.add_argument("--no-clf", action="store_true",
                   help="Disable the auxiliary CLF on V_ICNN; revert to "
                        "CBF-only closed-form projection.")
    p.add_argument("--c-V", type=float, default=0.5,
                   help="CLF rate: V_ICNN should decay at rate ≥ c_V·V_ICNN. "
                        "Default 0.5.  Try ~α_empirical for tighter goal-pull.")
    p.add_argument("--w-clf", type=float, default=100.0,
                   help="CLF slack penalty.  Large = enforce CLF strictly; "
                        "smaller = let CBF dominate.  Default 100.")
    p.add_argument("--cbf-buffer", type=float, default=0.1,
                   help="Margin in the CBF: enforce V ≥ buffer (not just ≥ 0). "
                        "Absorbs Euler discretization error near boundary. "
                        "Default 0.1; try 0.0 (no margin) or 0.3 (more conservative).")

    # Round obstacle in raw space
    p.add_argument("--obs-center", type=float, nargs=2, required=True,
                   metavar=("X", "Y"))
    p.add_argument("--obs-radius", type=float, required=True)

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    run(args.shape, args.data_dir, args.checkpoint_dir, args.results_dir,
        args.hidden_dim, args.lyap_type, args.ckpt_prefix, args.stage1_alpha,
        args.n_samples, args.n_epochs, args.batch, args.lr, args.val_frac,
        args.eps_conv, args.alpha_empirical, args.kappa, args.dt,
        args.n_steps, args.obs_center, args.obs_radius,
        cache_data=not args.no_cache, activation=args.activation,
        gamma_cbf=args.gamma_cbf, slack_w=args.slack_w,
        c_V=args.c_V, w_clf=args.w_clf, use_clf=not args.no_clf,
        cbf_buffer=args.cbf_buffer,
        sobolev_weight=args.sobolev_weight,
        sobolev_eps=args.sobolev_eps,
        curvature_weight=args.curvature_weight,
        device=device)
