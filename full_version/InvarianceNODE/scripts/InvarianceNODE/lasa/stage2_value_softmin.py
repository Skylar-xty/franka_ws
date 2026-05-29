"""
Stage-2 variant: softmin instead of min over τ in the rollout target.

Replace
    V_target(x_0) = min_τ h(φ_τ(x_0))
with the soft (LogSumExp) min
    V_target(x_0) = -β · log Σ_τ exp(-h(φ_τ(x_0)) / β)

For any β > 0:
  • softmin ≤ min, so V_target is conservative (errs on the safe side).
  • softmin → min as β → 0; → mean as β → ∞.
  • softmin is Lipschitz in x_0 even when min is discontinuous (the obstacle
    watershed where two nearby x_0 land on opposite sides of the obstacle).

Implementation: maintain an online LogSumExp accumulator across rollout
steps via torch.logaddexp.  Region A targets are unchanged (closed-form V=h).

Usage: same CLI as stage2_value.py.  Tune β via the SOFTMIN_BETA constant
below (default 0.05; smaller = closer to true min, larger = smoother).
Outputs to {results_dir}_softmin{β}/ to keep cache + plots distinct.
"""

import time

import numpy as np
import torch

import stage2_value as base
from value_model import safety_h


# ---- variant-specific knob -------------------------------------------------
SOFTMIN_BETA = 0.05  # softmin temperature (state-space normalized units)
# ---------------------------------------------------------------------------


def update_projection_goal(f_theta, goal):
    f_theta._goal = goal


def generate_training_data_softmin(
        f_theta, V_ICNN, x_star, x_obs, r, c_star,
        alpha, kappa, eps_conv, n_samples,
        x_lo, x_hi, dt=0.005, T_cap=20.0,
        batch_rollout=128, device="cpu"):
    """Like base.generate_training_data, but the Region B target is the
    soft-min over τ (LSE) rather than the hard min."""

    update_projection_goal(f_theta, x_star)
    beta = float(SOFTMIN_BETA)
    if beta <= 0.0:
        raise ValueError(f"SOFTMIN_BETA must be > 0; got {beta}")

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
          f"— softmin rollout V_target (β={beta})")

    V_target = torch.empty(n_samples, device=device)

    # Region A unchanged
    if n_A > 0:
        V_target[in_A] = safety_h(X[in_A], x_obs, r)

    # Region B: softmin over the rollout
    if n_B > 0:
        idx_B = torch.where(~in_A)[0]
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
            n_steps_b = int(np.max(n_steps_per[ptr:ptr + batch_rollout]))

            # LSE accumulator initialized at h(x_0).
            h_init = safety_h(x, x_obs, r)
            lse = -h_init / beta             # log Σ exp(-h_τ/β) so far

            for _ in range(n_steps_b):
                x_t = x.requires_grad_(True)
                with torch.enable_grad():
                    x_dot = f_theta(None, x_t).detach()
                x = x.detach() + x_dot * dt
                h_now = safety_h(x, x_obs, r)
                lse = torch.logaddexp(lse, -h_now / beta)

            h_softmin = -beta * lse           # ≤ true min
            V_target[batch_idx] = h_softmin

            ptr += batch_rollout
            if ptr % (batch_rollout * 4) == 0 or ptr >= n_B:
                pct = 100 * ptr / n_B
                eta = (time.time() - t_start) / max(ptr, 1) * (n_B - ptr)
                print(f"    Region B softmin rollouts: {ptr}/{n_B} "
                      f"({pct:.0f}%)  eta {eta:.0f}s")

        print(f"  Region B done in {time.time() - t_start:.1f}s")

    return X.detach(), V_target.detach(), in_A.detach()


def main():
    args = base.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[softmin variant] Device: {device}, β={SOFTMIN_BETA}")

    base.generate_training_data = generate_training_data_softmin
    args.results_dir = args.results_dir.rstrip("/") + f"_softmin{SOFTMIN_BETA}"

    base.run(
        args.shape, args.data_dir, args.checkpoint_dir, args.results_dir,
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


if __name__ == "__main__":
    main()
