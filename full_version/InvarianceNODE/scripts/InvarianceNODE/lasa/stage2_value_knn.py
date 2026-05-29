"""
Stage-2 variant: k-NN target smoothing on Region B labels.

After generate_training_data produces V_target = min_τ h(φ_τ(x_0)) for each
Region-B sample, replace each sample's label with the mean of its k nearest
neighbors' labels (in state space).  This Lipschitzifies the supervision at
the obstacle "watershed" — states from which the rollout barely clears one
side vs. the other — where the raw rollout-min is near-discontinuous in x_0
and contributes most of the V_θ gradient noise.

Region A labels (closed-form V = h) are left untouched: they're already
smooth and exact.

Usage: same CLI as stage2_value.py.  Tune k via the KNN_K constant below
(default 5).  Outputs to {results_dir}_knn{K}/ to keep cache + plots
distinct from the base run.
"""

import torch

import stage2_value as base


# ---- variant-specific knob -------------------------------------------------
KNN_K = 5  # number of neighbors (incl. self) to average for each Region-B label
# ---------------------------------------------------------------------------


def install_knn_smoothing(k):
    """Wrap base.generate_training_data with a post-hoc k-NN label smoother."""
    _orig = base.generate_training_data

    def patched(*args, **kwargs):
        X, V_target, in_A = _orig(*args, **kwargs)
        idx_B = torch.where(~in_A)[0]
        n_B = int(idx_B.numel())
        if n_B < k + 1:
            print(f"  [k-NN] only {n_B} Region-B samples (< k+1={k+1}); "
                  f"skipping smoothing")
            return X, V_target, in_A

        XB = X[idx_B]                              # (n_B, D)
        VB = V_target[idx_B]                       # (n_B,)
        # Pairwise distances, then top-k nearest indices (includes self).
        D = torch.cdist(XB, XB)                    # (n_B, n_B)
        _, nn_idx = D.topk(k, largest=False)       # (n_B, k)
        smoothed = VB[nn_idx].mean(dim=-1)         # (n_B,)
        delta = (smoothed - VB).abs()
        V_target[idx_B] = smoothed
        print(f"  [k-NN] smoothed {n_B} Region-B labels with k={k};  "
              f"|Δ| mean={delta.mean().item():.4f}, "
              f"max={delta.max().item():.4f}")
        return X, V_target, in_A

    base.generate_training_data = patched


def main():
    args = base.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[k-NN variant] Device: {device}, K={KNN_K}")

    install_knn_smoothing(KNN_K)
    args.results_dir = args.results_dir.rstrip("/") + f"_knn{KNN_K}"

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
