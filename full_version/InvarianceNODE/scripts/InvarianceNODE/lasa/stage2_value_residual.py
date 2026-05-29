"""
Stage-2 variant: residual parameterization V_θ(x) = h(x) + φ_θ(x).

φ_θ is a smooth MLP residual.  Two structural wins over plain V_θ regression:

  1. Eliminates the Region A/B handoff discontinuity at inference: V_θ ≈ h
     in Region A by construction (φ_θ trains toward 0 there because the
     supervised target equals h there), so V_a = h and V_b ≈ h agree along
     the entire c* level set, not just at x_critical.

  2. Pushes most of the gradient mass onto the analytic ∇h.  The CBF
     projection δ ∝ ∇V then inherits clean obstacle-radial geometry from
     ∇h, with φ_θ providing only a small smooth correction.  Label-noise
     and Region-B watershed effects on ∇φ_θ have far less effect on the
     trajectory than they do on a from-scratch ∇V_θ.

Usage: same CLI as stage2_value.py.  Outputs to {results_dir}_residual/.
"""

import numpy as np
import torch
import torch.nn as nn

import stage2_value as base
from data_loader.data import load_lasa_raw
from value_model import V_Net as BaseVNet


class ResidualVNet(nn.Module):
    """V(x) = h(x) + φ_θ(x).

    Constructor signature matches BaseVNet so it can be drop-in
    monkey-patched into stage2_value.run().  Obstacle params are pulled
    from class-level slots populated by `register_obstacle` before the
    first instance is built.
    """

    _x_obs = None
    _r = None

    def __init__(self, state_dim=2, hidden=512, depth=2,
                 activation="tanh", omega_0=30.0):
        super().__init__()
        if ResidualVNet._x_obs is None or ResidualVNet._r is None:
            raise RuntimeError("ResidualVNet.register_obstacle(...) must be "
                               "called before construction.")
        self.phi = BaseVNet(state_dim=state_dim, hidden=hidden, depth=depth,
                            activation=activation, omega_0=omega_0)
        # Per-instance buffers so .to(device) moves them.
        self.register_buffer("x_obs", ResidualVNet._x_obs.clone())
        self.register_buffer("r",     ResidualVNet._r.clone())

    def forward(self, x):
        h = ((x - self.x_obs) / self.r).norm(dim=-1) - 1.0
        return h + self.phi(x)

    @classmethod
    def register_obstacle(cls, x_obs_norm, r_vec_norm):
        cls._x_obs = torch.as_tensor(x_obs_norm, dtype=torch.float32)
        cls._r     = torch.as_tensor(r_vec_norm, dtype=torch.float32)


def main():
    args = base.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[residual variant] Device: {device}")

    # Compute normalized obstacle params from data (same way base.run does)
    # so ResidualVNet has them before base.run constructs V_Net.
    demos_pos_raw, _, _, _ = load_lasa_raw(args.shape, args.data_dir)
    all_pos = np.vstack(demos_pos_raw)
    mean = all_pos.mean(axis=0)
    std = all_pos.std(axis=0) + 1e-8
    obs_raw = np.asarray(args.obs_center, dtype=np.float64)
    x_obs_norm = (obs_raw - mean) / std
    r_vec_norm = args.obs_radius / std

    ResidualVNet.register_obstacle(x_obs_norm, r_vec_norm)
    base.V_Net = ResidualVNet     # monkey-patch the V_Net symbol used in run()
    print(f"  Residual V_Net ON.  x_obs_norm={x_obs_norm}, r_vec_norm={r_vec_norm}")

    # Distinct output dir so we don't clobber the base-variant results.
    args.results_dir = args.results_dir.rstrip("/") + "_residual"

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
