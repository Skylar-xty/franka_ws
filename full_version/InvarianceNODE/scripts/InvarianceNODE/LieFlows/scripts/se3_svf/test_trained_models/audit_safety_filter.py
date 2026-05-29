"""
Verification spot-checks for the workspace V-CBF safety filter.

Per the user-provided spec §13. Runs the three highest-signal checks:
  (1) Round-trip identity error of f_theta^{-1}(f_theta(x_hat)).
  (3) Alpha verification: print magnitudes of ScaledLinearDynamics output.
  (4) Autograd test: V is finite, grad_V is finite + non-zero near obstacle.

Run from the repo root:
    python scripts/se3_svf/test_trained_models/audit_safety_filter.py

Does NOT spin up PyBullet. Pure torch checks against the trained model.
"""

import os
import numpy as np
import torch

from liesvf import loading_models, riemannian_manifolds, dynamic_systems
from liesvf.network_models.tangent_inn import SE3_models
from liesvf.utils import load_torch_file
from liesvf.safety import WorkspaceVCBFWrapper


def build_msvf(device='cpu'):
    dirname = os.path.abspath(os.path.dirname(__file__) + '/../')
    load_file = os.path.join(dirname, 'dynamic_se3.pth')
    load_params = load_torch_file(load_file)

    manifold = riemannian_manifolds.SE3Map()
    dynamics = dynamic_systems.ScaledLinearDynamics(dim=6)
    bijective_mapping = SE3_models.SE3DynamicFlows()
    model = loading_models.MainManifoldModel(
        device=device, bijective_map=bijective_mapping,
        dynamics=dynamics, manifold=manifold,
    )
    msvf = model.get_msvf()
    msvf.load_state_dict(load_params['params'])
    msvf.eval()
    return msvf


def _round_trip(msvf, x_hat, label):
    with torch.no_grad():
        z = msvf.bijective_map(x_hat)
        x_recovered = msvf.bijective_map.inverse(z)
    err_max = (x_recovered - x_hat).abs().max().item()
    err_mean = (x_recovered - x_hat).abs().mean().item()
    print('   {:20s} max {:.3e}   mean {:.3e}'.format(label, err_max, err_mean))
    return err_max, err_mean


def check_round_trip(msvf, n_samples=8):
    print('\n=== (1) Round-trip identity: f_theta^-1(f_theta(x)) ?= x ===')
    torch.manual_seed(0)
    # Three input regimes: typical in-distribution (small scale), medium, large/random.
    _round_trip(msvf, 0.10 * torch.randn(n_samples, 6), 'scale=0.10 (small)')
    _round_trip(msvf, 0.30 * torch.randn(n_samples, 6), 'scale=0.30 (medium)')
    err_max, _ = _round_trip(msvf, 0.50 * torch.randn(n_samples, 6), 'scale=0.50 (large)')
    if err_max < 1e-2:
        print('   verdict            : OK  (inverse approximation acceptable)')
    elif err_max < 1e-1:
        print('   verdict            : MARGINAL')
    else:
        print('   verdict            : POOR (offset injection is load-bearing)')


def check_alpha(msvf, n_samples=8, scale=0.5):
    print('\n=== (3) Alpha verification: |dynamics(z)| / |z| ratio ===')
    torch.manual_seed(1)
    z = scale * torch.randn(n_samples, 6)
    with torch.no_grad():
        raw = msvf.dynamics(z)         # outward radial: sc(z) * z/||z||
    raw_norms = raw.norm(dim=-1)
    z_norms = z.norm(dim=-1)
    ratios = (raw_norms / z_norms).numpy()
    sc_values = raw_norms.numpy()      # since dynamics returns sc * (z/||z||), |dynamics| = sc
    print('   ||z|| range        : [{:.3f}, {:.3f}]'.format(z_norms.min(), z_norms.max()))
    print('   sc(z) values       : [{:.3f}, {:.3f}], mean {:.3f}'.format(
        sc_values.min(), sc_values.max(), sc_values.mean()))
    print('   sc(z)/||z|| ratios : [{:.3f}, {:.3f}], mean {:.3f}'.format(
        ratios.min(), ratios.max(), ratios.mean()))
    print('   note               : ScaledLinearDynamics is unit-speed radial '
          '(sc(z) constant magnitude, NOT exponential ż=-α·z).')
    print('                        For wrapper alpha_latent, use mean sc(z) ≈ {:.3f} '
          'as the time-rate.'.format(float(sc_values.mean())))


def check_autograd(msvf):
    print('\n=== (4) Autograd through V: V finite, grad_V finite + non-zero ===')
    # Pick an obstacle near a trajectory midpoint just for diagnostic.
    # Use an arbitrary z that's not at origin.
    torch.manual_seed(2)
    z0 = 0.3 * torch.randn(1, 6)

    obstacle_center = torch.tensor([0.45, -0.15, 1.0])  # arbitrary world-frame point
    wrapper = WorkspaceVCBFWrapper(
        base_dynamics=msvf.dynamics, msvf=msvf,
        center_world=obstacle_center, radius_world=0.05,
        alpha_v=2.0, beta_softmin=50.0,
        alpha_latent=1.0, eta=1e-2, n_tau=20,
        device='cpu', print_stride=0,
    )

    z_g = z0.clone().requires_grad_(True)
    V = wrapper.reachability_V(z_g)
    V_val = float(V.item())
    print('   V                  : {:+.4f}'.format(V_val))
    print('   V finite?          : {}'.format(np.isfinite(V_val)))

    grad_V, = torch.autograd.grad(V.sum(), z_g, create_graph=False)
    grad_norm = float(grad_V.norm())
    grad_finite = bool(torch.all(torch.isfinite(grad_V)).item())
    print('   ||grad_V||         : {:.4f}'.format(grad_norm))
    print('   grad_V finite?     : {}'.format(grad_finite))

    if not (np.isfinite(V_val) and grad_finite):
        print('   verdict            : FAIL (NaN or Inf in V or grad_V)')
    elif grad_norm < 1e-9:
        print('   verdict            : SUSPICIOUS (gradient ~0; V may not depend on z here)')
    else:
        print('   verdict            : OK')


if __name__ == '__main__':
    print('Loading trained SE3 mSVF model ...')
    msvf = build_msvf(device='cpu')
    check_round_trip(msvf)
    check_alpha(msvf)
    check_autograd(msvf)
    print('\nDone.')
