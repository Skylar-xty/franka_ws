"""Quick diagnostic: probe what gamma_theta, V_lock, and f_proj actually do
at a few representative phases. Reveals whether the model is busted or just
poorly tuned."""
import sys, argparse
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import numpy as np
import torch
from validate_periodic import load
from model_periodic import PhaseConditionedProjector

p = argparse.ArgumentParser()
p.add_argument('--ckpt', type=str, required=True)
args = p.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
f_net, gamma, V_lock, omega_0, train_args = load(args.ckpt, device)
proj = PhaseConditionedProjector(
    f_net, gamma, V_lock, omega_0,
    obs_centers=None, obs_radii=None,
    alpha=train_args['alpha'], alpha_cbf=train_args['alpha_cbf'],
    n_iter=train_args['cbf_n_iter'],
    h_cap=train_args['h_cap']).to(device)

phis = torch.tensor([0.0, np.pi/2, np.pi, 3*np.pi/2], device=device)
print(f"omega_0 = {omega_0},  alpha = {train_args['alpha']}")
print()
print(f"{'phi':>8}  {'gamma(phi)':>22}  {'V_lock at gamma':>16}  "
      f"{'f_proj at gamma':>22}  {'expected omega*gamma_prime':>26}")
print("-" * 110)

for p in phis:
    p_one = p.unsqueeze(0)
    g = gamma(p_one).detach().cpu().numpy()[0]
    gp = gamma.derivative(p_one).detach().cpu().numpy()[0]
    expected_v = omega_0 * gp

    # V at gamma(phi) — should be ~0
    x_gamma = gamma(p_one).detach().requires_grad_(True)
    phi_g = p_one.detach().requires_grad_(True)
    Vval = V_lock(x_gamma, phi_g).item()

    # f_proj at gamma(phi) — should be omega_0 * gamma_prime(phi) (tangent)
    x_in = gamma(p_one).detach().requires_grad_(True)
    phi_in = p_one.detach().requires_grad_(True)
    f = proj(x_in, phi_in).detach().cpu().numpy()[0]

    print(f"{p.item():>8.4f}  ({g[0]:>+8.4f}, {g[1]:>+8.4f})  "
          f"{Vval:>16.6f}  ({f[0]:>+8.4f}, {f[1]:>+8.4f})  "
          f"({expected_v[0]:>+8.4f}, {expected_v[1]:>+8.4f})")

print()
# Also check at OFF-cycle point: x = 1.5 * gamma(phi=0) = (1.5, 0), phi=pi/2
x_off = torch.tensor([[1.5, 0.0]], device=device).requires_grad_(True)
phi_off = torch.tensor([np.pi/2], device=device).requires_grad_(True)
f_off = proj(x_off, phi_off).detach().cpu().numpy()[0]
g_pi2 = gamma(torch.tensor([np.pi/2], device=device)).detach().cpu().numpy()[0]
gp_pi2 = gamma.derivative(torch.tensor([np.pi/2], device=device)).detach().cpu().numpy()[0]
expected_off = omega_0 * gp_pi2 - train_args['alpha'] * (np.array([1.5, 0.0]) - g_pi2)
print(f"f_proj at off-cycle x=(1.5, 0), phi=pi/2:  ({f_off[0]:+.4f}, {f_off[1]:+.4f})")
print(f"  expected (omega*gamma' - alpha*(x-gamma)): ({expected_off[0]:+.4f}, {expected_off[1]:+.4f})")
print(f"  gamma(pi/2) = ({g_pi2[0]:+.4f}, {g_pi2[1]:+.4f})  (should be near (0, 1) for unit circle)")
