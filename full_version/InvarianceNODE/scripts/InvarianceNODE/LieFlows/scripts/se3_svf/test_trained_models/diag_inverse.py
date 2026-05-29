"""Diagnostic: isolate why the latent-line prediction (green dashed)
does not match the actual trajectory.

Runs four checks and prints results. No plotting.
"""

import os
import numpy as np
import torch

from liesvf import loading_models, riemannian_manifolds, dynamic_systems
from liesvf.network_models.tangent_inn import SE3_models
from liesvf.utils import load_torch_file, to_torch
from liesvf.kinematics import DarIASArm
from liesvf.safety.latent_cbf import _so3_left_jacobian

DEVICE = 'cpu'
HERE = os.path.dirname(os.path.abspath(__file__))

Q_INITS = [
    np.array([ 0.2466,  1.234,    1.971,   -1.0153,  -1.81158, 0.20280, -1.17]),
    np.array([-0.6033,  1.202,    1.920,   -1.69,    -1.86,    0.078,   -1.19]),
    np.array([ 0.447,   1.116,    2.01,    -1.161,   -1.910,   0.403,   -1.209]),
    np.array([-0.3618,  1.089,    2.524,   -1.584,   -1.646,   0.085,   -1.209]),
    np.array([ 0.50484, 1.3375860, 1.6416, -1.1276,  -1.81,    0.108,   -1.208]),
    np.array([-0.360,   1.231,    1.346,   -2.0469,  -1.845,   0.104,   -1.207]),
]


def build_msvf():
    manifold = riemannian_manifolds.SE3Map()
    dynamics = dynamic_systems.ScaledLinearDynamics(dim=6)
    bijective_mapping = SE3_models.SE3DynamicFlows()
    model = loading_models.MainManifoldModel(
        device=DEVICE, bijective_map=bijective_mapping,
        dynamics=dynamics, manifold=manifold,
    )
    msvf = model.get_msvf()
    sd = load_torch_file(os.path.join(HERE, '..', 'dynamic_se3.pth'))['params']
    print('=== state-dict keys mentioning "origin" ===')
    for k in sd.keys():
        if 'origin' in k.lower() or 'H_origin' in k:
            print('  ', k, '→', sd[k].shape if hasattr(sd[k], 'shape') else sd[k])
    msvf.load_state_dict(sd)
    msvf.eval()
    return msvf


def get_H_init_from_q(q):
    arm = DarIASArm()
    arm.update_kindyn(q)
    pos, R = arm.link_fk('R_endeffector_link')
    H = np.eye(4); H[:3, :3] = R; H[:3, 3] = pos
    return H


def expmap_position_world(x_hat, H_origin):
    """Replicates wrapper's t_local → world conversion."""
    rho = x_hat[:, :3]
    phi = x_hat[:, 3:]
    V = _so3_left_jacobian(phi)
    t_local = torch.matmul(V, rho.unsqueeze(-1)).squeeze(-1)        # (n, 3)
    R_o = H_origin[:3, :3].to(x_hat.dtype)
    t_o = H_origin[:3, 3].to(x_hat.dtype)
    return torch.matmul(t_local, R_o.transpose(-1, -2)) + t_o       # (n, 3)


def main():
    msvf = build_msvf()

    # --- Diagnostic 1: H_origin ---
    H_origin = msvf.H_origin
    print('\n=== Diagnostic 1: H_origin (after load_state_dict) ===')
    print(H_origin.detach().cpu().numpy())
    print('  goal position t_origin =', H_origin[:3, 3].detach().cpu().numpy())
    print('  R_origin det =', float(torch.det(H_origin[:3, :3])))

    # --- Diagnostic 2: inverse round-trip on small random x_hat ---
    print('\n=== Diagnostic 2: inverse round-trip (small random x_hat) ===')
    torch.manual_seed(0)
    for scale in [0.05, 0.2, 0.5, 1.0, 2.0]:
        x_hat_orig = torch.randn(4, 6) * scale
        z = msvf.bijective_map(x_hat_orig)
        x_hat_rec = msvf.bijective_map.inverse(z)
        err = (x_hat_rec - x_hat_orig).norm(dim=-1).mean().item()
        print('  scale={:.2f}  ||x_hat||={:.3f}  ||z||={:.3f}  recover_err={:.3e}'.format(
            scale, x_hat_orig.norm(dim=-1).mean().item(), z.norm(dim=-1).mean().item(), err))

    # --- Diagnostic 3: from trial 3 IC, does τ=0 land at IC? ---
    print('\n=== Diagnostic 3: trial 3 IC → wrapper position at τ=0 ===')
    trial_idx = 3
    H_ic = get_H_init_from_q(Q_INITS[trial_idx])
    print('  IC world position =', H_ic[:3, 3])
    H_t = to_torch(H_ic, device=DEVICE).float().unsqueeze(0)        # (1, 4, 4)

    # forward: world H → x_hat → z
    with torch.no_grad():
        x_hat_ic = msvf.manifold.LogMap(H_t, msvf.H_origin)         # (1, 6)
        z_ic = msvf.bijective_map(x_hat_ic)                          # (1, 6)
    print('  x_hat_ic =', x_hat_ic.numpy().reshape(-1))
    print('  ||x_hat_ic|| =', x_hat_ic.norm().item())
    print('  z_ic     =', z_ic.numpy().reshape(-1))
    print('  ||z_ic|| =', z_ic.norm().item())

    # inverse: z → x_hat_recovered
    with torch.no_grad():
        x_hat_rec = msvf.bijective_map.inverse(z_ic)                 # (1, 6)
    rt_err = (x_hat_rec - x_hat_ic).norm().item()
    print('  inverse round-trip err = {:.3e}'.format(rt_err))
    print('  x_hat_recovered =', x_hat_rec.numpy().reshape(-1))

    # ExpMap of recovered x_hat to world
    pos_at_tau0 = expmap_position_world(x_hat_rec, msvf.H_origin)
    pos_at_tau0_true = expmap_position_world(x_hat_ic, msvf.H_origin)
    print('  ExpMap(x_hat_recovered) world pos =', pos_at_tau0.numpy().reshape(-1))
    print('  ExpMap(x_hat_ic_true)   world pos =', pos_at_tau0_true.numpy().reshape(-1))
    print('  IC world position (expected)      =', H_ic[:3, 3])

    # --- Diagnostic 4: latent decay endpoints ---
    print('\n=== Diagnostic 4: τ=0 and τ=T_fin endpoints ===')
    alpha_latent = 1.15
    eta = 1e-2
    z_norm = z_ic.norm(dim=-1, keepdim=True).clamp_min(eta * 1.01)
    T_fin = (1.0 / alpha_latent) * torch.log(z_norm / eta)
    n_tau = 64
    ts = torch.linspace(0, 1, n_tau).unsqueeze(0)
    decay = torch.exp(-alpha_latent * (T_fin * ts))
    z_seq = (z_ic.unsqueeze(1) * decay.unsqueeze(-1)).squeeze(0)
    print('  T_fin =', T_fin.item(), '  ||z_0|| =', z_norm.item())
    print('  ||z_seq[0]||   =', z_seq[0].norm().item(),  '(should = ||z_ic||)')
    print('  ||z_seq[-1]||  =', z_seq[-1].norm().item(), '(should ≈ eta = {:.3f})'.format(eta))

    with torch.no_grad():
        x_hat_seq = msvf.bijective_map.inverse(z_seq)
    pos_seq = expmap_position_world(x_hat_seq, msvf.H_origin)
    print('  pos_seq[0]   =', pos_seq[0].numpy(),  '(should ≈ IC world =', H_ic[:3, 3], ')')
    print('  pos_seq[-1]  =', pos_seq[-1].numpy(), '(should ≈ goal =',
          msvf.H_origin[:3, 3].detach().cpu().numpy(), ')')
    print('  ||pos_seq[0]  − IC||   = {:.3e}'.format(
        np.linalg.norm(pos_seq[0].numpy() - H_ic[:3, 3])))
    print('  ||pos_seq[-1] − goal|| = {:.3e}'.format(
        np.linalg.norm(pos_seq[-1].numpy() - msvf.H_origin[:3, 3].detach().cpu().numpy())))

    # --- Diagnostic 5: pushforward consistency ---
    print('\n=== Diagnostic 5: pushforward(x_hat) vs forward bijection ===')
    with torch.enable_grad():
        z_p, J = msvf.bijective_map.pushforward(x_hat_ic.clone().requires_grad_(True))
    print('  z (forward bijection)    =', z_ic.numpy().reshape(-1))
    print('  z (pushforward)           =', z_p.detach().numpy().reshape(-1))
    print('  diff = {:.3e}'.format((z_p.detach() - z_ic).norm().item()))


if __name__ == '__main__':
    main()
