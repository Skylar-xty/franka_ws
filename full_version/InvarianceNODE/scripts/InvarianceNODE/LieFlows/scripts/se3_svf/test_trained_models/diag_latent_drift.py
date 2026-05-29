"""Diagnostic: check whether the open-loop SE(3) rollout (blue) stays on the
latent line z(t) = α(t) · z_0 / ||z_0|| · ||z_0||  (radial in latent space).

If yes, the blue and green curves should be set-equal — any visible shape
mismatch is integration drift and we need a tighter integrator.

If no, the policy / open-loop integration are inconsistent with the
latent-radial-decay assumption — convention bug.
"""

import os
import numpy as np
import torch

from liesvf import loading_models, riemannian_manifolds, dynamic_systems
from liesvf.network_models.tangent_inn import SE3_models
from liesvf.utils import load_torch_file, to_torch
from liesvf.kinematics import DarIASArm
from liesvf.riemannian_manifolds.liegroups.numpy import SE3 as SE3_np

DEVICE = 'cpu'
HERE = os.path.dirname(os.path.abspath(__file__))

Q_INITS = [
    np.array([ 0.2466,  1.234,    1.971,   -1.0153,  -1.81158, 0.20280, -1.17]),
    np.array([-0.6033,  1.202,    1.920,   -1.69,    -1.86,    0.078,   -1.19]),
    np.array([ 0.447,   1.116,    2.01,    -1.161,   -1.910,   0.403,   -1.209]),
    np.array([-0.3618,  1.089,    2.524,   -1.584,   -1.646,   0.085,   -1.209]),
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
    msvf.load_state_dict(load_torch_file(
        os.path.join(HERE, '..', 'dynamic_se3.pth'))['params'])
    msvf.eval()
    return msvf


def get_H_init(q):
    arm = DarIASArm()
    arm.update_kindyn(q)
    pos, R = arm.link_fk('R_endeffector_link')
    H = np.eye(4); H[:3, :3] = R; H[:3, 3] = pos
    return H


def reorth(H):
    R = H[:3, :3]
    U, _, Vh = np.linalg.svd(R)
    Ro = U @ Vh
    if np.linalg.det(Ro) < 0:
        Vh[-1, :] *= -1
        Ro = U @ Vh
    Hn = np.eye(4); Hn[:3, :3] = Ro; Hn[:3, 3] = H[:3, 3]
    return Hn


def main():
    msvf = build_msvf()
    H_origin_np = msvf.H_origin.detach().cpu().numpy()
    H_init = get_H_init(Q_INITS[3])

    # latent state at IC
    H_t = to_torch(H_init, device=DEVICE).float().unsqueeze(0)
    with torch.no_grad():
        x_hat_0 = msvf.manifold.LogMap(H_t, msvf.H_origin)
        z_0 = msvf.bijective_map(x_hat_0).detach().numpy().reshape(-1)
    z_0_dir = z_0 / np.linalg.norm(z_0)
    print('z_0 =', z_0)
    print('||z_0|| =', np.linalg.norm(z_0))

    # open-loop SE(3) rollout
    H = reorth(H_init.copy())
    dt = 1.0 / 240.0
    max_steps = 2500

    snaps = []  # (step, ||z||, cos_angle_with_z0_dir)
    for step in range(max_steps):
        H_t = to_torch(H, device=DEVICE).float()
        twist = msvf(H_t).detach().cpu().numpy().reshape(-1)

        # latent state at current pose
        with torch.no_grad():
            x_hat = msvf.manifold.LogMap(
                to_torch(H, device=DEVICE).float().unsqueeze(0), msvf.H_origin)
            z_t = msvf.bijective_map(x_hat).detach().numpy().reshape(-1)
        zn = np.linalg.norm(z_t)

        if step % 50 == 0 or step < 5:
            cos = float(np.dot(z_t, z_0_dir) / (zn + 1e-12))
            snaps.append((step, zn, cos, z_t.copy()))

        if zn < 1e-2:
            break

        delta = SE3_np.exp(twist * dt).as_matrix()
        H = reorth(delta @ H)

    print('\n=== Latent state along open-loop SE(3) rollout ===')
    print('  step    ||z||      cos(z, z0_dir)   z_components')
    for s, zn, cos, z in snaps:
        print('  {:4d}  {:8.4f}     {:+.4f}        [{}]'.format(
            s, zn, cos,
            ', '.join('{:+.3f}'.format(zi) for zi in z)))

    print('\nIf cos ≈ +1 throughout, the rollout stays on the latent line — ')
    print('shape difference is parametrization only.')
    print('If cos drifts (varies significantly), open-loop SE(3) Euler is')
    print('drifting off the latent line — Euler discretization error.')


if __name__ == '__main__':
    main()
