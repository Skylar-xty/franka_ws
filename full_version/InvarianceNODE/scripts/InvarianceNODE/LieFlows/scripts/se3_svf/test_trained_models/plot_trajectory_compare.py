"""Compare predictive trajectories to the actual rollout for one trial.

Three curves in 3D for the IC of trial SAFETY_TRIAL_INDEX:

  1. Latent-line prediction (Φ⁻¹(z₀·exp(-α·τ)))
     — what the wrapper's V "looks at" when deciding the future.
  2. Open-loop DS rollout (integrate body twist directly in SE(3))
     — what the policy itself wants the EE to do, no joint chain.
  3. Actual saved trajectory (from nominal_ee_paths_se3.npz)
     — what really happened in PyBullet under the no-safety run.

Plus the obstacle wireframe and IC/goal markers. Reads SAFETY_TRIAL_INDEX
and SAFETY_TRIAL_FRAC etc. from load_and_test.py so they stay in sync.

Run from the repo root:
    python scripts/se3_svf/test_trained_models/plot_trajectory_compare.py
"""

import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers '3d')

from liesvf import loading_models, riemannian_manifolds, dynamic_systems
from liesvf.network_models.tangent_inn import SE3_models
from liesvf.utils import load_torch_file, to_torch
from liesvf.kinematics import DarIASArm
from liesvf.riemannian_manifolds.liegroups.numpy import SE3 as SE3_np
from liesvf.safety.latent_cbf import _so3_left_jacobian

import load_and_test as cfg


DEVICE = 'cpu'
HERE = os.path.dirname(os.path.abspath(__file__))

# Match the q_inits list used by se3_test.py exactly. Copying inline avoids
# side effects from importing the test runner.
Q_INITS = [
    np.array([ 0.2466,  1.234,    1.971,   -1.0153,  -1.81158, 0.20280, -1.17]),
    np.array([-0.6033,  1.202,    1.920,   -1.69,    -1.86,    0.078,   -1.19]),
    np.array([ 0.447,   1.116,    2.01,    -1.161,   -1.910,   0.403,   -1.209]),
    np.array([-0.3618,  1.089,    2.524,   -1.584,   -1.646,   0.085,   -1.209]),
    np.array([ 0.50484, 1.3375860, 1.6416, -1.1276,  -1.81,    0.108,   -1.208]),
    np.array([-0.360,   1.231,    1.346,   -2.0469,  -1.845,   0.104,   -1.207]),
    np.array([ 0.645,   1.444,    1.256,   -0.7008,  -1.824,   0.1562,  -1.207]),
    np.array([ 0.6385,  1.439,    1.252,   -1.152,   -1.80,    0.160,   -1.207]),
    np.array([ 0.1602,  1.564,    1.147,   -1.163,   -1.8047,  0.195,   -1.2192]),
    np.array([ 0.2523,  1.634,    1.091,   -1.440,   -1.803,   0.1945,  -1.219]),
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


def get_H_init_from_q(q_init):
    """Forward-kinematics: joint config → 4×4 EE pose in world frame."""
    arm = DarIASArm()
    arm.update_kindyn(q_init)
    pos, R = arm.link_fk('R_endeffector_link')
    H = np.eye(4)
    H[:3, :3] = R
    H[:3, 3] = pos
    return H


def latent_line_positions(msvf, H_ee_init, n_samples=200, alpha=1.15, eta=1e-2):
    """Sample Φ⁻¹(z₀·exp(-α·τ)) for τ ∈ [0, T_fin]; ExpMap to world positions."""
    H_t = to_torch(H_ee_init, device=DEVICE).float().unsqueeze(0)

    # latent state at IC.  Use the plain forward (Φ) — pushforward also
    # builds J via autograd which fails outside enable_grad, and we don't
    # need J here.
    with torch.no_grad():
        x_hat_init = msvf.manifold.LogMap(H_t, msvf.H_origin)
        z = msvf.bijective_map(x_hat_init)                        # (1, 6)
    z = z.detach()

    # closed-form decay sampling
    z_norm = z.norm(dim=-1, keepdim=True).clamp_min(eta * 1.01)
    T_fin = (1.0 / alpha) * torch.log(z_norm / eta)              # (1, 1)
    ts = torch.linspace(0.0, 1.0, n_samples).unsqueeze(0)        # (1, n)
    decay = torch.exp(-alpha * (T_fin * ts))                     # (1, n)
    z_seq = (z.unsqueeze(1) * decay.unsqueeze(-1)).squeeze(0)    # (n, 6)

    # inverse-Φ + manual SE(3) ExpMap → world positions
    with torch.no_grad():
        x_hat_seq = msvf.bijective_map.inverse(z_seq)
    rho = x_hat_seq[:, :3]
    phi = x_hat_seq[:, 3:]
    V_jac = _so3_left_jacobian(phi)
    t_local = torch.matmul(V_jac, rho.unsqueeze(-1)).squeeze(-1)  # (n, 3)
    R_origin = msvf.H_origin[:3, :3].float()
    t_origin = msvf.H_origin[:3, 3].float()
    positions = torch.matmul(t_local, R_origin.transpose(-1, -2)) + t_origin
    return positions.numpy()


def _reorthogonalize_se3(H):
    """Project a near-SE(3) matrix back onto SE(3) by re-orthogonalising the
    rotation block via SVD. Prevents accumulated floating-point drift across
    many integration steps."""
    R = H[:3, :3]
    U, _, Vh = np.linalg.svd(R)
    R_ortho = U @ Vh
    if np.linalg.det(R_ortho) < 0:
        Vh[-1, :] *= -1
        R_ortho = U @ Vh
    H_new = np.eye(4)
    H_new[:3, :3] = R_ortho
    H_new[:3, 3] = H[:3, 3]
    return H_new


def open_loop_ds_positions(msvf, H_ee_init, dt=1.0/240.0,
                           max_steps=2500, conv_thresh=1e-3):
    """Roll out msvf in pose space by composing exp(twist·dt) with the current
    pose (Way 2: spatial-twist left-composition). This is what the *old*
    deployment did and what we now know is INCONSISTENT with how the policy
    was trained. Kept here as a reference curve.
    """
    H = _reorthogonalize_se3(H_ee_init.copy())
    positions = [H[:3, 3].copy()]

    H_origin_np = msvf.H_origin.detach().cpu().numpy()

    for step in range(max_steps):
        H_t = to_torch(H, device=DEVICE).float()
        # NOTE: cannot wrap in torch.no_grad() — `msvf` calls `pushforward`
        # which internally uses autograd to build the Jacobian J. We just
        # `.detach()` after to avoid retaining the graph.
        twist = msvf(H_t).detach().cpu().numpy().reshape(-1)  # (6,)

        Htl = np.linalg.solve(H_origin_np, H)
        x_hat_now = SE3_np.from_matrix(Htl, normalize=True).log()
        if np.linalg.norm(x_hat_now) < conv_thresh:
            break

        delta = SE3_np.exp(twist * dt).as_matrix()
        H = _reorthogonalize_se3(delta @ H)
        positions.append(H[:3, 3].copy())

    return np.asarray(positions)


def way1_deployment_positions(msvf, H_ee_init, dt=1.0/240.0,
                              max_steps=2500, conv_thresh=1e-3):
    """Roll out the policy under Way 1 — Euclidean Euler in x_hat coordinates,
    matching how the policy was trained. At each step:
        x_hat = LogMap(H_origin^{-1} · H)
        dx_hat = msvf(x_hat, already_tangent=True)
        x_hat_next = x_hat + dx_hat · dt
        H_next = H_origin · ExpMap(x_hat_next)
    This trace should overlap the latent-line prediction up to numerical
    precision (their underlying geometry is identical)."""
    H_origin_np = msvf.H_origin.detach().cpu().numpy()
    H_origin_inv = np.linalg.inv(H_origin_np)

    H = _reorthogonalize_se3(H_ee_init.copy())
    positions = [H[:3, 3].copy()]

    for step in range(max_steps):
        Htl = H_origin_inv @ H
        x_hat = SE3_np.from_matrix(Htl, normalize=True).log()        # (6,)
        if np.linalg.norm(x_hat) < conv_thresh:
            break

        x_hat_t = to_torch(x_hat[None, :], device=DEVICE).float()
        # already_tangent=True returns dx_hat directly (no Pullback).
        dx_hat = msvf(x_hat_t, already_tangent=True).detach().cpu().numpy().reshape(-1)

        x_hat_next = x_hat + dx_hat * dt
        H = _reorthogonalize_se3(H_origin_np @ SE3_np.exp(x_hat_next).as_matrix())
        positions.append(H[:3, 3].copy())

    return np.asarray(positions)


def reference_latent_positions(msvf, H_ee_init, alpha=1.15, dt=1.0/240.0,
                                max_steps=2500, conv_thresh=1e-3):
    """Roll out under the 'reference_latent' deployment. At each step:
        x_hat   = LogMap(H_origin^{-1} · H)
        z, J    = bijective_map.pushforward(x_hat)
        dz      = -alpha · z              (closed-form radial-linear decay)
        dx_hat  = J^{-1} @ dz             (pull back to x_hat tangent)
        twist   = Adj_{H_origin} @ dx_hat (spatial twist)
        H_next  = exp(twist · dt) · H     (left-composition)
    Naturally damps near the goal: ||dz|| = alpha · ||z|| → 0 as z → 0."""
    H_origin_np = msvf.H_origin.detach().cpu().numpy()
    H_origin_inv = np.linalg.inv(H_origin_np)
    Adj = SE3_np.from_matrix(H_origin_np, normalize=True).adjoint()  # (6, 6)

    H = _reorthogonalize_se3(H_ee_init.copy())
    positions = [H[:3, 3].copy()]

    for step in range(max_steps):
        Htl = H_origin_inv @ H
        x_hat_np = SE3_np.from_matrix(Htl, normalize=True).log()        # (6,)
        if np.linalg.norm(x_hat_np) < conv_thresh:
            break

        x_hat_t = to_torch(x_hat_np[None, :], device=DEVICE).float()
        x_hat_t.requires_grad_(True)
        z_t, J_t = msvf.bijective_map.pushforward(x_hat_t)
        dz_t = -alpha * z_t
        J_inv_t = torch.inverse(J_t)
        dx_hat_t = torch.einsum('bqx,bx->bq', J_inv_t, dz_t).squeeze(0)
        dx_hat = dx_hat_t.detach().cpu().numpy().reshape(-1)
        twist = Adj @ dx_hat                                            # (6,)
        delta = SE3_np.exp(twist * dt).as_matrix()
        H = _reorthogonalize_se3(delta @ H)
        positions.append(H[:3, 3].copy())

    return np.asarray(positions)


def v_pose_rollout_samples(msvf, H_ee_init, alpha=1.15, n_tau=32, eta=1e-2):
    """Build a minimal WorkspaceVCBFWrapper and call its
    `_workspace_positions_pose_rollout` to get the (n_tau+1) sample positions
    that V actually evaluates. These should lie on the same curve as the
    fine `reference_latent_positions` rollout (modulo BCH coarseness)."""
    from liesvf.safety import WorkspaceVCBFWrapper

    H_t = to_torch(H_ee_init, device=DEVICE).float().unsqueeze(0)
    with torch.no_grad():
        x_hat = msvf.manifold.LogMap(H_t, msvf.H_origin)
        z = msvf.bijective_map(x_hat).detach()

    wrapper = WorkspaceVCBFWrapper(
        base_dynamics=msvf.dynamics, msvf=msvf,
        center_world=np.zeros(3), radius_world=0.0,         # irrelevant for rollout
        alpha_v=1.0, beta_softmin=500.0,
        alpha_latent=alpha, eta=eta, n_tau=n_tau,
        cbf_method='linearized', cbf_dt=1./240.,
        v_mode='pose_rollout',
        device=DEVICE, print_stride=0,
    )
    positions = wrapper._workspace_positions_pose_rollout(z).detach().cpu().numpy()
    return positions


def main():
    msvf = build_msvf()
    print('msvf.H_origin =\n', msvf.H_origin.detach().cpu().numpy())

    trial_idx = cfg.SAFETY_TRIAL_INDEX
    q_init = Q_INITS[trial_idx]
    H_init = get_H_init_from_q(q_init)
    print('IC EE position (FK):', H_init[:3, 3])

    print('Computing latent-line prediction ...')
    latent_pred = latent_line_positions(msvf, H_init)

    print('Computing open-loop DS rollout (Way 2 — left-composition) ...')
    ds_rollout = open_loop_ds_positions(msvf, H_init)
    print('  rollout terminated after {} steps'.format(len(ds_rollout)))

    print('Computing Way-1 deployment rollout (Euclidean x_hat Euler) ...')
    way1_rollout = way1_deployment_positions(msvf, H_init)
    print('  rollout terminated after {} steps'.format(len(way1_rollout)))

    print('Computing reference-latent rollout (dz = -alpha*z, left-composition) ...')
    refl_rollout = reference_latent_positions(msvf, H_init,
                                              alpha=getattr(cfg, 'INTEGRATION_ALPHA_LATENT', 1.15))
    print('  rollout terminated after {} steps'.format(len(refl_rollout)))

    print('Computing V pose-rollout sample points (wrapper internals) ...')
    v_samples = v_pose_rollout_samples(
        msvf, H_init,
        alpha=getattr(cfg, 'INTEGRATION_ALPHA_LATENT', 1.15),
        n_tau=getattr(cfg, 'SAFETY_N_SAMPLES', 32),
    )
    print('  V sampled at {} points'.format(len(v_samples)))

    print('Loading saved actual trajectory ...')
    nominal_npz = os.path.join(HERE, 'nominal_ee_paths_se3.npz')
    actual = None
    if not os.path.exists(nominal_npz):
        print('  no nominal saved trajectories at {} — proceeding without "actual" trace.'.format(nominal_npz))
    else:
        saved = np.load(nominal_npz)
        target_key = 'trial_{}'.format(trial_idx)
        if target_key not in saved.files:
            if trial_idx < len(saved.files):
                target_key = saved.files[trial_idx]
            else:
                target_key = saved.files[0]
                print('  WARN: no key for trial {}; using {}'.format(trial_idx, target_key))
        actual = saved[target_key]
        print('  using key "{}" with shape {}'.format(target_key, actual.shape))

    # Obstacle (matches load_and_test.py logic). Use the saved nominal
    # trajectory if available; otherwise fall back to the Way-1 synthetic
    # rollout (which is what the policy will follow under the new deployment).
    if cfg.SAFETY_CENTER is not None:
        obs_center = np.asarray(cfg.SAFETY_CENTER, dtype=float)
    else:
        ref_path = actual if actual is not None else way1_rollout
        idx_along = int(np.clip(cfg.SAFETY_TRIAL_FRAC, 0, 1) * (len(ref_path) - 1))
        obs_center = np.asarray(ref_path[idx_along], dtype=float).copy()
    obs_radius = float(cfg.SAFETY_RADIUS)
    print('Obstacle center {} radius {}'.format(obs_center, obs_radius))

    # === Plot ===
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(ds_rollout[:, 0], ds_rollout[:, 1], ds_rollout[:, 2],
            color='C0', linewidth=2.0, label='Way 2: open-loop DS (left-composition)')
    ax.plot(way1_rollout[:, 0], way1_rollout[:, 1], way1_rollout[:, 2],
            color='C3', linewidth=2.0,
            label='Way 1: Euclidean x_hat Euler (matches training)')
    ax.plot(refl_rollout[:, 0], refl_rollout[:, 1], refl_rollout[:, 2],
            color='C4', linewidth=2.0, linestyle=':',
            label='Reference-latent: dz=-α·z, left-composition')
    ax.scatter(v_samples[:, 0], v_samples[:, 1], v_samples[:, 2],
               color='C5', s=40, marker='x', zorder=10, linewidths=1.5,
               label='V pose-rollout samples (n_tau={})'.format(len(v_samples) - 1))
    ax.plot(latent_pred[:, 0], latent_pred[:, 1], latent_pred[:, 2],
            color='C2', linewidth=2.0, linestyle='--',
            label='Latent-line prediction (wrapper V)')

    ax.scatter(H_init[0, 3], H_init[1, 3], H_init[2, 3],
               c='black', s=100, marker='o', label='IC')
    t_origin = msvf.H_origin[:3, 3].detach().cpu().numpy()
    ax.scatter(t_origin[0], t_origin[1], t_origin[2],
               c='gold', s=180, marker='*', edgecolor='k',
               label='Goal (H_origin)')

    # Obstacle wireframe sphere
    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 16)
    sx = obs_center[0] + obs_radius * np.outer(np.cos(u), np.sin(v))
    sy = obs_center[1] + obs_radius * np.outer(np.sin(u), np.sin(v))
    sz = obs_center[2] + obs_radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(sx, sy, sz, color='red', alpha=0.4, linewidth=0.5)
    ax.scatter([obs_center[0]], [obs_center[1]], [obs_center[2]],
               c='red', s=50, label='Obstacle center')

    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_zlabel('z [m]')
    ax.set_title('Trial {}: predicted vs actual EE trajectories'.format(trial_idx))
    ax.legend(loc='best', fontsize=9)

    out_path = os.path.join(HERE, 'fig_trajectory_compare_trial{}.png'.format(trial_idx))
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print('wrote', out_path)
    plt.show()

    # Closest-approach metrics
    def closest(pts):
        d = np.linalg.norm(pts - obs_center, axis=1) - obs_radius
        return float(d.min()), int(d.argmin())

    print('\n=== Signed surface distance to obstacle (m) ===')
    for name, pts in [('Latent prediction (V latent_line)', latent_pred),
                      ('V pose-rollout samples',           v_samples),
                      ('Way 1 deployment',                 way1_rollout),
                      ('Reference-latent deployment',      refl_rollout),
                      ('Way 2 open-loop DS',               ds_rollout)]:
        d, k = closest(pts)
        print('  {:35s}: min={:+.4f}  at sample {}/{}'.format(
            name, d, k, len(pts)))

    # Consistency check: V's pose-rollout samples should overlay the fine
    # reference-latent rollout. For each V sample, find the nearest fine point
    # in 3D and report the gap distribution.
    if len(v_samples) > 0 and len(refl_rollout) > 0:
        gaps = np.array([
            float(np.linalg.norm(refl_rollout - vs, axis=1).min())
            for vs in v_samples
        ])
        print('\n=== V samples → nearest reference-latent point (mm) ===')
        print('  per-sample gap (mm): mean={:.2f}  max={:.2f}  median={:.2f}'.format(
            1000 * gaps.mean(), 1000 * gaps.max(), 1000 * np.median(gaps)))
        print('  (small gaps = V geometry consistent with deployment)')


if __name__ == '__main__':
    main()
