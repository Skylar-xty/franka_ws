"""
Train + evaluate LieFlows SE(3) on external datasets in InvarianceNODE/se3-dataset/Dataset/.

Supports:
  - CLFD-style:    (N, T, 7)  [x,y,z,qw,qx,qy,qz]   (also (N,T,8) with time as col 0)
  - Euler-style:   (N, T, 6)  [x,y,z,roll,pitch,yaw]
  - Axis-angle:    (N, T, 6)  [x,y,z,wx,wy,wz]      (heuristic: if |w|>pi looks Euler)
  - Matrix-flat:   (N, T, 12) first-3-rows of 4x4   or (N, T, 16) full 4x4
  - Pos-only:      (N, T, 3)  -> wraps with identity rotation (won't actually use SE(3))

Usage examples (cmd):
  python scripts/se3_svf/test_external_datasets.py \
      --data G:/.../se3-dataset/Dataset/clfd_data/pouring.npy \
      --format auto --epochs 8000 --save runs_external/pouring

  python scripts/se3_svf/test_external_datasets.py \
      --data ../se3-dataset/Dataset/IROS_dataset/SShape.npy \
      --format euler --epochs 4000 --no-train --ckpt runs_external/sshape/model.pth
"""

import os
import sys
# Make `liesvf` importable without `pip install -e .` — add repo root to sys.path.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
import time
import numpy as np
import torch
import torch.optim as optim
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    class SummaryWriter:           # no-op fallback if tensorboard isn't installed
        def __init__(self, *a, **k): pass
        def __getattr__(self, name):  # add_scalar / add_histogram / close / ...
            return lambda *a, **k: None
import matplotlib
matplotlib.use('Agg')   # save figures, no GUI required
import matplotlib.pyplot as plt

from liesvf import loading_models, riemannian_manifolds, dynamic_systems
from liesvf.network_models.tangent_inn import SE3_models
from liesvf.trainers import goto_train, fix_center, regression_trainer
from liesvf.dataset.generic_dataset import VDataset
from liesvf.riemannian_manifolds.liegroups.numpy import SE3, SO3
from liesvf.utils import to_torch
from liesvf.safety import WorkspaceVCBFWrapper


# ---------------------------------------------------------------------------
# 1. Format detection & conversion to (N, T, 4, 4)
# ---------------------------------------------------------------------------

def _quat_to_R(q):
    """q = (w, x, y, z)  ->  3x3 rotation matrix."""
    w, x, y, z = q
    n = w*w + x*x + y*y + z*z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    R = np.array([
        [1 - s*(y*y + z*z),   s*(x*y - z*w),     s*(x*z + y*w)],
        [s*(x*y + z*w),       1 - s*(x*x + z*z), s*(y*z - x*w)],
        [s*(x*z - y*w),       s*(y*z + x*w),     1 - s*(x*x + y*y)],
    ])
    return R


def _euler_zyx_to_R(rpy):
    """rpy = (roll, pitch, yaw), same convention as pouring_dataset.eul2rot."""
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    R = np.array([
        [cp*cy,            sr*sp*cy - sy*cr,   sp*cr*cy + sr*sy],
        [sy*cp,            sr*sp*sy + cr*cy,   sp*sy*cr - sr*cy],
        [-sp,              sr*cp,              cr*cp],
    ])
    return R


def _axisangle_to_R(w):
    """w = axis * angle  ->  R via SO3.exp."""
    return SO3.exp(np.asarray(w)).as_matrix()


def detect_format(arr, override='auto'):
    """
    Return one of: 'xyzrpy', 'xyz_axisangle', 'xyz_quat', 'mat34', 'mat44', 'xyz'.
    arr can be ndarray or object-array of trajectories.
    """
    if override != 'auto':
        return override

    # Sample the first trajectory's last-dim shape
    if arr.dtype == object:
        sample = np.asarray(arr[0])
    else:
        sample = arr if arr.ndim == 3 else arr[0]

    D = sample.shape[-1]
    if D == 3:
        return 'xyz'
    if D == 7:
        return 'xyz_quat'           # assume [x,y,z,qw,qx,qy,qz]
    if D == 8:
        return 'xyz_quat_t'         # CLFD with time col -> handled by stripping col 0
    if D == 12:
        return 'mat34'
    if D == 16:
        return 'mat44'
    if D == 6:
        # Heuristic: if any |last3| > pi, it's almost surely Euler in radians OR
        # axis-angle with rotation > pi (rare for demo data which stays in chart).
        # If max |last3| <= 2*pi and many samples sit near pi, lean axis-angle.
        last3 = np.abs(sample[..., 3:].reshape(-1, 3))
        max_norm = np.linalg.norm(last3, axis=1).max() if last3.size else 0.0
        # Euler can also stay small. Default to xyzrpy (the LieFlows convention).
        if max_norm > np.pi + 0.2:
            return 'xyz_axisangle'  # only axis-angle would naturally exceed pi here
        return 'xyzrpy'
    raise ValueError(f'Cannot detect format for last-dim={D}; pass --format explicitly')


def to_H_list(arr, fmt):
    """
    Normalize any supported format to a list of (T, 4, 4) homogeneous arrays.
    """
    if arr.dtype == object:
        trjs = [np.asarray(a) for a in arr]
    else:
        # (N, T, D) dense array
        trjs = [arr[i] for i in range(arr.shape[0])]

    H_list = []
    for trj in trjs:
        T = trj.shape[0]
        H = np.zeros((T, 4, 4))
        H[:, 3, 3] = 1.0

        if fmt == 'xyz':
            H[:, :3, :3] = np.eye(3)[None].repeat(T, 0)
            H[:, :3, 3] = trj[:, :3]
        elif fmt == 'xyzrpy':
            for t in range(T):
                H[t, :3, :3] = _euler_zyx_to_R(trj[t, 3:6])
                H[t, :3, 3]  = trj[t, :3]
        elif fmt == 'xyz_axisangle':
            for t in range(T):
                H[t, :3, :3] = _axisangle_to_R(trj[t, 3:6])
                H[t, :3, 3]  = trj[t, :3]
        elif fmt == 'xyz_quat':
            for t in range(T):
                H[t, :3, :3] = _quat_to_R(trj[t, 3:7])
                H[t, :3, 3]  = trj[t, :3]
        elif fmt == 'xyz_quat_t':
            for t in range(T):
                H[t, :3, :3] = _quat_to_R(trj[t, 4:8])
                H[t, :3, 3]  = trj[t, 1:4]
        elif fmt == 'mat34':
            for t in range(T):
                H[t, :3, :] = trj[t].reshape(3, 4)
        elif fmt == 'mat44':
            for t in range(T):
                H[t] = trj[t].reshape(4, 4)
        else:
            raise ValueError(f'Unknown format {fmt}')
        H_list.append(H)
    return H_list


# ---------------------------------------------------------------------------
# 2. SE(3) goal mean + tangent encoding (copied from pouring_dataset, cleaned)
# ---------------------------------------------------------------------------

def compute_se3_center(rot_trajectories, opt_steps=10):
    goals = np.stack([t[-1] for t in rot_trajectories], 0)
    mean = np.eye(4)
    for _ in range(opt_steps):
        axes = np.stack([SE3.from_matrix(np.linalg.inv(mean) @ g).log() for g in goals], 0)
        mean = mean @ SE3.exp(axes.mean(0)).as_matrix()
    return mean


def to_tangent_trajs(H_list, goal_H):
    main_trajs = []
    for H in H_list:
        T = H.shape[0]
        out = np.zeros((T, 6))
        Goal_inv = np.linalg.inv(goal_H)
        for t in range(T):
            out[t] = SE3.from_matrix(Goal_inv @ H[t]).log()
        main_trajs.append(out)
    return main_trajs


class GenericSE3Dataset:
    """Thin object exposing the same interface as POURING_SE3."""
    def __init__(self, npy_path, fmt='auto', dt=0.01, max_trjs=None,
                 pos_scale=1.0):
        arr = np.load(npy_path, allow_pickle=True)
        fmt = detect_format(arr, fmt)
        print(f'[data] {npy_path}: format={fmt}')

        H_list = to_H_list(arr, fmt)
        if max_trjs is not None:
            H_list = H_list[:max_trjs]
        # Scale translations (CLFD ships in cm; LieFlow network defaults expect
        # m-scale inputs). pos_scale=0.01 converts cm -> m.
        if pos_scale != 1.0:
            for H in H_list:
                H[:, :3, 3] *= pos_scale
            print(f'[data] applied position scale {pos_scale} to all translations')
        print(f'[data] {len(H_list)} trajectories, T={[h.shape[0] for h in H_list[:5]]}...')

        self.rot_trajs = H_list
        self.goal_H = compute_se3_center(H_list)
        self.main_trajs = to_tangent_trajs(H_list, self.goal_H)
        self.dim = 6
        self.dt = dt
        self.pos_scale = pos_scale
        self.dataset = VDataset(trajs=self.main_trajs, dt=dt)


# ---------------------------------------------------------------------------
# 3. Train / Eval
# ---------------------------------------------------------------------------

def build_model(goal_H, device, model_kind='dynamic_flows', flow_steps=5):
    """model_kind: 'dynamic_flows' (default) or 'neural_splines'.

    flow_steps is the neural-ODE Euler depth of SE3DynamicFlows and MUST match
    the value used at training time: the diffeomorphism is the time-1 Euler flow
    of a shared vector field, so a different step count silently yields a
    different discretized map (the state_dict still loads because the params are
    shared across steps). Ignored for 'neural_splines'."""
    manifold = riemannian_manifolds.SE3Map()
    dynamics = dynamic_systems.ScaledLinearDynamics(dim=6)
    if model_kind == 'neural_splines':
        bijection = SE3_models.SE3NeuralFlows()
    else:
        bijection = SE3_models.SE3DynamicFlows(steps=flow_steps)
    H_o = to_torch(goal_H, device)
    wrapper = loading_models.MainManifoldModel(
        device=device, bijective_map=bijection, dynamics=dynamics,
        manifold=manifold, H_origin=H_o)
    return wrapper.get_msvf()


def train(msvf, data, epochs, lr, batch_size, device, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    optim_ = optim.Adamax(msvf.parameters(), lr=lr, weight_decay=1e-5)

    def loss_fn(model, x, y):
        return goto_train(model, x, y) + fix_center(msvf, dim=6, device=device)

    logger = SummaryWriter(log_dir=os.path.join(save_dir, 'tb'))
    ckpt_path = os.path.join(save_dir, 'model.pth')

    msvf, loss = regression_trainer(
        model=msvf, loss_fn=loss_fn, optimizer=optim_, dataset=data.dataset,
        n_epochs=epochs, batch_size=batch_size, device=device,
        vis_fn=None, vis_freq=10000, logger=logger, model_save_file=ckpt_path)
    logger.close()
    print(f'[train] final loss={float(loss):.6f}  ckpt -> {ckpt_path}')
    return ckpt_path


def x_hat_to_H(x_hat, goal_H):
    H_rel = SE3.exp(np.asarray(x_hat)).as_matrix()
    return goal_H @ H_rel


def H_to_x_hat(H, goal_H):
    return SE3.from_matrix(np.linalg.inv(goal_H) @ H).log()


def _net_xdot_hat(msvf, x_hat, device):
    """One call of msvf to get chart-coord velocity at x_hat (with autograd)."""
    x = torch.as_tensor(np.asarray(x_hat), dtype=torch.float32,
                        device=device).unsqueeze(0).requires_grad_(True)
    dx = msvf(x, already_tangent=True)
    return dx.squeeze(0).detach().cpu().numpy()


def way1_rollout(msvf, x_hat_0, n_steps, dt, goal_H, device,
                 cbf_skip_far_dist=0.0, substep=1):
    """Way 1: x_hat_{k+1} = x_hat_k + xdot_hat_k * dt (Euclidean in chart).

    cbf_skip_far_dist > 0  enables an early-out: when current EE distance to
    obstacle > this threshold, temporarily detach the wrapper and use the base
    dynamics, skipping the expensive V/∇V computation. Restores wrapper after.

    substep > 1 integrates with `substep` sub-steps of dt/substep per recorded
    point. Finer integration prevents the discrete-time CBF from over-correcting
    and bouncing (the source of the sawtooth/chattering in the rollout).
    """
    # NOTE: skip msvf.eval() — WorkspaceVCBFWrapper holds msvf as a submodule,
    # which creates a cycle that recursion-limits torch's .train()/.eval() walker.
    # Models here use no dropout/BN, so eval mode is a no-op for numerics.
    x_hat_traj = [np.asarray(x_hat_0, dtype=np.float64)]
    H_traj     = [x_hat_to_H(x_hat_traj[0], goal_H)]
    x_hat = x_hat_traj[0].copy()
    h = dt / substep

    wrapper = msvf.dynamics
    has_cbf = isinstance(wrapper, WorkspaceVCBFWrapper)
    base_dyn = wrapper.base if has_cbf else None
    if has_cbf and cbf_skip_far_dist > 0:
        obs_center = wrapper.center_world.detach().cpu().numpy().reshape(3)
        obs_radius = float(wrapper.radius_world)

    cbf_calls = 0
    fast_calls = 0
    for _ in range(n_steps):
        for _ in range(substep):
            # Decide: full CBF or fast bypass?
            use_cbf = has_cbf
            if has_cbf and cbf_skip_far_dist > 0:
                ee_pos = x_hat_to_H(x_hat, goal_H)[:3, 3]
                d_obs = float(np.linalg.norm(ee_pos - obs_center) - obs_radius)
                if d_obs > cbf_skip_far_dist:
                    use_cbf = False

            if use_cbf:
                dx = _net_xdot_hat(msvf, x_hat, device)
                cbf_calls += 1
            else:
                # Temporarily swap wrapper -> base to skip V/∇V
                msvf.dynamics = base_dyn if base_dyn is not None else wrapper
                dx = _net_xdot_hat(msvf, x_hat, device)
                msvf.dynamics = wrapper
                fast_calls += 1

            x_hat = x_hat + dx * h
        x_hat_traj.append(x_hat.copy())
        H_traj.append(x_hat_to_H(x_hat, goal_H))

    if has_cbf:
        print(f'  [rollout] CBF calls: {cbf_calls}/{cbf_calls+fast_calls} '
              f'(fast-path skipped {fast_calls})')
    return np.array(x_hat_traj), np.array(H_traj)


def _adjoint_of_H(H):
    """6x6 Adjoint matrix of H ∈ SE(3); takes body twist -> spatial twist."""
    R = H[:3, :3]
    t = H[:3, 3]
    t_skew = np.array([[0, -t[2], t[1]],
                       [t[2], 0, -t[0]],
                       [-t[1], t[0], 0]])
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[:3, 3:] = t_skew @ R
    Ad[3:, 3:] = R
    return Ad


def way2_rollout(msvf, x_hat_0, n_steps, dt, goal_H, device):
    """Way 2: H_{k+1} = exp(Ad_{H_o} . xdot_hat . dt) @ H_k (spatial twist left-compose)."""
    # NOTE: skip msvf.eval() — WorkspaceVCBFWrapper holds msvf as a submodule,
    # which creates a cycle that recursion-limits torch's .train()/.eval() walker.
    # Models here use no dropout/BN, so eval mode is a no-op for numerics.
    Ad_Ho = _adjoint_of_H(goal_H)
    H = x_hat_to_H(x_hat_0, goal_H)
    H_traj     = [H.copy()]
    x_hat_traj = [np.asarray(x_hat_0, dtype=np.float64)]
    for _ in range(n_steps):
        x_hat = H_to_x_hat(H, goal_H)
        dx = _net_xdot_hat(msvf, x_hat, device)
        xi = Ad_Ho @ dx                              # body -> spatial twist
        H = SE3.exp(xi * dt).as_matrix() @ H
        H_traj.append(H.copy())
        x_hat_traj.append(H_to_x_hat(H, goal_H))
    return np.array(x_hat_traj), np.array(H_traj)


def reflatent_rollout(msvf, x_hat_0, n_steps, dt, goal_H, alpha_latent, device,
                      cbf_skip_far_dist=0.0, substep=1):
    """Reference-latent: replace dyn with zdot = -alpha . z, then Way-2 left-compose.

    cbf_skip_far_dist > 0  enables an early-out: when the current EE distance to
    the obstacle is greater than this threshold, skip the expensive V/∇V
    computation and use the nominal radial dynamics directly. Set to 0 to disable.
    """
    # NOTE: skip msvf.eval() — WorkspaceVCBFWrapper holds msvf as a submodule,
    # which creates a cycle that recursion-limits torch's .train()/.eval() walker.
    # Models here use no dropout/BN, so eval mode is a no-op for numerics.
    Ad_Ho = _adjoint_of_H(goal_H)
    H = x_hat_to_H(x_hat_0, goal_H)
    H_traj     = [H.copy()]
    x_hat_traj = [np.asarray(x_hat_0, dtype=np.float64)]

    dyn = msvf.dynamics
    has_cbf = isinstance(dyn, WorkspaceVCBFWrapper)
    if has_cbf and cbf_skip_far_dist > 0:
        obs_center = dyn.center_world.detach().cpu().numpy().reshape(3)
        obs_radius = float(dyn.radius_world)

    h = dt / substep
    cbf_calls = 0
    fast_calls = 0
    for _ in range(n_steps):
        for _ in range(substep):
            x_hat = H_to_x_hat(H, goal_H)
            x_t = torch.as_tensor(x_hat, dtype=torch.float32,
                                  device=device).unsqueeze(0).requires_grad_(True)
            z, J = msvf.bijective_map.pushforward(x_t)

            # Decide: full CBF, or fast nominal dynamics?
            use_cbf = has_cbf
            if has_cbf and cbf_skip_far_dist > 0:
                ee_pos = H[:3, 3]
                d_obs_now = float(np.linalg.norm(ee_pos - obs_center) - obs_radius)
                if d_obs_now > cbf_skip_far_dist:
                    use_cbf = False   # too far from obstacle, skip V/∇V

            if use_cbf:
                zdot = -dyn(z); cbf_calls += 1
            else:
                zdot = -alpha_latent * z; fast_calls += 1

            J_inv = torch.linalg.inv(J)
            dx = torch.einsum('bij,bj->bi', J_inv, zdot).squeeze(0).detach().cpu().numpy()
            xi = Ad_Ho @ dx
            H = SE3.exp(xi * h).as_matrix() @ H
        H_traj.append(H.copy())
        x_hat_traj.append(H_to_x_hat(H, goal_H))

    if has_cbf:
        print(f'  [rollout] CBF calls: {cbf_calls}/{cbf_calls+fast_calls} '
              f'(fast-path skipped {fast_calls})')
    return np.array(x_hat_traj), np.array(H_traj)


def rollout(msvf, x0, n, dt, goal_H, mode, alpha_latent, device,
            cbf_skip_far_dist=0.0, substep=1):
    if mode == 'way1':
        return way1_rollout(msvf, x0, n, dt, goal_H, device,
                            cbf_skip_far_dist=cbf_skip_far_dist, substep=substep)
    if mode == 'way2':
        return way2_rollout(msvf, x0, n, dt, goal_H, device)
    if mode == 'ref_latent':
        return reflatent_rollout(msvf, x0, n, dt, goal_H, alpha_latent, device,
                                 cbf_skip_far_dist=cbf_skip_far_dist, substep=substep)
    raise ValueError(f'unknown integration mode {mode}')


def _plot_sphere(ax, center, radius, color='red', alpha=0.25):
    u, v = np.meshgrid(np.linspace(0, 2*np.pi, 24), np.linspace(0, np.pi, 12))
    x = center[0] + radius * np.cos(u) * np.sin(v)
    y = center[1] + radius * np.sin(u) * np.sin(v)
    z = center[2] + radius * np.cos(v)
    ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0)


def _resample_poly(P, n):
    """Arclength-resample a polyline P:(T,d) to n points (for cheap DTW)."""
    if len(P) <= n:
        return P
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if s[-1] < 1e-12:
        return P[np.linspace(0, len(P) - 1, n).astype(int)]
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, P[:, k]) for k in range(P.shape[1])], axis=1)


def nn_path_rmse(A, B, n=400):
    """Mean nearest-point distance from path A to path B (geometric shape error,
    invariant to traversal speed). B is resampled to <=n points to bound cost."""
    B = _resample_poly(B, n)
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))   # (len(A), nB)
    return float(np.sqrt((d.min(axis=1) ** 2).mean()))


def dtw_mean(A, B, n=200):
    """Mean per-step distance along the optimal DTW alignment of two paths
    (order-preserving, speed-invariant). Both resampled to <=n points."""
    A = _resample_poly(A, n); B = _resample_poly(B, n)
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    na, nb = C.shape
    D = np.full((na + 1, nb + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, na + 1):
        Ci = C[i - 1]; row = D[i]; prev = D[i - 1]
        for j in range(1, nb + 1):
            row[j] = Ci[j - 1] + min(prev[j], row[j - 1], prev[j - 1])
    i, j, steps = na, nb, 0
    while i > 0 and j > 0:
        steps += 1
        m = min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
        if m == D[i - 1, j - 1]:
            i, j = i - 1, j - 1
        elif m == D[i - 1, j]:
            i -= 1
        else:
            j -= 1
    return float(D[na, nb] / max(steps, 1))


def evaluate(msvf, data, device, save_dir, n_rollout=None,
             integration='way1', alpha_latent=1.15,
             obstacle_center=None, obstacle_radius=None,
             cbf_skip_far_dist=0.0, start_trial=0,
             save_traj_npz=True, substep=1, only_trial=None,
             plot_nominal=True, proj_axes=(0, 1)):
    os.makedirs(save_dir, exist_ok=True)
    summary = []
    fig = plt.figure(figsize=(24, 6))
    ax3d = fig.add_subplot(1, 4, 1, projection='3d')
    ax2d = fig.add_subplot(1, 4, 2)
    axcl = fig.add_subplot(1, 4, 3)   # clearance time series
    axpr = fig.add_subplot(1, 4, 4)   # workspace 2D projection (obstacle = true circle)
    _AXN = ['x', 'y', 'z']
    a0, a1 = proj_axes                 # which two world axes to project onto

    has_obs = obstacle_center is not None and obstacle_radius is not None
    color_roll = {'way1': 'C0', 'way2': 'C3', 'ref_latent': 'C2'}[integration]
    label_roll = integration

    # Collect EE position trajectories for npz dump (mirrors load_and_test.py's
    # nominal_ee_paths_se3.npz convention, so other scripts can use this as a
    # gray reference / obstacle source).
    ee_paths_for_npz = {}

    # only_trial: evaluate just that single demo (clean single-trajectory figure);
    # otherwise every demo from start_trial onward.
    if only_trial is not None:
        trial_indices = [only_trial]
    else:
        trial_indices = [i for i in range(len(data.main_trajs)) if i >= start_trial]

    # Always show ALL demos as gray context (even when only one is rolled out).
    for j, dx_all in enumerate(data.main_trajs):
        H_all = np.array([x_hat_to_H(dx_all[t], data.goal_H)
                          for t in range(dx_all.shape[0])])
        ax3d.plot(H_all[:, 0, 3], H_all[:, 1, 3], H_all[:, 2, 3],
                  color='gray', lw=1.0, alpha=0.4, label='demo' if j == 0 else None)
        ax2d.plot(dx_all[:, 0], dx_all[:, 1], color='gray', alpha=0.3)
        axpr.plot(H_all[:, a0, 3], H_all[:, a1, 3], color='gray', alpha=0.4,
                  label='demo' if j == 0 else None)

    for i in trial_indices:
        demo_x = data.main_trajs[i]
        T = demo_x.shape[0]
        steps = n_rollout if n_rollout is not None else T - 1
        roll_x, H_roll = rollout(msvf, demo_x[0], steps, data.dt,
                                 data.goal_H, integration, alpha_latent, device,
                                 cbf_skip_far_dist=cbf_skip_far_dist, substep=substep)
        H_demo = np.array([x_hat_to_H(demo_x[t], data.goal_H) for t in range(T)])

        # imitation / convergence metrics
        L = min(T, roll_x.shape[0])
        chart_rmse = float(np.sqrt(((demo_x[:L] - roll_x[:L]) ** 2).mean()))
        final_t_err = float(np.linalg.norm(H_demo[-1, :3, 3] - H_roll[-1, :3, 3]))
        R_err = H_demo[-1, :3, :3].T @ H_roll[-1, :3, :3]
        final_R_err = float(np.linalg.norm(SO3.from_matrix(R_err, normalize=True).log()))
        final_goal_t = float(np.linalg.norm(H_roll[-1, :3, 3] - data.goal_H[:3, 3]))

        # speed-invariant path-shape metrics (EE world position, m). These tell
        # imitation fidelity apart from the timing/speed-profile mismatch that
        # inflates the index-aligned chart_rmse for a globally-stable DS.
        ee_demo = H_demo[:, :3, 3]; ee_roll = H_roll[:, :3, 3]
        ee_nn = nn_path_rmse(ee_roll, ee_demo)
        ee_dtw = dtw_mean(ee_roll, ee_demo)
        len_d = float(np.linalg.norm(np.diff(ee_demo, axis=0), axis=1).sum())
        len_r = float(np.linalg.norm(np.diff(ee_roll, axis=0), axis=1).sum())
        path_len_ratio = len_r / max(len_d, 1e-9)

        row = dict(demo=i, T=T, chart_rmse=chart_rmse,
                   final_t_err_m=final_t_err, final_R_err_rad=final_R_err,
                   final_goal_dist_m=final_goal_t,
                   ee_nn_path_m=ee_nn, ee_dtw_m=ee_dtw,
                   path_len_ratio=path_len_ratio)

        # safety metrics if obstacle present
        if has_obs:
            ee_positions = H_roll[:, :3, 3]
            distances = np.linalg.norm(ee_positions - obstacle_center, axis=1) - obstacle_radius
            min_clear = float(distances.min())
            argmin = int(distances.argmin())
            collided = int(min_clear < 0.0)
            row.update(min_clearance_m=min_clear,
                       min_clear_step=argmin,
                       collided=collided)
            axcl.plot(distances, color=color_roll, lw=0.8, alpha=0.7)

        summary.append(row)
        ee_paths_for_npz[f'trial_{i:02d}'] = H_roll[:, :3, 3].astype(np.float64)

        # (all demos already drawn gray above; here only the rollout)
        ax3d.plot(H_roll[:, 0, 3], H_roll[:, 1, 3], H_roll[:, 2, 3],
                  color=color_roll, lw=1.6, alpha=0.95,
                  label=label_roll if i == trial_indices[0] else None)
        ax2d.plot(roll_x[:, 0], roll_x[:, 1], color=color_roll, lw=1.6, alpha=0.9)
        axpr.plot(H_roll[:, a0, 3], H_roll[:, a1, 3], color=color_roll, lw=1.8,
                  alpha=0.95, label=label_roll if i == trial_indices[0] else None)

        # Optional: overlay the NOMINAL (no-CBF) rollout for the same trial, so the
        # figure shows what the unfiltered policy would do (collide vs avoid).
        if plot_nominal and isinstance(msvf.dynamics, WorkspaceVCBFWrapper):
            _wrap = msvf.dynamics
            msvf.dynamics = _wrap.base                 # temporarily drop the CBF
            nom_x, nom_H = rollout(msvf, demo_x[0], steps, data.dt, data.goal_H,
                                   integration, alpha_latent, device,
                                   cbf_skip_far_dist=0.0, substep=substep)
            msvf.dynamics = _wrap                       # restore
            ax3d.plot(nom_H[:, 0, 3], nom_H[:, 1, 3], nom_H[:, 2, 3],
                      color='C3', ls='--', lw=1.3, alpha=0.8,
                      label='nominal (no CBF)' if i == trial_indices[0] else None)
            ax2d.plot(nom_x[:, 0], nom_x[:, 1], color='C3', ls='--', lw=1.3, alpha=0.7)
            axpr.plot(nom_H[:, a0, 3], nom_H[:, a1, 3], color='C3', ls='--', lw=1.3,
                      alpha=0.8, label='nominal (no CBF)' if i == trial_indices[0] else None)
            if has_obs:
                nom_d = np.linalg.norm(nom_H[:, :3, 3] - obstacle_center, axis=1) - obstacle_radius
                axcl.plot(nom_d, color='C3', ls='--', lw=1.0, alpha=0.8,
                          label='nominal' if i == trial_indices[0] else None)
                row['nominal_min_clearance_m'] = float(nom_d.min())

    ax3d.scatter(*data.goal_H[:3, 3], c='red', s=60, label='goal $H_o$', marker='*')
    if has_obs:
        _plot_sphere(ax3d, obstacle_center, obstacle_radius, color='red', alpha=0.3)
    # Equal scale on all 3 axes so the spherical obstacle renders round
    # (box_aspect proportional to the data spans = true 1:1:1 metric scale).
    _xl, _yl, _zl = ax3d.get_xlim(), ax3d.get_ylim(), ax3d.get_zlim()
    ax3d.set_box_aspect((_xl[1] - _xl[0], _yl[1] - _yl[0], _zl[1] - _zl[0]))
    if has_obs:
        axcl.axhline(0, color='red', lw=1.0, ls='--', label='collision threshold')
        axcl.set_title('EE clearance over time (m); below 0 = inside obstacle')
        axcl.set_xlabel('step'); axcl.set_ylabel('clearance (m)')
        axcl.legend(loc='best', fontsize=9)
    else:
        axcl.text(0.5, 0.5, 'no obstacle\n(imitation-only eval)',
                  ha='center', va='center', transform=axcl.transAxes, fontsize=11)
        axcl.set_xticks([]); axcl.set_yticks([])

    ax3d.set_title(f'EE position  (gray=demo, {color_roll}={label_roll})')
    ax3d.legend(loc='best', fontsize=9)
    ax2d.set_title('chart coord x_hat[0] vs x_hat[1]')
    ax2d.set_xlabel('x_hat[0]'); ax2d.set_ylabel('x_hat[1]')

    # workspace 2D projection: obstacle renders as a TRUE circle here
    if has_obs:
        axpr.add_patch(plt.Circle((obstacle_center[a0], obstacle_center[a1]),
                                  obstacle_radius, color='red', alpha=0.3))
        axpr.add_patch(plt.Circle((obstacle_center[a0], obstacle_center[a1]),
                                  obstacle_radius, color='red', fill=False, lw=1.5))
    axpr.scatter(data.goal_H[a0, 3], data.goal_H[a1, 3], c='red', s=60, marker='*',
                 label='goal', zorder=5)
    axpr.set_aspect('equal', 'box')          # 1:1 so the circle is round
    axpr.set_title(f'workspace projection ({_AXN[a0]}-{_AXN[a1]})')
    axpr.set_xlabel(f'{_AXN[a0]} (m)'); axpr.set_ylabel(f'{_AXN[a1]} (m)')
    axpr.legend(loc='best', fontsize=8)
    plt.tight_layout()
    suffix = integration + ('_cbf' if isinstance(msvf.dynamics, WorkspaceVCBFWrapper) else '')
    fig_path = os.path.join(save_dir, f'eval_rollouts_{suffix}.png')
    plt.savefig(fig_path, dpi=130); plt.close(fig)

    import csv
    csv_path = os.path.join(save_dir, f'eval_metrics_{suffix}.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)

    # NPZ dump — mirrors load_and_test.py's nominal_ee_paths_se3.npz convention.
    # File naming: nominal_* for vanilla runs (no safety wrapper), safety_* otherwise.
    # This lets a separate batch run reuse the vanilla EE paths as a gray baseline
    # reference and as the source for obstacle auto-placement (see --obstacle-from-baseline).
    npz_path = None
    if save_traj_npz and len(ee_paths_for_npz) > 0:
        is_safety = isinstance(msvf.dynamics, WorkspaceVCBFWrapper)
        prefix = 'safety' if is_safety else 'nominal'
        npz_path = os.path.join(save_dir, f'{prefix}_ee_paths_{integration}.npz')
        np.savez(npz_path, **ee_paths_for_npz)

    arr = lambda k: np.array([s[k] for s in summary if k in s])
    print(f'\n[eval] integration={integration}  safety={isinstance(msvf.dynamics, WorkspaceVCBFWrapper)}')
    print(f'[eval] per-demo metrics over {len(summary)} demos:')
    keys = ['chart_rmse', 'final_t_err_m', 'final_R_err_rad', 'final_goal_dist_m',
            'ee_nn_path_m', 'ee_dtw_m', 'path_len_ratio']
    if has_obs:
        keys += ['min_clearance_m', 'collided']
    for k in keys:
        v = arr(k)
        if k == 'collided':
            print(f'   {k:<22} {int(v.sum())}/{len(v)} demos collided')
        else:
            print(f'   {k:<22} {v.mean():.4f} ± {v.std():.4f}')
    print(f'[eval] figure  -> {fig_path}')
    print(f'[eval] metrics -> {csv_path}')
    if npz_path:
        print(f'[eval] EE paths-> {npz_path}')
    return summary


# ---------------------------------------------------------------------------
# 4. CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, help='path to .npy file')
    p.add_argument('--format', default='auto',
                   choices=['auto', 'xyzrpy', 'xyz_axisangle', 'xyz_quat',
                            'xyz_quat_t', 'mat34', 'mat44', 'xyz'])
    p.add_argument('--dt', type=float, default=0.01)
    p.add_argument('--max-trjs', type=int, default=None)
    p.add_argument('--pos-scale', type=float, default=1.0,
                   help='multiply translations by this (use 0.01 for cm->m, '
                        'critical for CLFD pouring/openbox/bottle2shelf)')
    p.add_argument('--model', default='dynamic_flows',
                   choices=['dynamic_flows', 'neural_splines'],
                   help='bijection backbone (mirrors load_and_test.py MODEL)')
    p.add_argument('--epochs', type=int, default=8000)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--batch-size', type=int, default=1000)
    p.add_argument('--start-trial', type=int, default=0,
                   help='skip demos with index < this (mirrors load_and_test SAFETY_TRIAL_INDEX)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--save', default=None,
                   help='output dir; default = runs_external/<dataset-stem>')
    p.add_argument('--no-train', action='store_true',
                   help='skip training; load --ckpt and only evaluate')
    p.add_argument('--ckpt', default=None,
                   help='checkpoint to load when --no-train (else <save>/model.pth)')
    p.add_argument('--rollout-steps', type=int, default=None,
                   help='override rollout length (default = demo length - 1)')
    # ── integration mode ───────────────────────────────────────────────────
    p.add_argument('--integration', choices=['way1', 'way2', 'ref_latent'],
                   default='way1',
                   help='way1: Euclidean Euler in x_hat (matches training)\n'
                        'way2: spatial twist left-compose (LieFlow original)\n'
                        'ref_latent: replace dyn with -alpha z + left-compose')
    p.add_argument('--alpha-latent', type=float, default=1.15)
    # ── obstacle + CBF ─────────────────────────────────────────────────────
    p.add_argument('--obstacle-center', nargs=3, type=float, default=None,
                   metavar=('X', 'Y', 'Z'),
                   help='obstacle center in world frame (metres after pos-scale)')
    p.add_argument('--obstacle-from-demo', type=int, default=None,
                   help='auto-place obstacle on demo #i at fraction --obstacle-frac')
    p.add_argument('--obstacle-from-baseline', default=None,
                   help='path to a nominal_ee_paths_*.npz saved by a previous vanilla run; '
                        'use trial #--obstacle-from-demo (default 0) at --obstacle-frac. '
                        'Mirrors load_and_test.py SAFETY_TRIAL_INDEX + SAFETY_TRIAL_FRAC logic.')
    p.add_argument('--obstacle-frac', type=float, default=0.3,
                   help='fraction along chosen demo/trial to place obstacle (0=start,1=goal)')
    p.add_argument('--obstacle-radius', type=float, default=0.05,
                   help='visual obstacle radius (m); CBF sees this + --safety-buffer')
    p.add_argument('--enable-safety', action='store_true',
                   help='wrap msvf.dynamics with WorkspaceVCBFWrapper (V-CBF)')
    p.add_argument('--safety-alpha', type=float, default=10.0,
                   help='CBF class-K rate on V')
    p.add_argument('--safety-buffer', type=float, default=0.0,
                   help='extra radius inflation for CBF (m)')
    p.add_argument('--safety-n-tau', type=int, default=32,
                   help='V rollout samples')
    p.add_argument('--safety-method', default='linearized',
                   choices=['linearized', 'discrete_latent', 'discrete_full'])
    p.add_argument('--cbf-skip-far-dist', type=float, default=0.0,
                   help='when EE-to-obstacle distance > this (m), skip the full V/∇V '
                        'computation and use nominal dynamics. 0 disables (full CBF '
                        'every step). Try 0.15 for ~5x speedup with no safety loss.')
    args = p.parse_args()

    stem = os.path.splitext(os.path.basename(args.data))[0]
    save_dir = args.save or os.path.join('runs_external', stem)
    os.makedirs(save_dir, exist_ok=True)
    print(f'[run] save_dir = {save_dir}')
    device = torch.device(args.device)
    if device.type == 'cuda':
        print(f'[device] using GPU: {torch.cuda.get_device_name(0)}  '
              f'(torch {torch.__version__})')
    else:
        print(f'[device] using CPU  (torch {torch.__version__})  '
              f'-- CUDA available: {torch.cuda.is_available()}')

    # ----- Data -----
    t0 = time.time()
    data = GenericSE3Dataset(args.data, fmt=args.format, dt=args.dt,
                             max_trjs=args.max_trjs, pos_scale=args.pos_scale)
    print(f'[data] goal_H translation = {data.goal_H[:3, 3]}')
    print(f'[data] prep took {time.time()-t0:.1f}s')

    # ----- Model -----
    msvf = build_model(data.goal_H, device, model_kind=args.model)
    print(f'[model] backbone = {args.model}')

    # ----- Train / load -----
    if args.no_train:
        ckpt = args.ckpt or os.path.join(save_dir, 'model.pth')
        print(f'[load] {ckpt}')
        params = torch.load(ckpt, map_location=device)
        msvf.load_state_dict(params['params'] if 'params' in params else params)
    else:
        train(msvf, data, args.epochs, args.lr, args.batch_size, device, save_dir)

    # ----- Obstacle placement (3 priority levels, mirrors load_and_test.py) -----
    # 1. explicit --obstacle-center wins
    # 2. else --obstacle-from-baseline (saved nominal npz)
    # 3. else --obstacle-from-demo (live demo data)
    obstacle_center, obstacle_radius = None, None
    if args.obstacle_center is not None:
        obstacle_center = np.asarray(args.obstacle_center, dtype=np.float64)
        print(f'[obstacle] explicit center -> {obstacle_center}')
    elif args.obstacle_from_baseline is not None:
        prev = np.load(args.obstacle_from_baseline)
        keys = list(prev.files)
        trial_idx = args.obstacle_from_demo if args.obstacle_from_demo is not None else 0
        key = keys[trial_idx] if trial_idx < len(keys) else keys[0]
        trj = prev[key]                                          # (T, 3) world positions
        k = int(np.clip(args.obstacle_frac, 0, 1) * (len(trj) - 1))
        obstacle_center = np.asarray(trj[k], dtype=np.float64)
        print(f'[obstacle] sourced from baseline npz "{args.obstacle_from_baseline}" '
              f'trial="{key}" frac={args.obstacle_frac} -> center={obstacle_center}')
    elif args.obstacle_from_demo is not None:
        idx = args.obstacle_from_demo
        demo_x = data.main_trajs[idx]
        H_demo_i = np.array([x_hat_to_H(demo_x[t], data.goal_H)
                             for t in range(demo_x.shape[0])])
        k = int(np.clip(args.obstacle_frac, 0, 1) * (H_demo_i.shape[0] - 1))
        obstacle_center = H_demo_i[k, :3, 3]
        print(f'[obstacle] auto-placed on demo {idx} at frac={args.obstacle_frac} '
              f'-> center={obstacle_center}')
    if obstacle_center is not None:
        obstacle_radius = float(args.obstacle_radius)
        print(f'[obstacle] visual_radius={obstacle_radius} m, '
              f'cbf_radius={obstacle_radius + args.safety_buffer} m '
              f'(+{args.safety_buffer:.3f} m buffer)')

    # ----- V-CBF wrapper -----
    if args.enable_safety:
        if obstacle_center is None:
            raise SystemExit('--enable-safety requires --obstacle-center or --obstacle-from-demo')
        v_mode = 'pose_rollout' if args.integration == 'ref_latent' else 'latent_line'
        msvf.dynamics = WorkspaceVCBFWrapper(
            msvf.dynamics, msvf,
            center_world=obstacle_center,
            radius_world=obstacle_radius + args.safety_buffer,
            alpha_v=args.safety_alpha,
            beta_softmin=500.0,
            alpha_latent=args.alpha_latent,
            eta=1e-2,
            n_tau=args.safety_n_tau,
            cbf_method=args.safety_method,
            cbf_dt=args.dt,
            cbf_newton_iters=3,
            v_mode=v_mode,
            device=device,
            print_stride=200,   # less console spam; lower to 10 for debugging
        ).to(device)
        print(f'[safety] V-CBF enabled (v_mode={v_mode}, method={args.safety_method}, '
              f'alpha_v={args.safety_alpha})')

    # ----- Evaluate -----
    evaluate(msvf, data, device, save_dir, n_rollout=args.rollout_steps,
             integration=args.integration, alpha_latent=args.alpha_latent,
             obstacle_center=obstacle_center, obstacle_radius=obstacle_radius,
             cbf_skip_far_dist=args.cbf_skip_far_dist,
             start_trial=args.start_trial)


if __name__ == '__main__':
    main()
