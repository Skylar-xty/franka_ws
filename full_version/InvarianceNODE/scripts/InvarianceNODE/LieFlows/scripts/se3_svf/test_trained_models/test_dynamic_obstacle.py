"""
Dynamic (moving) obstacle avoidance test for a CLFD-trained autonomous SE(3)
ManifoldSVF + the Reachability-V CBF safety filter.

The static `load_and_test_clfd.py` fixes the obstacle in place. Here the obstacle
MOVES during the rollout: at every control step we update the wrapper's
`center_world` buffer to the obstacle's current position, so the CBF re-plans
against where the obstacle is NOW.

Honest scope: the CBF's value function V predicts the END-EFFECTOR's future path
vs the obstacle's CURRENT position (it does not model the obstacle's future
motion). This is the standard "myopic" CBF dynamic-avoidance setting; keep the
obstacle speed moderate.

We roll out the same moving obstacle twice and overlay them:
  * NOMINAL  (no CBF)  -> expected to collide (clearance < 0)
  * SAFE     (CBF on)  -> expected to stay clear (clearance >= 0)

Run:  python scripts/se3_svf/test_trained_models/test_dynamic_obstacle.py
(First run load_and_test_clfd.py with ENABLE_SAFETY=False to create the nominal
 EE-path npz that seeds the obstacle's crossing point.)
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SE3_DIR = os.path.abspath(os.path.join(_HERE, '..'))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, '..', '..', '..'))
for _p in (_REPO_ROOT, _SE3_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from test_external_datasets import GenericSE3Dataset, build_model, x_hat_to_H
from learn_clfd_dynamics import downsample_dataset
from liesvf.safety import WorkspaceVCBFWrapper


# ===========================================================================
# CONSTANTS
# ===========================================================================
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

CLFD_DIR = os.path.abspath(os.path.join(_REPO_ROOT, '..', 'se3-dataset', 'Dataset', 'clfd_data'))
TASK = 'pouring'
DATA_PATH = os.path.join(CLFD_DIR, TASK + '.npy')
POS_SCALE = 0.01
DOWNSAMPLE = 5
MODEL = 'dynamic_flows'
CKPT = os.path.join(_SE3_DIR, 'runs_clfd', TASK + '_9demo', 'model.pth')
SAVE_DIR = os.path.join(_HERE, 'runs_clfd_eval', TASK)

TRIAL_INDEX = 0                 # which demo's start to roll out from / path to seed obstacle

# ---- moving obstacle ----
OBS_RADIUS = 0.02               # obstacle radius (m)
OBS_CROSS_FRAC = 0.3            # anchor point P0 on the nominal path (0=start,1=goal)
OBS_DIR = np.array([0.0, 1.0, 0.0])   # primary motion direction (auto-normalized)
OBS_MODE = 'oscillate'          # 'linear' | 'oscillate' | 'circular'
OBS_SPEED = 0.15                # [linear]   sweep speed (m/s)
OBS_AMP = 0.12                  # [oscillate/circular] amplitude / orbit radius (m)
OBS_FREQ = 0.25                 # [oscillate/circular] frequency (Hz)

# ---- CBF ----
SAFETY_BUFFER = 0.03            # extra margin to cover the moving obstacle's per-step
                                # displacement (OBS_SPEED*DT) that myopic CBF can't foresee
SAFETY_ALPHA = 15.0
SAFETY_N_SAMPLES = 32
SAFETY_METHOD = 'linearized'
DT = 0.01 * DOWNSAMPLE          # rollout dt = 0.05 (matches downsample)
# ===========================================================================


def net_dx(msvf, x, device):
    """One way1 step velocity dx = msvf(x) in the tangent chart (grad needed for J)."""
    xt = torch.as_tensor(np.asarray(x), dtype=torch.float32,
                         device=device).unsqueeze(0).requires_grad_(True)
    return msvf(xt, already_tangent=True).squeeze(0).detach().cpu().numpy()


def rollout(msvf, x0, n_steps, dt, goal_H, device, obs_pos_fn=None, wrapper=None):
    """way1 rollout. If wrapper given, update its center_world to obs_pos_fn(k)
    each step (moving obstacle). Returns EE positions and clearance-to-obstacle."""
    x = np.asarray(x0, dtype=np.float64).copy()
    ee = [x_hat_to_H(x, goal_H)[:3, 3]]
    clr = []
    obs_path = []
    for k in range(n_steps):
        if obs_pos_fn is not None:
            opos = obs_pos_fn(k)
            obs_path.append(opos)
            if wrapper is not None:
                wrapper.center_world.copy_(torch.as_tensor(
                    opos, dtype=wrapper.center_world.dtype, device=wrapper.center_world.device))
        dx = net_dx(msvf, x, device)
        x = x + dx * dt
        p = x_hat_to_H(x, goal_H)[:3, 3]
        ee.append(p)
        if obs_pos_fn is not None:
            clr.append(float(np.linalg.norm(p - opos) - OBS_RADIUS))
    return np.array(ee), np.array(clr), np.array(obs_path)


def make_gif(ee_nom, ee_safe, obs_path, goal_p, radius, save_path, n_frames=80):
    """Animate the moving obstacle + the safe (CBF) and nominal end-effectors."""
    M = len(obs_path)
    stride = max(1, M // n_frames)
    frames = list(range(0, M, stride))
    # unit sphere for the obstacle
    u, v = np.mgrid[0:2*np.pi:14j, 0:np.pi:7j]
    sx, sy, sz = np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v)
    allpts = np.vstack([ee_nom, ee_safe, obs_path])
    lo, hi = allpts.min(0) - radius, allpts.max(0) + radius

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')

    def draw(k):
        ax.cla()
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        # paths traced so far
        ax.plot(*ee_nom[:k+1].T, color='C3', lw=1.3, alpha=0.7, label='nominal (no CBF)')
        ax.plot(*ee_safe[:k+1].T, color='C0', lw=1.6, alpha=0.9, label='safe (CBF)')
        # current EE markers
        ax.scatter(*ee_nom[k], color='C3', s=40)
        ax.scatter(*ee_safe[k], color='C0', s=40)
        # moving obstacle
        c = obs_path[k]
        ax.plot_surface(c[0]+radius*sx, c[1]+radius*sy, c[2]+radius*sz,
                        color='orange', alpha=0.35, linewidth=0)
        ax.scatter(*goal_p, c='green', s=90, marker='*', label='goal')
        ax.set_title(f'Dynamic obstacle avoidance  (step {k}/{M})', fontsize=10)
        ax.legend(loc='upper left', fontsize=8)

    anim = animation.FuncAnimation(fig, draw, frames=frames, interval=60)
    anim.save(save_path, writer=animation.PillowWriter(fps=15))
    plt.close(fig)
    print(f'[gif]  -> {save_path}  ({len(frames)} frames)')


def main():
    device = torch.device(DEVICE)
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f'[run] DYNAMIC obstacle test  task={TASK}  device={device}')

    data = GenericSE3Dataset(DATA_PATH, fmt='xyz_quat', dt=0.01, pos_scale=POS_SCALE)
    data = downsample_dataset(data, DOWNSAMPLE)
    msvf = build_model(data.goal_H, device, model_kind=MODEL)
    blob = torch.load(CKPT, map_location=device)
    msvf.load_state_dict(blob['params'] if 'params' in blob else blob)
    base_dynamics = msvf.dynamics                     # keep the un-wrapped dynamics

    demo_x = data.main_trajs[TRIAL_INDEX]
    x0 = demo_x[0]
    N = demo_x.shape[0] - 1

    # ---- obstacle motion: sweep through P0 (on the nominal path) at t_cross ----
    nominal_npz = os.path.join(SAVE_DIR, f'nominal_ee_paths_way1.npz')
    if os.path.exists(nominal_npz):
        prev = np.load(nominal_npz)
        key = list(prev.files)[TRIAL_INDEX]
        P0 = np.asarray(prev[key][int(OBS_CROSS_FRAC * (len(prev[key]) - 1))], np.float64)
    else:
        H = np.array([x_hat_to_H(demo_x[t], data.goal_H) for t in range(demo_x.shape[0])])
        P0 = H[int(OBS_CROSS_FRAC * (H.shape[0] - 1)), :3, 3]
    d = OBS_DIR / (np.linalg.norm(OBS_DIR) + 1e-9)
    # second axis perpendicular to d (for circular orbit)
    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e2 = np.cross(d, ref); e2 /= (np.linalg.norm(e2) + 1e-9)
    w = 2 * np.pi * OBS_FREQ
    if OBS_MODE == 'linear':
        k_cross = OBS_CROSS_FRAC * N
        obs_pos_fn = lambda k: P0 + d * OBS_SPEED * ((k - k_cross) * DT)
        print(f'[obs] linear sweep through P0={P0} dir={d} speed={OBS_SPEED} m/s')
    elif OBS_MODE == 'oscillate':
        # back-and-forth through P0 along d -> crosses the path region repeatedly
        obs_pos_fn = lambda k: P0 + d * OBS_AMP * np.sin(w * k * DT)
        print(f'[obs] oscillate about P0={P0} dir={d} amp={OBS_AMP} m freq={OBS_FREQ} Hz')
    elif OBS_MODE == 'circular':
        obs_pos_fn = lambda k: P0 + OBS_AMP * (np.cos(w * k * DT) * d + np.sin(w * k * DT) * e2)
        print(f'[obs] circular orbit about P0={P0} radius={OBS_AMP} m freq={OBS_FREQ} Hz')
    else:
        raise SystemExit(f'unknown OBS_MODE {OBS_MODE}')

    # ---- nominal rollout (no CBF) ----
    msvf.dynamics = base_dynamics
    ee_nom, clr_nom, obs_path = rollout(msvf, x0, N, DT, data.goal_H, device, obs_pos_fn)

    # ---- safe rollout (CBF, moving obstacle) ----
    wrapper = WorkspaceVCBFWrapper(
        base_dynamics, msvf, center_world=P0, radius_world=OBS_RADIUS + SAFETY_BUFFER,
        alpha_v=SAFETY_ALPHA, beta_softmin=500.0, alpha_latent=1.15, eta=1e-2,
        n_tau=SAFETY_N_SAMPLES, cbf_method=SAFETY_METHOD, cbf_dt=DT,
        cbf_newton_iters=3, v_mode='latent_line', device=device, print_stride=0,
    ).to(device)
    msvf.dynamics = wrapper
    ee_safe, clr_safe, _ = rollout(msvf, x0, N, DT, data.goal_H, device, obs_pos_fn, wrapper)

    # ---- metrics ----
    def report(name, clr):
        print(f'[{name}] min_clearance={clr.min()*1000:.1f} mm   '
              f'collided={"YES" if clr.min() < 0 else "no"}  '
              f'(steps inside: {(clr<0).sum()}/{len(clr)})')
    report('nominal', clr_nom)
    report('safe   ', clr_safe)
    goal_p = data.goal_H[:3, 3]
    print(f'[safe] final goal dist = {np.linalg.norm(ee_safe[-1]-goal_p)*1000:.1f} mm')

    # ---- plot ----
    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_subplot(1, 2, 1, projection='3d')
    ax.plot(*ee_nom.T, color='C3', lw=1.5, alpha=0.8, label='nominal (no CBF)')
    ax.plot(*ee_safe.T, color='C0', lw=1.5, alpha=0.9, label='safe (CBF)')
    ax.plot(*obs_path.T, color='orange', lw=1.0, ls='--', alpha=0.7, label='obstacle path')
    # obstacle spheres at a few snapshots
    for frac in (0.0, 0.5, 1.0):
        c = obs_path[int(frac * (len(obs_path) - 1))]
        u, v = np.mgrid[0:2*np.pi:16j, 0:np.pi:8j]
        ax.plot_surface(c[0]+OBS_RADIUS*np.cos(u)*np.sin(v),
                        c[1]+OBS_RADIUS*np.sin(u)*np.sin(v),
                        c[2]+OBS_RADIUS*np.cos(v), color='orange', alpha=0.15, linewidth=0)
    ax.scatter(*goal_p, c='green', s=80, marker='*', label='goal')
    ax.set_title('EE paths vs MOVING obstacle'); ax.legend(fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(clr_nom*1000, color='C3', label='nominal (no CBF)')
    ax2.plot(clr_safe*1000, color='C0', label='safe (CBF)')
    ax2.axhline(0, color='red', ls='--', lw=1.0, label='collision (0)')
    ax2.set_xlabel('step'); ax2.set_ylabel('clearance to moving obstacle (mm)')
    ax2.set_title('clearance over time'); ax2.legend(fontsize=8)
    plt.tight_layout()
    fig_path = os.path.join(SAVE_DIR, 'dynamic_obstacle.png')
    plt.savefig(fig_path, dpi=130); plt.close(fig)
    print(f'[plot] -> {fig_path}')

    # ---- animated gif ----
    L = min(len(ee_nom), len(ee_safe), len(obs_path))
    make_gif(ee_nom[:L], ee_safe[:L], obs_path[:L], goal_p, OBS_RADIUS,
             os.path.join(SAVE_DIR, 'dynamic_obstacle.gif'))


if __name__ == '__main__':
    main()
