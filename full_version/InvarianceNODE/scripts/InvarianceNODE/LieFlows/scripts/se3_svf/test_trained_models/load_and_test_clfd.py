"""
Load a CLFD-trained autonomous SE(3) ManifoldSVF and test it on a CLFD dataset,
with an optional Reachability-V CBF obstacle-avoidance filter.

This mirrors `load_and_test.py` (edit the CONSTANTS below, then run) but targets
the CLFD datasets in InvarianceNODE/se3-dataset/Dataset/clfd_data/ instead of the
PyBullet pouring task. Evaluation is trajectory rollout vs the demos (no robot
sim, since CLFD demos are not tied to the darias environment); the heavy lifting
is reused from ../test_external_datasets.py.

IMPORTANT — model compatibility:
  The V-CBF wrapper only fits the autonomous ManifoldSVF (the model produced by
  learn_clfd_dynamics.py / test_external_datasets.py, saved as runs_clfd/*/model.pth).
  The phase / Lyapunov / second-order models have different structures and are
  NOT loadable here.

Two-step usage (same convention as load_and_test.py):
  1. ENABLE_SAFETY = False  -> saves the nominal (no-obstacle) EE paths as the
     gray baseline + the obstacle source.
  2. ENABLE_SAFETY = True   -> places an obstacle on that baseline and runs the
     CBF-filtered rollout, comparing against the gray baseline.
"""

import os
import sys

# ../ is scripts/se3_svf (where test_external_datasets.py lives); ../../.. is repo root.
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

from test_external_datasets import (
    GenericSE3Dataset, build_model, evaluate, x_hat_to_H, rollout,
)
from learn_clfd_dynamics import downsample_dataset
from liesvf.safety import WorkspaceVCBFWrapper


# ===========================================================================
# CONSTANTS  — edit these, then run
# ===========================================================================
DEVICE = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'   # 'cuda' or 'cpu'

# ---- data + model ----
CLFD_DIR = os.path.abspath(os.path.join(
    _REPO_ROOT, '..', 'se3-dataset', 'Dataset', 'clfd_data'))
# TASK = 'openbox'
# TASK = 'bottle2shelf'
TASK = 'pouring'                # bottle2shelf | pouring | openbox | platestandingtolying
DATA_PATH = os.path.join(CLFD_DIR, TASK + '.npy')
POS_SCALE = 0.01                # CLFD ships in cm -> 0.01 to metres (must match training)
DOWNSAMPLE = 5                  # must match how the checkpoint was trained (learn_clfd_dynamics default 5)
MAX_TRJS = None                 # None = all 9 demos

MODEL = 'dynamic_flows'         # 'dynamic_flows' | 'neural_splines' (must match the checkpoint)
FLOW_STEPS = 10                 # neural-ODE depth — MUST match training (--flow-steps).
                                # fs25_vw was trained with 25; the repo/9demo default is 10.
# Checkpoint to load. Pointing at the flow-steps=25 + vel-weight run.
CKPT = os.path.join(_SE3_DIR, 'runs_clfd', 'pouring_fs10', 'model.pth')

# Where to save figures / metrics / EE-path npz for this run.
SAVE_DIR = os.path.join(_HERE, 'runs_clfd_eval', TASK)

# ---- forward integration ----
INTEGRATION_MODE = 'way1'       # 'way1' (Euclidean Euler, matches training) | 'ref_latent'
INTEGRATION_ALPHA_LATENT = 1.15 # latent decay rate for 'ref_latent'

# ---- Reachability-V CBF safety filter ----
ENABLE_SAFETY = True           # if False, just do the pure LieFlow rollout (saves the nominal baseline)
# ENABLE_SAFETY = os.environ.get('SAFETY', '1') == '1'   # env SAFETY=0 -> baseline
                                                        # (run first), SAFETY=1 -> CBF avoidance
SAFETY_RADIUS = 0.02            # drawn obstacle radius (m) -> 4cm-diameter real-world sphere
SAFETY_BUFFER = 0.02            # CBF sees radius + buffer (overshoot margin) -> eff r = 0.04
SAFETY_ALPHA = 3.0              # class-K rate on V (larger = more aggressive; lowered
                                # to reduce CBF over-correction / chattering)
ONLY_TRIAL = 0                  # evaluate just this ONE demo (clean figure); None = all
SAFETY_CENTER = None            # explicit (3,) world center, or None to auto-place
SAFETY_TRIAL_INDEX = 0          # which demo drives obstacle placement + which IC to start at
SAFETY_TRIAL_FRAC = 0.5         # fraction along that demo to place obstacle (0=start,1=goal) -> middle
SAFETY_N_SAMPLES = 32           # latent boundary samples for V
SAFETY_METHOD = 'linearized'    # 'linearized' | 'discrete_latent' | 'discrete_full'
SAFETY_NEWTON_ITERS = 3
SAFETY_DT = 0.05                # CBF dt — must match rollout dt = base_dt(0.01) * DOWNSAMPLE(5)
CBF_SKIP_FAR_DIST = 0.08        # >0 skips full V/grad-V when EE clearance exceeds this (m);
                                # CBF only engages within 8cm of the obstacle surface (big speedup)
PLOT_LATENT_FIELD = True        # also draw the z-space reachability value field V(z)
LATENT_ZDIMS = None             # which two latent dims to slice for V(z); None = auto-pick
                                # the two MOST CBF-corrected dims (data-driven)
LATENT_GRID_N = 35              # grid resolution for V(z) (NxN reachability evals)
SAFETY_SUBSTEP = 3              # Euler sub-steps per recorded point during rollout.
                                # >1 = finer integration -> kills the CBF sawtooth/
                                # chattering caused by coarse dt overshoot.
# ===========================================================================


def main():
    device = torch.device(DEVICE)
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f'[run] CLFD load+test  task={TASK}  model={MODEL}  device={device}')
    print(f'[run] ckpt={CKPT}')

    # ----- Data -----
    data = GenericSE3Dataset(DATA_PATH, fmt='xyz_quat', dt=0.01,
                             max_trjs=MAX_TRJS, pos_scale=POS_SCALE)
    data = downsample_dataset(data, DOWNSAMPLE)
    print(f'[data] goal_H translation (m) = {data.goal_H[:3, 3]}')

    # ----- Model + checkpoint -----
    msvf = build_model(data.goal_H, device, model_kind=MODEL, flow_steps=FLOW_STEPS)
    blob = torch.load(CKPT, map_location=device)
    msvf.load_state_dict(blob['params'] if 'params' in blob else blob)
    print('[model] loaded autonomous ManifoldSVF')

    # ----- Obstacle placement (only if safety on) -----
    obstacle_center = obstacle_radius = None
    if ENABLE_SAFETY:
        nominal_npz = os.path.join(SAVE_DIR, f'nominal_ee_paths_{INTEGRATION_MODE}.npz')
        if SAFETY_CENTER is not None:
            obstacle_center = np.asarray(SAFETY_CENTER, dtype=np.float64)
            print(f'[safety] explicit obstacle center {obstacle_center}')
        elif os.path.exists(nominal_npz):
            # Place on the actual NOMINAL ROLLOUT path (run with ENABLE_SAFETY=False
            # first to generate it) so the unfiltered rollout WOULD hit it and the
            # CBF has something to avoid. Placing on the demo misses, because the
            # rollout doesn't track the demo exactly.
            prev = np.load(nominal_npz)
            keys = list(prev.files)
            key = keys[SAFETY_TRIAL_INDEX] if SAFETY_TRIAL_INDEX < len(keys) else keys[0]
            trj = prev[key]                                   # (T,3) world EE path
            k = int(np.clip(SAFETY_TRIAL_FRAC, 0, 1) * (len(trj) - 1))
            obstacle_center = np.asarray(trj[k], dtype=np.float64)
            print(f'[safety] obstacle on NOMINAL ROLLOUT "{key}" frac={SAFETY_TRIAL_FRAC} '
                  f'-> {obstacle_center}')
        else:
            # Fallback: demo path (less reliable — rollout may not pass through it).
            demo_x = data.main_trajs[SAFETY_TRIAL_INDEX]
            H_demo = np.array([x_hat_to_H(demo_x[t], data.goal_H)
                               for t in range(demo_x.shape[0])])
            k = int(np.clip(SAFETY_TRIAL_FRAC, 0, 1) * (H_demo.shape[0] - 1))
            obstacle_center = H_demo[k, :3, 3]
            print(f'[safety] WARNING no nominal npz; obstacle on DEMO {SAFETY_TRIAL_INDEX} '
                  f'frac={SAFETY_TRIAL_FRAC} -> {obstacle_center} (may miss the rollout; '
                  f'run with ENABLE_SAFETY=False first)')
        obstacle_radius = float(SAFETY_RADIUS)

        v_mode = 'pose_rollout' if INTEGRATION_MODE == 'ref_latent' else 'latent_line'
        msvf.dynamics = WorkspaceVCBFWrapper(
            msvf.dynamics, msvf,
            center_world=obstacle_center,
            radius_world=obstacle_radius + SAFETY_BUFFER,
            alpha_v=SAFETY_ALPHA,
            beta_softmin=500.0,
            alpha_latent=INTEGRATION_ALPHA_LATENT,
            eta=1e-2,
            n_tau=SAFETY_N_SAMPLES,
            cbf_method=SAFETY_METHOD,
            cbf_dt=SAFETY_DT,
            cbf_newton_iters=SAFETY_NEWTON_ITERS,
            v_mode=v_mode,
            device=device,
            print_stride=200,
        ).to(device)
        print(f'[safety] V-CBF enabled (v_mode={v_mode}, method={SAFETY_METHOD}, '
              f'alpha_v={SAFETY_ALPHA}, cbf_radius={obstacle_radius + SAFETY_BUFFER})')
    else:
        print('[safety] disabled - pure LieFlow rollout (saves nominal baseline)')

    # ----- Evaluate (rollout vs demos; saves fig + metrics + EE-path npz) -----
    evaluate(msvf, data, device, SAVE_DIR,
             integration=INTEGRATION_MODE,
             alpha_latent=INTEGRATION_ALPHA_LATENT,
             obstacle_center=obstacle_center,
             obstacle_radius=obstacle_radius,
             cbf_skip_far_dist=CBF_SKIP_FAR_DIST,
             start_trial=SAFETY_TRIAL_INDEX if ENABLE_SAFETY else 0,
             substep=SAFETY_SUBSTEP, only_trial=ONLY_TRIAL)

    # ----- z-space reachability value field (latent HJB) -----
    if ENABLE_SAFETY and PLOT_LATENT_FIELD and isinstance(msvf.dynamics, WorkspaceVCBFWrapper):
        plot_latent_value_field(msvf, data, device, SAVE_DIR,
                                trial=ONLY_TRIAL if ONLY_TRIAL is not None else SAFETY_TRIAL_INDEX,
                                obstacle_center=obstacle_center)


def plot_latent_value_field(msvf, data, device, save_dir, trial, obstacle_center,
                            zdims=LATENT_ZDIMS, n=LATENT_GRID_N):
    """z-space (latent) reachability value field V(z) on a 2D slice, with the
    V=0 'unsafe set' boundary and the nominal vs CBF latent trajectories.

    This is the latent analogue of an HJB value field: the workspace obstacle,
    pulled back through the diffeomorphism into the linearised latent space.
    The other 4 latent dims are fixed at the slice through the nominal
    closest-approach point (where the collision would happen)."""
    wrapper = msvf.dynamics
    demo_x = data.main_trajs[trial]
    x0 = demo_x[0]
    steps = demo_x.shape[0] - 1

    # latent trajectories: CBF (filtered) and nominal (base, no CBF)
    roll_x, _ = rollout(msvf, x0, steps, data.dt, data.goal_H, INTEGRATION_MODE,
                        INTEGRATION_ALPHA_LATENT, device, substep=SAFETY_SUBSTEP)
    base = wrapper.base
    msvf.dynamics = base
    nom_x, nom_H = rollout(msvf, x0, steps, data.dt, data.goal_H, INTEGRATION_MODE,
                           INTEGRATION_ALPHA_LATENT, device, substep=SAFETY_SUBSTEP)
    msvf.dynamics = wrapper

    def to_z(xhat):
        with torch.no_grad():
            xt = torch.as_tensor(xhat, dtype=torch.float32, device=device)
            return msvf.bijective_map(xt).cpu().numpy()
    z_cbf, z_nom = to_z(roll_x), to_z(nom_x)

    # Per-dim CBF deviation from nominal -> rank, and (if zdims is None) auto-pick
    # the two MOST-corrected latent dims for the value-field slice.
    _L = min(len(z_cbf), len(z_nom))
    perdim_dev = np.abs(z_cbf[:_L] - z_nom[:_L]).max(axis=0)
    order = np.argsort(perdim_dev)[::-1]
    print('[latent] per-dim max |z_cbf - z_nom|: ' +
          '  '.join(f'z[{k}]={perdim_dev[k]:.4f}' for k in range(6)))
    print(f'[latent] most-corrected dims (desc): {order.tolist()}')
    if zdims is None:
        d0, d1 = int(order[0]), int(order[1])
        print(f'[latent] auto-selected slice dims for value field: z[{d0}], z[{d1}]')
    else:
        d0, d1 = zdims

    # ---- FAITHFUL latent-safety view: reachability value V(z(t)) ALONG each
    # trajectory (no 2D slicing artifact). V<0 = the predicted radial future from
    # that state would enter the obstacle. nominal should dip below 0; CBF stays >=0.
    def V_along(z_traj):
        out = np.zeros(len(z_traj))
        with torch.no_grad():
            for t in range(len(z_traj)):
                zt = torch.as_tensor(z_traj[t], dtype=torch.float32, device=device)
                out[t] = float(wrapper.reachability_V(zt).item())
        return out
    V_cbf, V_nom = V_along(z_cbf), V_along(z_nom)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(V_nom, '--', color='C3', lw=1.6, label='nominal (no CBF)')
    ax.plot(V_cbf, '-', color='C0', lw=1.8, label='CBF')
    ax.axhline(0.0, color='red', lw=1.0, ls=':', label='V=0 (unsafe below)')
    ax.fill_between(range(len(V_nom)), V_nom, 0, where=(V_nom < 0),
                    color='C3', alpha=0.2)
    ax.set_xlabel('step'); ax.set_ylabel('reachability value V(z(t))')
    ax.set_title('Latent reachability value along the trajectory\n'
                 '(V<0 = predicted future enters obstacle)', fontsize=10)
    ax.legend(loc='best', fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    fpath = os.path.join(save_dir, 'latent_value_vs_time.png')
    plt.savefig(fpath, dpi=130); plt.close(fig)
    print(f'[latent] V(z(t)) along trajectory -> {fpath}  '
          f'(nominal min V={V_nom.min():+.4f}, CBF min V={V_cbf.min():+.4f})')

    # ---- per-dim latent trajectories (nominal vs CBF) + deviation ----
    L = min(len(z_cbf), len(z_nom))
    zc, zn = z_cbf[:L], z_nom[:L]
    dev = zc - zn                                   # (L, 6)
    fig2, axes = plt.subplots(2, 4, figsize=(18, 8))
    for k in range(6):
        ax = axes[k // 4][k % 4]
        ax.plot(zn[:, k], '--', color='C3', lw=1.4, label='nominal')
        ax.plot(zc[:, k], '-', color='C0', lw=1.6, label='CBF')
        ax.set_title(f'z[{k}]', fontsize=10); ax.tick_params(labelsize=7)
        if k == 0:
            ax.legend(fontsize=8)
    # per-dim deviation z_cbf - z_nom
    axd = axes[1][2]
    for k in range(6):
        axd.plot(dev[:, k], lw=1.2, label=f'z[{k}]')
    axd.axhline(0, color='k', lw=0.6)
    axd.set_title('deviation  z_cbf - z_nom', fontsize=10)
    axd.legend(fontsize=7, ncol=2); axd.tick_params(labelsize=7)
    # total deviation norm
    axn = axes[1][3]
    axn.plot(np.linalg.norm(dev, axis=1), color='C2', lw=1.6)
    axn.set_title('||z_cbf - z_nom||', fontsize=10)
    axn.set_xlabel('step'); axn.tick_params(labelsize=7)
    fig2.suptitle('Latent trajectories per dimension: nominal (dashed) vs CBF (solid)',
                  fontsize=12)
    fig2.tight_layout()
    fpath2 = os.path.join(save_dir, 'latent_dims.png')
    fig2.savefig(fpath2, dpi=130); plt.close(fig2)
    print(f'[latent] per-dim latent trajectories -> {fpath2}')


if __name__ == '__main__':
    main()
