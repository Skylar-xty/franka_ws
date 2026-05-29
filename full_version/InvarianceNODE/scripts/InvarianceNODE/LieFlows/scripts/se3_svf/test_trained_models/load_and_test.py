import os
import numpy as np
import torch
from liesvf import loading_models, riemannian_manifolds, dynamic_systems
from liesvf.network_models.tangent_inn import SE3_models
from liesvf.utils import load_torch_file
from liesvf.robot_testers import se3_evaluation
from liesvf.safety import WorkspaceVCBFWrapper

## Device: CPU/GPU ##
device = torch.device('cuda:' + str(0) if torch.cuda.is_available() else 'cpu')
device = 'cpu'

## Testing parameters ##
## trained models: DynamicFlows/Neural Splines
MODEL = 'DynamicFlows'

## Reachability-V CBF safety filter ##
ENABLE_SAFETY = True           # False -> identical to the original rollout
SAFETY_RADIUS = 0.05            # visual obstacle radius (metres) — what's drawn
SAFETY_BUFFER = 0.0           # CBF sees inflated radius = RADIUS + BUFFER. Compensates
                                # for discrete-time CBF overshoot + latent→workspace
                                # chain dilution. Larger = more safety margin / detour.
SAFETY_ALPHA = 10              # class-K rate on V; larger = more aggressive
SAFETY_CENTER = None            # None -> sample trial SAFETY_TRIAL_INDEX at SAFETY_TRIAL_FRAC;
                                # else pass a (3,) array in world frame
SAFETY_TRIAL_INDEX = 2          # which saved nominal trial drives obstacle placement
                                # AND which IC the rollout starts at (skips earlier ICs)
SAFETY_TRIAL_FRAC = 0.08        # fraction along that trial to place obstacle
                                # (0=start, 0.5=midpoint, 1=goal)
SAFETY_N_SAMPLES = 32           # boundary samples for latent pushforward
SAFETY_METHOD = 'linearized'    # 'linearized'      — current closed-form Manek-Kolter (continuous)
                                # 'discrete_latent' — Method 1: V(z + ż·dt) ≥ (1-α·dt)V(z), latent Euler
                                # 'discrete_full'   — Method 2: V(F(z, ż, dt)) ≥ (1-α·dt)V(z),
                                #                     uses chain_step_fn if registered (else latent Euler)
SAFETY_NEWTON_ITERS = 3         # Newton iterations for discrete CBF methods (ignored by 'linearized')
SAFETY_DT = 1.0/240.0           # control loop dt (must match PyBullet time_step in se3_test.py)

## Forward-integration mode ##
INTEGRATION_MODE = 'way1'       # 'way1'             — Euclidean Euler in x_hat (matches training).
                                # 'reference_latent' — closed-form latent dz = -alpha_latent·z,
                                #                      pulled back via J^{-1} and Adj_{H_origin}.
                                #                      Naturally damps near goal; bypasses safety
                                #                      wrapper (CBF assumes nominal radial-unit dz).
INTEGRATION_ALPHA_LATENT = 1.15 # latent decay rate for 'reference_latent' (matches wrapper alpha_latent)

if __name__ == '__main__':
    ## Load Vector Field Model ##
    dirname = os.path.abspath(os.path.dirname(__file__)+'/../')
    if MODEL=='Neural Splines':
        load_file = 'neural_se3.pth'
    elif MODEL =='DynamicFlows':
        load_file = 'dynamic_se3.pth'
    load_file = os.path.join(dirname, load_file)
    load_params = load_torch_file(load_file)
    if MODEL=='Neural Splines':
        manifold = riemannian_manifolds.SE3Map()
        dynamics = dynamic_systems.ScaledLinearDynamics(dim = 6)
        bijective_mapping = SE3_models.SE3NeuralFlows()

        model = loading_models.MainManifoldModel(device=device, bijective_map = bijective_mapping, dynamics = dynamics, manifold= manifold)
        msvf = model.get_msvf()
        msvf.load_state_dict(load_params['params'])
    elif MODEL=='DynamicFlows':
        manifold = riemannian_manifolds.SE3Map()
        dynamics = dynamic_systems.ScaledLinearDynamics(dim = 6)
        bijective_mapping = SE3_models.SE3DynamicFlows()

        model = loading_models.MainManifoldModel(device=device, bijective_map = bijective_mapping, dynamics = dynamics, manifold= manifold)
        msvf = model.get_msvf()
        msvf.load_state_dict(load_params['params'])

    ## Run Policy in Test Environment ##
    here = os.path.dirname(os.path.abspath(__file__))
    # Persistent nominal baseline (no-safety rollouts) — drawn as gray reference,
    # only overwritten when the script runs with ENABLE_SAFETY=False.
    nominal_paths_file = os.path.join(here, 'nominal_ee_paths_se3.npz')
    # Per-run save target for the safety-filtered rollouts.
    safety_paths_file  = os.path.join(here, 'safety_ee_paths_se3.npz')

    obstacle_center = None
    obstacle_radius = None
    if ENABLE_SAFETY:
        if SAFETY_CENTER is not None:
            obstacle_center = np.asarray(SAFETY_CENTER, dtype=np.float64)
        elif os.path.exists(nominal_paths_file):
            prev = np.load(nominal_paths_file)
            keys = list(prev.files)
            if keys:
                key = keys[SAFETY_TRIAL_INDEX] if SAFETY_TRIAL_INDEX < len(keys) else keys[0]
                trj = prev[key]
                idx = int(np.clip(SAFETY_TRIAL_FRAC, 0.0, 1.0) * (len(trj) - 1))
                obstacle_center = np.asarray(trj[idx], dtype=np.float64)
                print('[safety] obstacle sourced from saved nominal trial '
                      '"{}" at frac={}'.format(key, SAFETY_TRIAL_FRAC))
        if obstacle_center is None:
            obstacle_center = np.array([0.55, -0.05, 0.7], dtype=np.float64)
        obstacle_radius = float(SAFETY_RADIUS)

        # Match V's geometry to the deployment's integration mode so the CBF
        # predicts the same trajectory the policy actually traces.
        v_mode_for_safety = ('pose_rollout' if INTEGRATION_MODE == 'reference_latent'
                             else 'latent_line')
        msvf.dynamics = WorkspaceVCBFWrapper(
            msvf.dynamics, msvf,
            center_world=obstacle_center,
            radius_world=obstacle_radius + SAFETY_BUFFER,  # inflated radius for CBF math
            alpha_v=SAFETY_ALPHA,
            beta_softmin=500.0,       # smooth-min sharpness (spec §7); larger ≈ hard min.
                                      # log(K)/beta = log(64)/500 ≈ 8mm worst-case gap
            alpha_latent=INTEGRATION_ALPHA_LATENT,  # used by both V and (for pose_rollout) nominal dz
            eta=1e-2,                 # T_fin terminal-ball radius (spec §6)
            n_tau=SAFETY_N_SAMPLES,
            cbf_method=SAFETY_METHOD,
            cbf_dt=SAFETY_DT,
            cbf_newton_iters=SAFETY_NEWTON_ITERS,
            v_mode=v_mode_for_safety,
            device=device,
            print_stride=1,
        ).to(device)
        print('[safety] v_mode={} (matched to integration_mode={})'.format(
            v_mode_for_safety, INTEGRATION_MODE))
        print('[safety] workspace V-CBF: visual_radius={}, cbf_radius={} (+{:.3f}m buffer), '
              'center={}, n_tau={}, method={}'.format(
                  obstacle_radius, obstacle_radius + SAFETY_BUFFER, SAFETY_BUFFER,
                  obstacle_center.tolist(), SAFETY_N_SAMPLES, SAFETY_METHOD))
        save_paths_file = safety_paths_file
    else:
        print('[safety] disabled — running pure LieFlow rollout')
        save_paths_file = nominal_paths_file

    # Always display the nominal baseline as gray reference; save current run
    # to whichever file is appropriate for the mode (so safety runs do NOT
    # overwrite the nominal baseline).
    se3_evaluation(msvf, device,
                   display_paths_file=nominal_paths_file,
                   save_paths_file=save_paths_file,
                   obstacle_center=obstacle_center,
                   obstacle_radius=obstacle_radius,
                   start_trial=SAFETY_TRIAL_INDEX if ENABLE_SAFETY else 0,
                   integration_mode=INTEGRATION_MODE,
                   alpha_latent=INTEGRATION_ALPHA_LATENT)
