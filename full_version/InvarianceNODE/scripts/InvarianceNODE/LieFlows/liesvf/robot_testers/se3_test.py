import numpy as np
import pybullet as p
import os
import time
from tqdm import tqdm

import matplotlib.pyplot as plt

from liesvf.environments import DariasHandSimple
from liesvf.kinematics import DarIASArm
from liesvf.riemannian_manifolds.liegroups.numpy import SE3

import torch
from liesvf.utils import makedirs
from liesvf.utils import to_torch,to_numpy
from liesvf.utils.geometry import invert_H

DRAW_STRIDE = 25  # draw a debug line every Nth step (saved trajectory is unaffected)

q_inits = []
q_inits.append(np.array([0.2466, 1.234, 1.971, -1.0153, -1.81158, 0.20280, -1.17]))
q_inits.append(np.array([-0.6033, 1.202, 1.920, -1.69, -1.86, 0.078, -1.19]))
q_inits.append(np.array([0.447, 1.116, 2.01, -1.161, -1.910, 0.403, -1.209]))
q_inits.append(np.array([-0.3618, 1.089, 2.524, -1.584, -1.646, 0.085, -1.209]))
q_inits.append(np.array([0.50484, 1.3375860, 1.6416, -1.1276, -1.81, 0.108, -1.208]))
q_inits.append(np.array([-0.360, 1.231, 1.346, -2.0469, -1.845, 0.104, -1.207]))
q_inits.append(np.array([0.645, 1.444, 1.256, -0.7008, -1.824, 0.1562, -1.207]))
q_inits.append(np.array([0.6385, 1.439, 1.252, -1.152, -1.80, 0.160, -1.207]))
q_inits.append(np.array([0.1602, 1.564, 1.147, -1.163, -1.8047, 0.195, -1.2192]))
q_inits.append(np.array([0.2523, 1.634, 1.091, -1.440, -1.803, 0.1945, -1.219]))

class Controller():
    def __init__(self, policy, device, dt=1 / 240., dtype='float64', q_home = None,
                 integration_mode='way1', alpha_latent=1.15):
        """
        integration_mode:
          'way1'              -- Euclidean Euler in x_hat coords, then convert to
                                 equivalent spatial twist for the joint pipeline.
                                 Matches how the policy was trained.
          'reference_latent'  -- Bypass policy.dynamics and use the closed-form
                                 latent decay dz = -alpha*z (with alpha=alpha_latent),
                                 then standard pullback (J^{-1}, Adj_{H_origin}) and
                                 left-composition. Naturally damps near goal because
                                 ||dz|| = alpha*||z|| -> 0 as z -> 0. Disables the
                                 safety wrapper for this mode (CBF assumes the
                                 nominal dynamics, not the reference latent).
        """
        self.dt = dt
        self.dtype = dtype
        self.device = device

        self.link_id = 'R_endeffector_link'

        self.darias = DarIASArm()
        self.policy = policy

        self.H_origin = to_numpy(self.policy.H_origin)

        self.H_origin_inv = invert_H(self.H_origin)

        self.q_home = q_home
        self.last_ee_pos = None
        self.last_ee_R = None

        self.integration_mode = integration_mode
        self.alpha_latent = float(alpha_latent)
        # Cached SE(3) Adjoint of H_origin (6x6), reused every tick in 'reference_latent'.
        self.Adj_H_origin = SE3.from_matrix(self.H_origin, normalize=True).adjoint()

    def get_action(self, state):
        ## SE3 ##
        ## Action is applied in Position, so you might integrate your acceleration ##
        joint_poses = state[0, :7]
        joint_vels = state[0, 7:]

        self.darias.update_kindyn(joint_poses)
        x_ee_p = self.darias.link_fk(self.link_id)
        self.last_ee_pos = np.asarray(x_ee_p[0]).copy()
        self.last_ee_R = np.asarray(x_ee_p[1]).copy()
        Htw = np.eye(4)
        Htw[:3, :3] = x_ee_p[1]
        Htw[:3, -1] = x_ee_p[0]
        J_ee_w = self.darias.link_worldJ(self.link_id)
        J_pinv = np.linalg.pinv(J_ee_w)
        ###################

        ### SE3 error ###
        Htl = np.matmul(self.H_origin_inv, Htw)
        Xe = SE3.from_matrix(Htl, normalize=True)
        x_hat_now_np = Xe.log()
        error = np.linalg.norm(x_hat_now_np)
        #################

        ## SE3 policy ##
        # Two integration modes (selected by self.integration_mode):
        #   'way1'             -- Euclidean Euler in x_hat (matches training).
        #   'reference_latent' -- closed-form latent dz = -alpha*z, pulled back
        #                         to spatial twist via J^{-1} and Adj_{H_origin}.
        if self.integration_mode == 'reference_latent':
            # Closed-form latent decay (radial-linear, not radial-unit). With
            # the safety wrapper attached AND configured with v_mode='pose_rollout',
            # routing through `policy(x_hat)` lets the wrapper apply CBF using
            # the matching nominal dynamics (-alpha*z) and pose-rollout V.
            # Without a wrapper, substitute -alpha*z manually.
            if hasattr(self.policy, 'dynamics') and hasattr(self.policy.dynamics, 'set_actual_ee_pos'):
                self.policy.dynamics.set_actual_ee_pos(self.last_ee_pos, self.last_ee_R)

            dyn = getattr(self.policy, 'dynamics', None)
            wrapper_active = dyn is not None and hasattr(dyn, 'reachability_V')
            if wrapper_active:
                x_hat_now_t = to_torch(x_hat_now_np[None, :], device=self.device).float()
                dx_hat_t = self.policy(x_hat_now_t, already_tangent=True)     # (6,)
                dx_hat_np = to_numpy(dx_hat_t).reshape(-1)
            else:
                x_hat_t = to_torch(x_hat_now_np[None, :], device=self.device).float()
                x_hat_t.requires_grad_(True)
                z_t, J_t = self.policy.bijective_map.pushforward(x_hat_t)
                dz_t = -self.alpha_latent * z_t                                # (1, 6)
                J_inv_t = torch.inverse(J_t)
                dx_hat_t = torch.einsum('bqx,bx->bq', J_inv_t, dz_t).squeeze(0)
                dx_hat_np = to_numpy(dx_hat_t).reshape(-1)
            # Spatial twist via Adj_{H_origin} (cached at __init__).
            dxw = self.Adj_H_origin @ dx_hat_np                                # (6,)
        else:
            # Way 1 (default). Training fits flow(x_hat) ≈ d/dt x_hat where
            # x_hat = LogMap(H_origin^{-1}·H), so the deployment integrates
            # Euclideanly in x_hat coords. Existing joint pipeline does spatial-
            # twist left-composition; we convert Way-1's H_next into the
            # equivalent spatial twist.
            if hasattr(self.policy, 'dynamics') and hasattr(self.policy.dynamics, 'set_actual_ee_pos'):
                self.policy.dynamics.set_actual_ee_pos(self.last_ee_pos, self.last_ee_R)
            if hasattr(self.policy, 'dynamics') and hasattr(self.policy.dynamics, 'set_chain_context'):
                self.policy.dynamics.set_chain_context(J_ee_w, J_pinv)

            # already_tangent=True returns dx_hat directly (no Pullback). The
            # safety wrapper at policy.dynamics still fires inside this call.
            x_hat_now_t = to_torch(x_hat_now_np[None, :], device=self.device).float()
            dx_hat_t = self.policy(x_hat_now_t, already_tangent=True)
            dx_hat_np = to_numpy(dx_hat_t).reshape(-1)                       # (6,)

            # === Goal-shake mitigation ===
            # Trained ScaledLinearDynamics has ||dz|| ∈ [0.37, 2.72] (never zero
            # at z=0). With dt=1/240 this is a constant chart-coord step
            # regardless of how close x_hat is to the goal. Once ||x_hat|| <
            # step, the Euclidean update lands past zero and the EE oscillates.
            # Cap step magnitude at ||x_hat|| so we land at most at the goal,
            # never past it. Direction is preserved; only the size is shortened.
            step_norm = float(np.linalg.norm(dx_hat_np)) * self.dt
            x_norm = float(np.linalg.norm(x_hat_now_np))
            if step_norm > x_norm:
                dx_hat_np = dx_hat_np * (x_norm / max(step_norm, 1e-12))

            x_hat_next_np = x_hat_now_np + dx_hat_np * self.dt
            H_next = self.H_origin @ SE3.exp(x_hat_next_np).as_matrix()
            delta = H_next @ invert_H(Htw)
            dxw = SE3.from_matrix(delta, normalize=True).log() / self.dt     # (6,)
        ################

        ## Map velocity to configuration Space ##
        dq = J_pinv @ dxw

        ## Add Null Space Control ##
        q_home = np.array([-0.361, 1.08, 2.52, -1.58, -1.64, 0.08, -1.20])
        dq_home = - (joint_poses - q_home)
        I = np.eye(7)
        J = self.darias.link_localJ(self.link_id)
        JTpinv = np.linalg.pinv(J.T)
        IJJ = (I - np.matmul(J.T, JTpinv))
        dq_null =  np.matmul(IJJ, dq_home)
        dq += dq_null
        ############################

        joint_poses, joint_vels = self.step(joint_poses, joint_vels, dq)
        return joint_poses, joint_vels, [error]

    def step(self, joint_poses, joint_vels, joint_accs):
        norm_v = np.linalg.norm(joint_accs) + 0.0001
        joint_accs = joint_accs / norm_v * np.tanh(norm_v / 2) * 2
        joint_poses = joint_poses + joint_accs * self.dt
        joint_vels = joint_accs
        return joint_poses, joint_vels


def se3_evaluation(policy, device, paths_file=None,
                   display_paths_file=None, save_paths_file=None,
                   obstacle_center=None, obstacle_radius=None,
                   start_trial=0,
                   integration_mode='way1', alpha_latent=1.15):
    p.connect(p.GUI,
              options='--background_color_red=1. --background_color_green=1. --background_color_blue=1.')
    p.resetDebugVisualizerCamera(2.0, 127.2, -49.4, [0.04, 0.06, 0.31])
    time_step = 1 / 250.
    env = DariasHandSimple(time_step=time_step)

    if obstacle_center is not None and obstacle_radius is not None:
        vid = p.createVisualShape(p.GEOM_SPHERE, radius=float(obstacle_radius),
                                  rgbaColor=[0.9, 0.2, 0.2, 0.45])
        p.createMultiBody(baseMass=0.0,
                          baseVisualShapeIndex=vid,
                          baseCollisionShapeIndex=-1,
                          basePosition=[float(c) for c in obstacle_center])

    # Yellow marker tracking the SAME point on the robot the CBF treats as
    # "the robot": the origin of link `R_endeffector_link` (the EE link).
    # Other parts of the gripper (fingers, palm) are NOT in the constraint.
    marker_vid = p.createVisualShape(p.GEOM_SPHERE, radius=0.025,
                                     rgbaColor=[1.0, 1.0, 0.0, 0.85])
    ee_marker_id = p.createMultiBody(baseMass=0.0,
                                     baseVisualShapeIndex=marker_vid,
                                     baseCollisionShapeIndex=-1,
                                     basePosition=[0.0, 0.0, 0.0])

    ## Controller ##
    controller = Controller(policy=policy, device=device,
                            integration_mode=integration_mode,
                            alpha_latent=alpha_latent)
    print('[controller] integration_mode={}  alpha_latent={}'.format(
        integration_mode, alpha_latent))
    ################

    # Backward-compatible defaulting: if caller passed only `paths_file`,
    # use it for both display and save.
    if display_paths_file is None:
        display_paths_file = paths_file
    if save_paths_file is None:
        save_paths_file = paths_file
    if display_paths_file is None and save_paths_file is None:
        save_paths_file = os.path.join(os.getcwd(), 'ee_paths_se3.npz')

    if display_paths_file is not None and os.path.exists(display_paths_file):
        prev_data = np.load(display_paths_file)
        print('Drawing {} reference trajectories from {}'.format(len(prev_data.files), display_paths_file))
        for key in prev_data.files:
            path = prev_data[key]
            n = len(path)
            for j in range(0, n - 1, DRAW_STRIDE):
                end_j = min(j + DRAW_STRIDE, n - 1)
                p.addUserDebugLine(path[j].tolist(), path[end_j].tolist(),
                                   lineColorRGB=[0.0, 0.45, 1.0], lineWidth=3)
    elif display_paths_file is not None:
        print('No reference trajectories found at {} (yet).'.format(display_paths_file))

    if save_paths_file is not None:
        print('Will save trajectories to {} after each trial.'.format(save_paths_file))

    # Per-step diagnostic CSV (V, |corr|, d_obs, pos/ori deviation from goal).
    metrics_file = None
    if save_paths_file is not None:
        metrics_file = os.path.splitext(save_paths_file)[0] + '_metrics.csv'
        with open(metrics_file, 'w') as f:
            f.write('trial,step,x,y,z,V,corr_norm,d_obs,pos_dev_goal,ori_dev_goal_rad\n')
        print('Will save per-step metrics to {}'.format(metrics_file))

    # Goal frame for deviation computation.
    H_origin_np = controller.H_origin
    R_origin_np = H_origin_np[:3, :3]
    t_origin_np = H_origin_np[:3, 3]

    n_trials = 10
    horizon = 1500
    succeded = 0
    new_paths = []
    start_trial = max(0, min(int(start_trial), n_trials - 1))
    if start_trial > 0:
        print('Starting rollout at trial {} (skipping {} earlier ICs).'.format(
            start_trial, start_trial))
    for itr in range(start_trial, n_trials):

        print('Iteration: {}'.format(itr))
        ############################
        q0 = q_inits[itr]
        state = env.reset(q0)
        p.addUserDebugLine([0., 0., -0.189], [1.5, 0., -0.189], [1., 0., 0.])

        trial_path = []
        prev_drawn_pos = None
        metrics_rows = []
        wrapper = getattr(policy, 'dynamics', None)
        for i in range(horizon):
            #### Get Control Action (Position Control)####
            a = controller.get_action(state)

            curr_pos = controller.last_ee_pos
            curr_R   = controller.last_ee_R
            if curr_pos is not None:
                trial_path.append(curr_pos.copy())
                # Move the yellow EE marker to the current tracked point
                p.resetBasePositionAndOrientation(
                    ee_marker_id, curr_pos.tolist(), [0.0, 0.0, 0.0, 1.0])
                if i % DRAW_STRIDE == 0:
                    if prev_drawn_pos is not None:
                        p.addUserDebugLine(prev_drawn_pos.tolist(), curr_pos.tolist(),
                                           lineColorRGB=[1.0, 0.0, 0.0], lineWidth=5)
                    prev_drawn_pos = curr_pos

                # Per-step metrics row.
                pos_dev = float(np.linalg.norm(curr_pos - t_origin_np))
                if curr_R is not None:
                    R_rel = R_origin_np.T @ curr_R
                    cos_t = np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0)
                    ori_dev = float(np.arccos(cos_t))
                else:
                    ori_dev = float('nan')
                V_val = float(getattr(wrapper, 'last_V', None) or float('nan')) \
                        if wrapper is not None and getattr(wrapper, 'last_V', None) is not None \
                        else float('nan')
                corr_val = float(getattr(wrapper, 'last_corr_norm', None) or float('nan')) \
                        if wrapper is not None and getattr(wrapper, 'last_corr_norm', None) is not None \
                        else float('nan')
                d_obs_val = float(getattr(wrapper, 'last_d_obs', None) or float('nan')) \
                        if wrapper is not None and getattr(wrapper, 'last_d_obs', None) is not None \
                        else float('nan')
                metrics_rows.append((itr, i,
                                     float(curr_pos[0]), float(curr_pos[1]), float(curr_pos[2]),
                                     V_val, corr_val, d_obs_val, pos_dev, ori_dev))

            if a[2][0] < 0.01:
                succeded += 1
                break

            state, reward, done, success = env.step(a[:2])
            #############################

        if len(trial_path) > 1:
            new_paths.append(np.asarray(trial_path))
            # Save after every trial so a Ctrl+C or window close still preserves
            # what has been recorded so far.
            if save_paths_file is not None:
                np.savez(save_paths_file,
                         **{'trial_{}'.format(k): arr for k, arr in enumerate(new_paths)})
                print('  [saved {} trial(s) so far → {}]'.format(len(new_paths), save_paths_file))
            if metrics_file is not None and metrics_rows:
                with open(metrics_file, 'a') as f:
                    for row in metrics_rows:
                        f.write(','.join('{:.6g}'.format(v) if isinstance(v, float)
                                          else str(v) for v in row) + '\n')

    p.disconnect()

    print('Succeded Cases: ', succeded)


if __name__ == '__main__':
    import torch.nn as nn
    ## Device ##
    device = 'cpu'

    ## Policy ##
    class SillyPolicy(nn.Module):
        def __init__(self):
            super(SillyPolicy, self).__init__()
            self.H_origin = torch.eye(4)

        def forward(self, x):
            return torch.zeros(6)
    random_policy = SillyPolicy()

    ## Test Policy Model ##
    se3_evaluation(policy=random_policy, device=device)