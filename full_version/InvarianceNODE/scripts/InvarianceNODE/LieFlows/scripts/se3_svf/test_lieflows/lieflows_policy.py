"""LieFlows SE(3) DS policy (+ optional Reachability-V CBF obstacle avoidance)
-> base-frame Franka twist.

Wraps the autonomous SE(3) ManifoldSVF trained by
`learn_clfd_dynamics.py` / `test_external_datasets.py` (saved as
`runs_clfd/<task>_fs<N>/model.pth`) and turns the current EE pose into a
base-frame spatial twist `[v, w]`:

    x_hat  = SE3.log(inv(H_o_world) @ g_world)    # body-twist chart at H_o
    dx_hat = msvf(x_hat)                          # chart velocity (CBF-filtered
                                                  #   in latent space if enabled)
    xi     = Ad_{H_o_world} @ dx_hat              # spatial twist in world frame

The model's goal `H_o_demo` (SE(3) Karcher mean of demo finals, in the cm->m
demo frame) is rigidly placed at a user-chosen world pose `H_o_world` so the
trajectory lands inside the Franka workspace. Because the chart
`inv(H_o_world) @ g` is left-invariant, the learned field is preserved and we
build the model directly with `H_origin = H_o_world`. A side benefit: the CBF's
predicted workspace positions then come out *directly in the WORLD
(panda_link0) frame*, so the mocap obstacle centre is fed in as-is (no
demo<->world transform needed).

Reachability-V CBF
------------------
When the `cbf` block has `enable: true`, `msvf.dynamics` is replaced (per tick,
only when the EE is within `skip_far_dist` of the obstacle) by
`WorkspaceVCBFWrapper`, which predicts the future EE trajectory in latent space,
forms a smooth-min signed distance to the (spherical) obstacle, and projects the
latent velocity onto the CBF-safe halfspace ``grad_V . z_dot + alpha_v . V >= 0``.
The obstacle centre lives in the WORLD frame and may be updated each tick from
mocap via `set_obstacle()`. This is exactly the filter validated offline by
`test_trained_models/load_and_test_clfd.py`, here driven by the live EE pose.

This mirrors `franka/test_se3_lpvds/lpvds_policy.py` (and `test_se3/se3_policy.py`)
but for the LieFlows model + latent CBF.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# --- Resolve the LieFlows repo on sys.path (this file lives at
#     <repo>/scripts/se3_svf/test_lieflows/lieflows_policy.py) -------------------
_HERE = Path(__file__).resolve().parent                 # .../scripts/se3_svf/test_lieflows
_SE3_DIR = _HERE.parent                                 # .../scripts/se3_svf
_REPO_ROOT = _HERE.parents[2]                            # .../LieFlows
for _p in (_REPO_ROOT, _SE3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from liesvf.riemannian_manifolds.liegroups.numpy import SE3                    # noqa: E402
from liesvf.safety import WorkspaceVCBFWrapper                                  # noqa: E402
from test_external_datasets import (                                           # noqa: E402
    GenericSE3Dataset, build_model, _adjoint_of_H, _euler_zyx_to_R,
)
from learn_clfd_dynamics import downsample_dataset                              # noqa: E402


def _resolve(path: str) -> str:
    """Expand ~ and resolve a relative path against scripts/se3_svf so configs
    can use repo-relative paths like `runs_clfd/openbox_fs10/model.pth`."""
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = _SE3_DIR / p
    return str(p.resolve())


def H_to_x_hat(H: np.ndarray, goal_H: np.ndarray) -> np.ndarray:
    """Chart coords of H wrt goal_H. Mirrors the test_external_datasets helper,
    but normalises the rotation: live FrankaState rotations are not perfectly
    orthogonal (~1e-7 drift), which trips liegroups' strict matrix check."""
    return SE3.from_matrix(np.linalg.inv(goal_H) @ H, normalize=True).log()


def _R_to_axis_angle(R: np.ndarray) -> tuple[np.ndarray, float]:
    cos_t = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(cos_t))
    if theta < 1e-6:
        return np.zeros(3), 0.0
    s = 2.0 * np.sin(theta)
    axis = np.array([R[2, 1] - R[1, 2],
                     R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]]) / s
    return axis, theta


@dataclass
class LieFlowsPolicyInfo:
    x_hat: np.ndarray         # (6,) chart coord [rho, phi]
    dx_hat: np.ndarray        # (6,) chart-frame velocity at H_o (post-CBF)
    pos_err_m: float          # ||p_world - p_goal_world||
    rot_err_rad: float        # axis-angle magnitude of R_world.T @ R_goal_world
    chart_dist: float         # ||x_hat||  (zero at the goal)
    # --- CBF diagnostics (NaN / False when the CBF did not run this tick) ---
    cbf_active: bool          # True if the CBF (not the bare DS) produced dx_hat
    d_obs_m: float            # signed clearance to obstacle surface (m), <0 inside
    V: float                  # reachability value V(z0)
    corr_norm: float          # ||latent correction|| (0 => CBF inactive / no push)


class LieFlowsPolicy:
    """Loads a trained LieFlows SE(3) msvf (+ optional latent CBF) and maps an
    EE pose to a base-frame spatial twist."""

    def __init__(
        self,
        ckpt_path: str,
        data_path: str,
        data_format: str = 'auto',
        pos_scale: float = 0.01,          # CLFD ships in cm -> 0.01 (MUST match training)
        dt: float = 0.01,
        downsample: Optional[int] = None,  # match training (CLFD default 5); only
                                           # affects the demo trace, not the field
        max_trjs: Optional[int] = None,
        model_kind: str = 'dynamic_flows',
        flow_steps: int = 10,             # neural-ODE depth — MUST match training
        # workspace placement of the demo goal
        goal_world_xyz: tuple[float, float, float] = (0.5, 0.0, 0.4),
        goal_world_rpy: Optional[tuple[float, float, float]] = None,
        # twist limits inside the policy (the envelope re-caps later)
        v_max: float = 0.3,
        w_max: float = 1.5,
        device: str = 'cpu',
        # Reachability-V CBF block (None / {'enable': False} -> bare DS)
        cbf: Optional[dict] = None,
    ):
        self.device = torch.device(device)
        self.v_max = float(v_max)
        self.w_max = float(w_max)

        # ----- dataset: recovers goal_H + demo traces (no robot sim) -----
        self._data = GenericSE3Dataset(
            _resolve(data_path), fmt=data_format, dt=dt, max_trjs=max_trjs,
            pos_scale=pos_scale)
        if downsample:
            self._data = downsample_dataset(self._data, int(downsample))
        H_o_demo = self._data.goal_H

        # ----- rigid placement of the demo goal into the Franka workspace -----
        H_o_world = np.eye(4)
        if goal_world_rpy is None:
            H_o_world[:3, :3] = H_o_demo[:3, :3]
        else:
            H_o_world[:3, :3] = _euler_zyx_to_R(np.asarray(goal_world_rpy,
                                                           dtype=np.float64))
        H_o_world[:3, 3] = np.asarray(goal_world_xyz, dtype=np.float64)
        self.H_o_world = H_o_world
        self.T_demo_to_world = H_o_world @ np.linalg.inv(H_o_demo)
        self.Ad_Ho_world = _adjoint_of_H(H_o_world)

        # ----- model + checkpoint (H_origin = world goal => world-frame chart) -----
        self.msvf = build_model(H_o_world, self.device, model_kind=model_kind,
                                flow_steps=flow_steps)
        blob = torch.load(_resolve(ckpt_path), map_location=self.device)
        self.msvf.load_state_dict(blob['params'] if 'params' in blob else blob)
        self.msvf.eval()

        # Keep the bare latent dynamics so we can toggle the CBF off when the EE
        # is far from the obstacle (big speedup; mirrors rollout's skip_far_dist).
        self._base_dynamics = self.msvf.dynamics

        # ----- optional Reachability-V CBF -----
        self.cbf = None
        self._cbf_skip_far_dist = 0.0
        self._obstacle_world = None        # (3,) world centre, set via set_obstacle()
        self._radius_world = 0.0           # physical radius + buffer
        cbf = cbf or {}
        if cbf.get('enable', False):
            self._radius_world = (float(cbf.get('radius', 0.05))
                                  + float(cbf.get('buffer', 0.0)))
            self._cbf_skip_far_dist = float(cbf.get('skip_far_dist', 0.08))
            v_mode = str(cbf.get('v_mode', 'latent_line'))
            # Centre is unknown until mocap reports; seed with the world goal so
            # the buffer registers correctly, then require set_obstacle() before
            # the CBF actually engages (guarded by self._obstacle_world).
            seed_center = np.asarray(cbf.get('xyz', H_o_world[:3, 3]),
                                     dtype=np.float64)
            self.cbf = WorkspaceVCBFWrapper(
                self._base_dynamics, self.msvf,
                center_world=seed_center,
                radius_world=self._radius_world,
                alpha_v=float(cbf.get('alpha_v', 3.0)),
                beta_softmin=float(cbf.get('beta_softmin', 500.0)),
                alpha_latent=float(cbf.get('alpha_latent', 1.15)),
                eta=float(cbf.get('eta', 1e-2)),
                n_tau=int(cbf.get('n_tau', 32)),
                cbf_method=str(cbf.get('method', 'linearized')),
                cbf_dt=float(cbf.get('cbf_dt', 0.05)),
                cbf_newton_iters=int(cbf.get('newton_iters', 3)),
                v_mode=v_mode,
                device=self.device,
                print_stride=0,        # we log via LieFlowsPolicyInfo instead
            ).to(self.device)
            if 'xyz' in cbf and cbf['xyz'] is not None:
                self.set_obstacle(seed_center)
        # IMPORTANT: leave msvf.dynamics == base here (no self-reference cycle),
        # toggle the wrapper in per tick inside step().

    # ------------------------------------------------------------------
    # introspection / scene
    # ------------------------------------------------------------------
    def cbf_enabled(self) -> bool:
        return self.cbf is not None

    def goal_world_pose(self) -> np.ndarray:
        return self.H_o_world.copy()

    def n_demos(self) -> int:
        return len(self._data.rot_trajs)

    def demo_start_pose(self, idx: int = 0) -> np.ndarray:
        """First pose of demo idx, transformed into world frame (for pre-roll)."""
        if not (0 <= idx < len(self._data.rot_trajs)):
            raise IndexError(
                f"demo idx {idx} out of range [0, {len(self._data.rot_trajs)})")
        return self.T_demo_to_world @ self._data.rot_trajs[idx][0]

    def demo_path_world(self, idx: int = 0) -> np.ndarray:
        """All (T, 4, 4) demo poses for demo idx, in world frame (RViz trace)."""
        Hs = self._data.rot_trajs[idx]
        return np.stack([self.T_demo_to_world @ H for H in Hs], axis=0)

    def obstacle_world(self) -> Optional[tuple[np.ndarray, float]]:
        """Current obstacle (centre_world, radius_world) or None if unset."""
        if self.cbf is None or self._obstacle_world is None:
            return None
        return self._obstacle_world.copy(), self._radius_world

    # ------------------------------------------------------------------
    def set_obstacle(self, center_world, radius: Optional[float] = None) -> None:
        """Update the obstacle centre (world frame) — call each tick from mocap.

        The radius is part of the safety spec (set once from the cbf config);
        pass `radius` only if you also want to override it live."""
        if self.cbf is None:
            return
        c = np.asarray(center_world, dtype=np.float64).reshape(3)
        self.cbf.center_world.copy_(torch.as_tensor(
            c, dtype=self.cbf.center_world.dtype, device=self.cbf.center_world.device))
        if radius is not None:
            self._radius_world = float(radius)
            self.cbf.radius_world = float(radius)
        self._obstacle_world = c

    # ------------------------------------------------------------------
    def goto_twist(
        self,
        g_world: np.ndarray,
        target_H_world: np.ndarray,
        k_pos: float = 0.6,
        k_rot: float = 0.6,
    ) -> np.ndarray:
        """Proportional twist driving EE to a target SE(3) pose (pre-roll)."""
        p_w, R_w = g_world[:3, 3], g_world[:3, :3]
        p_t, R_t = target_H_world[:3, 3], target_H_world[:3, :3]
        v_lin = k_pos * (p_t - p_w)
        sp = float(np.linalg.norm(v_lin))
        if sp > self.v_max:
            v_lin *= self.v_max / sp
        axis, theta = _R_to_axis_angle(R_t @ R_w.T)
        omega = k_rot * theta * axis
        wn = float(np.linalg.norm(omega))
        if wn > self.w_max:
            omega *= self.w_max / wn
        return np.concatenate([v_lin, omega])

    # ------------------------------------------------------------------
    def step(self, g_world: np.ndarray) -> tuple[np.ndarray, LieFlowsPolicyInfo]:
        """Map current EE pose to a world-frame twist via the trained SE(3) DS,
        with the latent CBF engaged when the EE is near the obstacle."""
        x_hat = H_to_x_hat(g_world, self.H_o_world)
        p_world = g_world[:3, 3]

        # Decide whether to engage the CBF this tick (cheap clearance gate).
        cbf_active = False
        d_obs_m = float('nan')
        if self.cbf is not None and self._obstacle_world is not None:
            d_obs_m = float(np.linalg.norm(p_world - self._obstacle_world)
                            - self._radius_world)
            cbf_active = (self._cbf_skip_far_dist <= 0.0
                          or d_obs_m <= self._cbf_skip_far_dist)

        if cbf_active:
            self.msvf.dynamics = self.cbf
            self.cbf.set_actual_ee_pos(p_world, g_world[:3, :3])
        else:
            self.msvf.dynamics = self._base_dynamics

        # autograd is needed: msvf.pushforward builds J via torch.autograd, and
        # the CBF wrapper takes grad_V w.r.t. z. Do NOT wrap in no_grad.
        x_t = torch.as_tensor(x_hat, dtype=torch.float32,
                              device=self.device).unsqueeze(0).requires_grad_(True)
        dx_hat = self.msvf(x_t, already_tangent=True).squeeze(0).detach().cpu().numpy()

        xi = self.Ad_Ho_world @ dx_hat
        v, w = xi[:3].copy(), xi[3:].copy()
        sp = float(np.linalg.norm(v))
        if sp > self.v_max:
            v *= self.v_max / sp
        wn = float(np.linalg.norm(w))
        if wn > self.w_max:
            w *= self.w_max / wn
        xi_capped = np.concatenate([v, w])

        p_err = float(np.linalg.norm(p_world - self.H_o_world[:3, 3]))
        _, theta_err = _R_to_axis_angle(self.H_o_world[:3, :3] @ g_world[:3, :3].T)
        chart_dist = float(np.linalg.norm(x_hat))

        V = corr_norm = float('nan')
        if cbf_active:
            # Wrapper caches these on every forward call; prefer its d_obs (uses
            # the ground-truth EE pose we just pushed) over the cheap estimate.
            V = self.cbf.last_V if self.cbf.last_V is not None else float('nan')
            corr_norm = (self.cbf.last_corr_norm
                         if self.cbf.last_corr_norm is not None else float('nan'))
            if self.cbf.last_d_obs is not None:
                d_obs_m = float(self.cbf.last_d_obs)

        info = LieFlowsPolicyInfo(
            x_hat=x_hat.copy(), dx_hat=dx_hat.copy(),
            pos_err_m=p_err, rot_err_rad=float(theta_err),
            chart_dist=chart_dist,
            cbf_active=cbf_active, d_obs_m=d_obs_m, V=V, corr_norm=corr_norm,
        )
        return xi_capped, info
