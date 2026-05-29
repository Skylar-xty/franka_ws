"""LieFlows SE(3) dynamical-system policy -> base-frame Franka twist.

Wraps the `msvf` model trained by
`scripts/InvarianceNODE/LieFlows/scripts/se3_svf/test_external_datasets.py`
and applies its chart-coordinate twist as a world-frame spatial twist:

    x_hat  = SE3.log(inv(H_o_world) @ g_world)        # body-twist chart at H_o
    dx_hat = msvf(x_hat)                              # body twist at H_o
    xi     = Ad_{H_o_world} @ dx_hat                  # spatial twist in world

The goal pose H_o is the SE(3) Karcher mean of demo final poses (computed
exactly like training); we pose-shift it to a user-supplied world target so
the trajectory lands inside the Franka workspace.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# Repo root: this file is at <root>/src/franka/test_se3/se3_policy.py
_REPO_ROOT    = Path(__file__).resolve().parents[3]
LIEFLOWS_ROOT = _REPO_ROOT / 'scripts' / 'InvarianceNODE' / 'LieFlows'
SE3_SVF_DIR   = LIEFLOWS_ROOT / 'scripts' / 'se3_svf'
for p in (LIEFLOWS_ROOT, SE3_SVF_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from liesvf.riemannian_manifolds.liegroups.numpy import SE3, SO3          # noqa: E402
from test_external_datasets import (                                       # noqa: E402
    GenericSE3Dataset, build_model, x_hat_to_H, _adjoint_of_H,
    _euler_zyx_to_R,
)


def H_to_x_hat(H: np.ndarray, goal_H: np.ndarray) -> np.ndarray:
    """Chart coords of H wrt goal_H. Mirrors the test_external_datasets helper,
    but normalizes the rotation: live FrankaState rotations are not perfectly
    orthogonal (~1e-7 drift), which trips liegroups' strict matrix check."""
    return SE3.from_matrix(np.linalg.inv(goal_H) @ H, normalize=True).log()


@dataclass
class SE3PolicyInfo:
    x_hat: np.ndarray         # (6,) chart coord [rho, phi]
    dx_hat: np.ndarray        # (6,) body twist at H_o (chart-frame velocity)
    pos_err_m: float          # ||p_world - p_goal_world||
    rot_err_rad: float        # axis-angle magnitude of R_world.T @ R_goal_world
    chart_dist: float         # ||x_hat||  (zero at the goal)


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


class SE3Policy:
    """Loads a trained LieFlows SE(3) msvf and converts EE pose -> base-frame twist."""

    def __init__(
        self,
        ckpt_path: str,
        data_path: str,
        data_format: str = 'auto',
        pos_scale: float = 0.01,          # CLFD pouring/etc ship in cm
        dt: float = 0.01,
        max_trjs: Optional[int] = None,
        model_kind: str = 'dynamic_flows',
        # workspace placement of the demo trajectory
        goal_world_xyz: tuple[float, float, float] = (0.5, 0.0, 0.4),
        goal_world_rpy: Optional[tuple[float, float, float]] = None,
        # twist limits applied inside the policy (envelope re-caps later)
        v_max: float = 0.3,
        w_max: float = 1.5,
        device: str = 'cpu',
    ):
        self.device = torch.device(device)
        self.v_max = float(v_max)
        self.w_max = float(w_max)

        self._data = GenericSE3Dataset(
            data_path, fmt=data_format, dt=dt, max_trjs=max_trjs,
            pos_scale=pos_scale)
        H_o_demo = self._data.goal_H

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

        self.msvf = build_model(H_o_world, self.device, model_kind=model_kind)
        params = torch.load(ckpt_path, map_location=self.device)
        self.msvf.load_state_dict(params['params'] if 'params' in params else params)
        self.msvf.eval()

    # ------------------------------------------------------------------
    def goal_world_pose(self) -> np.ndarray:
        return self.H_o_world.copy()

    def demo_start_pose(self, idx: int = 0) -> np.ndarray:
        """First pose of demo idx, transformed into world frame.

        Mirrors test_external_datasets.py's `demo_x[0]` rollout init, but in
        world coordinates so the runner can pre-roll the EE there.
        """
        if not (0 <= idx < len(self._data.rot_trajs)):
            raise IndexError(
                f"demo idx {idx} out of range [0, {len(self._data.rot_trajs)})")
        return self.T_demo_to_world @ self._data.rot_trajs[idx][0]

    def n_demos(self) -> int:
        return len(self._data.rot_trajs)

    def demo_path_world(self, idx: int = 0) -> np.ndarray:
        """All (T, 4, 4) demo poses for demo idx, in world frame. For RViz tracing."""
        Hs = self._data.rot_trajs[idx]
        return np.stack([self.T_demo_to_world @ H for H in Hs], axis=0)

    # ------------------------------------------------------------------
    def goto_twist(
        self,
        g_world: np.ndarray,
        target_H_world: np.ndarray,
        k_pos: float = 0.6,
        k_rot: float = 0.6,
    ) -> np.ndarray:
        """Proportional twist driving EE to target SE(3) pose. Used for pre-roll."""
        p_w = g_world[:3, 3]; R_w = g_world[:3, :3]
        p_t = target_H_world[:3, 3]; R_t = target_H_world[:3, :3]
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
    def step(self, g_world: np.ndarray) -> tuple[np.ndarray, SE3PolicyInfo]:
        """Map current EE pose to a world-frame twist via the trained SE(3) DS."""
        x_hat = H_to_x_hat(g_world, self.H_o_world)

        x_t = torch.as_tensor(x_hat, dtype=torch.float32,
                              device=self.device).unsqueeze(0).requires_grad_(True)
        dx_t = self.msvf(x_t, already_tangent=True)
        dx_hat = dx_t.squeeze(0).detach().cpu().numpy()

        xi = self.Ad_Ho_world @ dx_hat

        v, w = xi[:3].copy(), xi[3:].copy()
        sp = float(np.linalg.norm(v))
        if sp > self.v_max:
            v *= self.v_max / sp
        wn = float(np.linalg.norm(w))
        if wn > self.w_max:
            w *= self.w_max / wn
        xi_capped = np.concatenate([v, w])

        p_err = float(np.linalg.norm(g_world[:3, 3] - self.H_o_world[:3, 3]))
        R_err = self.H_o_world[:3, :3] @ g_world[:3, :3].T
        _, theta_err = _R_to_axis_angle(R_err)
        chart_dist = float(np.linalg.norm(x_hat))

        info = SE3PolicyInfo(
            x_hat=x_hat.copy(), dx_hat=dx_hat.copy(),
            pos_err_m=p_err, rot_err_rad=float(theta_err),
            chart_dist=chart_dist,
        )
        return xi_capped, info
