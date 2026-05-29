"""LASA 2D dynamical-system policy → base-frame Franka twist.

Wraps a v2 `SafeNeuralODE` (CLF + optional CBF projection) trained on a
LASA shape and embeds its 2D state into the robot workspace:

    p_world_xy = origin_xy + scale * x_norm
    v_world_xy = scale * (d/dt x_norm) = scale * f_theta(x_norm)

The Z axis is held at `z_fixed` with a P-term, and orientation is held at
`R_target` (default: EE pointing down, Rx(pi)) via axis-angle.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# Repo root: this file is at <root>/src/franka/test_ds/ds_policy.py
_REPO_ROOT = Path(__file__).resolve().parents[3]
LASA_DIR = _REPO_ROOT / 'scripts' / 'InvarianceNODE' / 'lasa'
for p in (LASA_DIR, LASA_DIR / 'v2'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from model import ICNN, PosDefICNN, PICNN, WarpedICNN          # noqa: E402
from model_safe import SafeNeuralODE                            # noqa: E402
from data_loader.data import load_lasa_raw                      # noqa: E402


def _norm_params(shape_name: str):
    """Per-axis mean and std over all demos for a LASA shape."""
    demos_pos, _, _, _ = load_lasa_raw(shape_name)
    positions = np.vstack(demos_pos)
    return positions.mean(axis=0), positions.std(axis=0) + 1e-8


_LYAP = {'icnn': ICNN, 'posdef': PosDefICNN,
         'picnn': PICNN, 'warped': WarpedICNN}


@dataclass
class PolicyInfo:
    V: float
    pos_err_2d: float
    x_norm: np.ndarray
    v_norm: np.ndarray
    cbf_active: bool


def _Rx(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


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


class DSPolicy:
    """Loads SafeNeuralODE + Lyapunov; returns base-frame twist for an EE pose."""

    def __init__(
        self,
        ckpt_prefix: str,
        checkpoint_dir: str = str(LASA_DIR / 'checkpoint'),
        shape_name: str = 'Sshape',
        hidden_dim: int = 128,
        lyap_type: str = 'warped',
        alpha: float = 0.01,
        # workspace embedding
        scale: float = 0.15,
        origin_xy: tuple[float, float] = (0.5, 0.0),
        z_fixed: float = 0.4,
        R_target: Optional[np.ndarray] = None,
        k_z: float = 0.6,
        k_rot: float = 0.6,
        v_max: float = 0.3,
        # obstacles in WORLD coordinates (meters); CBF off if empty
        obstacles_world: Optional[list] = None,
        alpha_cbf: float = 1.0,
        cbf_n_iter: int = 2,
        h_cap: float = float('inf'),
        device: str = 'cpu',
    ):
        self.device = torch.device(device)
        self.scale = float(scale)
        self.origin_xy = np.asarray(origin_xy, dtype=np.float64)
        self.z_fixed = float(z_fixed)
        self.R_target = _Rx(np.pi) if R_target is None else np.asarray(R_target, dtype=np.float64)
        self.k_z = float(k_z)
        self.k_rot = float(k_rot)
        self.v_max = float(v_max)
        self.alpha = float(alpha)
        self.lyap_type = lyap_type

        # ---- Models ----
        self.f_theta = SafeNeuralODE(hidden_dim=hidden_dim).to(self.device)
        self.V_phi = _LYAP[lyap_type](
            input_dim=2, hidden_dims=[hidden_dim, hidden_dim]).to(self.device)

        # Goal + normalization + per-demo trajectories (must match training).
        # Same path used by lasa/v2/validate.py: x0_i = (demos_pos_raw[i][0] - mean) / std
        mean, std = _norm_params(shape_name)
        demos_pos_raw, _, _, goal_raw = load_lasa_raw(shape_name)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.goal_norm = np.asarray((goal_raw - mean) / std, dtype=np.float64)
        self._demos_norm = [
            np.asarray((d - mean) / std, dtype=np.float64) for d in demos_pos_raw
        ]
        goal_t = torch.tensor(self.goal_norm, dtype=torch.float32, device=self.device)

        # Enable CLF projection BEFORE loading state dict so V_phi.* keys map.
        self.f_theta.enable_projection(self.V_phi, goal_t, alpha=alpha)
        ode_path = Path(checkpoint_dir) / f'{ckpt_prefix}_ode.pt'
        lyap_path = Path(checkpoint_dir) / f'{ckpt_prefix}_lyapunov.pt'
        self.f_theta.load_state_dict(torch.load(ode_path, map_location=self.device),
                                     strict=False)
        self.V_phi.load_state_dict(torch.load(lyap_path, map_location=self.device))

        # ---- Optional CBF ----
        self.cbf_enabled = False
        if obstacles_world:
            centers_norm = []
            radii_norm = []
            for obs in obstacles_world:
                c_world = np.asarray(obs['center_world_xy'], dtype=np.float64)
                r_world = float(obs['radius_world'])
                # Convert (x, y) world circle into normalized-2D ellipse (per-axis).
                # x_norm = (x_world - origin) / scale, so radius scales by 1/scale,
                # uniformly in x and y since `scale` is a scalar here.
                c_norm = (c_world - self.origin_xy) / self.scale
                r_norm = np.array([r_world / self.scale, r_world / self.scale])
                centers_norm.append(c_norm); radii_norm.append(r_norm)
            self.f_theta.enable_cbf_projection(
                np.stack(centers_norm), np.stack(radii_norm),
                alpha_cbf=alpha_cbf, n_iter=cbf_n_iter, h_cap=h_cap,
            )
            self.cbf_enabled = True

        self.f_theta.eval()
        self.V_phi.eval()
        self._goal_t = goal_t.unsqueeze(0)

    # -------------------------------------------------------------------
    def goal_world_xy(self) -> np.ndarray:
        return self.origin_xy + self.scale * self.goal_norm

    def x_norm(self, g_world: np.ndarray) -> np.ndarray:
        """Project EE world XY into normalized DS state."""
        return (g_world[:2, 3] - self.origin_xy) / self.scale

    def demo_start_norm(self, idx: int = 0) -> np.ndarray:
        """First point of the idx-th LASA demo, in normalized 2D.

        This is the same starting state validate.py uses for its rollouts:
            x0 = (demos_pos_raw[idx][0] - mean) / std
        """
        if not (0 <= idx < len(self._demos_norm)):
            raise IndexError(
                f"demo idx {idx} out of range [0, {len(self._demos_norm)})")
        return self._demos_norm[idx][0].copy()

    def n_demos(self) -> int:
        return len(self._demos_norm)

    def goto_twist(
        self,
        g_world: np.ndarray,
        target_xy_norm: np.ndarray,
        k_pos: float = 0.6,
    ) -> np.ndarray:
        """Proportional twist driving EE to (target in normalized 2D, z_fixed, R_target).

        Same Z-hold and orientation-hold as `step()`; XY is a P-term toward the
        world point that maps to `target_xy_norm`. Used for pre-roll before the
        DS phase so the EE starts inside the demo support.
        """
        p_w = g_world[:3, 3]
        R_w = g_world[:3, :3]
        target_xy_world = self.origin_xy + self.scale * np.asarray(target_xy_norm,
                                                                   dtype=np.float64)
        v_xy = k_pos * (target_xy_world - p_w[:2])
        vz = self.k_z * (self.z_fixed - p_w[2])
        v_lin = np.array([v_xy[0], v_xy[1], vz], dtype=np.float64)
        sp = np.linalg.norm(v_lin)
        if sp > self.v_max:
            v_lin *= (self.v_max / sp)

        R_err = self.R_target @ R_w.T
        axis, theta_err = _R_to_axis_angle(R_err)
        omega = self.k_rot * theta_err * axis
        return np.concatenate([v_lin, omega])

    # -------------------------------------------------------------------
    def step(self, g_world: np.ndarray) -> tuple[np.ndarray, PolicyInfo]:
        """Map current EE pose to a base-frame twist."""
        p_w = g_world[:3, 3]
        R_w = g_world[:3, :3]

        # World XY -> normalized 2D state
        x_norm = (p_w[:2] - self.origin_xy) / self.scale

        # DS forward (autograd needed when CLF/CBF projection is on)
        x_t = torch.tensor(x_norm, dtype=torch.float32,
                           device=self.device).unsqueeze(0).requires_grad_(True)
        v_norm_t = self.f_theta(None, x_t)
        v_norm = v_norm_t.detach().squeeze(0).cpu().numpy()

        # Normalized -> world XY velocity
        v_xy = self.scale * v_norm
        # Z hold via P-term
        vz = self.k_z * (self.z_fixed - p_w[2])
        v_lin = np.array([v_xy[0], v_xy[1], vz], dtype=np.float64)

        # Speed cap (linear only)
        sp = np.linalg.norm(v_lin)
        if sp > self.v_max:
            v_lin *= (self.v_max / sp)

        # Angular: align R_w with R_target
        R_err = self.R_target @ R_w.T
        axis, theta_err = _R_to_axis_angle(R_err)
        omega = self.k_rot * theta_err * axis

        xi = np.concatenate([v_lin, omega])

        # Diagnostics
        with torch.no_grad():
            V = float(self.V_phi(x_t.detach(), self._goal_t).squeeze())
        pos_err_2d = float(np.linalg.norm(x_norm - self.goal_norm))

        info = PolicyInfo(
            V=V, pos_err_2d=pos_err_2d,
            x_norm=x_norm.copy(), v_norm=v_norm.copy(),
            cbf_active=self.cbf_enabled,
        )
        return xi, info
