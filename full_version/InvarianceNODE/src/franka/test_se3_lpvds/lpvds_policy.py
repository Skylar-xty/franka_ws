"""SE(3) LPV-DS policy -> base-frame Franka twist.

Wraps a trained `se3_class` (SE(3) LPV-DS from `InvarianceNODE/se3_lpvds`,
saved via `se3_obj.save(path)` — see `main.py`) and converts the current EE
pose into a base-frame spatial twist `[v, w]`.

The LPV-DS lives in its own "demo" frame with attractor `(p_att, q_att)`. We
rigidly place that attractor at a user-chosen world pose `H_goal_world` so the
trajectory lands inside the Franka workspace, then map the per-tick twist back
into the base frame:

    H_demo  = T^{-1} @ g_world                      # current EE in (scaled) demo frame
    p_demo  = H_demo[:3,3] / pos_scale              # un-scale to demo units
    v,w     = se3._step(p_demo, q_demo, dt)         # LPV-DS twist in demo frame
    v_world = R_T @ (pos_scale * v)                 # base-frame linear vel
    w_world = R_T @ w                               # base-frame angular vel

where `T = H_goal_world @ inv(H_att_demo)` is a constant rigid placement, so the
demo-frame velocity field just rotates by `R_T` (and linear scales by pos_scale).
This mirrors `test_se3/se3_policy.py` but for the LPV-DS model instead of LieFlows.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

# se3_lpvds is a SEPARATE repo (not inside franka_ws). Its joblib pickle
# references the module path `src.se3_class`, so the se3_lpvds ROOT must be on
# sys.path BEFORE we unpickle. Override with the SE3_LPVDS_ROOT env var or the
# `se3_lpvds_root` YAML key.
DEFAULT_SE3_LPVDS_ROOT = os.environ.get(
    "SE3_LPVDS_ROOT",
    str(Path.home() / "test" / "InvarianceNODE" / "se3_lpvds"),
)


def _ensure_se3_lpvds_on_path(root: str) -> str:
    root = str(Path(root).expanduser().resolve())
    if not Path(root, "src", "se3_class.py").is_file():
        raise FileNotFoundError(
            f"se3_lpvds not found at {root} (expected {root}/src/se3_class.py). "
            "Set `se3_lpvds_root` in the YAML or the SE3_LPVDS_ROOT env var."
        )
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def _cap(vec: np.ndarray, vmax: float) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    return vec * (vmax / n) if n > vmax else vec


def _R_to_axis_angle(Rm: np.ndarray) -> tuple[np.ndarray, float]:
    """3x3 rotation -> (unit axis, angle in rad). Robust near theta=0."""
    cos_t = np.clip((np.trace(Rm) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(cos_t))
    if theta < 1e-6:
        return np.zeros(3), 0.0
    s = 2.0 * np.sin(theta)
    axis = np.array([Rm[2, 1] - Rm[1, 2],
                     Rm[0, 2] - Rm[2, 0],
                     Rm[1, 0] - Rm[0, 1]]) / s
    return axis, theta


@dataclass
class LpvdsPolicyInfo:
    p_demo: np.ndarray        # (3,) position in demo frame (un-scaled)
    v_demo: np.ndarray        # (3,) demo-frame linear velocity (raw LPV-DS output)
    w_demo: np.ndarray        # (3,) demo-frame angular velocity (raw LPV-DS output)
    pos_err_m: float          # ||p - p_att|| mapped to meters (= demo_dist * pos_scale)
    rot_err_rad: float        # ||(q * q_att^-1).rotvec||  (frame-independent)
    demo_dist: float          # ||p_demo - p_att|| in raw demo units (for logging)


class LpvdsPolicy:
    """Loads a trained SE(3) LPV-DS (`se3_class`) and maps EE pose -> base twist."""

    def __init__(
        self,
        model_path: str,
        se3_lpvds_root: str = DEFAULT_SE3_LPVDS_ROOT,
        dt: float = 0.01,
        pos_scale: float = 1.0,                 # set to 0.01 if the dataset ships in cm
        # workspace placement of the demo attractor
        goal_world_xyz: Optional[tuple[float, float, float]] = None,  # None -> keep demo position
        goal_world_rpy: Optional[tuple[float, float, float]] = None,  # None -> keep demo orientation; else [roll,pitch,yaw] rad
        # twist caps inside the policy (envelope re-caps later)
        v_max: float = 0.25,
        w_max: float = 1.2,
    ):
        self.root = _ensure_se3_lpvds_on_path(se3_lpvds_root)
        from src.se3_class import se3_class  # noqa: E402  (resolvable after path insert)

        self.se3 = se3_class.load(str(Path(model_path).expanduser()))
        self.dt = float(dt)
        self.s = float(pos_scale)
        self.v_max = float(v_max)
        self.w_max = float(w_max)

        # ----- attractor in the demo frame -----
        self.p_att = np.asarray(self.se3.pos_ds.x_att, dtype=np.float64).reshape(3)
        self.q_att = self.se3.ori_ds.q_att                  # scipy Rotation

        H_att = np.eye(4)
        H_att[:3, :3] = self.q_att.as_matrix()
        H_att[:3, 3] = self.s * self.p_att                  # scaled to meters

        # ----- world goal pose where the attractor is placed -----
        Hg = np.eye(4)
        if goal_world_rpy is None:
            Hg[:3, :3] = self.q_att.as_matrix()
        else:
            Hg[:3, :3] = R.from_euler("xyz", np.asarray(goal_world_rpy, float)).as_matrix()
        if goal_world_xyz is None:
            Hg[:3, 3] = self.s * self.p_att
        else:
            Hg[:3, 3] = np.asarray(goal_world_xyz, dtype=np.float64)
        self.H_goal_world = Hg

        # constant rigid map: (scaled) demo frame -> world
        self.T = Hg @ np.linalg.inv(H_att)
        self.T_inv = np.linalg.inv(self.T)
        self.R_T = self.T[:3, :3].copy()

    # ------------------------------------------------------------------
    def goal_world_pose(self) -> np.ndarray:
        return self.H_goal_world.copy()

    def demo_start_pose(self) -> np.ndarray:
        """First pose of the (concatenated) demo input, mapped into world.

        Uses `pos_ds.x_0` (first position) and `ori_ds.q_in[0]` (first
        orientation) retained inside the trained model. Used for the optional
        pre-roll so the EE starts where the demo started.
        """
        p0 = np.asarray(self.se3.pos_ds.x_0, dtype=np.float64).reshape(3)
        q0 = self.se3.ori_ds.q_in[0]                        # scipy Rotation
        H = np.eye(4)
        H[:3, :3] = q0.as_matrix()
        H[:3, 3] = self.s * p0
        return self.T @ H

    def demo_path_world(self) -> np.ndarray:
        """All demo input positions mapped into world (N, 3). For RViz tracing."""
        X = np.asarray(self.se3.pos_ds.x, dtype=np.float64).reshape(-1, 3)
        Xw = (self.R_T @ (self.s * X).T).T + self.T[:3, 3]
        return Xw

    # ------------------------------------------------------------------
    def goto_twist(
        self,
        g_world: np.ndarray,
        target_H_world: np.ndarray,
        k_pos: float = 0.6,
        k_rot: float = 0.6,
    ) -> np.ndarray:
        """Proportional base-frame twist driving EE to a target pose (pre-roll)."""
        p_w, R_w = g_world[:3, 3], g_world[:3, :3]
        p_t, R_t = target_H_world[:3, 3], target_H_world[:3, :3]
        v = _cap(k_pos * (p_t - p_w), self.v_max)
        axis, theta = _R_to_axis_angle(R_t @ R_w.T)
        w = _cap(k_rot * theta * axis, self.w_max)
        return np.concatenate([v, w])

    # ------------------------------------------------------------------
    def step(self, g_world: np.ndarray) -> tuple[np.ndarray, LpvdsPolicyInfo]:
        """Map current EE pose -> base-frame twist via the SE(3) LPV-DS."""
        H_demo_scaled = self.T_inv @ g_world
        p_demo = (H_demo_scaled[:3, 3] / self.s).reshape(1, 3)
        q_demo = R.from_matrix(H_demo_scaled[:3, :3])

        p_next, q_next, _gp, _go, v, w = self.se3._step(p_demo, q_demo, self.dt)

        v_demo = np.asarray(v, dtype=np.float64).reshape(3)
        w_demo = np.asarray(w, dtype=np.float64).reshape(3)

        v_world = _cap(self.R_T @ (self.s * v_demo), self.v_max)
        w_world = _cap(self.R_T @ w_demo, self.w_max)
        xi = np.concatenate([v_world, w_world])

        p3 = p_demo.reshape(3)
        demo_dist = float(np.linalg.norm(p3 - self.p_att))
        pos_err_m = demo_dist * self.s
        rot_err = float(np.linalg.norm((q_demo * self.q_att.inv()).as_rotvec()))

        info = LpvdsPolicyInfo(
            p_demo=p3, v_demo=v_demo, w_demo=w_demo,
            pos_err_m=pos_err_m, rot_err_rad=rot_err, demo_dist=demo_dist,
        )
        return xi, info
