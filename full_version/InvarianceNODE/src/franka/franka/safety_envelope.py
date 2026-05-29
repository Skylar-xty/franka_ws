"""Application-layer safety envelope.

This is the LAST line of defense, completely independent of the HJB
filter. Even if the filter has a bug, this module enforces:
  - Workspace box on EE position
  - Maximum linear / angular velocity
  - Deep-violation e-stop on h(x_t)
  - Latched e-stop (once tripped, must be reset() to release)

Always wrap the filter output through .filter() before publishing.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class SafetyEnvelope:
    def __init__(
        self,
        workspace_box: Sequence[Sequence[float]] = (
            (0.30, 0.70),       # x  [m]
            (-0.30, 0.30),      # y
            (0.05, 0.40),       # z
        ),
        v_max: float = 0.25,    # m/s
        w_max: float = 1.0,     # rad/s
        deep_violation: float = -0.02,   # h threshold for hard stop
        workspace_margin: float = 0.005,  # m, soft buffer before clip
    ):
        self.box = np.asarray(workspace_box, dtype=np.float64)   # (3, 2)
        if self.box.shape != (3, 2):
            raise ValueError(f"workspace_box must be 3x2, got {self.box.shape}")
        self.v_max = float(v_max)
        self.w_max = float(w_max)
        self.deep_violation = float(deep_violation)
        self.workspace_margin = float(workspace_margin)
        self._estop_latched = False
        self._estop_reason: str = ""

    # ------------------------------------------------------------------
    # Per-component checks
    # ------------------------------------------------------------------
    def in_workspace(self, p: np.ndarray) -> bool:
        return bool(((p >= self.box[:, 0]) & (p <= self.box[:, 1])).all())

    def near_workspace_edge(self, p: np.ndarray) -> np.ndarray:
        """Return a (3,) boolean indicating which axes are within margin
        of the workspace box. Used to suppress motion into the wall."""
        lo = p - self.box[:, 0] < self.workspace_margin
        hi = self.box[:, 1] - p < self.workspace_margin
        return lo | hi

    def clip_twist(self, xi: np.ndarray) -> np.ndarray:
        v, w = xi[:3].copy(), xi[3:].copy()
        v_n = float(np.linalg.norm(v))
        if v_n > self.v_max:
            v *= self.v_max / v_n
        w_n = float(np.linalg.norm(w))
        if w_n > self.w_max:
            w *= self.w_max / w_n
        return np.concatenate([v, w])

    # ------------------------------------------------------------------
    # E-stop
    # ------------------------------------------------------------------
    def trigger_estop(self, reason: str) -> None:
        if not self._estop_latched:
            self._estop_latched = True
            self._estop_reason = reason

    @property
    def estop_active(self) -> bool:
        return self._estop_latched

    @property
    def estop_reason(self) -> str:
        return self._estop_reason

    def reset(self) -> None:
        self._estop_latched = False
        self._estop_reason = ""

    # ------------------------------------------------------------------
    # One-call sanitization
    # ------------------------------------------------------------------
    def filter(
        self,
        xi: np.ndarray,
        p: np.ndarray,
        h_value: float,
    ) -> tuple[np.ndarray, bool, str]:
        """Sanitize a candidate twist.

        Returns:
            xi_safe: (6,) twist actually safe to publish
            ok:      False if loop should stop and let watchdog take over
            reason:  short string describing what (if anything) tripped
        """
        # Latched e-stop: once on, always off
        if self._estop_latched:
            return np.zeros(6), False, f"estop_latched:{self._estop_reason}"

        # Hard e-stop on deep violation
        if h_value < self.deep_violation:
            self.trigger_estop(f"deep_violation h={h_value:.4f}")
            return np.zeros(6), False, self._estop_reason

        # Workspace check
        if not self.in_workspace(p):
            self.trigger_estop(f"out_of_box p={p.round(3).tolist()}")
            return np.zeros(6), False, self._estop_reason

        xi_clipped = self.clip_twist(xi)

        # Suppress motion INTO the wall when near edge
        edge = self.near_workspace_edge(p)
        if edge.any():
            v = xi_clipped[:3].copy()
            for axis in range(3):
                if not edge[axis]:
                    continue
                # If at low edge and moving negative -> zero that component
                if (p[axis] - self.box[axis, 0] < self.workspace_margin
                        and v[axis] < 0):
                    v[axis] = 0.0
                if (self.box[axis, 1] - p[axis] < self.workspace_margin
                        and v[axis] > 0):
                    v[axis] = 0.0
            xi_clipped = np.concatenate([v, xi_clipped[3:]])
            return xi_clipped, True, "near_edge"

        return xi_clipped, True, ""
