"""Time-varying SE(3) pose obstacle.

A ``DynamicPoseObstacle`` wraps an arbitrary user-supplied callable

    pose_fn : float -> (p_obs(t) in R^3,  q_obs(t) as scipy Rotation)

together with constant safety thresholds ``(r_p, r_q)``. The pointwise
safety function at time ``t`` is

    h(p, q ; t) = max( ||p - p_obs(t)|| - r_p,
                       angle( q, q_obs(t) ) - r_q )

Two convenience factories cover the most common cases:

    * ``DynamicPoseObstacle.from_constant_velocity(p0, q0, v_p, omega_q, r_p, r_q)``
        p_obs(t) = p_0 + v_p * (t - t_start)
        q_obs(t) = exp(omega_q * (t - t_start)) o q_0

    * ``DynamicPoseObstacle.from_waypoints(times, ps, qs, r_p, r_q)``
        Linear interpolation for position, Slerp for orientation;
        clamps to endpoint values for queries outside ``[times[0], times[-1]]``.

For any other trajectory (spline, learned, simulated, ...), just pass your
own ``pose_fn`` to the constructor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp


@dataclass
class DynamicPoseObstacle:
    """Time-varying SE(3) pose obstacle.

    Attributes
    ----------
    pose_fn : Callable[[float], tuple[np.ndarray, Rotation]]
        Returns ``(p_obs, q_obs)`` evaluated at absolute time ``t``.
    r_p : float
        Position safety radius (metres / whatever units p_in uses).
    r_q : float
        Orientation safety radius (radians).
    t_start : float
        Reference time of the obstacle motion; only used by the
        constant-velocity / waypoint factories.
    label : str
        Optional human-readable name shown in plots.
    """
    pose_fn: Callable[[float], tuple[np.ndarray, R]]
    r_p: float
    r_q: float
    t_start: float = 0.0
    label: str = "moving_obstacle"

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------
    def pose_at(self, t: float) -> tuple[np.ndarray, R]:
        """Return ``(p_obs, q_obs)`` at absolute time ``t``."""
        p, q = self.pose_fn(float(t))
        p = np.asarray(p, dtype=float).reshape(-1)
        if not isinstance(q, R):
            raise TypeError(
                f"pose_fn must return q_obs as scipy Rotation, got {type(q)}"
            )
        return p, q

    def position_at(self, t: float) -> np.ndarray:
        return self.pose_at(t)[0]

    def orientation_at(self, t: float) -> R:
        return self.pose_at(t)[1]

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------
    @classmethod
    def from_constant_velocity(
        cls,
        p0: np.ndarray,
        q0: R,
        v_p: np.ndarray,
        omega_q: np.ndarray,
        r_p: float,
        r_q: float,
        t_start: float = 0.0,
        label: str = "const_vel",
    ) -> "DynamicPoseObstacle":
        """Obstacle with constant linear AND angular velocity in world frame.

        p_obs(t) = p0 + v_p * (t - t_start)
        q_obs(t) = exp(omega_q * (t - t_start)) o q0

        Set ``omega_q = np.zeros(3)`` for translation-only motion.
        """
        p0 = np.asarray(p0, dtype=float).reshape(-1)
        v_p = np.asarray(v_p, dtype=float).reshape(-1)
        omega_q = np.asarray(omega_q, dtype=float).reshape(-1)

        def pose_fn(t: float) -> tuple[np.ndarray, R]:
            dt = float(t) - t_start
            p = p0 + v_p * dt
            q = R.from_rotvec(omega_q * dt) * q0
            return p, q

        return cls(pose_fn=pose_fn, r_p=r_p, r_q=r_q,
                   t_start=t_start, label=label)

    @classmethod
    def from_waypoints(
        cls,
        times: Sequence[float],
        ps: Sequence[np.ndarray],
        qs: Sequence[R],
        r_p: float,
        r_q: float,
        label: str = "waypoints",
    ) -> "DynamicPoseObstacle":
        """Interpolated obstacle motion through (t_i, p_i, q_i) waypoints.

        - Position: per-component linear interpolation.
        - Orientation: scipy ``Slerp`` (Riemannian on S^3).
        - Outside ``[times[0], times[-1]]``: clamp to the nearest endpoint.
        """
        times_arr = np.asarray(times, dtype=float)
        ps_arr = np.asarray(ps, dtype=float)        # (N, 3)
        if ps_arr.shape[0] != len(times_arr):
            raise ValueError("len(times) must match len(ps)")
        if len(qs) != len(times_arr):
            raise ValueError("len(times) must match len(qs)")
        # Combine list of Rotations into a single batched Rotation
        q_quats = np.array([q.as_quat() for q in qs])      # (N, 4) xyzw
        q_batch = R.from_quat(q_quats)
        slerp = Slerp(times_arr, q_batch)

        t_min = float(times_arr[0])
        t_max = float(times_arr[-1])

        def pose_fn(t: float) -> tuple[np.ndarray, R]:
            t_clamped = float(np.clip(t, t_min, t_max))
            p = np.array([
                float(np.interp(t_clamped, times_arr, ps_arr[:, j]))
                for j in range(3)
            ])
            q = slerp(t_clamped)
            return p, q

        return cls(pose_fn=pose_fn, r_p=r_p, r_q=r_q,
                   t_start=t_min, label=label)

    # ------------------------------------------------------------------
    # Sampling helper (for plotting trails / animations)
    # ------------------------------------------------------------------
    def sample(self, ts: Sequence[float]) -> tuple[np.ndarray, list]:
        """Sample the obstacle pose at the given times.

        Returns
        -------
        ps : (T, 3) ndarray
        qs : list of T scipy Rotations
        """
        ps, qs = [], []
        for t in ts:
            p, q = self.pose_at(t)
            ps.append(p)
            qs.append(q)
        return np.asarray(ps), qs
