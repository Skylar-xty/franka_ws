"""Obstacle pose source. Two modes:

  static    — fixed pose loaded once from .npz (E1, E3 main trials).
  apriltag  — TF lookup of AprilTag in base frame, EMA-smoothed (E2 / E4).

The obstacle is assumed to be a sphere parameterized by (p_obs in R^3, r).
Orientation is ignored even when the AprilTag has one.
"""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np

try:
    import rospy
    import tf2_ros
    HAVE_ROS = True
except ImportError:
    HAVE_ROS = False


class ObstacleTracker:
    def __init__(
        self,
        mode: str = 'static',
        radius: float = 0.04,
        # static mode
        static_pose_path: Optional[str] = None,
        # apriltag mode
        apriltag_frame: str = 'obstacle_tag',
        base_frame: str = 'panda_link0',
        tag_offset: Optional[np.ndarray] = None,   # (3,) p_obs - p_tag
        ema_tau: float = 0.05,                     # seconds
        update_hz: float = 30.0,
    ):
        if mode not in ('static', 'apriltag'):
            raise ValueError(f"Unknown mode {mode!r}")
        self.mode = mode
        self.radius = float(radius)
        self._lock = threading.Lock()
        self._p: Optional[np.ndarray] = None

        if mode == 'static':
            if static_pose_path is None:
                raise ValueError("static_pose_path required for mode='static'")
            blob = np.load(static_pose_path)
            self._p = np.asarray(blob['p_obs'], dtype=np.float64)
            self._timer = None

        else:  # apriltag
            if not HAVE_ROS:
                raise RuntimeError(
                    "rospy / tf2_ros not importable; cannot use AprilTag mode"
                )
            self._frame_obs = apriltag_frame
            self._frame_base = base_frame
            self._tag_offset = (np.zeros(3) if tag_offset is None
                                else np.asarray(tag_offset, dtype=np.float64))
            self._update_period = 1.0 / float(update_hz)
            # EMA per update: alpha = 1 - exp(-dt / tau)
            self._ema_alpha = 1.0 - np.exp(-self._update_period / float(ema_tau))
            self._tf_buffer: Optional[tf2_ros.Buffer] = None
            self._tf_listener: Optional[tf2_ros.TransformListener] = None
            self._timer = None

    # ------------------------------------------------------------------
    def start(self) -> None:
        if self.mode == 'static':
            return
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer)
        self._timer = rospy.Timer(rospy.Duration(self._update_period),
                                   self._tick)

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.shutdown()
            self._timer = None

    # ------------------------------------------------------------------
    def _tick(self, _evt) -> None:
        try:
            trans = self._tf_buffer.lookup_transform(
                self._frame_base, self._frame_obs,
                rospy.Time(0), rospy.Duration(0.0)
            )
        except Exception as e:
            rospy.logwarn_throttle(2.0, f"AprilTag TF lookup failed: {e}")
            return
        p_tag = np.array([
            trans.transform.translation.x,
            trans.transform.translation.y,
            trans.transform.translation.z,
        ])
        p_new = p_tag + self._tag_offset
        with self._lock:
            if self._p is None:
                self._p = p_new
            else:
                self._p = (1.0 - self._ema_alpha) * self._p + self._ema_alpha * p_new

    # ------------------------------------------------------------------
    def get(self) -> Optional[np.ndarray]:
        """Returns current obstacle position in base frame, or None."""
        with self._lock:
            return None if self._p is None else self._p.copy()

    def has_pose(self) -> bool:
        with self._lock:
            return self._p is not None
