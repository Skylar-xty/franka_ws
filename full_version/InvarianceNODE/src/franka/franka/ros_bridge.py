"""Thin ROS1 bridge: subscribe to FrankaState, publish desired Twist.

Threading model:
  - rospy.Subscriber callback fires on the ROS spinner thread; we lock
    when writing to the latest-state cache.
  - Main thread (the control loop in online_filter.py) calls
    get_latest_state() / publish_twist(); both are lock-protected.

For ROS2 the API is structurally identical; swap rospy -> rclpy and
the message types accordingly.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import rospy
    from geometry_msgs.msg import Twist
    from franka_msgs.msg import FrankaState
    HAVE_ROS = True
except ImportError:
    HAVE_ROS = False


@dataclass
class StateSnapshot:
    g: np.ndarray              # (4, 4) base-frame EE pose
    xi: np.ndarray             # (6,) [v, omega] base frame
    q: np.ndarray              # (7,) joint positions
    dq: np.ndarray             # (7,) joint velocities
    stamp: float               # ROS time, seconds
    seq: int                   # message counter


class FrankaROSBridge:
    """Latest-snapshot cache + Twist publisher.

    Args:
        state_topic: where FrankaState is published
        twist_topic: where geometry_msgs/Twist setpoints go
        queue_size:  ROS sub/pub buffer
    """

    def __init__(
        self,
        state_topic: str = '/franka_state_controller/franka_states',
        twist_topic: str = '/cartesian_impedance_controller/desired_twist',
        queue_size: int = 1,
    ):
        if not HAVE_ROS:
            raise RuntimeError(
                "rospy / franka_msgs not importable. "
                "Source your ROS workspace before importing this module."
            )
        self._state_topic = state_topic
        self._twist_topic = twist_topic
        self._queue_size = queue_size

        self._lock = threading.Lock()
        self._snap: Optional[StateSnapshot] = None
        self._seq_counter = 0

        self._sub = None
        self._pub = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Create publisher + subscriber. Must be called after rospy.init_node."""
        self._pub = rospy.Publisher(self._twist_topic, Twist,
                                     queue_size=self._queue_size)
        self._sub = rospy.Subscriber(self._state_topic, FrankaState,
                                      self._on_state,
                                      queue_size=self._queue_size,
                                      tcp_nodelay=True)

    def stop(self) -> None:
        if self._sub is not None:
            self._sub.unregister()
            self._sub = None
        if self._pub is not None:
            self.publish_zero()
            self._pub = None

    # ------------------------------------------------------------------
    # Subscription callback
    # ------------------------------------------------------------------
    def _on_state(self, msg) -> None:
        # FrankaState.O_T_EE is column-major flat 16
        g = np.array(msg.O_T_EE, dtype=np.float64).reshape(4, 4, order='F')
        # franka_msgs/FrankaState has no measured EE twist; fall back to the
        # desired/commanded twist or zeros. xi is informational only — the
        # filter computes its commanded twist from g, not from this field.
        xi_field = getattr(msg, 'O_dP_EE',
                   getattr(msg, 'O_dP_EE_d',
                   getattr(msg, 'O_dP_EE_c', None)))
        xi = np.array(xi_field, dtype=np.float64) if xi_field is not None \
             else np.zeros(6, dtype=np.float64)
        q = np.array(msg.q, dtype=np.float64)
        dq = np.array(msg.dq, dtype=np.float64)
        stamp = msg.header.stamp.to_sec() if msg.header.stamp.to_sec() > 0 \
                else rospy.Time.now().to_sec()
        with self._lock:
            self._seq_counter += 1
            self._snap = StateSnapshot(g=g, xi=xi, q=q, dq=dq,
                                        stamp=stamp, seq=self._seq_counter)

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------
    def get_latest_state(self) -> Optional[StateSnapshot]:
        """Returns a copy of the latest snapshot, or None if no data yet."""
        with self._lock:
            if self._snap is None:
                return None
            # Shallow copy is fine — ndarrays are immutable in our usage
            return StateSnapshot(
                g=self._snap.g.copy(),
                xi=self._snap.xi.copy(),
                q=self._snap.q.copy(),
                dq=self._snap.dq.copy(),
                stamp=self._snap.stamp,
                seq=self._snap.seq,
            )

    def get_age(self) -> float:
        """Seconds since last state message (inf if none)."""
        with self._lock:
            if self._snap is None:
                return float('inf')
            return rospy.Time.now().to_sec() - self._snap.stamp

    def wait_for_state(self, timeout: float = 5.0) -> StateSnapshot:
        """Block until the first state arrives, or raise on timeout."""
        deadline = rospy.Time.now().to_sec() + timeout
        rate = rospy.Rate(50)
        while not rospy.is_shutdown():
            snap = self.get_latest_state()
            if snap is not None:
                return snap
            if rospy.Time.now().to_sec() > deadline:
                raise TimeoutError(
                    f"No FrankaState received on {self._state_topic} "
                    f"within {timeout:.1f} s"
                )
            rate.sleep()
        raise RuntimeError("ROS shut down while waiting for state")

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------
    def publish_twist(self, xi: np.ndarray) -> None:
        """xi: (6,) [vx, vy, vz, wx, wy, wz] in base frame."""
        if self._pub is None:
            raise RuntimeError("Bridge not started; call .start() first")
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.linear.z = float(xi[0]), float(xi[1]), float(xi[2])
        msg.angular.x, msg.angular.y, msg.angular.z = float(xi[3]), float(xi[4]), float(xi[5])
        self._pub.publish(msg)

    def publish_zero(self) -> None:
        """Emergency zero — used by watchdog and on shutdown."""
        if self._pub is None:
            return
        self._pub.publish(Twist())
