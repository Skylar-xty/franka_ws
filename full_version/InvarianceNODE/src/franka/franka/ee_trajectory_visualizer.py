"""Publish the Franka EE position as a nav_msgs/Path for RViz display.

Subscribes to /franka_state_controller/franka_states, extracts the EE
translation from O_T_EE, appends to a Path message, and re-publishes the
whole path at a fixed rate (decoupled from the 500 Hz state stream).

Run via:
    rosrun franka ee_trajectory_visualizer.py
"""

from __future__ import annotations

import threading

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from std_srvs.srv import Empty, EmptyResponse

try:
    from franka_msgs.msg import FrankaState
    HAVE_FRANKA_STATE = True
except ImportError:
    HAVE_FRANKA_STATE = False


class EETrajectoryVisualizer:
    def __init__(
        self,
        frame_id: str = 'panda_link0',
        state_topic: str = '/franka_state_controller/franka_states',
        path_topic: str = '/ee_trajectory',
        publish_hz: float = 10.0,
        max_points: int = 5000,
        min_step: float = 0.002,
    ):
        self.frame_id = frame_id
        self.max_points = int(max_points)
        self.min_step = float(min_step)

        self._lock = threading.Lock()
        self._path = Path()
        self._path.header.frame_id = frame_id
        self._last_p = None

        self._pub = rospy.Publisher(path_topic, Path, queue_size=1, latch=True)
        self._sub = rospy.Subscriber(state_topic, FrankaState, self._on_state,
                                     queue_size=1, tcp_nodelay=True)
        self._timer = rospy.Timer(rospy.Duration(1.0 / publish_hz),
                                  self._publish)
        self._clear_srv = rospy.Service('~clear', Empty, self._clear)

        rospy.loginfo(
            f'[ee_trajectory_visualizer] frame={frame_id} '
            f'state={state_topic} -> path={path_topic} '
            f'@ {publish_hz:.0f} Hz, min_step={min_step*1000:.0f} mm'
        )

    def _on_state(self, msg) -> None:
        g = np.array(msg.O_T_EE, dtype=np.float64).reshape(4, 4, order='F')
        p = g[:3, 3]
        # Drop near-duplicate points so the Path doesn't grow when stationary
        if self._last_p is not None \
                and float(np.linalg.norm(p - self._last_p)) < self.min_step:
            return

        ps = PoseStamped()
        ps.header.stamp = rospy.Time.now()
        ps.header.frame_id = self.frame_id
        ps.pose.position.x = float(p[0])
        ps.pose.position.y = float(p[1])
        ps.pose.position.z = float(p[2])
        ps.pose.orientation.w = 1.0

        with self._lock:
            self._path.poses.append(ps)
            if len(self._path.poses) > self.max_points:
                self._path.poses = self._path.poses[-self.max_points:]
        self._last_p = p.copy()

    def _publish(self, _evt) -> None:
        with self._lock:
            if not self._path.poses:
                return
            self._path.header.stamp = rospy.Time.now()
            self._pub.publish(self._path)

    def _clear(self, _req):
        with self._lock:
            self._path.poses = []
            self._last_p = None
        rospy.loginfo('[ee_trajectory_visualizer] cleared')
        return EmptyResponse()


def main():
    if not HAVE_FRANKA_STATE:
        raise RuntimeError(
            'franka_msgs not importable; source ~/franka_ws/devel/setup.bash')
    rospy.init_node('ee_trajectory_visualizer')
    EETrajectoryVisualizer(
        frame_id=rospy.get_param('~frame_id', 'panda_link0'),
        state_topic=rospy.get_param(
            '~state_topic', '/franka_state_controller/franka_states'),
        path_topic=rospy.get_param('~path_topic', '/ee_trajectory'),
        publish_hz=float(rospy.get_param('~publish_hz', 10.0)),
        max_points=int(rospy.get_param('~max_points', 5000)),
        min_step=float(rospy.get_param('~min_step', 0.002)),
    )
    rospy.spin()


if __name__ == '__main__':
    main()
