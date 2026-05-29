"""SE(3) Lie group utilities — log/exp/hat/vee + ROS Pose conversions.

Twist convention used throughout this package:
  xi = (v, omega) in R^6, with v the linear velocity (3) and omega the
  angular velocity (3), both expressed in the BASE frame (consistent with
  geometry_msgs/Twist and FrankaState.O_dP_EE).

For body-frame twists used inside the Neural ODE forward pass, convert
explicitly via the adjoint Ad_g.
"""

from __future__ import annotations

import numpy as np
import torch

# ---------------------------------------------------------------------------
# hat / vee on so(3) and se(3)
# ---------------------------------------------------------------------------

def hat_so3(w: torch.Tensor) -> torch.Tensor:
    """w: (..., 3) -> (..., 3, 3) skew-symmetric."""
    raise NotImplementedError("TODO: implement so(3) hat operator")


def vee_so3(W: torch.Tensor) -> torch.Tensor:
    """W: (..., 3, 3) -> (..., 3)."""
    raise NotImplementedError("TODO: implement so(3) vee operator")


def hat_se3(xi: torch.Tensor) -> torch.Tensor:
    """xi: (..., 6) [v, omega] -> (..., 4, 4)."""
    raise NotImplementedError("TODO: implement se(3) hat operator")


# ---------------------------------------------------------------------------
# log / exp on SE(3)
# ---------------------------------------------------------------------------

def se3_log(g: torch.Tensor) -> torch.Tensor:
    """g: (..., 4, 4) -> xi: (..., 6).

    Use small-angle Taylor expansion near identity for numerical stability.
    Recommended: pytorch3d.transforms.se3_log_map for reference.
    """
    raise NotImplementedError("TODO: implement SE(3) log map")


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """xi: (..., 6) -> g: (..., 4, 4).

    Recommended: pytorch3d.transforms.se3_exp_map for reference.
    """
    raise NotImplementedError("TODO: implement SE(3) exp map")


def se3_inv(g: torch.Tensor) -> torch.Tensor:
    """Closed-form inverse of an SE(3) element."""
    raise NotImplementedError("TODO: implement SE(3) inverse")


# ---------------------------------------------------------------------------
# Lyapunov-style coordinates
# ---------------------------------------------------------------------------

def relative_log(g: torch.Tensor, g_star: torch.Tensor) -> torch.Tensor:
    """xi = log(g^{-1} g_star). The natural 'distance to goal' tangent vector.

    Used as input to the log-Euclidean ICNN Lyapunov network.
    """
    raise NotImplementedError("TODO: compute log(g^{-1} g_star)")


# ---------------------------------------------------------------------------
# ROS / numpy helpers (no torch dependency)
# ---------------------------------------------------------------------------

def pose_msg_to_matrix(pose_msg) -> np.ndarray:
    """geometry_msgs/Pose -> 4x4 numpy."""
    from scipy.spatial.transform import Rotation as R
    g = np.eye(4)
    g[:3, 3] = [pose_msg.position.x, pose_msg.position.y, pose_msg.position.z]
    q = pose_msg.orientation
    g[:3, :3] = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    return g


def matrix_to_pose_msg(g: np.ndarray):
    """4x4 numpy -> geometry_msgs/Pose."""
    from scipy.spatial.transform import Rotation as R
    from geometry_msgs.msg import Pose
    msg = Pose()
    msg.position.x, msg.position.y, msg.position.z = g[:3, 3]
    qx, qy, qz, qw = R.from_matrix(g[:3, :3]).as_quat()
    msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = qx, qy, qz, qw
    return msg


def franka_state_to_g(franka_state_msg) -> np.ndarray:
    """FrankaState.O_T_EE (column-major flat 16) -> 4x4 numpy in row-major."""
    return np.array(franka_state_msg.O_T_EE, dtype=np.float64).reshape(4, 4, order='F')


def franka_state_to_xi(franka_state_msg) -> np.ndarray:
    """FrankaState.O_dP_EE -> (6,) [v, omega] in base frame."""
    return np.array(franka_state_msg.O_dP_EE, dtype=np.float64)


def xi_to_twist_msg(xi: np.ndarray):
    """(6,) [v, omega] -> geometry_msgs/Twist."""
    from geometry_msgs.msg import Twist
    msg = Twist()
    msg.linear.x, msg.linear.y, msg.linear.z = float(xi[0]), float(xi[1]), float(xi[2])
    msg.angular.x, msg.angular.y, msg.angular.z = float(xi[3]), float(xi[4]), float(xi[5])
    return msg


# ---------------------------------------------------------------------------
# Distances / metrics (no learning required)
# ---------------------------------------------------------------------------

def position_error(g: np.ndarray, g_star: np.ndarray) -> float:
    """Euclidean distance between translations."""
    return float(np.linalg.norm(g[:3, 3] - g_star[:3, 3]))


def orientation_error(g: np.ndarray, g_star: np.ndarray) -> float:
    """Angle (rad) of R^T R_star, via trace formula. Robust to numerical noise."""
    R_rel = g[:3, :3].T @ g_star[:3, :3]
    cos_angle = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cos_angle))
