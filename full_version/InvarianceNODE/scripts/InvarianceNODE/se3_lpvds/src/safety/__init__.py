"""
HJB reachability safety filter for the SE(3) LPV-DS.

Implements the HJ-reachability safety certificate of Xia & Vats (MEAM 623),
specialised to the LPV-DS. The learned DS proposes a nominal end-effector
velocity; we build a *forward-reachability* value function ``V(p)`` that rolls
the DS forward and soft-mins the signed distance to the unsafe set over the
whole future trajectory, then minimally edit the velocity so ``{V >= 0}`` is
forward invariant.

Pipeline
--------
    from src.safety import (SphereObstacle, box_interior,
                            ReachabilityValueFunction, HJBSafetyFilter,
                            make_pos_flow)

    # 1) signed-distance primitives h_j (obstacles, workspace box)
    obstacles = [SphereObstacle(center=[0.4, 0.0, 0.3], radius=0.1, margin=0.02)]
    walls     = box_interior(lower=[-1, -1, 0.0], upper=[1, 1, 1.2])

    # 2) HJ reachability value function V(p) rolled out along the learned DS
    flow = make_pos_flow(se3_obj.pos_ds, dt)
    V = ReachabilityValueFunction(obstacles + walls, flow,
                                  horizon=2.0, rollout_dt=dt, beta=50.0)

    # 3) min-norm HJB filter enforcing  V_dot >= -gamma V
    se3_obj.attach_safety_filter(HJBSafetyFilter(V, gamma=5.0))
"""

from .value_function import (
    SignedDistance,
    SphereObstacle,
    HalfSpace,
    box_interior,
    make_pos_flow,
    lyapunov_certificate,
    t_fin_from_constants,
    compute_T_fin,
    ReachabilityValueFunction,
)
from .hjb_filter import HJBSafetyFilter
from .hji_value_iteration import (
    GridValueFunction,
    closed_loop_value_iteration,
    make_nominal_batch,
    batch_safe_velocity,
    batch_min_h,
    batch_rollout_min_h,
)

__all__ = [
    "SignedDistance",
    "SphereObstacle",
    "HalfSpace",
    "box_interior",
    "make_pos_flow",
    "lyapunov_certificate",
    "t_fin_from_constants",
    "compute_T_fin",
    "ReachabilityValueFunction",
    "HJBSafetyFilter",
    "GridValueFunction",
    "closed_loop_value_iteration",
    "make_nominal_batch",
    "batch_safe_velocity",
    "batch_min_h",
    "batch_rollout_min_h",
]
