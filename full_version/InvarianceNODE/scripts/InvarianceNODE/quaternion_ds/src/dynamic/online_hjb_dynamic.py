"""Time-aware HJB / CBF safety filter for a moving SE(3) obstacle.

This is a 1-to-1 generalisation of ``src.safety.online_hjb`` to the case
where the obstacle pose depends on time:

    h(p, q ; t) = max( ||p - p_obs(t)|| - r_p,  angle(q, q_obs(t)) - r_q )
    V(p, q ; t) = min_{tau in [0, T*]} h( phi_tau(p, q) ;  t + tau )

i.e. the inner rollout walks the EGO forward by tau AND the OBSTACLE
forward by tau (each by its own dynamics). Only ``h`` and the rollouts
change; the CBF QP (closed form on a single linear constraint) is
identical and is re-exported from ``src.safety.online_hjb`` to avoid
duplicating the math.

Public symbols (all suffixed ``_dynamic`` to avoid colliding with the
static versions):
    safety_h_dynamic
    _flow_and_h_dynamic
    h_min_dynamic
    value_and_grad_dynamic
    rollout_dynamic
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

from src.safety.online_hjb import (
    SE3DS,             # we use the same SE3DS wrapper (coupled mode auto-detect)
    angle_between,
    cbf_filter,
)
from src.dynamic.dynamic_obstacle import DynamicPoseObstacle


# =============================================================================
# Pointwise safety function at time t
# =============================================================================

def safety_h_dynamic(p: np.ndarray, q: R,
                     dyn_obs: DynamicPoseObstacle, t: float,
                     mode: str = "max") -> float:
    """Same combination as ``safety_h`` but the obstacle is evaluated at
    absolute time ``t``."""
    p = np.asarray(p, dtype=float).reshape(-1)
    p_obs_t, q_obs_t = dyn_obs.pose_at(t)
    h_p = float(np.linalg.norm(p - p_obs_t)) - dyn_obs.r_p
    h_q = angle_between(q, q_obs_t) - dyn_obs.r_q
    return max(h_p, h_q) if mode == "max" else min(h_p, h_q)


# =============================================================================
# Inner rollout that also advances the obstacle
# =============================================================================

def _flow_and_h_dynamic(
    se3: SE3DS, p0: np.ndarray, q0: R,
    dyn_obs: DynamicPoseObstacle, t0: float,
    dt: float, max_steps: int,
    eps_p: float, eps_q: float,
    mode: str = "min",
) -> tuple[np.ndarray, list, list, np.ndarray]:
    """Joint SE(3) flow from (p0, q0) at time t0; obstacle moves along.

    Returns
    -------
    hs : (n,) ndarray
        Safety value along the predicted future, ``hs[k] = h(ego_k ; t0+k*dt)``.
    ps : list of (3,) ndarrays
    qs : list of Rotations
    ts : (n,) ndarray
        Absolute times corresponding to ``ps[k] / qs[k] / hs[k]``.
    """
    p = np.asarray(p0, dtype=float).reshape(-1).copy()
    q = q0
    p_att = se3.p_att
    q_att = se3.q_att

    ps = [p.copy()]
    qs = [q]
    ts = [float(t0)]
    hs = [safety_h_dynamic(p, q, dyn_obs, t0, mode)]
    for k in range(max_steps):
        if (np.linalg.norm(p - p_att) < eps_p) and (angle_between(q, q_att) < eps_q):
            break
        p_dot, omega = se3.velocity(p, q)
        p = p + dt * p_dot
        q = R.from_rotvec(omega * dt) * q
        t = float(t0) + (k + 1) * dt
        ps.append(p.copy())
        qs.append(q)
        ts.append(t)
        hs.append(safety_h_dynamic(p, q, dyn_obs, t, mode))
    return np.asarray(hs), ps, qs, np.asarray(ts)


# =============================================================================
# V(p, q ; t)  and its argmin offset  tau*
# =============================================================================

def h_min_dynamic(
    se3: SE3DS, p: np.ndarray, q: R,
    dyn_obs: DynamicPoseObstacle, t: float,
    dt: float | None = None, max_steps: int = 50,
    eps_p: float = 1e-2, eps_q: float = 5e-2,
    mode: str = "min",
) -> tuple[float, float, np.ndarray, R]:
    """HJB value ``V(p, q ; t)`` and its argmin time offset ``tau*``."""
    dt = se3.dt if dt is None else dt
    hs, ps, qs, ts = _flow_and_h_dynamic(
        se3, p, q, dyn_obs, t, dt, max_steps, eps_p, eps_q, mode,
    )
    k = int(np.argmin(hs))
    return float(hs[k]), k * dt, ps[k], qs[k]


# =============================================================================
# Finite-difference gradient at fixed t
# =============================================================================

def value_and_grad_dynamic(
    se3: SE3DS, p: np.ndarray, q: R,
    dyn_obs: DynamicPoseObstacle, t: float,
    dt: float | None = None, max_steps: int = 50,
    eps_p: float = 1e-2, eps_q: float = 5e-2,
    delta_p: float = 1e-3, delta_q: float = 1e-3,
    mode: str = "min",
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Return ``V``, ``grad_p V``, ``grad_q V``, ``tau*`` at current pose / time.

    Same finite-difference scheme as the static version: 3 perturbations in
    R^3 (position) and 3 perturbations in so(3) (orientation, world frame),
    each requiring a fresh inner rollout. The obstacle is queried at the
    SAME absolute times during all 7 rollouts -- only the EGO start state
    is perturbed.
    """
    dt = se3.dt if dt is None else dt
    V0, tau, _, _ = h_min_dynamic(
        se3, p, q, dyn_obs, t, dt, max_steps, eps_p, eps_q, mode,
    )
    grad_p = np.zeros(3)
    grad_q = np.zeros(3)
    p = np.asarray(p, dtype=float).reshape(-1)
    for i in range(3):
        e = np.zeros(3); e[i] = 1.0
        V_pi, _, _, _ = h_min_dynamic(
            se3, p + delta_p * e, q, dyn_obs, t,
            dt, max_steps, eps_p, eps_q, mode,
        )
        grad_p[i] = (V_pi - V0) / delta_p
        q_pert = R.from_rotvec(delta_q * e) * q
        V_qi, _, _, _ = h_min_dynamic(
            se3, p, q_pert, dyn_obs, t,
            dt, max_steps, eps_p, eps_q, mode,
        )
        grad_q[i] = (V_qi - V0) / delta_q
    return V0, grad_p, grad_q, tau


# =============================================================================
# Outer rollout under the dynamic-obstacle HJB filter
# =============================================================================

def rollout_dynamic(
    se3: SE3DS, p0: np.ndarray, q0: R,
    dyn_obs: DynamicPoseObstacle,
    t_start: float = 0.0,
    dt: float | None = None, max_steps: int = 2000,
    eps_p: float = 1e-2, eps_q: float = 5e-2,
    safety: bool = True, alpha_cbf: float = 8.0,
    w_p: float = 1.0, w_q: float = 1.0,
    inner_max_steps: int = 200,
    delta_p: float = 1e-3, delta_q: float = 1e-3,
    mode: str = "min",
    verbose: int = 0,
) -> tuple[list, list, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Joint SE(3) rollout where the obstacle moves over absolute time.

    Returns
    -------
    ps, qs : trajectories of the ego (length T+1)
    ts     : absolute times of each ego state, ``ts[k] = t_start + k*dt`` (T+1,)
    Vs     : HJB value at each step (T,)
    taus   : argmin offsets tau* at each step (T,)
    us     : 6D correction norm ``sqrt(||u_p||^2 + ||u_om||^2)`` (T,)
    """
    dt = se3.dt if dt is None else dt
    p = np.asarray(p0, dtype=float).reshape(-1).copy()
    q = q0
    t = float(t_start)
    p_att = se3.p_att
    q_att = se3.q_att

    ps = [p.copy()]
    qs = [q]
    ts = [t]
    Vs: list[float] = []
    taus: list[float] = []
    us: list[float] = []
    for step in range(max_steps):
        if (np.linalg.norm(p - p_att) < eps_p) and (angle_between(q, q_att) < eps_q):
            if verbose:
                print(f"    converged at step {step}/{max_steps}  (t={t:.3f}s)")
            break
        p_dot, omega = se3.velocity(p, q)
        if safety:
            V, g_p, g_q, tau = value_and_grad_dynamic(
                se3, p, q, dyn_obs, t,
                dt=dt, max_steps=inner_max_steps,
                eps_p=eps_p, eps_q=eps_q,
                delta_p=delta_p, delta_q=delta_q, mode=mode,
            )
            p_dot, omega, u_p, u_om = cbf_filter(
                p_dot, omega, g_p, g_q, V, alpha_cbf, w_p, w_q
            )
            us.append(float(np.sqrt(u_p @ u_p + u_om @ u_om)))
        else:
            V = safety_h_dynamic(p, q, dyn_obs, t, mode)
            tau = 0.0
            us.append(0.0)
        Vs.append(V); taus.append(tau)
        if verbose and (step + 1) % verbose == 0:
            d_pos = float(np.linalg.norm(p - p_att))
            d_ori = angle_between(q, q_att)
            print(f"    step {step+1:4d}/{max_steps}  t={t:.3f}s  "
                  f"V={V:+.4f}  ||u||={us[-1]:.2e}  "
                  f"d_p={d_pos:.3f}  d_q={d_ori:.3f}")
        p = p + dt * p_dot
        q = R.from_rotvec(omega * dt) * q
        t = float(t_start) + (step + 1) * dt
        ps.append(p.copy()); qs.append(q); ts.append(t)
    return (ps, qs, np.asarray(ts),
            np.asarray(Vs), np.asarray(taus), np.asarray(us),
            np.asarray([safety_h_dynamic(p, q, dyn_obs, t_k, mode)
                        for p, q, t_k in zip(ps, qs, ts)]))
