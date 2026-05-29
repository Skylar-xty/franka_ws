"""Analytical SE(3) HJB safety filter on the LEARNED LPV-DS.

Strategy (mirrors ``InvarianceNODE/linear/online_hjb.py``):

  - At every outer step the trained ``se3_lpv_class`` is **linearised at the
    current pose** into a 6x6 Hurwitz A_eff (Linear_SE3_DS.from_lpv_local).

  - The inner HJB computation is then done **in closed form** on that
    A_eff:
        flow      phi_tau(z) = exp(A_eff tau) z          (la.expm)
        horizon   T*(z) = (2/alpha) log( sqrt(c2/c1) ||z|| / eps )
        tau*      closed form quadratic in u = exp(-alpha tau) when
                  A_eff = -alpha I; otherwise grid + Newton.
        grad V    envelope theorem:   J^T * subgradient_at_active_piece
                  where J = exp(A_eff tau*) and active piece picks
                  between h_p(tau*) and h_q(tau*).

  - The CBF QP itself is identical to the static-obstacle version and is
    re-exported from ``src.safety.online_hjb`` for code reuse.

  - The OUTER integration still uses the actual (non-linear) LPV-DS via
    ``se3_obj.velocity(p, q)``. Linearisation is only used for the inner
    HJB computation, which is short-horizon (T* < 1s typically) so the
    linearisation error stays small.

Speedup vs the LPV+FD version in ``src/safety/online_hjb.py``: roughly
two orders of magnitude (no inner forward simulation, no 7 perturbations
for FD gradient).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.linalg as la
from scipy.spatial.transform import Rotation as R

from src.util import quat_tools
from src.safety.online_hjb import (
    SE3DS, PoseObstacle, angle_between, cbf_filter, safety_h,
)
from src.analytical.se3_linear_ds import Linear_SE3_DS, is_pure_decay


# =============================================================================
# Augmented-state safety function in the q*-tangent linearisation
# =============================================================================

def _h_aug(z: np.ndarray, z_obs: np.ndarray, r_p: float, r_q: float,
           mode: str = "min") -> tuple[float, float, float]:
    """Linearised SE(3) safety function in R^6.

    Default ``mode="min"`` -> ``h = min(h_p, h_q)`` (conservative: unsafe
    when EITHER position or orientation is inside its radius).

    Returns ``(h, h_p, h_q)``. The position part is exact Euclidean
    distance; the orientation part uses the small-angle approximation
    ``angle(q, q_obs) approx || psi - psi_obs ||`` in T_{q*}S^3.
    """
    diff_p = z[:3] - z_obs[:3]
    diff_q = z[3:] - z_obs[3:]
    h_p = float(np.linalg.norm(diff_p)) - r_p
    h_q = float(np.linalg.norm(diff_q)) - r_q
    h = max(h_p, h_q) if mode == "max" else min(h_p, h_q)
    return h, h_p, h_q


# =============================================================================
# Closed-form tau* for the linearised inner problem
# =============================================================================

def _u_to_tau(u: float, alpha: float) -> float:
    return -np.log(max(u, 1e-300)) / alpha


def _tau_star_pure_decay(z0: np.ndarray, z_obs: np.ndarray,
                          r_p: float, r_q: float,
                          alpha: float, eps: float,
                          T_max: float = 0.5, mode: str = "min") -> float:
    """Closed form when A_eff = -alpha I.

    Reparameterise tau -> u = exp(-alpha tau), u in [u_min, 1] where
    u_min = exp(-alpha T*). Then z(tau) = u * z0, and

        h_p(u)^2 = || u z0_p - z_obs_p ||^2  =  a_p u^2 + b_p u + c_p
        h_q(u)^2 = || u z0_q - z_obs_q ||^2  =  a_q u^2 + b_q u + c_q

    Each squared-norm has its own quadratic minimum at
    ``u*_p = (z0_p . z_obs_p) / ||z0_p||^2``  (similarly for q).
    We evaluate ``h(u) = max(h_p, h_q)`` at a small candidate set
    {u_min, 1, u*_p (clipped), u*_q (clipped)} and pick the argmin.
    Sufficient because both h_p, h_q are unimodal in u, so the
    pointwise max is unimodal-or-piecewise-monotonic with extrema
    confined to those four candidates (up to one possible crossover
    of the two pieces, which is a saddle for the max and never the
    argmin).
    """
    r0 = float(np.linalg.norm(z0))
    if r0 < 1e-12:
        return 0.0
    T_star = float(np.log(r0 / eps) / alpha)
    T_star = min(T_star, T_max)              # cap to keep linearisation valid
    u_min = float(np.exp(-alpha * T_star))

    z0_p, z0_q = z0[:3], z0[3:]
    zob_p, zob_q = z_obs[:3], z_obs[3:]

    cand = {u_min, 1.0}
    norm_zp_sq = float(z0_p @ z0_p)
    if norm_zp_sq > 1e-16:
        u_p = float(np.clip((z0_p @ zob_p) / norm_zp_sq, u_min, 1.0))
        cand.add(u_p)
    norm_zq_sq = float(z0_q @ z0_q)
    if norm_zq_sq > 1e-16:
        u_q = float(np.clip((z0_q @ zob_q) / norm_zq_sq, u_min, 1.0))
        cand.add(u_q)

    best_u, best_h = 1.0, np.inf
    for u in cand:
        z_u = u * z0
        h, _, _ = _h_aug(z_u, z_obs, r_p, r_q, mode=mode)
        if h < best_h:
            best_h, best_u = h, u
    return _u_to_tau(best_u, alpha)


def _tau_star_general(z0: np.ndarray, z_obs: np.ndarray,
                      r_p: float, r_q: float, A_eff: np.ndarray,
                      alpha: float, c1: float, c2: float,
                      eps: float = 1e-3, K_grid: int = 100,
                      n_newton: int = 4, T_max: float = 0.5,
                      mode: str = "min") -> float:
    """Grid + Newton on g(tau) = h_aug(phi_tau)."""
    r0 = float(np.linalg.norm(z0))
    if r0 < 1e-12:
        return 0.0
    T_star = float((2.0 / alpha) * np.log(np.sqrt(c2 / c1) * r0 / eps))
    T_star = min(T_star, T_max)              # cap to keep linearisation valid
    if T_star <= 0.0:
        return 0.0
    taus = np.linspace(0.0, T_star, K_grid)

    # Cache expm(A tau) for each grid point
    def h_of(tau):
        z = la.expm(A_eff * tau) @ z0
        h, _, _ = _h_aug(z, z_obs, r_p, r_q, mode=mode)
        return h

    h_grid = np.array([h_of(t) for t in taus])
    tau = float(taus[int(np.argmin(h_grid))])

    # Newton refinement: g'(tau) = d/dtau h_aug(phi_tau)
    # Active piece switches between h_p and h_q; we use finite diff for g'
    h_fd = max(1e-5, T_star * 1e-6)
    for _ in range(n_newton):
        gp = (h_of(tau + h_fd) - h_of(tau - h_fd)) / (2 * h_fd)
        if abs(gp) < 1e-10:
            break
        gpp = (h_of(tau + h_fd) - 2 * h_of(tau) + h_of(tau - h_fd)) / (h_fd ** 2)
        if abs(gpp) < 1e-12:
            break
        tau_new = float(np.clip(tau - gp / gpp, 0.0, T_star))
        if abs(tau_new - tau) < 1e-9:
            return tau_new
        tau = tau_new
    return tau


# =============================================================================
# V(p, q) and grad V via envelope theorem
# =============================================================================

def _value_and_grad_at(lin: Linear_SE3_DS, z0: np.ndarray, z_obs: np.ndarray,
                       r_p: float, r_q: float, eps: float = 1e-3,
                       K_grid: int = 80, n_newton: int = 4,
                       T_max: float = 0.5, mode: str = "min"):
    """Closed-form (V, tau*, J, active_piece, diff) at the linearised state.

    Returns
    -------
    V : float
    tau : float
    J : (6, 6) ndarray   ``exp(A_eff * tau)``  (envelope-theorem Jacobian)
    diff : (6,) ndarray  ``z(tau) - z_obs``    (subgradient direction)
    active_p : bool      whether h_p is the binding piece (else h_q)
    """
    if lin.pure_decay:
        alpha = -float(lin.A[0, 0])
        tau = _tau_star_pure_decay(z0, z_obs, r_p, r_q, alpha, eps,
                                   T_max=T_max, mode=mode)
    else:
        tau = _tau_star_general(
            z0, z_obs, r_p, r_q, lin.A,
            lin.alpha, lin.c1, lin.c2, eps=eps,
            K_grid=K_grid, n_newton=n_newton, T_max=T_max, mode=mode,
        )
    z_tau = la.expm(lin.A * tau) @ z0
    V, h_p, h_q = _h_aug(z_tau, z_obs, r_p, r_q, mode=mode)
    diff = z_tau - z_obs
    J = la.expm(lin.A * tau)
    # The "binding" piece is the one that realises h = max/min(h_p, h_q):
    #   max-mode -> the LARGER piece;  min-mode -> the SMALLER piece.
    active_p = (h_p >= h_q) if mode == "max" else (h_p <= h_q)
    return V, tau, J, diff, active_p


def h_min_analytical(se3_obj: Any, p: np.ndarray, q: R,
                     obs: PoseObstacle, eps: float = 1e-3,
                     mode: str = "min") -> tuple[float, float]:
    """Analytical V(p, q) and tau* (single function for diagnostics)."""
    lin = Linear_SE3_DS.from_lpv_local(se3_obj, p, q)
    z0 = lin.aug_state(p, q)
    z_obs = _obs_aug(lin, obs)
    V, tau, _, _, _ = _value_and_grad_at(lin, z0, z_obs, obs.r_p, obs.r_q,
                                         eps, mode=mode)
    return V, tau


# =============================================================================
# Obstacle representation in the q*-tangent (linearised) frame
# =============================================================================

def _obs_aug(lin: Linear_SE3_DS, obs: PoseObstacle) -> np.ndarray:
    """Express the obstacle pose in z = [p - p*, psi] coordinates."""
    p_obs = np.asarray(obs.p_obs, dtype=float).reshape(-1)
    log_obs_4 = quat_tools.riem_log(lin.q_att, obs.q_obs)         # (1, 4)
    psi_obs = quat_tools.map(lin.q_att, log_obs_4).reshape(-1)     # (3,)
    return np.concatenate([p_obs - lin.p_att, psi_obs])


# =============================================================================
# Convert (grad_z V) to (grad_p V, grad_q V) for the CBF QP
# =============================================================================

def _split_z_gradient(lin: Linear_SE3_DS, grad_z: np.ndarray,
                       q: R) -> tuple[np.ndarray, np.ndarray]:
    """Convert a R^6 gradient w.r.t. z = [p, psi] into

        (grad_p V, grad_q V)

    where grad_p V is the gradient w.r.t. p in world frame (used directly
    by the CBF QP on p_dot) and grad_q V is the gradient w.r.t. so(3) at q
    in world frame (used by the CBF QP on omega).

    For position the conversion is trivial (z[:3] = p - p* so dz_p/dp = I).
    For orientation we have z[3:] = map(q*, log_{q*}(q)). Locally at q this
    is just a coordinate change, and the gradient in body coordinates at q
    transports correctly via parallel_transport from q* to q.
    """
    grad_p = grad_z[:3]
    grad_psi = grad_z[3:]
    # psi (3D, at q*) -> 4D tangent at q*
    v4_at_qatt = quat_tools.inv_map(lin.q_att, grad_psi)            # (4,)
    # parallel transport to q  -> 4D tangent at q
    v4_at_q = quat_tools.parallel_transport(
        lin.q_att, q, v4_at_qatt.reshape(1, -1)
    ).reshape(-1)                                                    # (4,)
    # Convert dq/dt-like tangent vector to so(3) angular-velocity gradient
    # (same identity as the velocity conversion in se3_linear_ds._dq_to_omega):
    #    omega = 2 * dq o q^{-1}
    # The dual identity for a gradient w.r.t. world-frame so(3) is the same
    # quaternion product up to factor 2.
    from src.analytical.se3_linear_ds import _dq_to_omega
    grad_q = _dq_to_omega(v4_at_q, q)
    return grad_p, grad_q


# =============================================================================
# Outer rollout under the analytical HJB filter
# =============================================================================

def rollout_analytical(
    se3_obj: Any, p0: np.ndarray, q0: R, obs: PoseObstacle,
    dt: float | None = None, max_steps: int = 300,
    eps_p: float = 1e-2, eps_q: float = 5e-2,
    safety: bool = True, alpha_cbf: float = 3.0,
    w_p: float = 1.0, w_q: float = 1.0,
    eps_horizon: float = 1e-3,
    T_horizon_max: float = 0.5,
    mode: str = "min",
    safety_margin: float = 0.0,
    verbose: int = 0,
) -> tuple[list, list, np.ndarray, np.ndarray, np.ndarray]:
    """Joint SE(3) rollout: outer dynamics from the trained LPV-DS,
    inner HJB / CBF in closed form via local linearisation.

    ``mode="min"`` (default): unsafe when EITHER position or orientation is
    inside its radius. ``mode="max"``: unsafe only when both are.

    ``safety_margin`` (fraction, default 0): the CBF acts on an INFLATED
    obstacle of radius ``(r_p, r_q) * (1 + safety_margin)`` while the
    reported V / margins use the TRUE obstacle. This buffers against
    discrete-time + linearisation overshoot, guaranteeing the true min h
    stays >= 0 as long as the violation against the inflated obstacle is
    smaller than the margin.

    Returns
    -------
    ps, qs : trajectories of the ego (length T+1)
    Vs     : analytical HJB value vs the TRUE obstacle at each step (T,)
    taus   : argmin offsets tau* at each step (T,)
    us     : 6D correction norm ``sqrt(||u_p||^2 + ||u_om||^2)`` (T,)
    Vs_cbf : HJB value vs the INFLATED obstacle -- what the CBF acts on (T,)
    """
    dt_val = float(se3_obj.dt if dt is None else dt)
    p = np.asarray(p0, dtype=float).reshape(-1).copy()
    q = q0
    p_att = se3_obj.p_att
    q_att = se3_obj.q_att

    ps = [p.copy()]; qs = [q]
    Vs: list[float] = []           # true-obstacle V (for display / safety)
    Vs_cbf: list[float] = []       # inflated-obstacle V (CBF trigger)
    taus: list[float] = []
    us: list[float] = []

    # Inflated radii used ONLY by the CBF (true obstacle untouched for stats).
    r_p_cbf = obs.r_p * (1.0 + safety_margin)
    r_q_cbf = obs.r_q * (1.0 + safety_margin)

    for step in range(max_steps):
        if (np.linalg.norm(p - p_att) < eps_p) and (angle_between(q, q_att) < eps_q):
            if verbose:
                print(f"    converged at step {step}/{max_steps}  "
                      f"(t={step*dt_val:.3f}s)")
            break

        # --- outer nominal velocity: full non-linear LPV-DS ----------------
        p_dot, omega = se3_obj.velocity(p, q)

        if safety:
            # --- local linearisation -------------------------------------
            lin = Linear_SE3_DS.from_lpv_local(se3_obj, p, q)
            z0 = lin.aug_state(p, q)
            z_obs = _obs_aug(lin, obs)
            # CBF acts on the INFLATED obstacle:
            V_cbf, tau, J, diff, active_p = _value_and_grad_at(
                lin, z0, z_obs, r_p_cbf, r_q_cbf,
                eps=eps_horizon, T_max=T_horizon_max, mode=mode,
            )
            # TRUE-obstacle V for display / safety reporting (forward-looking):
            if safety_margin > 0.0:
                V_true, _, _, _, _ = _value_and_grad_at(
                    lin, z0, z_obs, obs.r_p, obs.r_q,
                    eps=eps_horizon, T_max=T_horizon_max, mode=mode,
                )
            else:
                V_true = V_cbf

            # --- envelope-theorem gradient of V_cbf w.r.t. z0 ------------
            # V = ||diff_p|| - r_p  or  ||diff_q|| - r_q  (active piece)
            # d ||x|| / dx = x / ||x||
            grad_phi = np.zeros(6)
            dist = float(np.linalg.norm(diff[:3] if active_p else diff[3:]))
            if dist > 1e-12:
                if active_p:
                    grad_phi[:3] = diff[:3] / dist
                else:
                    grad_phi[3:] = diff[3:] / dist
            grad_z = J.T @ grad_phi
            grad_p, grad_q = _split_z_gradient(lin, grad_z, q)

            # --- CBF QP (acts on the inflated V) ------------------------
            p_dot, omega, u_p, u_om = cbf_filter(
                p_dot, omega, grad_p, grad_q, V_cbf, alpha_cbf, w_p, w_q,
            )
            us.append(float(np.sqrt(u_p @ u_p + u_om @ u_om)))
        else:
            V_true = safety_h(p, q, obs, mode)
            V_cbf = V_true
            tau = 0.0
            us.append(0.0)

        Vs.append(V_true); Vs_cbf.append(V_cbf); taus.append(tau)
        if verbose and (step + 1) % verbose == 0:
            d_pos = float(np.linalg.norm(p - p_att))
            d_ori = angle_between(q, q_att)
            print(f"    step {step+1:4d}/{max_steps}  V_true={V_true:+.4f}  "
                  f"V_cbf={V_cbf:+.4f}  tau*={tau*1000:5.1f}ms  "
                  f"||u||={us[-1]:.2e}  d_p={d_pos:.3f}  d_q={d_ori:.3f}")

        # --- forward Euler integration of the OUTER (non-linear) DS ------
        p = p + dt_val * p_dot
        q = R.from_rotvec(omega * dt_val) * q
        ps.append(p.copy()); qs.append(q)

    return (ps, qs,
            np.asarray(Vs), np.asarray(taus), np.asarray(us),
            np.asarray(Vs_cbf))
