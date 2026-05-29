"""
Hamilton-Jacobi (HJ) reachability safety value functions for the SE(3) LPV-DS.

This implements the safety certificate of

    "HJB-derived safety certificate and safe control of Dynamical Systems"
    (Xia & Vats, MEAM 623), Application 2 / 6,

specialised to the LPV-DS, which has no closed-form flow and is therefore
computed by *numerical rollout*.

Key idea (forward reachability)
-------------------------------
A static control-barrier function only knows the *instantaneous* distance to an
obstacle. The HJ-reachability value function instead looks **ahead along the DS
flow**: starting from a state ``p`` it rolls the (nominal) dynamics forward and
records the worst (closest) signed distance to the unsafe set over the whole
future trajectory,

    V(p) = min_{tau in [0, T_fin]} h( phi_tau(p) ),                        (Eq. 2)

where ``phi_tau(p)`` is the flow of the DS and ``h`` is the signed distance
(``h >= 0`` outside the obstacle). Because the LPV-DS is globally asymptotically
stable, every rollout reaches the attractor in finite time, so the infinite-time
min collapses to a finite horizon ``T_fin`` (Insight 1 of the paper) and ``V`` is
well-defined.

``V(p) >= 0`` therefore certifies that *the entire future trajectory* stays safe,
not just the current point. The :class:`~src.safety.hjb_filter.HJBSafetyFilter`
then enforces the HJB invariance condition ``V_dot >= -gamma * V`` so that the
zero-superlevel set ``{V >= 0}`` is forward invariant.

To keep ``min`` differentiable we use the soft-min (log-sum-exp) used in the
paper's SE(3) chain (page 15):

    V(p) = -1/beta * log sum_k exp( -beta * h(phi_{tau_k}(p)) ).

The gradient ``grad_p V`` is obtained by finite-differencing the whole rollout,
which automatically captures the flow sensitivity ``d phi_tau / d p`` (the
analogue of the ``(e^{A tau*})^T`` pull-back used for the analytic linear DS in
the paper). For the LPV-DS no analytic Jacobian is available, so this is the
practical choice.

Signed-distance primitives
---------------------------
:class:`SphereObstacle`, :class:`HalfSpace` and :func:`box_interior` are *not*
used as standalone barriers anymore -- they only provide the per-point signed
distance ``h`` that is fed into the rollout of
:class:`ReachabilityValueFunction`.
"""

from __future__ import annotations

import abc
import warnings
import numpy as np


def _as_vec(p) -> np.ndarray:
    """Flatten any (N,), (1, N) or list-like position to a 1-D float array."""
    return np.asarray(p, dtype=float).reshape(-1)


# ===========================================================================
#  Signed-distance primitives  h(p)   ( h >= 0  <=>  safe )
# ===========================================================================
class SignedDistance(abc.ABC):
    """A signed-distance-like function ``h(p)`` with safe side ``{h >= 0}``.

    These are the building blocks ``h`` that get rolled out inside
    :class:`ReachabilityValueFunction`; they are not safety filters themselves.
    """

    name: str = "h"

    @abc.abstractmethod
    def value(self, p: np.ndarray) -> float:
        """Signed distance ``h(p)`` (>= 0 means ``p`` is safe)."""

    def gradient(self, p: np.ndarray) -> np.ndarray:  # optional / analytic use
        """``grad_p h(p)``. Default: central finite differences."""
        p = _as_vec(p)
        eps = 1e-6 * max(1.0, np.linalg.norm(p))
        g = np.zeros_like(p)
        for i in range(p.shape[0]):
            dp = p.copy(); dp[i] += eps
            dm = p.copy(); dm[i] -= eps
            g[i] = (self.value(dp) - self.value(dm)) / (2 * eps)
        return g


class SphereObstacle(SignedDistance):
    """Signed distance to (the outside of) a sphere / ball obstacle.

    ``h(p) = ||p - center|| - (radius + margin)``  -> >= 0 outside, < 0 inside.
    """

    def __init__(self, center, radius: float, margin: float = 0.0, name: str | None = None):
        self.center = _as_vec(center)
        self.radius = float(radius)
        self.margin = float(margin)
        self.name = name or f"sphere@{np.round(self.center, 3).tolist()}"
        self._eps = 1e-9

    def value(self, p: np.ndarray) -> float:
        d = _as_vec(p) - self.center
        return float(np.linalg.norm(d) - (self.radius + self.margin))

    def gradient(self, p: np.ndarray) -> np.ndarray:
        d = _as_vec(p) - self.center
        n = np.linalg.norm(d)
        if n < self._eps:
            g = np.zeros_like(d); g[0] = 1.0
            return g
        return d / n


class HalfSpace(SignedDistance):
    """Signed distance to a plane; safe on the side the normal points to.

    ``h(p) = <normal_hat, p> - offset``.
    """

    def __init__(self, normal, offset: float, name: str | None = None):
        n = _as_vec(normal)
        nrm = np.linalg.norm(n)
        if nrm < 1e-12:
            raise ValueError("HalfSpace normal must be non-zero.")
        self.normal = n / nrm
        self.offset = float(offset) / nrm
        self.name = name or "halfspace"

    def value(self, p: np.ndarray) -> float:
        return float(self.normal @ _as_vec(p) - self.offset)

    def gradient(self, p: np.ndarray) -> np.ndarray:
        return self.normal.copy()


def box_interior(lower, upper, margin: float = 0.0):
    """List of :class:`HalfSpace` distances that keep the EE inside an
    axis-aligned box ``[lower + margin, upper - margin]`` (2*N faces)."""
    lo = _as_vec(lower) + margin
    hi = _as_vec(upper) - margin
    if lo.shape != hi.shape:
        raise ValueError("lower and upper must have the same dimension.")
    if np.any(lo > hi):
        raise ValueError("Box collapses after applying margin (lower > upper).")

    dim = lo.shape[0]
    faces: list[HalfSpace] = []
    axes = ("x", "y", "z")
    for i in range(dim):
        ax = axes[i] if i < len(axes) else f"d{i}"
        e = np.zeros(dim); e[i] = 1.0
        faces.append(HalfSpace(e, lo[i], name=f"{ax}>={lo[i]:.3f}"))
        faces.append(HalfSpace(-e, -hi[i], name=f"{ax}<={hi[i]:.3f}"))
    return faces


def make_pos_flow(pos_ds, dt):
    """Build a nominal-velocity flow ``flow(p) -> v`` from an lpvds position DS.

    Used to roll out :class:`ReachabilityValueFunction` along the *learned*
    (unfiltered) dynamics. ``pos_ds`` is ``se3_obj.pos_ds``.
    """
    def flow(p):
        p2 = np.asarray(p, dtype=float).reshape(1, -1)
        _, _, v = pos_ds._step(p2, dt)
        return np.asarray(v, dtype=float).reshape(-1)
    return flow


# ===========================================================================
#  Lyapunov convergence-time certificate  T_fin  (paper slide 3)
# ===========================================================================
def lyapunov_certificate(pos_ds):
    """Exponential-stability constants of the LPV-DS Lyapunov function.

    The LPV-DS ``e_dot = sum_k gamma_k(x) A_k e`` (``e = x - x*``) is certified
    by the quadratic Lyapunov function ``V(e) = e^T P e`` learned during DS
    optimisation, with each linear piece satisfying ``A_k^T P + P A_k <= -eps I``
    (see ``dsopt_class._optimize_A``). Because ``gamma`` is a partition of unity
    (``gamma_k >= 0``, ``sum_k gamma_k = 1``), for *every* state

        V_dot = e^T ( sum_k gamma_k (A_k^T P + P A_k) ) e  <=  -alpha * V,

    with the certified exponential rate ``alpha`` returned here. Together with
    ``c1 ||e||^2 <= V <= c2 ||e||^2`` this gives the paper's convergence-time
    bound ``T_fin`` (slide 3) -- and unlike the neural-ODE case all constants
    are read straight off the trained model, none need to be estimated.

    Returns
    -------
    (alpha, c1, c2, x_att) : tuple
        ``alpha`` = ``min_k lambda_min(-(A_k^T P + P A_k)) / lambda_max(P)``,
        ``c1`` = ``lambda_min(P)``, ``c2`` = ``lambda_max(P)``, and ``x_att`` the
        flattened attractor.

    Raises
    ------
    AttributeError
        If ``pos_ds`` is not an optimised LPV-DS exposing ``ds_opt.P`` / ``A``.
    ValueError
        If the certificate is degenerate (``alpha <= 0``), i.e. the stored
        ``P`` / ``A_k`` do not actually satisfy the stability LMI.
    """
    P = np.asarray(pos_ds.ds_opt.P, dtype=float)
    A = np.asarray(pos_ds.A, dtype=float)
    x_att = np.asarray(pos_ds.x_att, dtype=float).reshape(-1)

    evP = np.linalg.eigvalsh(0.5 * (P + P.T))   # symmetrise for safety
    c1, c2 = float(evP.min()), float(evP.max())
    if c1 <= 0.0:
        raise ValueError(f"Lyapunov matrix P is not positive definite "
                         f"(lambda_min={c1:.3e}).")

    # q = min_k lambda_min(-(A_k^T P + P A_k)) >= eps > 0  by the stability LMI.
    q = min(float(np.linalg.eigvalsh(-(Ak.T @ P + P @ Ak)).min()) for Ak in A)
    alpha = q / c2
    if alpha <= 0.0:
        raise ValueError(f"Non-positive certified decay rate (alpha={alpha:.3e});"
                         " the stored P / A_k violate A_k^T P + P A_k < 0.")
    return alpha, c1, c2, x_att


def t_fin_from_constants(alpha, c1, c2, e_norm, eta):
    """Convergence-time bound ``T_fin`` from precomputed Lyapunov constants.

    ``T_fin = (2 / alpha) * log( sqrt(c2 / c1) * ||e0|| / eta )`` -- the time for
    the worst-case trajectory to enter the ``eta``-ball around ``x*``. Clamped at
    0 (a start already inside the ball needs no rollout).
    """
    if e_norm <= 0.0 or eta <= 0.0:
        return 0.0
    val = (2.0 / alpha) * np.log(np.sqrt(c2 / c1) * e_norm / eta)
    return float(max(val, 0.0))


def compute_T_fin(pos_ds, x0, eta):
    """Paper slide-3 convergence-time bound for an LPV-DS rollout from ``x0``.

    Convenience wrapper combining :func:`lyapunov_certificate` and
    :func:`t_fin_from_constants`.

    Returns
    -------
    (T_fin, alpha) : tuple of float
    """
    alpha, c1, c2, x_att = lyapunov_certificate(pos_ds)
    e0 = np.asarray(x0, dtype=float).reshape(-1) - x_att
    return t_fin_from_constants(alpha, c1, c2, float(np.linalg.norm(e0)), eta), alpha


# ===========================================================================
#  HJ reachability value function  V(p) = soft-min_tau h(phi_tau(p))
# ===========================================================================
class ReachabilityValueFunction:
    """Forward-reachability HJ value function for ``p_dot = flow(p)``.

    ``V(p) = soft-min over a forward rollout of  min_j h_j``, i.e. the smoothed
    worst-case signed distance to any obstacle/wall along the future trajectory.
    ``V(p) >= 0`` certifies the whole future trajectory is safe.

    Parameters
    ----------
    distance_fns : SignedDistance | list[SignedDistance]
        Signed-distance primitives ``h_j`` (obstacles, walls). The safe set is
        the intersection of all ``{h_j >= 0}``.
    flow : callable
        ``flow(p) -> v`` giving the *nominal* DS velocity at position ``p``
        (e.g. from :func:`make_pos_flow`).
    rollout_dt : float
        Integration step used inside the rollout (may be coarser than the outer
        simulation ``dt`` to save compute).
    pos_ds : lpvds_class, optional
        The optimised LPV-DS position dynamics (``se3_obj.pos_ds``). If given,
        the rollout uses the paper's *certified* convergence-time horizon: per
        start point ``p`` the number of integration steps is capped at
        ``T_fin(p) = (2/alpha) log( sqrt(c2/c1) ||p - x*|| / eta )`` computed
        from the LPV-DS Lyapunov constants (:func:`lyapunov_certificate`), so
        each rollout is provably long enough to capture the whole future
        trajectory. Also sets ``attractor`` to ``pos_ds.x_att`` when ``attractor``
        is left None. ``horizon`` then acts only as an absolute safety cap.
    attractor : array-like, optional
        DS equilibrium ``x*``. If given (or derived from ``pos_ds``), the rollout
        stops once the trajectory reaches the ``eta``-ball around ``x*`` (Insight
        1 / Application 1, "rollout till eta distance of x*"). This is the
        principled choice for a globally stable DS -- ``V(p)`` then certifies the
        *entire* future trajectory. ``horizon`` is used only as a safety cap.
    eta : float, optional
        Convergence radius around the attractor (defines ``T_fin``).
    horizon : float, optional
        Fixed look-ahead time. Used directly when neither ``attractor`` nor
        ``pos_ds`` is given, or as the maximum rollout time (cap) otherwise.
    beta : float, optional
        Soft-min sharpness (larger -> closer to the true ``min``). Units of
        1/distance, so scale it to your workspace. Default ``50.0``.
    grad_eps : float, optional
        Relative finite-difference step for ``grad V``. Default ``1e-4``.
    name : str, optional
        Label for diagnostics.
    """

    name: str = "reachability_V"

    def __init__(self, distance_fns, flow, rollout_dt,
                 pos_ds=None, attractor=None, eta: float = 1e-2,
                 horizon: float = 10.0, beta: float = 50.0,
                 grad_eps: float = 1e-4, name: str | None = None):
        if isinstance(distance_fns, SignedDistance):
            distance_fns = [distance_fns]
        distance_fns = list(distance_fns)
        if not distance_fns:
            raise ValueError("Need at least one signed-distance primitive.")
        for h in distance_fns:
            if not isinstance(h, SignedDistance):
                raise TypeError(f"Expected SignedDistance, got {type(h)}.")

        self.distance_fns = distance_fns
        self.flow = flow
        self.rollout_dt = float(rollout_dt)
        self.eta = float(eta)
        self.horizon = float(horizon)
        self.max_steps = max(1, int(round(self.horizon / self.rollout_dt)))
        self.n_steps = self.max_steps  # backward-compat alias
        self.beta = float(beta)
        self.grad_eps = float(grad_eps)
        if name is not None:
            self.name = name

        # Optional certified convergence-time horizon (paper slide 3). When a
        # pos_ds is supplied we read its Lyapunov constants once and cap each
        # rollout at the per-start-point T_fin(p) instead of a hand-picked
        # horizon. Constants are model-wide, so they are computed only here.
        self._cert = None  # (alpha, c1, c2) or None
        self._cert_truncated = False  # warn-once guard for horizon truncation
        if pos_ds is not None:
            alpha, c1, c2, x_att = lyapunov_certificate(pos_ds)
            self._cert = (alpha, c1, c2)
            if attractor is None:
                attractor = x_att

        self.attractor = None if attractor is None else _as_vec(attractor)

    # --------------------------------------------------------------- rollout
    def _step_budget(self, p0) -> int:
        """Number of rollout steps for a start point ``p0``.

        With a Lyapunov certificate this is the paper's ``T_fin(p0)`` (converted
        to steps and capped by ``max_steps``); otherwise the fixed ``max_steps``.
        """
        if self._cert is None or self.attractor is None:
            return self.max_steps
        alpha, c1, c2 = self._cert
        e_norm = float(np.linalg.norm(_as_vec(p0) - self.attractor))
        t_fin = t_fin_from_constants(alpha, c1, c2, e_norm, self.eta)
        steps = int(np.ceil(t_fin / self.rollout_dt))
        if steps > self.max_steps and not self._cert_truncated:
            self._cert_truncated = True
            warnings.warn(
                f"Certified T_fin needs {steps} steps but horizon caps the "
                f"rollout at {self.max_steps} (={self.horizon}s); the whole-"
                "future safety guarantee is truncated to the horizon window. "
                "Increase `horizon` to restore it.", RuntimeWarning)
        return int(np.clip(steps, 1, self.max_steps))

    def rollout(self, p) -> np.ndarray:
        """Forward-simulate the nominal flow from ``p`` until convergence to the
        attractor (paper T_fin) or the horizon cap; return (>=2, N)."""
        p = _as_vec(p).copy()
        traj = [p.copy()]
        for _ in range(self._step_budget(p)):
            v = _as_vec(self.flow(p))
            p = p + v * self.rollout_dt
            traj.append(p.copy())
            # paper T_fin: stop once the trajectory has converged to x*
            if self.attractor is not None and \
                    np.linalg.norm(p - self.attractor) < self.eta:
                break
        return np.asarray(traj)

    def _distances_along(self, traj) -> np.ndarray:
        """Signed distance ``min_j h_j`` evaluated at every rollout point -> the
        full stack of values used by the soft-min."""
        return np.array([h.value(p) for p in traj for h in self.distance_fns])

    def _softmin(self, d: np.ndarray) -> float:
        # V = -1/beta log sum exp(-beta d), stabilised by subtracting the min.
        dmin = float(np.min(d))
        return dmin - (1.0 / self.beta) * np.log(np.sum(np.exp(-self.beta * (d - dmin))))

    # ----------------------------------------------------------- value / grad
    def value(self, p) -> float:
        """HJ reachability value ``V(p)`` (>= 0 means the future stays safe)."""
        return float(self._softmin(self._distances_along(self.rollout(p))))

    def hard_value(self, p) -> float:
        """The true (non-smoothed) reachability value ``min_tau,j h`` -- handy
        for diagnostics / certifying safety."""
        return float(np.min(self._distances_along(self.rollout(p))))

    def gradient(self, p) -> np.ndarray:
        """``grad_p V`` by forward finite differences over the whole rollout."""
        p = _as_vec(p)
        V0 = self.value(p)
        g = np.zeros_like(p)
        for i in range(p.shape[0]):
            eps = self.grad_eps * max(1.0, abs(p[i]))
            dp = p.copy(); dp[i] += eps
            g[i] = (self.value(dp) - V0) / eps
        return g

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        names = ", ".join(h.name for h in self.distance_fns)
        return (f"ReachabilityValueFunction(horizon={self.horizon}, "
                f"n_steps={self.n_steps}, beta={self.beta}, h=[{names}])")
