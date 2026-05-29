"""
Closed-loop (HJI fixed-point) reachability value function for the LPV-DS.

Motivation
----------
:class:`~src.safety.value_function.ReachabilityValueFunction` rolls out the
**nominal** (unfiltered) DS flow and soft-mins the signed distance:

    V_nom(p) = min_tau h( phi_nom_tau(p) ).

This answers "if I follow the *learned* DS from p, how close do I get to the
obstacle?". When the obstacle sits on the only path the DS knows, every upstream
point's nominal future hits the obstacle, so the whole in-flowing basin is
labelled unsafe (V < 0) and the min-norm filter dead-locks: it is pushed
radially off the obstacle with no tangential guidance.

The paper's *original* value (slide 2, Eq. 1) keeps a control optimisation,

    V(x, t) = min_tau  max_u  h( x(tau) ),

i.e. "under the best avoidance action, how close do I get?" -- the ``max_u`` was
dropped in Simpl. 1 to get the tractable nominal-flow value above. Reinstating
it makes V represent *"can I go around?"*: a point is safe iff some safe control
keeps the whole future clear.

Because the safe control is itself defined through V (the min-norm filter uses
``grad V`` / ``V``), V is a **fixed point**: V is the reachability value of the
*closed-loop* flow that V itself induces. This module computes that fixed point
by tabulating V on a regular grid and iterating

    V_{i+1}(p) = min_tau h( phi^{safe[V_i]}_tau(p) ),

where ``phi^{safe[V_i]}`` is the DS closed under the min-norm filter built from
``V_i``. Each sweep is a *vectorised batch rollout* from every grid node, so the
filter only does cheap grid look-ups (no nested rollouts).

The resulting :class:`GridValueFunction` exposes ``value`` / ``gradient`` /
``name`` and therefore plugs straight into
:class:`~src.safety.hjb_filter.HJBSafetyFilter`.

Scope
-----
This is a position-space (R^N, single-integrator) prototype. The batch min-norm
projection handles a single active half-space exactly (one obstacle / soft-min'd
``h``); with several simultaneously-active constraints it is approximate. For the
"one obstacle on the path" demo that is exactly the regime of interest.
"""

from __future__ import annotations

import numpy as np

from .value_function import SphereObstacle, HalfSpace, SignedDistance

try:
    from scipy.interpolate import RegularGridInterpolator
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False


# ===========================================================================
#  Batch primitives
# ===========================================================================
def batch_min_h(distance_fns, P) -> np.ndarray:
    """Vectorised ``min_j h_j(p)`` over a batch ``P`` of shape (M, N)."""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    cols = []
    for h in distance_fns:
        if isinstance(h, SphereObstacle):
            d = np.linalg.norm(P - h.center, axis=1) - (h.radius + h.margin)
        elif isinstance(h, HalfSpace):
            d = P @ h.normal - h.offset
        else:  # generic fallback (slow)
            d = np.array([h.value(p) for p in P])
        cols.append(d)
    return np.min(np.stack(cols, axis=1), axis=1)


def make_nominal_batch(pos_ds):
    """Return ``f(P) -> V`` giving the nominal LPV-DS velocity for a batch of
    positions ``P`` (M, N), matching ``pos_ds._step`` (uses ``compute_gamma``)."""
    A = np.asarray(pos_ds.A, dtype=float)            # (K, N, N)
    x_att = np.asarray(pos_ds.x_att, dtype=float).reshape(1, -1)
    Kc = A.shape[0]
    damm = getattr(pos_ds, "damm", None)

    def nominal_batch(P):
        P = np.atleast_2d(np.asarray(P, dtype=float))
        if damm is None:
            gamma = np.ones((Kc, P.shape[0]))
        else:
            gamma = damm.compute_gamma(P)            # (K, M)
        xsh = P - x_att                              # (M, N)
        V = np.zeros_like(P)
        for k in range(Kc):
            V += gamma[k, :][:, None] * (A[k] @ xsh.T).T
        return V

    return nominal_batch


def batch_safe_velocity(v_nom, gradV, Vval, gamma, v_max=None, grad_tol=1e-8):
    """Vectorised single-constraint min-norm safe velocity.

    Enforces ``<gradV, v> >= -gamma * V`` by orthogonally projecting ``v_nom``
    onto that half-space wherever it is violated (the closed-form solution of the
    one-constraint CBF-QP, Eq. 16 of the paper), then optionally clips ``||v||``.
    """
    v_nom = np.atleast_2d(np.asarray(v_nom, dtype=float))
    a = np.atleast_2d(np.asarray(gradV, dtype=float))      # (M, N)
    Vval = np.asarray(Vval, dtype=float).reshape(-1)       # (M,)
    b = -gamma * Vval                                      # (M,)  need a.v >= b
    aa = np.sum(a * a, axis=1)                             # (M,)
    av = np.sum(a * v_nom, axis=1)                         # (M,)
    informative = aa > grad_tol
    violated = (av < b) & informative
    coeff = np.where(informative, (b - av) / np.where(informative, aa, 1.0), 0.0)
    v = v_nom + np.where(violated[:, None], coeff[:, None] * a, 0.0)
    if v_max is not None:
        nrm = np.linalg.norm(v, axis=1)
        scale = np.where(nrm > v_max, v_max / np.maximum(nrm, 1e-12), 1.0)
        v = v * scale[:, None]
    return v


# ===========================================================================
#  Grid-tabulated value function (plugs into HJBSafetyFilter)
# ===========================================================================
class GridValueFunction:
    """Reachability value tabulated on a uniform N-D grid.

    Trilinear (N-linear) interpolation for ``value`` and grid finite-difference
    + interpolation for ``gradient``. Query points outside the grid are clamped
    to the bounding box. Exposes ``value`` / ``gradient`` / ``name`` so it is a
    drop-in for :class:`~src.safety.hjb_filter.HJBSafetyFilter`.
    """

    name = "closed_loop_V_grid"

    def __init__(self, axes, values, name=None):
        if not _HAS_SCIPY:
            raise ImportError("GridValueFunction needs scipy.interpolate.")
        self.axes = [np.asarray(a, dtype=float) for a in axes]
        self.values = np.asarray(values, dtype=float)
        self.lower = np.array([a[0] for a in self.axes])
        self.upper = np.array([a[-1] for a in self.axes])
        if name is not None:
            self.name = name
        self._build()

    def _build(self):
        self._vi = RegularGridInterpolator(self.axes, self.values,
                                           bounds_error=False, fill_value=None)
        spacings = [(a[-1] - a[0]) / (len(a) - 1) for a in self.axes]
        grads = np.gradient(self.values, *spacings)
        if self.values.ndim == 1:
            grads = [grads]
        self._gi = [RegularGridInterpolator(self.axes, g, bounds_error=False,
                                            fill_value=None) for g in grads]

    def _clip(self, P):
        return np.clip(P, self.lower, self.upper)

    # ---- batch ----
    def values_at(self, P):
        P = np.atleast_2d(np.asarray(P, dtype=float))
        return self._vi(self._clip(P))

    def gradients_at(self, P):
        P = np.atleast_2d(np.asarray(P, dtype=float))
        Pc = self._clip(P)
        return np.stack([gi(Pc) for gi in self._gi], axis=1)

    # ---- single point (HJBSafetyFilter API) ----
    def value(self, p) -> float:
        return float(self.values_at(np.atleast_2d(p))[0])

    def gradient(self, p) -> np.ndarray:
        return np.asarray(self.gradients_at(np.atleast_2d(p))[0], dtype=float)


# ===========================================================================
#  Batch rollout + HJI fixed-point value iteration
# ===========================================================================
def batch_rollout_min_h(P0, flow_batch, distance_fns, n_steps, dt):
    """Min signed distance along a forward batch rollout ``P_{k+1}=P_k+flow*dt``.

    ``flow_batch(P) -> V`` is any (possibly closed-loop) batch velocity field.
    Returns the per-start-point worst-case (min) ``h`` over the rollout.
    """
    P = np.array(P0, dtype=float, copy=True)
    minh = batch_min_h(distance_fns, P)
    for _ in range(n_steps):
        P = P + flow_batch(P) * dt
        minh = np.minimum(minh, batch_min_h(distance_fns, P))
    return minh


def closed_loop_value_iteration(
    distance_fns, pos_ds, *, lower, upper, shape, rollout_dt, n_steps,
    gamma, v_max=None, n_iter=8, tol=None, damping=1.0, verbose=True,
):
    """HJI fixed-point reachability value via grid value iteration.

    Iterates ``V <- (min h along the CLOSED-LOOP rollout under filter[V])`` until
    the grid values stop changing. ``V_0`` is the nominal-flow value.

    Parameters
    ----------
    distance_fns : SignedDistance | list
        Obstacle / wall signed distances (the unsafe set is ``{min_j h_j < 0}``).
    pos_ds : lpvds_class
        The position DS (``se3_obj.pos_ds``); supplies the nominal velocity.
    lower, upper : array-like (N,)
        Bounding box of the grid.
    shape : tuple (N,)
        Number of nodes per axis.
    rollout_dt, n_steps : float, int
        Integration step and horizon (in steps) of every rollout.
    gamma, v_max : float, float | None
        CBF gain and optional speed cap used by the induced filter.
    n_iter, tol, damping : int, float | None, float
        Iteration budget, optional sup-norm change tolerance, and update damping
        (``V <- (1-damping) V + damping V_new``).

    Returns
    -------
    (V, info) : (GridValueFunction, dict)
        The converged value function and a diagnostics dict (``deltas`` history).
    """
    if isinstance(distance_fns, SignedDistance):
        distance_fns = [distance_fns]
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    axes = [np.linspace(lower[i], upper[i], shape[i]) for i in range(len(shape))]
    mesh = np.meshgrid(*axes, indexing="ij")
    G = np.stack([m.ravel() for m in mesh], axis=1)        # (Ngrid, N)

    nominal_batch = make_nominal_batch(pos_ds)

    # V_0: nominal-flow reachability value (the dead-locking one).
    minh0 = batch_rollout_min_h(G, nominal_batch, distance_fns, n_steps, rollout_dt)
    V = GridValueFunction(axes, minh0.reshape(shape))
    deltas = []
    if verbose:
        print(f"[HJI] grid={tuple(shape)} ({G.shape[0]} nodes), "
              f"n_steps={n_steps}, gamma={gamma}")
        print(f"[HJI] iter 0 (nominal): "
              f"safe fraction={np.mean(minh0 >= 0):.3f}")

    for it in range(1, n_iter + 1):
        V_cur = V

        def closed_loop_flow(P):
            v_nom = nominal_batch(P)
            gV = V_cur.gradients_at(P)
            vV = V_cur.values_at(P)
            return batch_safe_velocity(v_nom, gV, vV, gamma, v_max)

        minh = batch_rollout_min_h(G, closed_loop_flow, distance_fns,
                                   n_steps, rollout_dt)
        V_new_vals = minh.reshape(shape)
        delta = float(np.max(np.abs(V_new_vals - V.values)))
        deltas.append(delta)
        new_vals = (1.0 - damping) * V.values + damping * V_new_vals
        V = GridValueFunction(axes, new_vals)
        if verbose:
            print(f"[HJI] iter {it}: delta={delta:.4g}  "
                  f"safe fraction={np.mean(minh >= 0):.3f}")
        if tol is not None and delta < tol:
            if verbose:
                print(f"[HJI] converged (delta {delta:.3g} < tol {tol:g})")
            break

    return V, {"deltas": deltas, "axes": axes}
