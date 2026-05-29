"""
Min-norm Hamilton-Jacobi-Bellman (HJB) safety filter for the SE(3) LPV-DS.

Idea
----
The position part of the SE(3) LPV-DS produces a *nominal* velocity command
``v_nom = f(p)`` and integrates the single-integrator dynamics ``p_dot = v``.
This filter post-processes ``v_nom`` so that the closed-loop trajectory provably
stays inside the safe set ``C = {p : V_i(p) >= 0  for all i}`` defined by HJ
*reachability* value functions ``V_i`` (see
:class:`~src.safety.value_function.ReachabilityValueFunction`). Each ``V_i``
already looks ahead along the DS flow and soft-mins the signed distance to the
unsafe set over the whole future trajectory, so ``V_i(p) >= 0`` certifies the
entire future motion -- not just the current point.

For a single integrator the (control) Hamilton-Jacobi-Bellman safety condition

    V_i_dot(p) = <grad V_i(p), v>  >=  -alpha_i(V_i(p))

is exactly the Nagumo / control-barrier invariance condition: if it holds then
``C`` is forward invariant, i.e. a trajectory that starts safe stays safe.
``alpha_i`` is any class-K function; we default to the linear
``alpha(V) = gamma * V`` (exponential push-back with rate ``gamma``).

The filter solves the min-norm quadratic program

    v* = argmin_v  ||v - v_nom||^2
         s.t.       <grad V_i(p), v>  >=  -gamma * V_i(p)     for all i
                    ||v|| <= v_max                            (optional)

which is the *least* modification of the DS velocity that keeps the system safe.
The closed-form single-constraint solution matches Eq. (16) of the paper,

    z_safe = z_nom + grad V * [ -( <grad V, z_nom> + alpha_v V) ]_+ / ||grad V||^2 .

Solver
------
* 0 active constraints                -> return ``v_nom`` unchanged.
* 1 active constraint, no ``v_max``    -> closed-form half-space projection.
* otherwise                            -> ``cvxpy`` QP if available, else a
                                          dependency-free Hildreth dual-QP
                                          fallback (``v_max`` handled by an
                                          outer scaling when cvxpy is absent).

Degenerate specs (e.g. the attractor itself lies in the unsafe set) make ``V``
nearly flat; constraints with ``||grad V|| < grad_tol`` are dropped, and setting
``v_max`` keeps commands bounded.
"""

from __future__ import annotations

import warnings
import numpy as np

from .value_function import ReachabilityValueFunction, _as_vec

try:  # cvxpy / mosek are listed in requirements.txt but keep it optional
    import cvxpy as cp
    _HAS_CVXPY = True
except Exception:  # pragma: no cover - optional dependency
    _HAS_CVXPY = False


class HJBSafetyFilter:
    """Min-norm HJB / control-barrier safety filter for ``p_dot = v``.

    Parameters
    ----------
    value_functions : ReachabilityValueFunction | list[...]
        One or more HJ reachability value functions ``V_i(p)`` (see
        :class:`~src.safety.value_function.ReachabilityValueFunction`). Each
        contributes the HJB invariance constraint ``<grad V_i, v> >= -gamma V_i``.
        Typically a single ``V`` that already soft-mins over all obstacles.
    gamma : float, optional
        Class-K gain in ``alpha(V) = gamma * V``. Larger ``gamma`` lets the EE
        approach the unsafe set more closely before the filter reacts; smaller
        ``gamma`` is more conservative. Default ``5.0``.
    v_max : float or None, optional
        Optional bound on the filtered speed ``||v|| <= v_max``. ``None``
        (default) means unconstrained magnitude.
    solver : {"auto", "closed_form", "cvxpy"}, optional
        Backend selection. ``"auto"`` (default) uses the closed-form projection
        when only one constraint is active and falls back to a QP otherwise.
    eps : float, optional
        Numerical tolerance for "active constraint" / division guards.
    """

    def __init__(
        self,
        value_functions,
        gamma: float = 5.0,
        v_max: float | None = None,
        solver: str = "auto",
        eps: float = 1e-9,
        grad_tol: float = 1e-6,
    ):
        # Accept a single value-function-like object (ReachabilityValueFunction,
        # GridValueFunction, ...) or a list/tuple of them.
        if isinstance(value_functions, (list, tuple)):
            value_functions = list(value_functions)
        else:
            value_functions = [value_functions]
        if not value_functions:
            raise ValueError("At least one reachability value function is required.")
        for vf in value_functions:
            if not (hasattr(vf, "value") and hasattr(vf, "gradient")):
                raise TypeError(
                    "value_functions must expose value()/gradient(); got "
                    f"{type(vf)}.")

        self.value_functions = value_functions
        self.gamma = float(gamma)
        self.v_max = None if v_max is None else float(v_max)
        self.solver = solver
        self.eps = float(eps)
        # constraints whose gradient norm is below this are "uninformative"
        # (e.g. V is locally flat / degenerate) and are skipped, so the
        # min-norm projection never divides by a vanishing ||grad V||.
        self.grad_tol = float(grad_tol)

        # lightweight diagnostics, populated on every filter() call
        self.last_active: list[str] = []
        self.last_intervened: bool = False
        self.last_min_value: float = np.inf

    # ------------------------------------------------------------------ utils
    def values(self, p) -> np.ndarray:
        """Return ``[h_1(p), ..., h_m(p)]``."""
        p = _as_vec(p)
        return np.array([vf.value(p) for vf in self.value_functions])

    def min_value(self, p) -> float:
        """Worst-case (smallest) safety value at ``p``; < 0 means unsafe."""
        return float(np.min(self.values(p)))

    def is_safe(self, p, margin: float = 0.0) -> bool:
        return self.min_value(p) >= margin

    # ----------------------------------------------------------------- filter
    def filter(self, p, v_nom) -> np.ndarray:
        """Return the min-norm safe velocity at position ``p``.

        Parameters
        ----------
        p : array-like
            Current end-effector position (any of (N,), (1, N)).
        v_nom : array-like
            Nominal DS velocity command at ``p``.

        Returns
        -------
        np.ndarray
            Filtered velocity, same flat dimension as ``v_nom``.
        """
        p = _as_vec(p)
        v_nom = _as_vec(v_nom)
        dim = v_nom.shape[0]

        # Build the linear constraints  A v >= b, with one row per value func:
        #   <grad h_i, v>  >=  -gamma * h_i
        A_rows = []
        b_rows = []
        names = []
        h_vals = []
        for vf in self.value_functions:
            h = vf.value(p)
            g = _as_vec(vf.gradient(p))
            A_rows.append(g)
            b_rows.append(-self.gamma * h)
            names.append(vf.name)
            h_vals.append(h)

        A = np.atleast_2d(np.array(A_rows))  # (m, dim)
        b = np.array(b_rows)                 # (m,)
        h_vals = np.array(h_vals)
        self.last_min_value = float(np.min(h_vals)) if h_vals.size else np.inf

        # Drop uninformative constraints (||grad V|| ~ 0). These arise when the
        # value function is locally flat -- e.g. the rollout is degenerate or the
        # attractor itself lies in the unsafe set, in which case no velocity edit
        # can help and we must not blow up by dividing by a vanishing gradient.
        keep = np.linalg.norm(A, axis=1) >= self.grad_tol
        if not keep.all():
            A = A[keep]; b = b[keep]
            names = [n for n, k in zip(names, keep) if k]
            if A.shape[0] == 0:
                self.last_active = []
                self.last_intervened = False
                return v_nom.copy()

        # Which constraints does v_nom already violate? (A v_nom < b)
        slack = A @ v_nom - b
        active_mask = slack < -self.eps
        self.last_active = [names[i] for i in np.where(active_mask)[0]]

        need_speed_clip = self.v_max is not None and np.linalg.norm(v_nom) > self.v_max + self.eps

        if not active_mask.any() and not need_speed_clip:
            self.last_intervened = False
            return v_nom.copy()

        self.last_intervened = True
        n_active = int(active_mask.sum())

        # Fast path: a single active half-space and no magnitude bound -> the
        # min-norm solution is the orthogonal projection onto {a.v = b}.
        if (
            self.solver in ("auto", "closed_form")
            and n_active == 1
            and self.v_max is None
        ):
            i = int(np.where(active_mask)[0][0])
            a = A[i]
            aa = float(a @ a)
            if aa < self.eps:
                return v_nom.copy()
            v = v_nom + ((b[i] - a @ v_nom) / aa) * a
            return v

        # General case: QP over all constraints (using all of them, not only the
        # currently-active ones, so the result is feasible & min-norm).
        if self.solver == "closed_form":
            # Caller forced closed form but problem is multi-constraint.
            warnings.warn(
                "closed_form solver requested but multiple constraints are "
                "active; falling back to iterative projection.",
                RuntimeWarning,
            )
            return self._solve_hildreth(A, b, v_nom)

        if _HAS_CVXPY and self.solver in ("auto", "cvxpy"):
            return self._solve_cvxpy(A, b, v_nom)

        if self.solver == "cvxpy" and not _HAS_CVXPY:
            warnings.warn(
                "cvxpy not available; using numpy Hildreth QP fallback.",
                RuntimeWarning,
            )
        return self._solve_hildreth(A, b, v_nom)

    # convenience alias
    __call__ = filter

    # ----------------------------------------------------------- QP backends
    def _solve_cvxpy(self, A, b, v_nom) -> np.ndarray:
        dim = v_nom.shape[0]
        v = cp.Variable(dim)
        constraints = [A @ v >= b]
        if self.v_max is not None:
            constraints.append(cp.norm(v, 2) <= self.v_max)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(v - v_nom)), constraints)
        try:
            prob.solve()
        except Exception as exc:  # pragma: no cover - solver hiccups
            warnings.warn(f"cvxpy solve failed ({exc}); using Hildreth fallback.",
                          RuntimeWarning)
            return self._solve_hildreth(A, b, v_nom)
        if v.value is None:
            warnings.warn("cvxpy returned no solution; using Hildreth fallback.",
                          RuntimeWarning)
            return self._solve_hildreth(A, b, v_nom)
        return np.asarray(v.value, dtype=float).reshape(-1)

    def _solve_hildreth(self, A, b, v_nom, max_iter: int = 200, tol: float = 1e-10):
        """Dependency-free inequality-constrained least squares via Hildreth's
        dual algorithm.

        Solves  min 1/2 ||v - v_nom||^2  s.t.  A v >= b.

        KKT: v = v_nom + A^T lambda, lambda >= 0. The dual problem is
            min 1/2 lambda^T (A A^T) lambda + (b - A v_nom)^T lambda,  lambda>=0
        which Hildreth solves by coordinate-wise non-negative updates.
        """
        A = np.atleast_2d(A)
        m = A.shape[0]
        H = A @ A.T                 # (m, m), PSD
        q = b - A @ v_nom           # (m,)
        lam = np.zeros(m)
        diag = np.diag(H).copy()
        diag[diag < self.eps] = self.eps

        for _ in range(max_iter):
            lam_old = lam.copy()
            for i in range(m):
                # coordinate update minimising the dual along lambda_i >= 0
                w = (q[i] + H[i] @ lam - H[i, i] * lam[i]) / diag[i]
                lam[i] = max(0.0, -w)
            if np.max(np.abs(lam - lam_old)) < tol:
                break

        v = v_nom + A.T @ lam
        if self.v_max is not None:
            nrm = np.linalg.norm(v)
            if nrm > self.v_max:
                # NOTE: scaling can re-violate constraints; with cvxpy installed
                # the magnitude bound is handled exactly. This is a graceful
                # best-effort fallback only.
                v = v * (self.v_max / nrm)
        return v

    # ----------------------------------------------------------------- repr
    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        names = ", ".join(vf.name for vf in self.value_functions)
        return (f"HJBSafetyFilter(gamma={self.gamma}, v_max={self.v_max}, "
                f"constraints=[{names}])")
