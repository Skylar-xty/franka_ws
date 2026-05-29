"""Stability-constrained optimization of the LPV-DS system matrices.

Port of ``ds-opt/lpv-opt/optimize_lpv_ds_from_data.m``. Given GMM posterior
weights ``h_k(xi)`` and demonstration data, solve for the local linear systems
``(A_k, b_k)`` minimizing velocity-prediction error subject to a Lyapunov
stability constraint.

Two constraint types are supported (both convex):

* ``ctr_type = 0`` -- convex QLF: ``A_k^T + A_k <= -eps I`` (SOCP objective).
* ``ctr_type = 2`` -- P-QLF with a given ``P``: ``A_k^T P + P A_k <= -eps I``
  (least-squares objective).

``ctr_type = 1`` (unknown ``P``) is a non-convex bilinear matrix inequality and
is intentionally not implemented.
"""

from __future__ import annotations

import warnings

import cvxpy as cp
import numpy as np

from .gmm import GmmModel

_EPSILON = 1e-3


def _solve(problem: cp.Problem, verbose: bool) -> None:
    """Solve ``problem`` with CLARABEL, falling back to SCS."""
    try:
        problem.solve(solver=cp.CLARABEL, verbose=verbose)
    except (cp.error.SolverError, Exception):  # noqa: BLE001 - retry on any failure
        problem.solve(solver=cp.SCS, verbose=verbose)
    if problem.status not in ("optimal", "optimal_inaccurate"):
        try:
            problem.solve(solver=cp.SCS, verbose=verbose)
        except Exception:  # noqa: BLE001
            pass


def optimize_lpv_ds(
    Data: np.ndarray,
    attractor: np.ndarray,
    ctr_type: int,
    gmm: GmmModel,
    P: np.ndarray | None = None,
    init_cvx: bool = True,
    symm_constr: bool = False,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optimize the LPV-DS matrices, port of ``optimize_lpv_ds_from_data.m``.

    Parameters
    ----------
    Data : (2M, N) array
        Positions (rows ``0:M``) and velocities (rows ``M:2M``).
    attractor : (M,) or (M, 1) array
        Target equilibrium.
    ctr_type : {0, 2}
        Stability constraint type.
    gmm : GmmModel
        The fitted mixture (posteriors provide the mixing weights ``h_k``).
    P : (M, M) array, optional
        Lyapunov matrix, required for ``ctr_type = 2``.
    init_cvx : bool
        Kept for API parity with the MATLAB code; the problems solved here are
        already convex so warm-starting does not change the optimum.
    symm_constr : bool
        Force every ``A_k`` symmetric (good for simple reaching motions).
    verbose : bool
        Solver verbosity.

    Returns
    -------
    A : (M, M, K) array
    b : (M, K) array
    P : (M, M) array
    """
    Data = np.asarray(Data, dtype=float)
    M = Data.shape[0] // 2
    N = Data.shape[1]
    Xi_ref = Data[:M, :]
    Xi_ref_dot = Data[M:, :]
    attractor = np.asarray(attractor, dtype=float).reshape(M, 1)
    K = gmm.K

    if ctr_type == 1:
        raise NotImplementedError(
            "ctr_type 1 (bilinear A^T P + P A with unknown P) is a non-convex BMI; "
            "use ctr_type 0 (convex QLF) or 2 (P-QLF with a learned P)."
        )
    if ctr_type not in (0, 2):
        raise ValueError(f"ctr_type must be 0 or 2, got {ctr_type}")
    if ctr_type == 2 and P is None:
        raise ValueError("ctr_type 2 requires a Lyapunov matrix P")

    # GMM posterior weights h_k(xi) -- constants in the optimization.
    h_k = gmm.posterior(Xi_ref, "norm")  # (K, N)

    A_vars: list[cp.Variable] = []
    b_vars: list[cp.Variable] = []
    Q_vars: list[cp.Variable] = []
    constraints: list[cp.Constraint] = []
    eps_I = _EPSILON * np.eye(M)
    ones_row = np.ones((1, N))

    for k in range(K):
        # Component 0 is always symmetric so the DS is linear at the attractor.
        symmetric = symm_constr or k == 0
        A_k = cp.Variable((M, M), symmetric=symmetric)
        b_k = cp.Variable((M, 1))
        A_vars.append(A_k)
        b_vars.append(b_k)

        if ctr_type == 0:
            constraints.append(A_k + A_k.T + eps_I << 0)
            constraints.append(b_k == -A_k @ attractor)
        else:  # ctr_type == 2
            Q_k = cp.Variable((M, M), symmetric=True)
            Q_vars.append(Q_k)
            constraints.append(A_k.T @ P + P @ A_k == Q_k)
            constraints.append(Q_k + eps_I << 0)
            constraints.append(b_k == -A_k @ attractor)

    # Predicted velocity: sum_k h_k(xi) * (A_k xi + b_k).
    xi_d_dot = 0
    for k in range(K):
        f_k = A_vars[k] @ Xi_ref + b_vars[k] @ ones_row     # (M, N)
        h_tile = np.tile(h_k[k, :], (M, 1))                  # (M, N)
        xi_d_dot = xi_d_dot + cp.multiply(h_tile, f_k)
    error = xi_d_dot - Xi_ref_dot                            # (M, N)

    if ctr_type == 0:
        objective = cp.Minimize(cp.sum(cp.norm(error, axis=0)))
    else:
        objective = cp.Minimize(cp.sum_squares(error))

    problem = cp.Problem(objective, constraints)
    _solve(problem, verbose)
    if problem.status not in ("optimal", "optimal_inaccurate"):
        warnings.warn(f"LPV-DS optimization status: {problem.status}", stacklevel=2)

    A = np.zeros((M, M, K))
    b = np.zeros((M, K))
    for k in range(K):
        A[:, :, k] = np.asarray(A_vars[k].value, dtype=float)
        b[:, k] = np.asarray(b_vars[k].value, dtype=float).reshape(-1)

    P_out = np.eye(M) if ctr_type == 0 else np.asarray(P, dtype=float)

    _check_constraints(A, P_out, ctr_type)
    return A, b, P_out


def _check_constraints(A: np.ndarray, P: np.ndarray, ctr_type: int) -> None:
    """Warn if the learned matrices violate the stability constraints."""
    K = A.shape[2]
    violations = 0
    for k in range(K):
        if ctr_type == 0:
            sym = A[:, :, k] + A[:, :, k].T
        else:
            sym = A[:, :, k].T @ P + P @ A[:, :, k]
        violations += int(np.sum(np.linalg.eigvalsh(sym) > 1e-6))
    if violations:
        warnings.warn(
            f"{violations} stability-constraint eigenvalue violation(s) detected.",
            stacklevel=2,
        )
