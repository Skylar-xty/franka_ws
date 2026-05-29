"""WSAQF Lyapunov-matrix learning.

Port of ``ds-opt/lpv-opt/learn_wsaqf.m`` -> ``CLFDM_lib/learnEnergy.m`` for the
single-component (``L = 0``) case used by ``demo_learn_lpvDS.m`` when it calls
``learn_wsaqf(Data_sh)`` with one argument.

For ``L = 0`` the energy is a single quadratic ``V(xi) = xi^T P xi`` (the data is
shifted so the attractor is at the origin). ``P`` is found by minimizing a
cosine-similarity stability objective between ``grad V`` and the demonstrated
velocity, subject to eigenvalue constraints.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize


def identity_lyapunov(M: int) -> np.ndarray:
    """Identity Lyapunov matrix (the QLF used for ``ctr_type = 0``)."""
    return np.eye(M)


def learn_wsaqf(
    Data_sh: np.ndarray,
    w: float = 1e-4,
    tol_mat_bias: float = 1e-1,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> np.ndarray:
    """Learn the WSAQF Lyapunov matrix ``P`` (single quadratic component).

    Parameters
    ----------
    Data_sh : (2M, N) array
        Demonstration data shifted so the attractor is at the origin.
    w : float
        Weight balancing the two halves of the stability objective.
    tol_mat_bias : float
        Lower bound on the eigenvalues of ``(P + P^T)/2``.
    max_iter : int
        Maximum SLSQP iterations.
    tol : float
        SLSQP stopping tolerance.

    Returns
    -------
    (M, M) symmetric positive-definite array. Falls back to the identity if the
    optimization fails or violates its constraints.
    """
    Data_sh = np.asarray(Data_sh, dtype=float)
    M = Data_sh.shape[0] // 2
    x = Data_sh[:M, :]
    xd = Data_sh[M:, :]

    norm_xd = np.sqrt(np.sum(xd * xd, axis=0))

    def objective(p: np.ndarray) -> float:
        P = p.reshape(M, M)
        Vx = (P + P.T) @ x                       # grad of V(xi) = xi^T P xi
        Vdot = np.sum(Vx * xd, axis=0)
        norm_Vx = np.sqrt(np.sum(Vx * Vx, axis=0))
        denom = norm_Vx * norm_xd
        with np.errstate(divide="ignore", invalid="ignore"):
            J_cos = np.where(denom > 0, Vdot / denom, 0.0)
        J = np.zeros_like(J_cos)
        pos = Vdot > 0
        neg = Vdot < 0
        J[pos] = J_cos[pos] ** 2
        J[neg] = -w * J_cos[neg] ** 2
        return float(np.sum(J))

    def sym_eigvals(p: np.ndarray) -> np.ndarray:
        P = p.reshape(M, M)
        return np.linalg.eigvalsh((P + P.T) / 2.0)

    constraints = [
        # eig((P+P^T)/2) >= tol_mat_bias
        {"type": "ineq", "fun": lambda p: sym_eigvals(p) - tol_mat_bias},
        # sum of eigenvalues == 1
        {"type": "eq", "fun": lambda p: float(np.sum(sym_eigvals(p)) - 1.0)},
    ]

    p0 = np.eye(M).ravel()
    result = minimize(
        objective,
        p0,
        method="SLSQP",
        constraints=constraints,
        options={"maxiter": max_iter, "ftol": tol},
    )

    P = result.x.reshape(M, M)
    P = (P + P.T) / 2.0  # only the symmetric part is meaningful

    eigvals = np.linalg.eigvalsh(P)
    if not result.success or np.min(eigvals) <= 0:
        warnings.warn(
            "learn_wsaqf did not converge to a valid P; falling back to identity.",
            stacklevel=2,
        )
        return identity_lyapunov(M)

    # Determinant normalization (learnEnergy.m lines 176-181, L=0 case).
    sum_det = np.linalg.det(P)
    if sum_det > 0:
        P = P / sum_det
    return P
