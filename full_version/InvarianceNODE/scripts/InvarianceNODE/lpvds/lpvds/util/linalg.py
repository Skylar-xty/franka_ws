"""Small numeric helpers used across the LPV-DS package."""

from __future__ import annotations

import numpy as np


def log_det(a: np.ndarray) -> float:
    """Numerically stable log-determinant of a (positive-definite) matrix.

    Port of ``phys-gmm/dd-crp/helper/logDet.m``. Uses the sign/log-abs-det
    decomposition so it does not overflow for large matrices.
    """
    sign, logabsdet = np.linalg.slogdet(np.asarray(a, dtype=float))
    if sign <= 0:
        # Fall back to an eigenvalue-based estimate for (near-)singular input.
        eigvals = np.linalg.eigvalsh((a + a.T) / 2.0)
        eigvals = np.clip(eigvals, 1e-12, None)
        return float(np.sum(np.log(eigvals)))
    return float(logabsdet)


def nearest_pd(a: np.ndarray, min_eig: float = 1e-9) -> np.ndarray:
    """Project a symmetric matrix onto the cone of positive-definite matrices.

    Symmetrizes ``a`` and clips its eigenvalues to ``min_eig``.
    """
    a = np.asarray(a, dtype=float)
    sym = (a + a.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, min_eig, None)
    return (eigvecs * eigvals) @ eigvecs.T


def isotropic_cov(sigma: np.ndarray, dim: int) -> np.ndarray:
    """Isotropic covariance with the largest diagonal entry of ``sigma``.

    Port of the MATLAB demo line ``Sigma(:,:,1) = max(diag(Sigma))*eye(M)``.
    """
    return np.max(np.diag(np.asarray(sigma, dtype=float))) * np.eye(dim)


def is_symmetric(a: np.ndarray, tol: float = 1e-8) -> bool:
    """True if ``a`` is symmetric within ``tol``."""
    a = np.asarray(a, dtype=float)
    return bool(np.allclose(a, a.T, atol=tol))


def is_neg_def(a: np.ndarray, tol: float = 1e-9) -> bool:
    """True if the symmetric part of ``a`` is negative-definite."""
    a = np.asarray(a, dtype=float)
    eigvals = np.linalg.eigvalsh((a + a.T) / 2.0)
    return bool(np.all(eigvals < tol))


def banded_dtw(a: np.ndarray, b: np.ndarray, window: int = 20) -> float:
    """Sakoe-Chiba banded dynamic time warping distance.

    Replacement for the MATLAB ``dtw(..., 20)`` call used in the demo. ``a`` and
    ``b`` are ``(T, M)`` arrays (time along axis 0); point distance is Euclidean.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n, m = a.shape[0], b.shape[0]
    window = max(window, abs(n - m))

    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - window)
        j_hi = min(m, i + window)
        for j in range(j_lo, j_hi + 1):
            d = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[n, m])
