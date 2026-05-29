"""Gaussian-mixture model: density, posteriors, clustering and conditioning.

Ports of ``ds-opt/lpv-opt/posterior_probs_gmm.m``,
``phys-gmm/utils/gmm-stuff/{ml_gaussPDF,my_gmm_cluster}.m``,
``phys-gmm/utils/linalg/my_pca.m``, ``phys-gmm/utils/adjust_Covariances.m`` and the
GMM re-ordering / attractor-anchoring block of ``demo_learn_lpvDS.m``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .util.linalg import isotropic_cov

_EPS = float(np.finfo(float).eps)
_TINY = float(np.finfo(float).tiny)  # MATLAB realmin


def gaussian_pdf(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Multivariate-Gaussian PDF, port of ``ml_gaussPDF.m``.

    Parameters
    ----------
    x : (M, N) array
        ``N`` data points of dimension ``M`` (one point per column).
    mu : (M,) array
    sigma : (M, M) array

    Returns
    -------
    (N,) array of densities.
    """
    x = np.asarray(x, dtype=float)
    mu = np.asarray(mu, dtype=float).reshape(-1, 1)
    sigma = np.asarray(sigma, dtype=float)
    M = x.shape[0]

    diff = (x - mu).T                                   # (N, M)
    inv_sigma = np.linalg.inv(sigma)
    maha = np.sum((diff @ inv_sigma) * diff, axis=1)    # (N,)
    norm = np.sqrt((2.0 * np.pi) ** M * (abs(np.linalg.det(sigma)) + _TINY))
    return np.exp(-0.5 * maha) / norm + _TINY


@dataclass
class GmmModel:
    """A Gaussian mixture in the MATLAB ``ds_gmm`` layout.

    Attributes
    ----------
    Priors : (K,) array
        Mixture weights (sum to 1).
    Mu : (M, K) array
        Component means (one per column).
    Sigma : (M, M, K) array
        Component covariances.
    """

    Priors: np.ndarray
    Mu: np.ndarray
    Sigma: np.ndarray

    def __post_init__(self) -> None:
        self.Priors = np.asarray(self.Priors, dtype=float).reshape(-1)
        self.Mu = np.asarray(self.Mu, dtype=float)
        self.Sigma = np.asarray(self.Sigma, dtype=float)

    @property
    def K(self) -> int:
        """Number of mixture components."""
        return self.Priors.shape[0]

    @property
    def M(self) -> int:
        """State-space dimension."""
        return self.Mu.shape[0]

    def posterior(self, x: np.ndarray, mode: str = "norm") -> np.ndarray:
        """Posterior mixing weights ``h_k(x)``; see :func:`posterior_probs_gmm`."""
        return posterior_probs_gmm(x, self, mode)

    def hard_cluster(self, x: np.ndarray) -> np.ndarray:
        """Hard cluster labels (0-based) for the columns of ``x``."""
        return my_gmm_cluster(x, self.Priors, self.Mu, self.Sigma)

    def copy(self) -> "GmmModel":
        """Deep copy of the mixture."""
        return GmmModel(self.Priors.copy(), self.Mu.copy(), self.Sigma.copy())


def posterior_probs_gmm(x: np.ndarray, gmm: GmmModel, mode: str = "norm") -> np.ndarray:
    """Posterior probabilities ``p(k | x)``, port of ``posterior_probs_gmm.m``.

    Parameters
    ----------
    x : (M, N) array
    gmm : GmmModel
    mode : {"norm", "un-norm"}
        ``"norm"`` normalizes each column to sum to 1.

    Returns
    -------
    (K, N) array of mixing weights.
    """
    x = np.asarray(x, dtype=float)
    K = gmm.K
    N = x.shape[1]

    px_k = np.empty((K, N))
    for k in range(K):
        px_k[k, :] = gaussian_pdf(x, gmm.Mu[:, k], gmm.Sigma[:, :, k]) + _EPS

    alpha_px_k = gmm.Priors[:, None] * px_k
    if mode == "norm":
        return alpha_px_k / np.sum(alpha_px_k, axis=0, keepdims=True)
    if mode == "un-norm":
        return alpha_px_k
    raise ValueError(f"Unknown posterior mode {mode!r}")


def my_gmm_cluster(
    x: np.ndarray, priors: np.ndarray, mu: np.ndarray, sigma: np.ndarray
) -> np.ndarray:
    """Hard GMM clustering, port of ``my_gmm_cluster.m`` (``type='hard'``).

    Returns 0-based labels of shape ``(N,)``.
    """
    x = np.asarray(x, dtype=float)
    priors = np.asarray(priors, dtype=float).reshape(-1)
    K = mu.shape[1]
    N = x.shape[1]

    px_k = np.empty((K, N))
    for k in range(K):
        px_k[k, :] = gaussian_pdf(x, mu[:, k], sigma[:, :, k])

    pk_x = priors[:, None] * px_k
    pk_x = pk_x / (np.sum(pk_x, axis=0, keepdims=True) + _EPS)
    return np.argmax(pk_x, axis=0)


def my_pca(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Principal-component analysis, port of ``my_pca.m``.

    Parameters
    ----------
    points : (M, n) array of column data points.

    Returns
    -------
    V : (M, M) eigenvectors (columns), ordered by descending eigenvalue.
    L : (M, M) diagonal matrix of eigenvalues (descending).
    mu : (M,) mean.
    """
    points = np.asarray(points, dtype=float)
    n = points.shape[1]
    mu = points.mean(axis=1)
    centered = points - mu[:, None]
    denom = (n - 1) if n > 1 else n
    cov = (centered @ centered.T) / denom

    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    return eigvecs, np.diag(eigvals), mu


def adjust_covariances(
    priors: np.ndarray,
    sigma: np.ndarray,
    tot_scale_fact: float,
    rel_scale_fact: float,
) -> np.ndarray:
    """Dilate thin covariance matrices, exact port of ``adjust_Covariances.m``.

    Eigen-decomposes each ``Sigma_k`` (eigenvalues ascending), optionally scales
    all eigenvalues of "heavy" components by ``tot_scale_fact``, then for thin
    components bumps the smaller eigenvalue(s) so the eigenvalue ratio reaches
    ``rel_scale_fact``. Yields smoother global streamlines.
    """
    priors = np.asarray(priors, dtype=float).reshape(-1)
    sigma = np.asarray(sigma, dtype=float).copy()
    est_K = sigma.shape[2]
    dim = sigma.shape[0]
    baseline_prior = 0.5 / len(priors)

    Vs = np.zeros((dim, dim, est_K))
    Ls = np.zeros((dim, dim, est_K))
    p1_eig = np.zeros(est_K)
    p2_eig = np.zeros(est_K)
    p3_eig = np.zeros(est_K)

    for k in range(est_K):
        # np.linalg.eigh returns ascending eigenvalues, matching the MATLAB sort.
        eigvals, eigvecs = np.linalg.eigh(sigma[:, :, k])
        if priors[k] > baseline_prior:
            eigvals = tot_scale_fact * eigvals
        Vs[:, :, k] = eigvecs
        Ls[:, :, k] = np.diag(eigvals)
        p1_eig[k] = eigvals[0]
        p2_eig[k] = eigvals[1]
        if dim == 3:
            p3_eig[k] = eigvals[2]
        sigma[:, :, k] = eigvecs @ np.diag(eigvals) @ eigvecs.T

    if dim == 2:
        cov_ratios = p1_eig / p2_eig
        for k in range(est_K):
            if cov_ratios[k] < rel_scale_fact:
                lambda_1 = p1_eig[k] + p2_eig[k] * (rel_scale_fact - cov_ratios[k])
                new_eig = np.diag([lambda_1, p2_eig[k]])
                sigma[:, :, k] = Vs[:, :, k] @ new_eig @ Vs[:, :, k].T
    elif dim == 3:
        cov_ratios = p2_eig / p3_eig
        for k in range(est_K):
            if cov_ratios[k] < rel_scale_fact:
                bump = (rel_scale_fact - cov_ratios[k])
                lambda_1 = p1_eig[k] + p3_eig[k] * bump
                lambda_2 = p2_eig[k] + p3_eig[k] * bump
                new_eig = np.diag([lambda_1, lambda_2, p3_eig[k]])
                sigma[:, :, k] = Vs[:, :, k] @ new_eig @ Vs[:, :, k].T

    return sigma


def reorder_and_anchor_gmm(gmm: GmmModel, att: np.ndarray) -> GmmModel:
    """Reorder components by closeness to the attractor and anchor component 0.

    Port of ``demo_learn_lpvDS.m`` lines 129-138: the GMM components are sorted
    by ascending ``||Mu - att||`` so that learning linearizes the DS at the
    attractor; the closest component is then forced isotropic and centred on the
    attractor.
    """
    att = np.asarray(att, dtype=float).reshape(-1, 1)
    M = gmm.M

    dist = np.linalg.norm(gmm.Mu - att, axis=0)
    idx = np.argsort(dist)

    priors = gmm.Priors[idx].copy()
    mu = gmm.Mu[:, idx].copy()
    sigma = gmm.Sigma[:, :, idx].copy()

    sigma[:, :, 0] = isotropic_cov(sigma[:, :, 0], M)
    mu[:, 0] = att.reshape(-1)

    return GmmModel(priors, mu, sigma)
