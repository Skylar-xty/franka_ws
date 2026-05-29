"""Normal-Inverse-Wishart conjugate-prior math for PC-GMM.

Ports ``phys-gmm/dd-crp/probs/table_logLik.m`` (``type='full'``),
``dd-crp/sample/{compute_lambdasN,sample_iwishart,sample_TableParams}.m`` and the
``logMvGamma`` helper.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln
from scipy.stats import invwishart

from ..util.linalg import log_det


@dataclass
class NiwHyperparams:
    """Normal-Inverse-Wishart base-distribution hyperparameters.

    Attributes
    ----------
    nu_0 : float
        Inverse-Wishart degrees of freedom.
    Lambda_0 : (M, M) array
        Inverse-Wishart scale matrix.
    mu_0 : (M, 1) array
        Prior mean.
    kappa_0 : float
        Prior mean precision.
    """

    nu_0: float
    Lambda_0: np.ndarray
    mu_0: np.ndarray
    kappa_0: float

    def __post_init__(self) -> None:
        self.Lambda_0 = np.asarray(self.Lambda_0, dtype=float)
        self.mu_0 = np.asarray(self.mu_0, dtype=float).reshape(-1, 1)


def log_mv_gamma(x: float, d: int) -> float:
    """Logarithm of the multivariate gamma function ``Gamma_d(x)``."""
    j = np.arange(1, d + 1)
    return float(d * (d - 1) / 4.0 * np.log(np.pi) + np.sum(gammaln(x + (1.0 - j) / 2.0)))


def table_log_lik(Y: np.ndarray, lam: NiwHyperparams) -> float:
    """Marginal log-likelihood ``log p(Y | lambda)``, port of ``table_logLik.m``.

    Closed-form NIW marginal likelihood (Murphy, "Conjugate Bayesian analysis of
    the Gaussian distribution", Eq. 266). ``Y`` has shape ``(M, N)``.
    """
    Y = np.asarray(Y, dtype=float)
    M, N = Y.shape
    mu_0, kappa_0, nu_0, Lambda_0 = lam.mu_0, lam.kappa_0, lam.nu_0, lam.Lambda_0

    kappa_N = kappa_0 + N
    Ybar = Y.mean(axis=1, keepdims=True)
    Y_Ybar = Y - Ybar
    nu_N = nu_0 + N
    S = Y_Ybar @ Y_Ybar.T
    d = Ybar - mu_0
    Lambda_N = Lambda_0 + S + (kappa_0 * N / kappa_N) * (d @ d.T)

    return (
        log_mv_gamma(0.5 * nu_N, M)
        - log_mv_gamma(0.5 * nu_0, M)
        + (nu_0 / 2.0) * log_det(Lambda_0)
        - (nu_N / 2.0) * log_det(Lambda_N)
        + 0.5 * M * (np.log(kappa_0) - np.log(kappa_N))
        - 2.0 * N * M * np.log(np.pi)
    )


def compute_lambdas_N(
    Y: np.ndarray, Z_C: np.ndarray, lam: NiwHyperparams
) -> dict[str, np.ndarray]:
    """Per-cluster NIW posterior hyperparameters, port of ``compute_lambdasN.m``.

    ``Z_C`` holds 0-based contiguous cluster labels ``0 .. K-1``.

    Returns a dict with ``mu_N`` ``(M, K)``, ``kappa_N`` ``(K,)``, ``nu_N`` ``(K,)``
    and ``Lambda_N`` ``(M, M, K)``.
    """
    Y = np.asarray(Y, dtype=float)
    M = Y.shape[0]
    K = len(np.unique(Z_C))
    mu_0, kappa_0, nu_0, Lambda_0 = lam.mu_0, lam.kappa_0, lam.nu_0, lam.Lambda_0

    mu_N = np.zeros((M, K))
    kappa_N = np.zeros(K)
    nu_N = np.zeros(K)
    Lambda_N = np.zeros((M, M, K))

    for k in range(K):
        Yk = Y[:, Z_C == k]
        N = Yk.shape[1]
        Ybar = Yk.mean(axis=1, keepdims=True)
        Y_Ybar = Yk - Ybar

        mu_N[:, k] = ((kappa_0 * mu_0 + Ybar * N) / (kappa_0 + N)).reshape(-1)
        kappa_N[k] = kappa_0 + N
        nu_N[k] = nu_0 + N
        S = Y_Ybar @ Y_Ybar.T
        d = Ybar - mu_0
        Lambda_N[:, :, k] = Lambda_0 + S + (kappa_0 * N / kappa_N[k]) * (d @ d.T)

    return {"mu_N": mu_N, "kappa_N": kappa_N, "nu_N": nu_N, "Lambda_N": Lambda_N}


def sample_table_params(
    Y: np.ndarray, Z_C: np.ndarray, lam: NiwHyperparams, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Sample per-cluster means and covariances, port of ``sample_TableParams.m``.

    Means are taken as the NIW posterior means; covariances are drawn from the
    Inverse-Wishart posterior.

    Returns ``(Mu (M, K), Sigma (M, M, K))``.
    """
    new_lambdas = compute_lambdas_N(Y, Z_C, lam)
    Mu = new_lambdas["mu_N"]
    M, K = Mu.shape
    Sigma = np.zeros((M, M, K))
    for k in range(K):
        Sigma[:, :, k] = invwishart.rvs(
            df=new_lambdas["nu_N"][k],
            scale=new_lambdas["Lambda_N"][:, :, k],
            random_state=rng,
        )
    return Mu, Sigma
