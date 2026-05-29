"""Physically-Consistent GMM (PC-GMM).

Python port of the ``phys-gmm`` MATLAB toolbox's ``est_type = 0`` estimator: an
SPCM / distance-dependent Chinese-Restaurant-Process collapsed Gibbs sampler.

The public entry point is :func:`fit_pc_gmm`.
"""

from __future__ import annotations

import numpy as np

from ..gmm import GmmModel
from .ddcrp import run_ddcrp_sampler
from .niw import NiwHyperparams
from .similarity import compute_similarity_matrix

__all__ = ["fit_pc_gmm", "NiwHyperparams"]


def fit_pc_gmm(
    Xi_ref: np.ndarray,
    Xi_dot_ref: np.ndarray,
    sampler_iter: int = 20,
    l_sensitivity: float = 2.0,
    estimate_l: bool = True,
    length_scale: float | None = None,
    alpha: float = 2.0,
    seed: int = 0,
) -> GmmModel:
    """Fit a physically-consistent GMM, port of the ``type = 0`` branch of ``fit_gmm.m``.

    Parameters
    ----------
    Xi_ref : (M, N) array
        Reference positions.
    Xi_dot_ref : (M, N) array
        Reference velocities (drive the position-velocity similarity prior).
    sampler_iter : int
        Number of dd-CRP Gibbs-sampler iterations.
    l_sensitivity : float
        Length-scale sensitivity for the position kernel.
    estimate_l : bool
        Estimate the kernel length-scale from the data.
    length_scale : float, optional
        Explicit length-scale ``l`` (used when ``estimate_l`` is False).
    alpha : float
        dd-CRP concentration parameter.
    seed : int
        RNG seed.

    Returns
    -------
    GmmModel
        The fitted mixture. The dd-CRP sampler statistics are attached as the
        attribute ``sampler_stats`` (a dict) for optional inspection/plotting.
    """
    Xi_ref = np.asarray(Xi_ref, dtype=float)
    Xi_dot_ref = np.asarray(Xi_dot_ref, dtype=float)
    M, N = Xi_ref.shape

    S, _ = compute_similarity_matrix(
        Xi_ref, Xi_dot_ref, l_sensitivity, estimate_l, length_scale
    )

    # Normal-Inverse-Wishart base distribution (fit_gmm.m, type='full' branch).
    cov = np.cov(Xi_ref)
    lam = NiwHyperparams(
        nu_0=float(M),
        Lambda_0=np.diag(np.diag(cov)),
        mu_0=Xi_ref.mean(axis=1).reshape(M, 1),
        kappa_0=1.0,
    )

    options = {"T": int(sampler_iter), "alpha": float(alpha), "lambda": lam}
    rng = np.random.default_rng(seed)
    Psi, stats = run_ddcrp_sampler(Xi_ref, S, options, rng)

    Z_C = Psi["Z_C"]
    _, counts = np.unique(Z_C, return_counts=True)
    priors = counts.astype(float) / N

    gmm = GmmModel(priors, Psi["Theta_Mu"], Psi["Theta_Sigma"])
    gmm.sampler_stats = stats  # noqa: attribute attached for optional plotting
    return gmm
