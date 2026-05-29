"""GMM fitting dispatch, port of ``phys-gmm/fit_gmm.m``.

Supports two of the original estimation algorithms:

* ``type = 0`` -- Physically-Consistent GMM (PC-GMM): an SPCM / dd-CRP collapsed
  Gibbs sampler (see :mod:`lpvds.pc_gmm`).
* ``type = 1`` -- standard GMM-EM with BIC model selection.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.mixture import GaussianMixture

from .gmm import GmmModel, adjust_covariances, my_gmm_cluster, my_pca


def _default_options(est_options: dict[str, Any] | None) -> dict[str, Any]:
    """Fill in the defaults from ``fit_gmm.m``."""
    opts: dict[str, Any] = {
        "type": 0,
        "maxK": 10,
        "fixed_K": None,
        "samplerIter": None,
        "do_plots": False,
        "sub_sample": 1,
        "estimate_l": 1,
        "l_sensitivity": 2,
        "length_scale": None,
    }
    if est_options:
        opts.update(est_options)
    return opts


def _fit_gmm_em_bic(
    Xi_ref: np.ndarray, max_K: int, fixed_K: int | None, seed: int
) -> GmmModel:
    """``type = 1``: GMM-EM with BIC model selection over ``K = 1 .. max_K``."""
    X = Xi_ref.T  # sklearn expects (n_samples, n_features)

    if fixed_K:
        best_K = int(fixed_K)
    else:
        best_K, best_bic = 1, np.inf
        for K in range(1, max_K + 1):
            gm = GaussianMixture(
                n_components=K,
                covariance_type="full",
                reg_covar=1e-6,
                n_init=10,
                random_state=seed,
            ).fit(X)
            bic = gm.bic(X)
            if bic < best_bic:
                best_bic, best_K = bic, K

    gm = GaussianMixture(
        n_components=best_K,
        covariance_type="full",
        reg_covar=1e-6,
        n_init=10,
        random_state=seed,
    ).fit(X)

    priors = gm.weights_.copy()
    mu = gm.means_.T.copy()                              # (M, K)
    sigma = np.transpose(gm.covariances_, (1, 2, 0)).copy()  # (M, M, K)
    return GmmModel(priors, mu, sigma)


def _drop_singletons(Xi_ref: np.ndarray, gmm: GmmModel) -> GmmModel:
    """Remove clusters with fewer than 2 assigned points and re-estimate priors.

    Port of the singleton-removal block in ``fit_gmm.m``.
    """
    labels = my_gmm_cluster(Xi_ref, gmm.Priors, gmm.Mu, gmm.Sigma)
    N = Xi_ref.shape[1]
    counts = np.array([np.sum(labels == k) for k in range(gmm.K)])
    if np.all(counts >= 2):
        return gmm

    keep = np.where(counts >= 2)[0]
    mu = gmm.Mu[:, keep]
    sigma = gmm.Sigma[:, :, keep]
    # Re-cluster on the kept components and recompute the priors.
    labels = my_gmm_cluster(Xi_ref, np.ones(len(keep)), mu, sigma)
    priors = np.array([np.sum(labels == k) for k in range(len(keep))], dtype=float) / N
    return GmmModel(priors, mu, sigma)


def fit_gmm(
    Xi_ref: np.ndarray,
    Xi_dot_ref: np.ndarray,
    est_options: dict[str, Any] | None = None,
    seed: int = 0,
) -> GmmModel:
    """Fit a GMM to trajectory data, port of ``fit_gmm.m``.

    Parameters
    ----------
    Xi_ref : (M, N) array
        Reference positions.
    Xi_dot_ref : (M, N) array
        Reference velocities (used by the PC-GMM similarity prior).
    est_options : dict, optional
        Estimation options; see :func:`_default_options` for keys/defaults.
    seed : int
        RNG seed for the stochastic estimators.

    Returns
    -------
    GmmModel
    """
    opts = _default_options(est_options)
    Xi_ref = np.asarray(Xi_ref, dtype=float)
    Xi_dot_ref = np.asarray(Xi_dot_ref, dtype=float)

    sub_sample = int(opts["sub_sample"] or 1)
    if sub_sample > 1:
        Xi_ref = Xi_ref[:, ::sub_sample]
        Xi_dot_ref = Xi_dot_ref[:, ::sub_sample]

    est_type = int(opts["type"])
    M = Xi_ref.shape[0]

    if est_type == 1:
        return _fit_gmm_em_bic(Xi_ref, int(opts["maxK"]), opts["fixed_K"], seed)

    if est_type == 0:
        # Lazy import: pc_gmm is heavy and only needed for PC-GMM.
        from .pc_gmm import fit_pc_gmm

        sampler_iter = opts["samplerIter"] or 20
        gmm = fit_pc_gmm(
            Xi_ref,
            Xi_dot_ref,
            sampler_iter=int(sampler_iter),
            l_sensitivity=float(opts["l_sensitivity"]),
            estimate_l=bool(opts["estimate_l"]),
            length_scale=opts["length_scale"],
            seed=seed,
        )
        gmm = _drop_singletons(Xi_ref, gmm)

        # For >2D data, re-estimate each cluster via PCA and dilate covariances.
        if M > 2:
            labels = my_gmm_cluster(Xi_ref, gmm.Priors, gmm.Mu, gmm.Sigma)
            mu = gmm.Mu.copy()
            sigma = gmm.Sigma.copy()
            for k in range(gmm.K):
                pts = Xi_ref[:, labels == k]
                if pts.shape[1] > 0:
                    V, L, mu_k = my_pca(pts)
                    mu[:, k] = mu_k
                    sigma[:, :, k] = V @ L @ V.T
            sigma = adjust_covariances(gmm.Priors, sigma, 1.0, 0.15)
            gmm = GmmModel(gmm.Priors, mu, sigma)
        return gmm

    raise NotImplementedError(
        f"GMM estimation type {est_type} is not supported (use 0=PC-GMM or 1=EM+BIC)."
    )
