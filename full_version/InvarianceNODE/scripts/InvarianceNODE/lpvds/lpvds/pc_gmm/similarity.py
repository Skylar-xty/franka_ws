"""Position-velocity similarity matrix for PC-GMM.

Ports ``phys-gmm/utils/computePairwiseDistances.m`` and the similarity-matrix
block of ``fit_gmm.m`` (the physically-consistent prior).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist, pdist


def compute_pairwise_distances(X: np.ndarray) -> tuple[float, float]:
    """Pairwise-distance statistics, port of ``computePairwiseDistances.m``.

    Parameters
    ----------
    X : (N, M) array
        Data points as rows.

    Returns
    -------
    mode_hist_D : float
        Left edge of the most-populated histogram bin of pairwise distances.
    mean_D : float
        Mean pairwise distance.
    """
    max_samples = 10000
    X_train = X if X.shape[0] < max_samples else X[:max_samples]
    D = pdist(X_train, metric="euclidean")
    mean_D = float(np.mean(D))
    counts, edges = np.histogram(D, bins="auto")
    mode_hist_D = float(edges[int(np.argmax(counts))])
    return mode_hist_D, mean_D


def compute_similarity_matrix(
    Xi_ref: np.ndarray,
    Xi_dot_ref: np.ndarray,
    l_sensitivity: float = 2.0,
    estimate_l: bool = True,
    length_scale: float | None = None,
) -> tuple[np.ndarray, float]:
    """Physically-consistent similarity matrix ``S``.

    ``S[i, j] = exp(-l * ||xi_i - xi_j||) * (1 + cos(angle(xi_dot_i, xi_dot_j)))``

    combining a Euclidean position kernel with a velocity-direction term.

    Parameters
    ----------
    Xi_ref : (M, N) array
        Positions.
    Xi_dot_ref : (M, N) array
        Velocities.
    l_sensitivity : float
        Length-scale sensitivity.
    estimate_l : bool
        Estimate ``l`` from the data; otherwise use ``length_scale``.
    length_scale : float, optional
        Explicit length-scale.

    Returns
    -------
    S : (N, N) array
    l : float
        Position-kernel length-scale.
    """
    Xi_ref = np.asarray(Xi_ref, dtype=float)
    Xi_dot_ref = np.asarray(Xi_dot_ref, dtype=float)

    if estimate_l:
        mode_hist_D, mean_D = compute_pairwise_distances(Xi_ref.T)
        if mode_hist_D == 0:
            mode_hist_D = mean_D
        sigma = np.sqrt(mode_hist_D / l_sensitivity)
        l = 1.0 / (2.0 * sigma ** 2)
    else:
        if length_scale is None:
            raise ValueError("length_scale must be given when estimate_l is False")
        l = float(length_scale)

    # Position kernel.
    dist = cdist(Xi_ref.T, Xi_ref.T, metric="euclidean")
    p = np.exp(-l * dist)

    # Velocity-direction term: shifted cosine similarity.
    norms = np.linalg.norm(Xi_dot_ref, axis=0)
    safe = norms.copy()
    safe[safe == 0] = 1.0
    V_unit = Xi_dot_ref / safe
    cos_angle = V_unit.T @ V_unit
    zero = norms == 0
    if np.any(zero):
        cos_angle[zero, :] = 0.0
        cos_angle[:, zero] = 0.0
    s = 1.0 + cos_angle

    return p * s, float(l)
