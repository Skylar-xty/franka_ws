"""Joint Gaussian Mixture Model on the augmented SE(3) state.

Implements Eq. (22) of Sun et al. (IROS 2024 SE(3) LPV-DS): the GMM is fit
on the augmented R^6 state

    z_i = [p_i, psi_i]      with   psi_i = map(q_att, log_{q_att}(q_i))

Each cluster k stores:
    - Mu_p[k] in R^3   (position mean)
    - Mu_q[k] (Rotation)   (orientation Riemannian mean)
    - Sigma[k] in R^{6x6}  (joint covariance, jointly across position and orientation tangents)
    - Prior[k]

Dual cover: a twin cluster (K + k) with mirrored orientation mean -Mu_q[k]
and the same position mean / covariance, so that the 2-to-1 SU(2)->SO(3)
ambiguity is handled exactly the way ``gmm_class`` does it for the SO(3)
half.

The joint mixing function gamma_k(p, q) (Eq. 23) is the (2K, M) posterior
returned by :py:meth:`gmm_se3_class.logProb`.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.stats import multivariate_normal
from sklearn.mixture import BayesianGaussianMixture

from .util import quat_tools


def _ridge_cov(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Add a tiny ridge to ensure SPD (avoids singular Gaussians)."""
    d = cov.shape[0]
    return cov + eps * np.eye(d)


class gmm_se3_class:
    """Joint GMM on R^6 augmented SE(3) state with dual cover."""

    def __init__(self, p_in, q_in, p_att, q_att, K_init):
        """
        Parameters
        ----------
        p_in : (N, 3) array_like
            Position samples.
        q_in : list of N scipy ``Rotation``
            Orientation samples.
        p_att : (3,) array_like
            Position attractor.
        q_att : ``Rotation``
            Orientation attractor.
        K_init : int
            Initial number of GMM components (before dual cover).
        """
        self.p_in = np.asarray(p_in, dtype=float)         # (N, 3)
        self.q_in = list(q_in)                             # list of N Rotations
        self.p_att = np.asarray(p_att, dtype=float).reshape(-1)  # (3,)
        self.q_att = q_att
        self.K_init = K_init
        self.M = len(self.q_in)
        self.D = 6

        # Augmented samples for the initial BayesianGaussianMixture fit.
        # Orientation half: ψ = map(q_att, log_{q_att}(q))  in R^3.
        log_arr = quat_tools.riem_log(q_att, self.q_in)    # (N, 4)
        psi_arr = quat_tools.map(q_att, log_arr)            # (N, 3)
        self.z_data = np.concatenate([self.p_in, psi_arr], axis=1)  # (N, 6)

    # ------------------------------------------------------------------
    # fit + extract
    # ------------------------------------------------------------------
    def fit(self):
        """Run BayesianGaussianMixture in R^6, then extract per-cluster joint
        statistics and set up dual cover.  Returns first-cover gamma (K, M).
        """
        bgm = BayesianGaussianMixture(
            n_components=self.K_init, n_init=3, random_state=2,
        ).fit(self.z_data)
        assignment_arr = bgm.predict(self.z_data)

        unique_elements, counts = np.unique(assignment_arr, return_counts=True)
        for element, count in zip(unique_elements, counts):
            print(f"Current SE(3) element {element}  has number {count}")

        self._rearrange_array(assignment_arr)
        self._extract_gaussians()

        full_gamma = self.logProb(self.p_in, self.q_in)    # (2K, M)
        return full_gamma[: self.K, :]                     # first half (K, M)

    def _rearrange_array(self, assignment_arr):
        """Drop empty clusters and renumber 0..K-1 (mirrors gmm_class)."""
        rearrange_list = []
        for idx, entry in enumerate(assignment_arr):
            if not rearrange_list:
                rearrange_list.append(entry)
            if entry not in rearrange_list:
                rearrange_list.append(entry)
                assignment_arr[idx] = len(rearrange_list) - 1
            else:
                assignment_arr[idx] = rearrange_list.index(entry)
        self.K = int(assignment_arr.max() + 1)
        self.assignment_arr = assignment_arr

    def _extract_gaussians(self):
        """Compute per-cluster (Mu_p, Mu_q, Sigma) + dual cover."""
        K = self.K
        Prior = [0.0] * (2 * K)
        Mu_p = [np.zeros(3) for _ in range(2 * K)]
        Mu_q = [R.identity() for _ in range(2 * K)]
        Sigma = [np.zeros((self.D, self.D)) for _ in range(2 * K)]

        gaussian_list = []
        dual_gaussian_list = []

        for k in range(K):
            mask = self.assignment_arr == k
            p_k = self.p_in[mask]
            q_k = [self.q_in[i] for i in range(self.M) if mask[i]]
            n_k = len(q_k)
            if n_k == 0:
                continue

            mu_p_k = p_k.mean(axis=0)
            mu_q_k = quat_tools.quat_mean(q_k)

            # Joint centred sample matrix in R^6 -- position centred at mu_p,
            # orientation tangent taken at mu_q (so its empirical mean is ~0).
            log_k = quat_tools.riem_log(mu_q_k, q_k)        # (n_k, 4)
            psi_k_local = quat_tools.map(mu_q_k, log_k)      # (n_k, 3)
            z_centered = np.concatenate(
                [p_k - mu_p_k, psi_k_local], axis=1
            )                                                # (n_k, 6)

            Sigma_k = z_centered.T @ z_centered / max(n_k - 1, 1)
            Sigma_k = _ridge_cov(Sigma_k)

            Prior[k] = n_k / (2 * self.M)
            Mu_p[k] = mu_p_k
            Mu_q[k] = mu_q_k
            Sigma[k] = Sigma_k

            gaussian_list.append({
                "prior": Prior[k],
                "mu_p": Mu_p[k],
                "mu_q": Mu_q[k],
                "sigma": Sigma[k],
                "rv": multivariate_normal(
                    np.zeros(self.D), Sigma[k], allow_singular=True
                ),
            })

            # Dual cover: mirrored quaternion mean, same Sigma / prior / mu_p.
            mu_q_dual = R.from_quat(-mu_q_k.as_quat())
            Prior[K + k] = Prior[k]
            Mu_p[K + k] = mu_p_k
            Mu_q[K + k] = mu_q_dual
            Sigma[K + k] = Sigma_k

            dual_gaussian_list.append({
                "prior": Prior[K + k],
                "mu_p": Mu_p[K + k],
                "mu_q": Mu_q[K + k],
                "sigma": Sigma[K + k],
                "rv": multivariate_normal(
                    np.zeros(self.D), Sigma[K + k], allow_singular=True
                ),
            })

        self.gaussian_list = gaussian_list
        self.dual_gaussian_list = dual_gaussian_list
        self.Prior = Prior
        self.Mu_p = Mu_p
        self.Mu_q = Mu_q
        self.Sigma = Sigma

    # ------------------------------------------------------------------
    # joint posterior  gamma_k(p, q)   (Eq. 23 of the paper)
    # ------------------------------------------------------------------
    def logProb(self, p_in, q_in):
        """Return joint posterior gamma of shape (2K, M).

        Parameters
        ----------
        p_in : (M, 3) array_like or single (3,) array
        q_in : list of M ``Rotation`` or single ``Rotation``
        """
        # Normalize inputs
        if isinstance(q_in, R):
            q_list = [q_in]
        else:
            q_list = list(q_in)
        M = len(q_list)
        p_arr = np.atleast_2d(np.asarray(p_in, dtype=float))
        if p_arr.shape[0] == 1 and M > 1:
            p_arr = np.tile(p_arr, (M, 1))

        K = self.K
        logProb = np.zeros((2 * K, M))

        for k, g in enumerate(self.gaussian_list):
            log_qk = quat_tools.riem_log(g["mu_q"], q_list)         # (M, 4)
            psi_k = quat_tools.map(g["mu_q"], log_qk)               # (M, 3)
            z = np.concatenate([p_arr - g["mu_p"], psi_k], axis=1)  # (M, 6)
            logProb[k, :] = np.log(g["prior"] + 1e-300) + g["rv"].logpdf(z)

        for k, g in enumerate(self.dual_gaussian_list):
            log_qk = quat_tools.riem_log(g["mu_q"], q_list)
            psi_k = quat_tools.map(g["mu_q"], log_qk)
            z = np.concatenate([p_arr - g["mu_p"], psi_k], axis=1)
            logProb[K + k, :] = np.log(g["prior"] + 1e-300) + g["rv"].logpdf(z)

        maxLog = np.max(logProb, axis=0, keepdims=True)
        expProb = np.exp(logProb - maxLog)
        postProb = expProb / np.sum(expProb, axis=0, keepdims=True)
        return postProb
