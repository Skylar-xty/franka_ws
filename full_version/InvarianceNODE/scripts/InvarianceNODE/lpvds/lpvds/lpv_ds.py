"""LPV-DS forward evaluation, simulation and the end-to-end learning pipeline.

Ports ``ds-opt/lpv-opt/lpv_ds.m`` and the learning flow of ``demo_learn_lpvDS.m``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .data_loader import ProcessedData
from .fit_gmm import fit_gmm
from .gmm import GmmModel, adjust_covariances, reorder_and_anchor_gmm
from .lyapunov import identity_lyapunov, learn_wsaqf
from .optimize import optimize_lpv_ds


def lpv_ds(x: np.ndarray, gmm: GmmModel, A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Evaluate the LPV-DS velocity field, port of ``lpv_ds.m``.

    Computes ``xi_dot = sum_k h_k(xi) * (A_k xi + b_k)``.

    Parameters
    ----------
    x : (M, N) array
        Query states (one per column).
    gmm : GmmModel
    A : (M, M, K) array
    b : (M, K) array

    Returns
    -------
    (M, N) array of velocities.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    beta = gmm.posterior(x, "norm")                   # (K, N)
    # A_k @ x for all k:  (m,n,k) x (n,N) -> (m,k,N)
    Ax = np.einsum("mnk,nN->mkN", A, x)
    f_all = Ax + b[:, :, None]                        # (M, K, N)
    return np.einsum("kN,mkN->mN", beta, f_all)       # (M, N)


@dataclass
class LpvDs:
    """A learned LPV dynamical system.

    Attributes
    ----------
    gmm : GmmModel
        The mixture providing the position-dependent mixing weights.
    A : (M, M, K) array
    b : (M, K) array
    att : (M, 1) array
        Attractor (in the world / demonstration frame).
    P : (M, M) array
        Lyapunov matrix.
    ctr_type : int
        Constraint type used during optimization (0 or 2).
    dt : float
        Default integration step for :meth:`simulate`.
    """

    gmm: GmmModel
    A: np.ndarray
    b: np.ndarray
    att: np.ndarray
    P: np.ndarray
    ctr_type: int
    dt: float

    @property
    def M(self) -> int:
        """State-space dimension."""
        return self.A.shape[0]

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Velocity field at ``x`` (world frame). ``x`` is ``(M,)`` or ``(M, N)``."""
        x = np.asarray(x, dtype=float)
        squeeze = x.ndim == 1
        out = lpv_ds(x, self.gmm, self.A, self.b)
        return out[:, 0] if squeeze else out

    def simulate(
        self,
        x0: np.ndarray,
        dt: float | None = None,
        max_steps: int = 10000,
        tol: float = 1e-3,
    ) -> np.ndarray:
        """Forward-Euler rollout from ``x0`` until convergence to the attractor.

        Returns an ``(M, n_steps)`` trajectory.
        """
        dt = self.dt if dt is None else dt
        att = self.att.reshape(-1)
        x = np.asarray(x0, dtype=float).reshape(-1)
        traj = [x.copy()]
        for _ in range(max_steps):
            if np.linalg.norm(x - att) < tol:
                break
            x = x + dt * self.predict(x)
            traj.append(x.copy())
        return np.column_stack(traj)

    def simulate_all(self, x0_all: np.ndarray, **kwargs: Any) -> list[np.ndarray]:
        """Simulate from every column of ``x0_all`` (shape ``(M, n_traj)``)."""
        x0_all = np.asarray(x0_all, dtype=float)
        return [self.simulate(x0_all[:, i], **kwargs) for i in range(x0_all.shape[1])]


def fit_lpvds(
    processed: ProcessedData,
    ctr_type: int = 2,
    est_type: int = 0,
    max_K: int = 10,
    fixed_K: int | None = None,
    samplerIter: int = 50,
    adjust_cov: bool = True,
    symm_constr: bool = False,
    init_cvx: bool = True,
    seed: int = 0,
    verbose: bool = False,
) -> LpvDs:
    """Learn an LPV-DS from processed demonstration data.

    Port of the GMM-fitting + DS-estimation flow of ``demo_learn_lpvDS.m``.

    Parameters
    ----------
    processed : ProcessedData
        Output of :func:`lpvds.data_loader.load_dataset`.
    ctr_type : {0, 2}
        Stability constraint type (0 = convex QLF, 2 = P-QLF).
    est_type : {0, 1}
        GMM estimator (0 = PC-GMM, 1 = GMM-EM + BIC).
    max_K : int
        Maximum number of Gaussians (``est_type = 1``).
    fixed_K : int, optional
        Pin the number of Gaussians (``est_type = 1``).
    samplerIter : int
        PC-GMM Gibbs-sampler iterations (``est_type = 0``).
    adjust_cov : bool
        Dilate thin covariances for smoother streamlines.
    symm_constr : bool
        Force every ``A_k`` symmetric.
    init_cvx : bool
        Kept for API parity with the MATLAB toolbox.
    seed : int
        RNG seed.
    verbose : bool
        Solver verbosity.

    Returns
    -------
    LpvDs
    """
    Data = processed.Data
    Data_sh = processed.Data_sh
    att = processed.att
    M = processed.M
    Xi_ref = Data[:M, :]
    Xi_dot_ref = Data[M:, :]

    # GMM sub-sampling rule from demo_learn_lpvDS.m.
    nb_data = Data.shape[1]
    sub_sample = 1
    if nb_data > 500:
        sub_sample = 2
    if nb_data > 1000:
        sub_sample = 3

    est_options = {
        "type": est_type,
        "maxK": max_K,
        "fixed_K": fixed_K,
        "samplerIter": samplerIter,
        "sub_sample": sub_sample,
        "estimate_l": 1,
        "l_sensitivity": 2,
        "do_plots": False,
    }
    gmm = fit_gmm(Xi_ref, Xi_dot_ref, est_options, seed=seed)
    # The PC-GMM sampler statistics, if any, are preserved across the
    # re-ordering / covariance-dilation steps below for optional plotting.
    sampler_stats = getattr(gmm, "sampler_stats", None)

    # Re-order components by closeness to the attractor and anchor component 0.
    gmm = reorder_and_anchor_gmm(gmm, att)

    # Dilate thin covariances (recommended for smoother global dynamics).
    if adjust_cov:
        tot, rel = (1.0, 0.25) if M == 2 else (1.0, 0.75)
        gmm = GmmModel(
            gmm.Priors,
            gmm.Mu,
            adjust_covariances(gmm.Priors, gmm.Sigma, tot, rel),
        )
    if sampler_stats is not None:
        gmm.sampler_stats = sampler_stats

    # Lyapunov matrix.
    if ctr_type == 2:
        P = learn_wsaqf(Data_sh)
    else:
        P = identity_lyapunov(M)

    A, b, P = optimize_lpv_ds(
        Data,
        att,
        ctr_type,
        gmm,
        P=P,
        init_cvx=init_cvx,
        symm_constr=symm_constr,
        verbose=verbose,
    )

    return LpvDs(gmm=gmm, A=A, b=b, att=att, P=P, ctr_type=ctr_type, dt=processed.dt)
