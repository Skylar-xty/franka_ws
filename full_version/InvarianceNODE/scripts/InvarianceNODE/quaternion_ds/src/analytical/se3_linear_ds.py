"""Linear SE(3) dynamical system with closed-form flow.

State / coordinates
-------------------
We work in the augmented tangent representation at the attractor::

    z = [p - p*,  psi]   in   R^6,
    psi = quat_tools.map(q*, riem_log(q*, q))   in R^3.

This is the same parameterisation used by `gmm_se3_class` and by the
`linear/` 2D filter, generalised to SE(3) = R^3 x S^3.

Dynamics
--------
A linear vector field on R^6::

    z_dot = A z,        A in R^{6x6}, Hurwitz.

For ``A = -alpha I`` this is pure radial decay (the "pure_decay" case in
`linear/online_hjb.py`). For block-diagonal::

    A = [[A_pp  0  ],
         [0    A_qq]]

position and orientation are independent. A fully general Hurwitz A
couples them.

Closed-form flow
----------------
``z(tau) = exp(A tau) z(0)`` via ``scipy.linalg.expm``. The ego trajectory
in (p, q) space is recovered as

    p(tau)  = p* + z(tau)[:3]
    q(tau)  = riem_exp_{q*}( inv_map( z(tau)[3:] ) )            # tangent->S^3

The orientation reconstruction is exact when ``||psi|| <= pi`` (no antipodal
issue) and is the standard linearised representation of SO(3) in the
LPV-DS literature.

Velocity interface
------------------
``Linear_SE3_DS.velocity(p, q) -> (p_dot, omega)`` is provided so the
existing `SE3DS` wrapper in ``src.safety.online_hjb`` can drop this class
in for "coupled" mode -- same duck-typed protocol as `se3_lpv_class`.

Lyapunov bounds
---------------
For Q = I and the unique solution of ``A^T P + P A = -I``::

    c1 = lambda_min(P),  c2 = lambda_max(P)
    alpha = lambda_min(Q) / lambda_max(P) = 1 / c2

so ``V_lyap(z) = z^T P z`` satisfies ``c1 ||z||^2 <= V_lyap <= c2 ||z||^2``
and ``dV/dt <= -alpha V``. This yields the finite-horizon bound::

    T*(z) = (2/alpha) log( sqrt(c2/c1) * ||z|| / eps )

inside which the inner argmin must lie.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
from scipy.spatial.transform import Rotation as R

from src.util import quat_tools


def lyap_PQ(A, Q=None, alpha=None):
    """Solve A^T P + P A = -Q for P; return (P, alpha, c1, c2).

    If ``alpha`` is given we enforce ``V_dot <= -alpha V`` exactly by
    solving (A + alpha/2 I)^T P + P (A + alpha/2 I) = -I and setting
    Q = alpha P. Otherwise Q = I and alpha is derived from the Rayleigh
    bound lambda_min(Q)/lambda_max(P).
    """
    n = A.shape[0]
    if alpha is not None:
        A_shift = A + 0.5 * alpha * np.eye(n)
        P = la.solve_continuous_lyapunov(A_shift.T, -np.eye(n))
        achieved_alpha = float(alpha)
    else:
        Q = np.eye(n) if Q is None else np.asarray(Q, float)
        P = la.solve_continuous_lyapunov(A.T, -Q)
        eigP = np.linalg.eigvalsh(0.5 * (P + P.T))
        eigQ = np.linalg.eigvalsh(0.5 * (Q + Q.T))
        achieved_alpha = float(eigQ.min() / eigP.max())
    eigP = np.linalg.eigvalsh(0.5 * (P + P.T))
    c1 = float(eigP.min())
    c2 = float(eigP.max())
    return P, achieved_alpha, c1, c2


def is_pure_decay(A, tol=1e-10):
    """Detect A = -alpha I (the closed-form-friendly special case)."""
    n = A.shape[0]
    if A.shape != (n, n):
        return False
    diag = float(A[0, 0])
    if diag >= 0:
        return False
    return np.allclose(A, diag * np.eye(n), atol=tol)


class Linear_SE3_DS:
    """Linear SE(3) DS with closed-form flow and HJB-friendly accessors.

    Two ways to construct:

        1. Hand-set A (e.g. ``A = -alpha * np.eye(6)`` for pure radial decay).

        2. ``Linear_SE3_DS.from_lpv_local(se3_obj, p_anchor, q_anchor)``
           - One-shot **local linearisation** of a trained se3_lpv_class at
             the anchor pose. The mixing weights gamma_k(p_anchor, q_anchor)
             are frozen and the effective velocity-rate matrix

                  A_eff = (1/dt) * sum_{k<K} gamma_k * A_se3[k]

             is returned. This is what the analytical HJB filter does at
             every outer step: the inner V/grad/tau* computation uses
             ``A_eff`` (closed form via matrix exponential), while the
             outer integration still uses the full non-linear LPV-DS.
    """

    @classmethod
    def from_lpv_local(cls, se3_obj, p_anchor, q_anchor,
                       include_dual: bool = False) -> "Linear_SE3_DS":
        """Local linearisation of a trained ``se3_lpv_class`` at ``(p, q)``.

        Parameters
        ----------
        se3_obj : se3_lpv_class
            Must have already had ``.begin()`` called.
        p_anchor, q_anchor : current pose at which to linearise.
        include_dual : if True, also includes the dual-cover contribution
            (relevant when q crosses the equator). Default False: for
            canonical q the dual gamma is ~0 anyway and dropping it keeps
            the linearisation in a single tangent basis at ``q_att``.
        """
        gamma_full = se3_obj.gmm.logProb(p_anchor, q_anchor).reshape(-1)  # (2K,)
        K = se3_obj.K
        # First cover contribution -- displacement per training step
        A_displ = np.zeros((6, 6))
        for k in range(K):
            A_displ += gamma_full[k] * se3_obj.A_se3[k]
        if include_dual:
            # Project dual A_se3[K+k] into the first-cover basis is not exact;
            # we conservatively just add it. For canonical q this is ~0.
            for k in range(K):
                A_displ += gamma_full[K + k] * se3_obj.A_se3[K + k]
        # Convert displacement-per-step -> velocity-per-second
        A_eff = A_displ / se3_obj.dt
        return cls(A_eff, se3_obj.p_att, se3_obj.q_att)

    def __init__(self, A: np.ndarray, p_att: np.ndarray, q_att: R):
        A = np.asarray(A, dtype=float)
        assert A.shape == (6, 6), "A must be 6x6 (R^3 + T_{q*}S^3)"
        eig = np.linalg.eigvals(A)
        if not np.all(eig.real < 0):
            raise ValueError(
                f"A must be Hurwitz; got eigenvalues {eig}"
            )
        self.A = A
        self.p_att = np.asarray(p_att, dtype=float).reshape(-1)
        self.q_att = q_att

        P, alpha, c1, c2 = lyap_PQ(A)
        self.P = P
        self.alpha = alpha
        self.c1 = c1
        self.c2 = c2
        self.pure_decay = is_pure_decay(A)
        self._dt_dummy = 0.01  # only needed by SE3DS's decoupled fallback

    # ------------------------------------------------------------------
    # SE3DS compatibility:  ``coupled`` detection looks for these.
    # ------------------------------------------------------------------
    @property
    def dt(self) -> float:
        return self._dt_dummy

    # ------------------------------------------------------------------
    # Augmented state / inverse
    # ------------------------------------------------------------------
    def aug_state(self, p, q) -> np.ndarray:
        """(p, q) -> z = [p - p*, psi(q)]  in R^6."""
        p = np.asarray(p, dtype=float).reshape(-1)
        log_q = quat_tools.riem_log(self.q_att, q)                 # (1, 4)
        psi = quat_tools.map(self.q_att, log_q).reshape(-1)         # (3,)
        return np.concatenate([p - self.p_att, psi])

    def from_aug(self, z) -> tuple[np.ndarray, R]:
        """Inverse of :py:meth:`aug_state`. Reconstructs (p, q) from z."""
        p = self.p_att + z[:3]
        psi = np.asarray(z[3:], dtype=float).reshape(-1)
        # inv_map -> 4D tangent at q_att, then riem_exp -> S^3
        v4 = quat_tools.inv_map(self.q_att, psi).reshape(1, -1)     # (1, 4)
        q_arr = quat_tools.riem_exp(self.q_att, v4)                  # (1, 4)
        return p, R.from_quat(q_arr.reshape(4))

    # ------------------------------------------------------------------
    # Closed-form flow
    # ------------------------------------------------------------------
    def flow(self, p, q, tau: float) -> tuple[np.ndarray, R]:
        """phi_tau(p, q) via z(tau) = exp(A tau) z(0)."""
        z0 = self.aug_state(p, q)
        z_tau = la.expm(self.A * float(tau)) @ z0
        return self.from_aug(z_tau)

    def flow_aug(self, z, tau: float) -> np.ndarray:
        """phi_tau in augmented coordinates (cheaper if you already have z)."""
        return la.expm(self.A * float(tau)) @ z

    def flow_jacobian(self, tau: float) -> np.ndarray:
        """d z(tau) / d z(0) = exp(A tau)  in R^{6x6}."""
        return la.expm(self.A * float(tau))

    # ------------------------------------------------------------------
    # Velocity field (interface for src.safety.online_hjb.SE3DS coupled mode)
    # ------------------------------------------------------------------
    def velocity(self, p, q) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(p_dot, omega)`` at pose ``(p, q)``.

        z_dot = A z   gives p_dot directly and psi_dot in the q*-tangent;
        psi_dot is then mapped back to world-frame angular velocity via
        the same inv_map + parallel_transport route used by
        ``se3_lpv_class.velocity``.
        """
        p_arr = np.asarray(p, dtype=float).reshape(-1)
        z = self.aug_state(p_arr, q)
        z_dot = self.A @ z

        p_dot = z_dot[:3]
        psi_dot = z_dot[3:]

        # psi_dot (3D, in q* null-space basis) -> 4D tangent at q* -> at q
        v4_at_qatt = quat_tools.inv_map(self.q_att, psi_dot)         # (4,)
        v4_at_q = quat_tools.parallel_transport(
            self.q_att, q, v4_at_qatt.reshape(1, -1)
        )                                                              # (1, 4)
        # dq/dt at q -> omega via   omega_hat = 2 * dq/dt o q^{-1}
        omega = _dq_to_omega(v4_at_q.reshape(-1), q)
        return p_dot, omega

    # ------------------------------------------------------------------
    # Lyapunov-based finite horizon
    # ------------------------------------------------------------------
    def time_to_eq(self, p, q, eps: float = 1e-3) -> float:
        """T*(z) = (2/alpha) log( sqrt(c2/c1) ||z|| / eps ).

        Past T*(z), ``z(tau)`` is guaranteed to lie inside the eps-ball
        around the attractor, so any argmin of ``h(phi_tau(p, q))`` over
        non-negative tau must lie in [0, T*(z)].
        """
        z = self.aug_state(p, q)
        r0 = float(np.linalg.norm(z))
        if r0 <= eps:
            return 0.0
        return float((2.0 / self.alpha) *
                     np.log(np.sqrt(self.c2 / self.c1) * r0 / eps))


# =============================================================================
# Quaternion-rate -> world angular-velocity conversion
# (Hamilton product, scipy xyzw layout)
# =============================================================================

def _dq_to_omega(dq: np.ndarray, q: R) -> np.ndarray:
    """omega = 2 * dq o q^{-1}   (vector part).

    For unit q with q_dot = (1/2) omega_hat o q, the world-frame angular
    velocity is omega_hat = 2 * q_dot o q^{-1}.
    """
    qx, qy, qz, qw = q.as_quat()
    inv = np.array([-qx, -qy, -qz, qw])      # q^{-1} for unit q
    dq = np.asarray(dq, dtype=float).reshape(-1)
    omega_q = 2.0 * _quat_mul_xyzw(dq, inv)
    return omega_q[:3]


def _quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by + ay * bw + az * bx - ax * bz,
        aw * bz + az * bw + ax * by - ay * bx,
        aw * bw - ax * bx - ay * by - az * bz,
    ])
