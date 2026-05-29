"""Full SE(3) LPV-DS coupling position and orientation.

Implements the method from
    Sun, Figueroa et al.,
    "SE(3) Linear Parameter Varying Dynamical Systems for Globally
    Asymptotically Stable End-Effector Control",  IROS 2024
    (arXiv:2403.16366).

Augmented state on R^3 x T_{q_att} S^3 (parameterised in R^6):

    z = [p, psi],    psi = map(q_att, log_{q_att}(q))   in R^3.

Dynamics (Eq. 23 of the paper, dual cover, displacement formulation
matching ``quat_class._step``):

    z_displ_first =  sum_{k<K}  gamma_k(p, q) * A_k @ [p-p_att, psi_at_q_att]
    z_displ_dual  =  sum_{k<K}  gamma_{K+k}(p, q) * A_{K+k} @ [p-p_att, psi_at_-q_att]
    delta_p  = z_displ_first[:3] + z_displ_dual[:3]
    p_dot    = delta_p / dt
    omega    = compute_ang_vel(q, q_pred_first, dt)
             + compute_ang_vel(q, q_pred_dual,  dt)

where ``q_pred_*`` is obtained by inv_map'ing the orientation half of
``z_displ_*`` to a 4D quaternion tangent at q_att (resp. -q_att),
parallel-transporting it to q, then riem_exp'ing.

Stability: each A_k + A_k.T <= 0  =>  V(z) = 0.5 z.T z is monotone non-increasing
under the convex combination, so the *joint* SE(3) DS is globally
asymptotically stable at (p_att, q_att).
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

from .gmm_se3_class import gmm_se3_class
from .quat_class import compute_ang_vel
from .util import quat_tools, optimize_tools


class se3_lpv_class:
    """Joint SE(3) LPV-DS (position + orientation, coupled via joint GMM)."""

    def __init__(self, p_in, q_in, p_out, q_out,
                 p_att, q_att, dt, K_init, eps_stable=0.01):
        """
        Parameters
        ----------
        p_in, p_out : (N, 3) array_like
            Input and output positions ``p_i`` and ``p_{i+1}``.
        q_in, q_out : list of N ``Rotation``
            Input and output orientations ``q_i`` and ``q_{i+1}``.
        p_att : (3,) array_like
            Position attractor.
        q_att : ``Rotation``
            Orientation attractor.
        dt : float
            Time step of the training data (used to convert one-step
            displacements to velocities).
        K_init : int
            Initial number of GMM components (before dual cover).
        eps_stable : float
            Strict-NSD slack used in optimize_se3:  A_k + A_k.T + eps*I <= 0.
            Forces an exponential convergence rate >= eps_stable per training
            step. Set to 0 to recover the classical (allows steady-state
            drift) formulation. Default 0.01.
        """
        self.p_in = np.asarray(p_in, dtype=float)
        self.q_in = list(q_in)
        self.p_out = np.asarray(p_out, dtype=float)
        self.q_out = list(q_out)
        self.p_att = np.asarray(p_att, dtype=float).reshape(-1)
        self.q_att = q_att
        self.dt = float(dt)
        self.K_init = K_init
        self.eps_stable = float(eps_stable)
        self.M = len(self.q_in)

        # Convergence tolerance used by .sim() bookkeeping
        self.tol_p = 1e-2
        self.tol_q = 5e-2

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def _cluster(self):
        gmm = gmm_se3_class(
            self.p_in, self.q_in, self.p_att, self.q_att, self.K_init,
        )
        self.gamma = gmm.fit()         # first-half (K, M)
        self.K = gmm.K
        self.gmm = gmm

    def _optimize(self):
        """Fit 2K LTI matrices in R^{6x6}: K for first cover, K for dual cover.
        Matches the two-call pattern in :py:meth:`quat_class._optimize`.
        """
        # ---- first cover (at q_att) ----
        A_first, ok1 = optimize_tools.optimize_se3(
            self.p_in, self.q_in, self.p_out, self.q_out,
            self.p_att, self.q_att, self.dt, self.gamma,
            eps_stable=self.eps_stable,
        )
        # ---- dual cover (at -q_att) ----
        q_in_dual = [R.from_quat(-q.as_quat()) for q in self.q_in]
        q_out_dual = [R.from_quat(-q.as_quat()) for q in self.q_out]
        q_att_dual = R.from_quat(-self.q_att.as_quat())
        A_dual, ok2 = optimize_tools.optimize_se3(
            self.p_in, q_in_dual, self.p_out, q_out_dual,
            self.p_att, q_att_dual, self.dt, self.gamma,
            eps_stable=self.eps_stable,
        )
        if not (ok1 and ok2):
            print("[se3] WARNING: CVXPY did not fully converge on one cover")
        self.A_se3 = np.concatenate([A_first, A_dual], axis=0)   # (2K, 6, 6)

    def begin(self):
        """Cluster + optimise. Call once before .velocity() / .sim()."""
        self._cluster()
        self._optimize()

    # ------------------------------------------------------------------
    # one cover's contribution (internal helper)
    # ------------------------------------------------------------------
    def _cover_step(self, p, q, p_att, q_att, A_block, gamma_block):
        """Compute (delta_p, q_pred) for a single cover.

        Returns
        -------
        delta_p : (3,) ndarray
            One-step position displacement predicted by this cover.
        q_pred : ``Rotation``
            Predicted next quaternion, used by ``compute_ang_vel`` to get omega.
        """
        # z_diff in this cover's frame
        log_q_4 = quat_tools.riem_log(q_att, q)                  # (1, 4)
        psi = quat_tools.map(q_att, log_q_4).reshape(-1)         # (3,)
        z_diff = np.concatenate([p - p_att, psi])                # (6,)

        # z_displ = sum_k gamma_k A_k z_diff
        z_displ = np.zeros(6)
        for k in range(A_block.shape[0]):
            z_displ += gamma_block[k] * (A_block[k] @ z_diff)
        delta_p = z_displ[:3]
        psi_displ = z_displ[3:]

        # orientation half: psi_displ (3D at q_att) -> 4D tangent at q_att
        v4_at_qatt = quat_tools.inv_map(q_att, psi_displ)        # (4,)
        # parallel-transport to q, then riem_exp from q
        v4_at_q = quat_tools.parallel_transport(
            q_att, q, v4_at_qatt.reshape(1, -1)
        )                                                          # (1, 4)
        q_pred_arr = quat_tools.riem_exp(q, v4_at_q)             # (1, 4)
        q_pred = R.from_quat(q_pred_arr.reshape(4))
        return delta_p, q_pred

    # ------------------------------------------------------------------
    # public single-step query   (interface for online_hjb.SE3DS)
    # ------------------------------------------------------------------
    def velocity(self, p, q):
        """Return ``(p_dot, omega)`` at pose (p, q).

        This is the single function ``online_hjb.SE3DS`` calls in coupled
        mode (when ``pos_ds is ori_ds``).
        """
        p = np.asarray(p, dtype=float).reshape(-1)
        K = self.K

        # joint mixing weights (Eq. 23):  full 2K posterior
        gamma = self.gmm.logProb(p, q).reshape(-1)               # (2K,)

        # first cover  (at q_att)
        dp_1, q_pred_1 = self._cover_step(
            p, q, self.p_att, self.q_att,
            self.A_se3[: K], gamma[: K],
        )
        omega_1 = compute_ang_vel(q, q_pred_1, self.dt)

        # dual cover   (at -q_att)
        q_att_dual = R.from_quat(-self.q_att.as_quat())
        dp_2, q_pred_2 = self._cover_step(
            p, q, self.p_att, q_att_dual,
            self.A_se3[K:], gamma[K:],
        )
        omega_2 = compute_ang_vel(q, q_pred_2, self.dt)

        # combine
        p_dot = (dp_1 + dp_2) / self.dt
        omega = omega_1 + omega_2
        return p_dot, omega

    # ------------------------------------------------------------------
    # forward simulation
    # ------------------------------------------------------------------
    def sim(self, p_init, q_init, step_size, duration):
        """Forward-integrate the coupled SE(3) DS.

        Returns
        -------
        p_traj : list of (3,) ndarrays
        q_traj : list of Rotations
        gamma_traj : (T, 2K) ndarray
        omega_traj : (T, 3) ndarray
        p_dot_traj : (T, 3) ndarray
        """
        p_cur = np.asarray(p_init, dtype=float).reshape(-1).copy()
        q_cur = q_init

        p_traj = [p_cur.copy()]
        q_traj = [q_cur]
        gamma_traj, omega_traj, p_dot_traj = [], [], []

        n_steps = int(duration / step_size)
        for _ in range(n_steps):
            p_dot, omega = self.velocity(p_cur, q_cur)
            gamma = self.gmm.logProb(p_cur, q_cur).reshape(-1)

            p_cur = p_cur + p_dot * step_size
            q_cur = R.from_rotvec(omega * step_size) * q_cur

            p_traj.append(p_cur.copy())
            q_traj.append(q_cur)
            gamma_traj.append(gamma)
            omega_traj.append(omega)
            p_dot_traj.append(p_dot)

        d_p = float(np.linalg.norm(p_cur - self.p_att))
        d_q = float(np.linalg.norm((q_cur * self.q_att.inv()).as_rotvec()))
        if d_p <= self.tol_p and d_q <= self.tol_q:
            print(f"[se3] sim converged: d_p={d_p:.4f}, d_q={d_q:.4f}")
        else:
            print(f"[se3] sim NOT converged: d_p={d_p:.4f}, d_q={d_q:.4f}")

        return (p_traj, q_traj,
                np.array(gamma_traj),
                np.array(omega_traj),
                np.array(p_dot_traj))
