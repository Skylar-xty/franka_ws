"""Online HJB safety filter on SE(3) for the coupled position + orientation DS.

Combines:

* a **position** LPV-DS  -- any object with ``.predict(p) -> p_dot`` in R^3
  (e.g. ``lpvds.LpvDs``, or the lightweight :class:`LinearPosDS` below);
* an **orientation** LPV-DS  -- a ``quat_class`` instance from this repo
  (state on S^3, output angular velocity ``omega`` in so(3)).

Pose obstacle: a sphere in SE(3) given by ``(p_obs, q_obs, r_p, r_q)``. The
default safety function uses the **max** combination

    h(p, q) = max( ||p - p_obs|| - r_p,  angle(q, q_obs) - r_q )

so the pose is "unsafe" only when close in **both** position AND orientation
simultaneously (the natural reading of an SE(3) configuration obstacle). The
``"min"`` variant -- unsafe in either coordinate -- is also available via the
``mode`` argument of :func:`safety_h`.
The HJB value is

    V(p, q) = min_{tau in [0, T*]} h(phi_tau(p, q))

with phi_tau the joint SE(3) flow (forward Euler in position + rotation
composition in orientation). A closed-form CBF-QP minimally corrects the 6D
nominal velocity (p_dot, omega) to satisfy ``grad V . v >= -alpha_cbf V``.

Gradient ``grad V`` is computed by **finite differences** -- 3 perturbations in
R^3 plus 3 perturbations in so(3) (world frame), 7 batched rollouts per
gradient. A closed-form (variational) gradient on SE(3) is left as future work
because of the BCH machinery required for the SO(3) factor.
"""

from __future__ import annotations

import os
import sys
from collections import namedtuple
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "..")))

from src.quat_class import quat_class  # noqa: E402


# =============================================================================
# Pose obstacle and tiny default position DS
# =============================================================================

PoseObstacle = namedtuple("PoseObstacle", ["p_obs", "q_obs", "r_p", "r_q"])


@dataclass
class LinearPosDS:
    """Trivial linear position DS  p_dot = -alpha (p - p_att). For demos."""
    p_att: np.ndarray
    alpha: float = 1.0

    def predict(self, p: np.ndarray) -> np.ndarray:
        return -self.alpha * (np.asarray(p, dtype=float).reshape(-1) - self.p_att)


# =============================================================================
# SE(3) DS wrapper
# =============================================================================

class SE3DS:
    """Bundles a position DS and an orientation DS as a single SE(3) flow.

    Two modes, picked automatically by :py:meth:`velocity`:

    * **Decoupled** (legacy): ``pos_ds`` has ``.predict(p) -> p_dot`` and
      ``ori_ds`` has ``._step(q, dt) -> (_, _, omega)``. They never see each
      other's state.

    * **Coupled** (joint SE(3) LPV-DS, Sun et al. 2024): pass the *same*
      object as both ``pos_ds`` and ``ori_ds``, and have it expose
      ``.velocity(p, q) -> (p_dot, omega)``. ``SE3DS`` detects this case
      (``pos_ds is ori_ds`` AND has ``velocity``) and forwards the joint
      call so the mixing function gamma_k(p, q) sees both halves of the state.
    """

    def __init__(self, pos_ds: Any, ori_ds: Any, dt: float = 0.01):
        self.pos_ds = pos_ds
        self.ori_ds = ori_ds
        self.dt = float(dt)
        self._coupled = (pos_ds is ori_ds) and hasattr(pos_ds, "velocity")

    @property
    def p_att(self) -> np.ndarray:
        att = getattr(self.pos_ds, "p_att", None)
        if att is None:
            att = np.asarray(self.pos_ds.att, dtype=float).reshape(-1)
        return np.asarray(att, dtype=float).reshape(-1)

    @property
    def q_att(self) -> R:
        return self.ori_ds.q_att

    def velocity(self, p: np.ndarray, q: R) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(p_dot, omega)`` at pose ``(p, q)``. ``omega`` is in so(3)."""
        if self._coupled:
            p_dot, omega = self.pos_ds.velocity(p, q)
            return (
                np.asarray(p_dot, dtype=float).reshape(-1),
                np.asarray(omega, dtype=float).reshape(-1),
            )
        p_dot = np.asarray(self.pos_ds.predict(p), dtype=float).reshape(-1)
        _, _, omega = self.ori_ds._step(q, self.dt)
        return p_dot, np.asarray(omega, dtype=float).reshape(-1)


# =============================================================================
# Geodesic distance / safety function
# =============================================================================

def angle_between(q1: R, q2: R) -> float:
    """Geodesic angle (rad) between two rotations on SO(3); in ``[0, pi]``."""
    return float(np.linalg.norm((q1 * q2.inv()).as_rotvec()))


def safety_h(p: np.ndarray, q: R, obs: PoseObstacle, mode: str = "min") -> float:
    """SE(3) safety function combining position and orientation margins.

    Parameters
    ----------
    mode : {"min", "max"}
        ``"min"`` (default) -- unsafe when close in **either** coordinate
        (conservative; equivalent to a Minkowski-sum tube in SE(3)).
        ``"max"`` -- unsafe only when close in **both** coordinates
        (the relaxed "pose obstacle" reading: position and orientation
        must BOTH be inside their respective r-balls).
    """
    p = np.asarray(p, dtype=float).reshape(-1)
    h_p = float(np.linalg.norm(p - obs.p_obs)) - obs.r_p
    h_q = angle_between(q, obs.q_obs) - obs.r_q
    return max(h_p, h_q) if mode == "max" else min(h_p, h_q)


# =============================================================================
# SE(3) flow and HJB value V(p, q) = min_tau h(phi_tau(p, q))
# =============================================================================

def _flow_and_h(
    se3: SE3DS, p0: np.ndarray, q0: R, obs: PoseObstacle,
    dt: float, max_steps: int, eps_p: float, eps_q: float,
    mode: str = "min",
) -> tuple[np.ndarray, list[np.ndarray], list[R]]:
    """Integrate the joint SE(3) flow and record h along the way."""
    p = np.asarray(p0, dtype=float).reshape(-1).copy()
    q = q0
    ps = [p.copy()]
    qs = [q]
    hs = [safety_h(p, q, obs, mode)]
    p_att = se3.p_att
    q_att = se3.q_att
    for _ in range(max_steps):
        if (np.linalg.norm(p - p_att) < eps_p) and (angle_between(q, q_att) < eps_q):
            break
        p_dot, omega = se3.velocity(p, q)
        p = p + dt * p_dot
        q = R.from_rotvec(omega * dt) * q
        ps.append(p.copy())
        qs.append(q)
        hs.append(safety_h(p, q, obs, mode))
    return np.asarray(hs), ps, qs


def h_min(
    se3: SE3DS, p: np.ndarray, q: R, obs: PoseObstacle,
    dt: float | None = None, max_steps: int = 2000,
    eps_p: float = 1e-2, eps_q: float = 5e-2,
    mode: str = "min",
) -> tuple[float, float, np.ndarray, R]:
    """HJB safety value ``V(p, q)`` and its argmin time/state."""
    dt = se3.dt if dt is None else dt
    hs, ps, qs = _flow_and_h(se3, p, q, obs, dt, max_steps, eps_p, eps_q, mode)
    k = int(np.argmin(hs))
    return float(hs[k]), k * dt, ps[k], qs[k]


# =============================================================================
# Finite-difference gradient: (grad_p in R^3, grad_q in so(3) world frame)
# =============================================================================

def value_and_grad(
    se3: SE3DS, p: np.ndarray, q: R, obs: PoseObstacle,
    dt: float | None = None, max_steps: int = 2000,
    eps_p: float = 1e-2, eps_q: float = 5e-2,
    delta_p: float = 1e-3, delta_q: float = 1e-3,
    mode: str = "min",
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """``V``, ``grad_p V (3,)``, ``grad_q V (3,)``, ``tau*``.

    Forward differences:
    * position: ``p_pert = p + delta_p e_i``;
    * orientation: ``q_pert = exp(delta_q e_i) * q`` (world-frame so(3)).
    """
    dt = se3.dt if dt is None else dt
    V0, tau, _, _ = h_min(se3, p, q, obs, dt, max_steps, eps_p, eps_q, mode)
    grad_p = np.zeros(3)
    grad_q = np.zeros(3)
    p = np.asarray(p, dtype=float).reshape(-1)
    for i in range(3):
        e = np.zeros(3); e[i] = 1.0
        V_pi, _, _, _ = h_min(se3, p + delta_p * e, q, obs,
                              dt, max_steps, eps_p, eps_q, mode)
        grad_p[i] = (V_pi - V0) / delta_p
        q_pert = R.from_rotvec(delta_q * e) * q
        V_qi, _, _, _ = h_min(se3, p, q_pert, obs,
                              dt, max_steps, eps_p, eps_q, mode)
        grad_q[i] = (V_qi - V0) / delta_q
    return V0, grad_p, grad_q, tau


# =============================================================================
# Closed-form SE(3) CBF safety QP
#
#   min  1/2 (w_p ||u_p||^2 + w_q ||u_omega||^2)
#   s.t. grad_p V . (p_dot + u_p) + grad_q V . (omega + u_omega)  >=  -alpha V
#
# KKT (single linear constraint):
#   u_p = (grad_p / w_p) * lambda,  u_omega = (grad_q / w_q) * lambda
#   lambda = max(0,  deficit / (||grad_p||^2 / w_p + ||grad_q||^2 / w_q) )
# =============================================================================

def cbf_filter(
    p_dot: np.ndarray, omega: np.ndarray,
    grad_p: np.ndarray, grad_q: np.ndarray,
    V: float, alpha_cbf: float,
    w_p: float = 1.0, w_q: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve the SE(3) CBF QP. Returns ``(p_dot_safe, omega_safe, u_p, u_omega)``."""
    deficit = -alpha_cbf * float(V) - float(grad_p @ p_dot) - float(grad_q @ omega)
    zero3 = np.zeros(3)
    if deficit <= 0.0:
        return p_dot, omega, zero3, zero3
    denom = float(grad_p @ grad_p) / w_p + float(grad_q @ grad_q) / w_q
    if denom < 1e-12:
        return p_dot, omega, zero3, zero3
    lam = deficit / denom
    u_p = grad_p * (lam / w_p)
    u_omega = grad_q * (lam / w_q)
    return p_dot + u_p, omega + u_omega, u_p, u_omega


# =============================================================================
# Online SE(3) rollout under the filter
# =============================================================================

def rollout(
    se3: SE3DS, p0: np.ndarray, q0: R, obs: PoseObstacle,
    dt: float | None = None, max_steps: int = 2000,
    eps_p: float = 1e-2, eps_q: float = 5e-2,
    safety: bool = True, alpha_cbf: float = 8.0,
    w_p: float = 1.0, w_q: float = 1.0,
    inner_max_steps: int = 200,
    delta_p: float = 1e-3, delta_q: float = 1e-3,
    mode: str = "min",
    verbose: int = 0,
) -> tuple[list[np.ndarray], list[R], np.ndarray, np.ndarray, np.ndarray]:
    """Joint SE(3) rollout, optionally under the HJB safety filter.

    Returns ``(ps, qs, Vs, taus, us)`` where ``us`` is the 6D correction norm
    ``sqrt(||u_p||^2 + ||u_omega||^2)`` at each step.

    ``verbose`` (int, default 0): if > 0, print one progress line every
    ``verbose`` outer steps (e.g. ``verbose=20`` prints every 20 steps).
    """
    dt = se3.dt if dt is None else dt
    p = np.asarray(p0, dtype=float).reshape(-1).copy()
    q = q0
    p_att = se3.p_att
    q_att = se3.q_att

    ps = [p.copy()]
    qs = [q]
    Vs: list[float] = []
    taus: list[float] = []
    us: list[float] = []
    for step in range(max_steps):
        if (np.linalg.norm(p - p_att) < eps_p) and (angle_between(q, q_att) < eps_q):
            if verbose:
                print(f"    converged at step {step}/{max_steps}")
            break
        p_dot, omega = se3.velocity(p, q)
        if safety and obs is not None:
            V, g_p, g_q, tau = value_and_grad(
                se3, p, q, obs, dt=dt, max_steps=inner_max_steps,
                eps_p=eps_p, eps_q=eps_q, delta_p=delta_p, delta_q=delta_q,
                mode=mode,
            )
            p_dot, omega, u_p, u_om = cbf_filter(
                p_dot, omega, g_p, g_q, V, alpha_cbf, w_p, w_q
            )
            us.append(float(np.sqrt(u_p @ u_p + u_om @ u_om)))
        else:
            V = safety_h(p, q, obs, mode) if obs is not None else 0.0
            tau = 0.0
            us.append(0.0)
        Vs.append(V); taus.append(tau)
        if verbose and (step + 1) % verbose == 0:
            u_now = us[-1]
            d_pos = float(np.linalg.norm(p - p_att))
            d_ori = angle_between(q, q_att)
            print(f"    step {step+1:4d}/{max_steps}  V={V:+.4f}  "
                  f"||u||={u_now:.2e}  d_p={d_pos:.3f}  d_q={d_ori:.3f}")
        p = p + dt * p_dot
        q = R.from_rotvec(omega * dt) * q
        ps.append(p.copy()); qs.append(q)
    return ps, qs, np.asarray(Vs), np.asarray(taus), np.asarray(us)


# =============================================================================
# Demo
# =============================================================================

def main(out_dir: str | None = None) -> None:
    """Trivial SE(3) demo: linear position DS + single_ds orientation, one pose obstacle."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  registers '3d'

    out_dir = out_dir or os.path.join(_HERE, "results_online_hjb_se3")
    os.makedirs(out_dir, exist_ok=True)

    # ----- nominal DSes ------------------------------------------------------
    p_att = np.zeros(3)
    pos_ds = LinearPosDS(p_att=p_att, alpha=1.0)

    q_att = R.identity()
    ori_ds = quat_class.single_ds(q_att)
    # Faster orientation decay -> nominal rollout converges in ~150 steps.
    ori_ds.A_ori = np.tile(-1.0 * np.eye(4), (2 * ori_ds.K, 1, 1))

    se3 = SE3DS(pos_ds, ori_ds, dt=0.03)

    # ----- starting pose -----------------------------------------------------
    p0 = np.array([2.0, 1.0, 0.5])
    q0 = R.from_rotvec([1.2, 0.6, -0.4])

    # Nominal rollout (no obstacle) to pick where to drop the obstacle.
    ps_nom_pre, qs_nom_pre, *_ = rollout(
        se3, p0, q0, obs=None, safety=False, max_steps=400,
    )
    idx = int(0.25 * len(ps_nom_pre))

    # Pose obstacle: on the joint nominal path, but offset in BOTH position and
    # orientation by ~0.6 of the corresponding radius (avoids the V-floor
    # degeneracy and gives V a usable gradient on both sub-manifolds).
    r_p, r_q = 0.25, 0.20
    p_offset_axis = np.array([0.0, 1.0, 0.0])      # arbitrary perpendicular-ish
    q_offset_axis = np.array([0.0, 0.0, 1.0])
    p_obs = ps_nom_pre[idx] + 0.6 * r_p * p_offset_axis
    q_obs = R.from_rotvec(0.6 * r_q * q_offset_axis) * qs_nom_pre[idx]
    obs = PoseObstacle(p_obs=p_obs, q_obs=q_obs, r_p=r_p, r_q=r_q)
    print(f"obstacle: p_obs={p_obs.round(3).tolist()}, "
          f"q_obs.as_rotvec={q_obs.as_rotvec().round(3).tolist()}, "
          f"r_p={r_p}, r_q={r_q}")

    # ----- nominal vs filtered rollouts --------------------------------------
    print("running nominal rollout ...")
    ps_nom, qs_nom, Vs_nom, _, _ = rollout(
        se3, p0, q0, obs, safety=False, max_steps=400
    )
    print("running filtered rollout ...")
    ps_safe, qs_safe, Vs_safe, _, us_safe = rollout(
        se3, p0, q0, obs, safety=True, alpha_cbf=3.0, max_steps=300,
        inner_max_steps=160,
    )

    def margins(ps, qs):
        h_p = np.array([np.linalg.norm(p - obs.p_obs) - obs.r_p for p in ps])
        h_q = np.array([angle_between(q, obs.q_obs) - obs.r_q for q in qs])
        return h_p, h_q

    hp_nom, hq_nom = margins(ps_nom, qs_nom)
    hp_safe, hq_safe = margins(ps_safe, qs_safe)
    # With mode="max": safety value at each time is max(h_p, h_q) (unsafe only
    # when BOTH are negative). The worst case is min over time of that.
    h_nom = float(np.min(np.maximum(hp_nom, hq_nom)))
    h_safe = float(np.min(np.maximum(hp_safe, hq_safe)))
    print(f"nominal  min h (max-mode) = {h_nom:+.4f}")
    print(f"filtered min h (max-mode) = {h_safe:+.4f}   "
          f"QP active {(us_safe > 1e-6).sum()}/{len(us_safe)} steps")

    # ----- plot --------------------------------------------------------------
    fig = plt.figure(figsize=(15, 5.5))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    P_nom = np.asarray(ps_nom)
    P_safe = np.asarray(ps_safe)
    ax1.plot(P_nom[:, 0], P_nom[:, 1], P_nom[:, 2], "-", color="#1f77b4",
             lw=2, label="nominal")
    ax1.plot(P_safe[:, 0], P_safe[:, 1], P_safe[:, 2], "--", color="crimson",
             lw=2, label="filtered")
    ax1.scatter([p_obs[0]], [p_obs[1]], [p_obs[2]], c="black", marker="o",
                s=80, label="$p_{obs}$")
    ax1.scatter([p_att[0]], [p_att[1]], [p_att[2]], c="black", marker="*",
                s=150, label="$p_{att}$")
    # Draw a wireframe sphere for the position obstacle.
    u_, v_ = np.mgrid[0:2 * np.pi:18j, 0:np.pi:10j]
    ax1.plot_wireframe(p_obs[0] + r_p * np.cos(u_) * np.sin(v_),
                       p_obs[1] + r_p * np.sin(u_) * np.sin(v_),
                       p_obs[2] + r_p * np.cos(v_),
                       color="black", alpha=0.25, lw=0.4)
    ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_zlabel("z")
    ax1.set_title("SE(3) position trajectory")
    ax1.legend(loc="best", fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2)
    dt_p = se3.dt
    t_n = np.arange(len(hp_nom)) * dt_p
    t_s = np.arange(len(hp_safe)) * dt_p
    ax2.plot(t_n, hp_nom, "-", color="#1f77b4", label=r"nominal $h_p$")
    ax2.plot(t_n, hq_nom, "-", color="#1f77b4", alpha=0.55, label=r"nominal $h_q$")
    ax2.plot(t_s, hp_safe, "--", color="crimson", label=r"filtered $h_p$")
    ax2.plot(t_s, hq_safe, "--", color="crimson", alpha=0.55, label=r"filtered $h_q$")
    ax2.axhline(0.0, color="k", lw=0.6, ls=":")
    ax2.set_xlabel("time"); ax2.set_ylabel(r"$h$  (m for $h_p$, rad for $h_q$)")
    ax2.set_title("Position & orientation safety margins")
    ax2.legend(fontsize=8, loc="lower right"); ax2.grid(alpha=0.3)

    fig.tight_layout()
    fname = os.path.join(out_dir, "se3_online_hjb.png")
    fig.savefig(fname, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"figure saved: {fname}")


if __name__ == "__main__":
    main()
