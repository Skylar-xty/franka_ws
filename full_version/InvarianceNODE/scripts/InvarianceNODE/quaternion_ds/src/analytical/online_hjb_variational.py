"""Variational-equation HJB safety filter for the SE(3) LPV-DS.

Faithful 6-D port of ``lpvds/safety/online_hjb.py`` to the augmented SE(3)
state

    z = [p - p*,  psi],     psi = map(q*, log_{q*} q)  in R^3.

KEY OBSERVATION
---------------
In these coordinates the SE(3) LPV-DS is itself an ordinary 6-D LPV-DS::

    F(z) = sum_{k<K} h_k(z) (A_k z),     A_k = se3_obj.A_se3[k] / dt,

with ``h_k(z)`` the joint GMM posteriors. Because ``h_k`` is a
softmax-of-Gaussians in z-space, ``F`` has a CLOSED-FORM Jacobian
``J_F(z)`` (same algebra as ``lpvds.lpv_jacobian``). The HJB value gradient
is then obtained EXACTLY by integrating the variational (sensitivity)
equation along the flow::

    Phi_dot = J_F(phi) Phi,   Phi(0) = I,
    grad_z V = Phi(tau*)^T  d h / d z |_{phi*}.

This is the same envelope-theorem gradient as the 2-D ``lpvds`` filter,
generalised to SE(3) -- and unlike ``online_hjb_analytical`` (which froze
the mixing weights and used a single matrix exponential), here the flow is
the TRUE non-linear z-space flow and the sensitivity tracks how the
Jacobian varies along it. Cost per gradient: ONE flow + one matrix ODE
(vs. M+1 = 7 flows for finite differences).

APPROXIMATIONS (documented; same family as online_hjb_analytical)
-----------------------------------------------------------------
* Tangent-space integration: z is integrated in R^6 and q is reconstructed
  as ``riem_exp(q*, inv_map(psi))``. Exact while ``||psi|| < pi``.
* q*-tangent GMM: cluster (mu, Sigma) are taken in the q*-tangent z-space
  (``gmm_se3.z_data``); valid for canonical q near q*.
* First cover only (dual cover dropped); its weight ~0 for canonical q.

Everything (flow, sensitivity, CBF QP) runs in z-space; the quaternion is
reconstructed from psi only for plotting.
"""

from __future__ import annotations

import collections
import os
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

# Make ``import src...`` work whether run as a module (-m) or as a script
# (python online_hjb_variational.py) from inside src/analytical/.
_REPO_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.util import quat_tools                                  # noqa: E402
from src.safety.online_hjb import angle_between                  # noqa: E402


def _cbf_z(F: np.ndarray, grad_V: np.ndarray, V: float,
           alpha_cbf: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form CBF QP in unified z-space:

        min ||u||^2   s.t.   grad_V . (F + u) >= -alpha_cbf * V
        u* = grad_V * ReLU(-alpha_cbf V - grad_V . F) / ||grad_V||^2

    Returns ``(F + u, u)``. (The SE(3) ``cbf_filter`` in src.safety splits
    position/orientation; here z = [p, psi] is a single 6-vector so we use
    the plain single-constraint form -- identical to it when w_p = w_q = 1.)
    """
    deficit = -alpha_cbf * float(V) - float(grad_V @ F)
    if deficit <= 0.0:
        return F, np.zeros_like(F)
    nrm = float(grad_V @ grad_V)
    if nrm < 1e-12:
        return F, np.zeros_like(F)
    u = grad_V * (deficit / nrm)
    return F + u, u


# =============================================================================
# Compiled z-space LPV-DS
# =============================================================================

_SE3Z = collections.namedtuple(
    "_SE3Z", "M K mu Sigma_inv gauss_norm Priors A dt p_att q_att"
)


def compile_se3_z(se3_obj: Any) -> _SE3Z:
    """Compile a trained ``se3_lpv_class`` into a 6-D z-space LPV-DS.

    Cluster statistics are read in the q*-tangent z-coordinates that
    ``gmm_se3_class`` already stores (``gmm.z_data``); the LTI matrices are
    the first-cover ``A_se3[k] / dt`` (velocity per second).
    """
    gmm = se3_obj.gmm
    z_data = np.asarray(gmm.z_data, dtype=float)        # (N, 6) in q*-tangent
    labels = np.asarray(gmm.assignment_arr)
    K = int(se3_obj.K)
    dt = float(se3_obj.dt)
    N = z_data.shape[0]

    mu = np.zeros((K, 6))
    Sigma_inv = np.zeros((K, 6, 6))
    gauss_norm = np.zeros(K)
    Priors = np.zeros(K)
    A = np.zeros((6, 6, K))
    for k in range(K):
        mask = labels == k
        n_k = int(mask.sum())
        zc = z_data[mask]
        mu[k] = zc.mean(axis=0)
        Sig = np.cov(zc.T) + 1e-6 * np.eye(6) if n_k > 1 else np.eye(6)
        Sigma_inv[k] = np.linalg.inv(Sig)
        gauss_norm[k] = np.sqrt((2.0 * np.pi) ** 6 * abs(np.linalg.det(Sig)))
        Priors[k] = max(n_k, 1) / N
        A[:, :, k] = se3_obj.A_se3[k] / dt
    Priors = Priors / Priors.sum()
    return _SE3Z(
        M=6, K=K, mu=mu, Sigma_inv=Sigma_inv, gauss_norm=gauss_norm,
        Priors=Priors, A=A, dt=dt,
        p_att=np.asarray(se3_obj.p_att, float).reshape(-1),
        q_att=se3_obj.q_att,
    )


# =============================================================================
# z <-> (p, q)
# =============================================================================

def aug_of(comp: _SE3Z, p, q) -> np.ndarray:
    """(p, q) -> z = [p - p*, psi]."""
    p = np.asarray(p, dtype=float).reshape(-1)
    log_q = quat_tools.riem_log(comp.q_att, q)              # (1, 4)
    psi = quat_tools.map(comp.q_att, log_q).reshape(-1)     # (3,)
    return np.concatenate([p - comp.p_att, psi])


def pose_of(comp: _SE3Z, z: np.ndarray) -> tuple[np.ndarray, R]:
    """z -> (p, q)  (q reconstructed via riem_exp from q*)."""
    p = comp.p_att + z[:3]
    v4 = quat_tools.inv_map(comp.q_att, z[3:]).reshape(1, -1)   # (1, 4)
    q_arr = quat_tools.riem_exp(comp.q_att, v4)                 # (1, 4)
    return p, R.from_quat(q_arr.reshape(4))


# =============================================================================
# z-space LPV-DS:  posterior, velocity, analytical Jacobian
# =============================================================================

def _posterior_z(comp: _SE3Z, Z: np.ndarray) -> np.ndarray:
    """GMM posteriors h_k for a batch. ``Z`` is ``(6, B)`` -> ``(K, B)``."""
    diff = Z[None, :, :] - comp.mu[:, :, None]                 # (K, 6, B)
    tmp = np.einsum("kij,kjb->kib", comp.Sigma_inv, diff)      # (K, 6, B)
    maha = np.einsum("kib,kib->kb", tmp, diff)                 # (K, B)
    pdf = np.exp(-0.5 * maha) / comp.gauss_norm[:, None]
    w = comp.Priors[:, None] * pdf + 1e-300
    return w / w.sum(axis=0, keepdims=True)


def predict_z(comp: _SE3Z, Z: np.ndarray) -> np.ndarray:
    """z-space velocity F(z) for a batch. ``Z`` is ``(6, B)`` -> ``(6, B)``."""
    post = _posterior_z(comp, Z)                               # (K, B)
    AZ = np.einsum("ijk,jb->kib", comp.A, Z)                   # (K, 6, B)
    return np.einsum("kb,kib->ib", post, AZ)


def jacobian_z(comp: _SE3Z, z: np.ndarray) -> np.ndarray:
    """Closed-form Jacobian J_F(z) = dF/dz  (6x6).

    F(z) = sum_k h_k(z) A_k z, so
        J_F = sum_k [ h_k A_k + (A_k z) grad h_k^T ],
        grad h_k = h_k (g_k - sum_j h_j g_j),  g_k = -Sigma_k^{-1}(z - mu_k).
    """
    z = np.asarray(z, dtype=float).reshape(6)
    post = _posterior_z(comp, z.reshape(6, 1))[:, 0]           # (K,)
    diff = z[None, :] - comp.mu                                # (K, 6)
    g = -np.einsum("kij,kj->ki", comp.Sigma_inv, diff)         # (K, 6)
    gbar = (post[:, None] * g).sum(axis=0)                     # (6,)
    J = np.zeros((6, 6))
    for k in range(comp.K):
        grad_hk = post[k] * (g[k] - gbar)                      # (6,)
        fk = comp.A[:, :, k] @ z                               # (6,)
        J += post[k] * comp.A[:, :, k] + np.outer(fk, grad_hk)
    return J


# =============================================================================
# Safety function in z-space  (min-mode SE(3) pose obstacle)
# =============================================================================

def safety_h_z(z: np.ndarray, z_obs: np.ndarray,
               r_p: float, r_q: float, mode: str = "min") -> tuple[float, float, float]:
    """Return (h, h_p, h_q). Default min-mode (unsafe if either coord close)."""
    dp = float(np.linalg.norm(z[:3] - z_obs[:3])) - r_p
    dq = float(np.linalg.norm(z[3:] - z_obs[3:])) - r_q
    h = max(dp, dq) if mode == "max" else min(dp, dq)
    return h, dp, dq


# =============================================================================
# Numerical flow + HJB value V(z) = min_tau h(phi_tau(z))
# =============================================================================

def _flow_and_h_z(comp: _SE3Z, z0: np.ndarray, z_obs: np.ndarray,
                  r_p: float, r_q: float, dt: float, max_steps: int,
                  eps_p: float, eps_q: float, mode: str):
    """Integrate the z-space flow; return (hs, zs)."""
    z = np.asarray(z0, dtype=float).reshape(6).copy()
    zs = [z.copy()]
    hs = [safety_h_z(z, z_obs, r_p, r_q, mode)[0]]
    for _ in range(max_steps):
        if np.linalg.norm(z[:3]) < eps_p and np.linalg.norm(z[3:]) < eps_q:
            break
        z = z + dt * predict_z(comp, z.reshape(6, 1))[:, 0]
        zs.append(z.copy())
        hs.append(safety_h_z(z, z_obs, r_p, r_q, mode)[0])
    return np.asarray(hs), np.asarray(zs)


def h_min_z(comp: _SE3Z, z: np.ndarray, z_obs: np.ndarray, r_p: float, r_q: float,
            dt: float, max_steps: int, eps_p: float, eps_q: float, mode: str):
    """V(z), tau*, z* (forward-looking HJB value)."""
    hs, zs = _flow_and_h_z(comp, z, z_obs, r_p, r_q, dt, max_steps, eps_p, eps_q, mode)
    k = int(np.argmin(hs))
    return float(hs[k]), k * dt, zs[k]


# =============================================================================
# Gradient of V -- variational (analytical Jacobian) and FD (for validation)
# =============================================================================

def _grad_var_z(comp: _SE3Z, z0: np.ndarray, z_obs: np.ndarray,
                r_p: float, r_q: float, dt: float, max_steps: int,
                eps_p: float, eps_q: float, mode: str):
    """Variational-equation gradient: integrate Phi_dot = J_F(phi) Phi."""
    z = np.asarray(z0, dtype=float).reshape(6).copy()
    Phi = np.eye(6)
    zs = [z.copy()]
    Phis = [Phi.copy()]
    PHI_CAP = 1e6                     # cap ||Phi|| to avoid matmul overflow
    blew_up = False
    for _ in range(max_steps):
        if np.linalg.norm(z[:3]) < eps_p and np.linalg.norm(z[3:]) < eps_q:
            break
        J = jacobian_z(comp, z)
        f = predict_z(comp, z.reshape(6, 1))[:, 0]
        Phi = Phi + dt * (J @ Phi)
        # The LPV-DS Jacobian contains a rank-1 mixing-gradient term that can
        # be expansive; cap ||Phi|| so it stays finite (flags an unreliable
        # variational gradient -> caller falls back to FD).
        fn = float(np.linalg.norm(Phi))
        if not np.isfinite(fn) or fn > PHI_CAP:
            blew_up = True
            break
        z = z + dt * f
        zs.append(z.copy())
        Phis.append(Phi.copy())
    if blew_up:
        return np.full(6, np.nan), float("nan"), 0.0
    zs = np.asarray(zs)
    # h along the flow (min-mode): need the active piece at the argmin
    hs = np.array([safety_h_z(zk, z_obs, r_p, r_q, mode)[0] for zk in zs])
    k = int(np.argmin(hs))
    _, hp, hq = safety_h_z(zs[k], z_obs, r_p, r_q, mode)
    active_p = (hp >= hq) if mode == "max" else (hp <= hq)
    # subgradient of h at the active piece
    sub = np.zeros(6)
    if active_p:
        d = zs[k][:3] - z_obs[:3]
        nrm = np.linalg.norm(d)
        if nrm > 1e-12:
            sub[:3] = d / nrm
    else:
        d = zs[k][3:] - z_obs[3:]
        nrm = np.linalg.norm(d)
        if nrm > 1e-12:
            sub[3:] = d / nrm
    grad = Phis[k].T @ sub
    return grad, float(hs[k]), k * dt


def _grad_fd_z(comp: _SE3Z, z0: np.ndarray, z_obs: np.ndarray,
               r_p: float, r_q: float, dt: float, max_steps: int,
               eps_p: float, eps_q: float, mode: str, delta: float = 1e-4):
    """Finite-difference gradient of V (M+1 = 7 flows in one batch)."""
    z0 = np.asarray(z0, dtype=float).reshape(6)
    batch = np.column_stack([z0] + [z0 + delta * np.eye(6)[i] for i in range(6)])  # (6, 7)
    # batched flow
    Z = batch.copy()
    hs_all = [np.array([safety_h_z(Z[:, b], z_obs, r_p, r_q, mode)[0]
                        for b in range(Z.shape[1])])]
    for _ in range(max_steps):
        # stop when the BASE column has converged
        if np.linalg.norm(Z[:3, 0]) < eps_p and np.linalg.norm(Z[3:, 0]) < eps_q:
            break
        Z = Z + dt * predict_z(comp, Z)
        hs_all.append(np.array([safety_h_z(Z[:, b], z_obs, r_p, r_q, mode)[0]
                                for b in range(Z.shape[1])]))
    hs_all = np.asarray(hs_all)                               # (S, 7)
    V_all = hs_all.min(axis=0)
    V0 = float(V_all[0])
    grad = (V_all[1:] - V0) / delta
    tau = float(np.argmin(hs_all[:, 0]) * dt)
    return grad, V0, tau


def value_and_grad_z(comp: _SE3Z, z: np.ndarray, z_obs: np.ndarray,
                     r_p: float, r_q: float, dt: float, max_steps: int,
                     eps_p: float, eps_q: float, mode: str = "min",
                     method: str = "variational"):
    if method == "variational":
        grad, V, tau = _grad_var_z(comp, z, z_obs, r_p, r_q, dt,
                                   max_steps, eps_p, eps_q, mode)
        # Variational sensitivity can blow up (ill-conditioned LPV-DS
        # Jacobian); fall back to the robust FD gradient when it does.
        if (not np.all(np.isfinite(grad))) or (not np.isfinite(V)):
            return _grad_fd_z(comp, z, z_obs, r_p, r_q, dt,
                              max_steps, eps_p, eps_q, mode)
        return grad, V, tau
    elif method == "fd":
        return _grad_fd_z(comp, z, z_obs, r_p, r_q, dt, max_steps, eps_p, eps_q, mode)
    raise ValueError(f"method must be 'variational' or 'fd', got {method!r}")


# =============================================================================
# z-space obstacle
# =============================================================================

def obs_to_z(comp: _SE3Z, p_obs, q_obs) -> np.ndarray:
    p_obs = np.asarray(p_obs, dtype=float).reshape(-1)
    log_obs = quat_tools.riem_log(comp.q_att, q_obs)
    psi_obs = quat_tools.map(comp.q_att, log_obs).reshape(-1)
    return np.concatenate([p_obs - comp.p_att, psi_obs])


# =============================================================================
# Outer rollout (everything in z-space; CBF QP closed form)
# =============================================================================

def rollout_variational(
    se3_obj: Any, p0: np.ndarray, q0: R, p_obs, q_obs, r_p: float, r_q: float,
    dt: float | None = None, max_steps: int = 1400,
    eps_p: float = 1e-2, eps_q: float = 5e-2,
    safety: bool = True, alpha_cbf: float = 8.0,
    grad_method: str = "variational",
    inner_max_steps: int = 400, safety_margin: float = 0.0,
    mode: str = "min", verbose: int = 0,
):
    """z-space rollout of the SE(3) LPV-DS under the variational HJB filter.

    Returns ``(ps, qs, Vs, taus, us)`` with ps/qs reconstructed from z.
    """
    comp = compile_se3_z(se3_obj)
    dt = comp.dt if dt is None else dt
    z = aug_of(comp, p0, q0)
    z_obs = obs_to_z(comp, p_obs, q_obs)
    r_p_cbf = r_p * (1.0 + safety_margin)
    r_q_cbf = r_q * (1.0 + safety_margin)

    zs = [z.copy()]
    Vs, taus, us = [], [], []
    for step in range(max_steps):
        if np.linalg.norm(z[:3]) < eps_p and np.linalg.norm(z[3:]) < eps_q:
            if verbose:
                print(f"    converged at step {step}/{max_steps} (t={step*dt:.3f}s)")
            break
        F = predict_z(comp, z.reshape(6, 1))[:, 0]
        if safety:
            grad_z, V, tau = value_and_grad_z(
                comp, z, z_obs, r_p_cbf, r_q_cbf, dt, inner_max_steps,
                eps_p, eps_q, mode=mode, method=grad_method,
            )
            F, u = _cbf_z(F, grad_z, V, alpha_cbf)
            us.append(float(np.linalg.norm(u)))
        else:
            V = safety_h_z(z, z_obs, r_p, r_q, mode)[0]
            tau = 0.0
            us.append(0.0)
        Vs.append(V); taus.append(tau)
        if verbose and (step + 1) % verbose == 0:
            print(f"    step {step+1:4d}/{max_steps}  V={V:+.4f}  "
                  f"tau*={tau*1000:5.1f}ms  ||u||={us[-1]:.2e}  "
                  f"d_p={np.linalg.norm(z[:3]):.3f}  d_q={np.linalg.norm(z[3:]):.3f}")
        z = z + dt * F
        zs.append(z.copy())

    ps, qs = [], []
    for zk in zs:
        pk, qk = pose_of(comp, zk)
        ps.append(pk); qs.append(qk)
    return ps, qs, np.asarray(Vs), np.asarray(taus), np.asarray(us)


# =============================================================================
# Demo
# =============================================================================

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.se3_lpv_class import se3_lpv_class
    from src.util import load_tools, process_tools
    from src.safety.online_hjb import SE3DS, rollout as static_rollout

    # ---- train SE(3) LPV-DS (same as demo_analytical) -------------------
    T = 5.0
    p_raw, q_raw, t_raw, dt = load_tools.load_clfd_dataset(
        task_id=2, num_traj=5, sub_sample=1, duration=T)
    p_in_list, q_in_list, t_in_list = process_tools.pre_process(p_raw, q_raw, t_raw, opt="savgol")
    p_out_list, q_out_list = process_tools.compute_output(p_in_list, q_in_list, t_in_list)
    p_init, q_init_list, p_att, q_att = process_tools.extract_state(p_in_list, q_in_list)
    p_in, q_in, p_out, q_out = process_tools.rollout_list(p_in_list, q_in_list, p_out_list, q_out_list)

    print("[var] training SE(3) LPV-DS ...")
    se3_obj = se3_lpv_class(p_in=p_in, q_in=q_in, p_out=p_out, q_out=q_out,
                            p_att=p_att, q_att=q_att, dt=dt, K_init=4, eps_stable=0.01)
    se3_obj.begin()

    p_init_np = np.asarray(p_in_list[0][0], float).reshape(-1)
    p_att_np = np.asarray(p_att, float).reshape(-1)
    q_init = R.from_quat(q_init_list[0].as_quat())

    out_dir = "results_main"; os.makedirs(out_dir, exist_ok=True)
    path_radius = float(np.linalg.norm(p_init_np - p_att_np))
    r_p, r_q = 0.05 * path_radius, 0.10

    # ---- z-space nominal rollout (obstacle irrelevant when safety=False) --
    # The obstacle MUST sit on the same z-space trajectory the variational
    # filter integrates, otherwise there is nothing to avoid (the manifold
    # pre-rollout would put it off-path).
    ps_nom, qs_nom, _, _, _ = rollout_variational(
        se3_obj, p_init_np, q_init, p_att_np, R.identity(), 1.0, 0.1,
        max_steps=1400, safety=False)

    # ---- place obstacle ON the z-space nominal path (step-frac 0.30) ------
    P_nom = np.asarray(ps_nom)
    idx = max(1, min(int(0.30 * len(ps_nom)), len(ps_nom) - 2))
    tangent = P_nom[idx + 1] - P_nom[idx]
    tangent = tangent / (np.linalg.norm(tangent) + 1e-9)
    seed = np.array([1.0, 0, 0]) if abs(tangent[0]) < 0.9 else np.array([0, 1.0, 0])
    perp = seed - (seed @ tangent) * tangent
    perp = perp / (np.linalg.norm(perp) + 1e-9)
    p_obs = P_nom[idx] + 0.6 * r_p * perp
    q_obs = R.from_rotvec(0.6 * r_q * np.array([0, 0, 1.0])) * qs_nom[idx]
    print(f"[var] obstacle on z-nominal @ step {idx}/{len(ps_nom)} "
          f"(d_p={np.linalg.norm(P_nom[idx]-p_att_np):.2f}), "
          f"p_obs={p_obs.round(2).tolist()}, r_p={r_p:.3f}, r_q={r_q:.3f}")

    # ---- filtered (variational gradient) ---------------------------------
    t0 = time.perf_counter()
    print("[var] filtered rollout (variational gradient) ...")
    ps_safe, qs_safe, Vs_safe, taus_safe, us_safe = rollout_variational(
        se3_obj, p_init_np, q_init, p_obs, q_obs, r_p, r_q,
        max_steps=1400, safety=True, alpha_cbf=8.0,
        grad_method="variational", inner_max_steps=200,
        safety_margin=0.15, verbose=100)
    print(f"[var] filtered wall time = {time.perf_counter()-t0:.2f}s")

    def margins(ps, qs):
        hp = np.array([np.linalg.norm(p - p_obs) - r_p for p in ps])
        hq = np.array([angle_between(q, q_obs) - r_q for q in qs])
        return hp, hq
    hp_n, hq_n = margins(ps_nom, qs_nom)
    hp_s, hq_s = margins(ps_safe, qs_safe)
    h_nom = float(np.min(np.minimum(hp_n, hq_n)))
    h_safe = float(np.min(np.minimum(hp_s, hq_s)))
    print(f"[var] nominal min h = {h_nom:+.4f}   filtered min h = {h_safe:+.4f}   "
          f"QP active {(us_safe>1e-6).sum()}/{len(us_safe)}")

    # ---- compact figure --------------------------------------------------
    Pn, Ps = np.asarray(ps_nom), np.asarray(ps_safe)
    fig = plt.figure(figsize=(13, 5.5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot(*Pn.T, "-", color="#1f77b4", lw=2, label="nominal")
    ax.plot(*Ps.T, "--", color="crimson", lw=2, label="filtered (variational)")
    ax.scatter(*p_obs, c="k", s=70, marker="o", label=r"$p_{obs}$")
    ax.scatter(*p_att_np, c="k", s=140, marker="*", label=r"$p_{att}$")
    ax.set_title("(a) SE(3) trajectory (variational HJB)"); ax.legend(fontsize=8)
    ax2 = fig.add_subplot(1, 2, 2)
    tn = np.arange(len(ps_nom)) * dt; ts = np.arange(len(ps_safe)) * dt
    ax2.plot(tn, np.minimum(hp_n, hq_n), "-", color="#1f77b4", label="nominal min(h_p,h_q)")
    ax2.plot(ts, np.minimum(hp_s, hq_s), "--", color="crimson", label="filtered min(h_p,h_q)")
    ax2.axhline(0, color="k", lw=0.6, ls=":")
    ax2.set_xlabel("time (s)"); ax2.set_ylabel("min(h_p, h_q)")
    ax2.set_title("(b) safety margin (min-mode)"); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    fig.tight_layout()
    fname = os.path.join(out_dir, "figure_hjb_se3_variational.png")
    fig.savefig(fname, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"[var] figure saved: {fname}")


if __name__ == "__main__":
    main()
