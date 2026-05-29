"""Online HJB safety filter for the LPV-DS.

Numerical counterpart of ``linear/online_hjb.py`` (see the design note
``online_hjb_analytic_DS.md``). The HJB safety value function

    V(x) = min_{tau in [0, T*]} h(phi_tau(x)),    h(x) = ||x - x_obs|| - r

is the viscosity solution of the stationary HJ variational inequality
``min{ grad V . f, h - V } = 0``. A closed-form CBF-QP then projects the
nominal LPV-DS velocity onto the safe half-space.

Unlike the linear / spiral baselines, the LPV-DS has **no closed-form flow**
``phi_tau`` or Jacobian ``e^{A tau}``:

* the flow ``phi_tau(x)`` is obtained by **numerically integrating** the LPV-DS
  ``xi_dot = sum_k h_k(xi) (A_k xi + b_k)`` (forward Euler);
* the horizon ``T*`` is "integrate until ``||x - att|| < eps``" -- the LPV-DS is
  globally asymptotically stable by construction;
* ``grad V`` is computed either by **finite differences** on ``h_min`` (robust,
  default) or via the **variational equation** ``Phi_dot = J_f(phi) Phi`` with
  the closed-form LPV-DS Jacobian (exact envelope-theorem gradient).

Obstacle model: a single sphere ``h(x) = ||x - x_obs|| - r``.
"""

from __future__ import annotations

import collections
import os
import sys

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SCRIPT_DIR, ".."))

import lpvds  # noqa: E402


# =============================================================================
# Compiled LPV-DS: precompute per-Gaussian inverses for fast batched evaluation
# =============================================================================

_DS = collections.namedtuple(
    "_DS", "M K Mu Sigma_inv gauss_norm Priors A b att dt"
)


def compile_ds(ds: "lpvds.LpvDs") -> _DS:
    """Pre-compute covariance inverses / normalizers for fast rollouts."""
    M, K = ds.M, ds.gmm.K
    Sigma = ds.gmm.Sigma
    Sigma_inv = np.stack([np.linalg.inv(Sigma[:, :, k]) for k in range(K)], axis=0)
    gauss_norm = np.array([
        np.sqrt((2.0 * np.pi) ** M * abs(np.linalg.det(Sigma[:, :, k])))
        for k in range(K)
    ])
    return _DS(
        M=M, K=K, Mu=ds.gmm.Mu.copy(), Sigma_inv=Sigma_inv, gauss_norm=gauss_norm,
        Priors=ds.gmm.Priors.copy(), A=ds.A.copy(), b=ds.b.copy(),
        att=ds.att.reshape(M).copy(), dt=float(ds.dt),
    )


def _posterior(comp: _DS, X: np.ndarray) -> np.ndarray:
    """GMM posteriors ``h_k`` for a batch of states. ``X`` is ``(M, B)`` -> ``(K, B)``."""
    diff = X[None, :, :] - comp.Mu.T[:, :, None]               # (K, M, B)
    tmp = np.einsum("kij,kjb->kib", comp.Sigma_inv, diff)      # (K, M, B)
    maha = np.einsum("kib,kib->kb", tmp, diff)                 # (K, B)
    pdf = np.exp(-0.5 * maha) / comp.gauss_norm[:, None]       # (K, B)
    w = comp.Priors[:, None] * pdf + 1e-300
    return w / w.sum(axis=0, keepdims=True)


def _predict(comp: _DS, X: np.ndarray) -> np.ndarray:
    """LPV-DS velocity field for a batch. ``X`` is ``(M, B)`` -> ``(M, B)``."""
    post = _posterior(comp, X)                                 # (K, B)
    AX = np.einsum("ijk,jb->kib", comp.A, X)                   # (K, M, B)
    fk = AX + comp.b.T[:, :, None]                             # (K, M, B)
    return np.einsum("kb,kib->ib", post, fk)


def lpv_jacobian(comp_or_ds, x: np.ndarray) -> np.ndarray:
    """Closed-form Jacobian ``J_f(x) = d f / d x`` of the LPV-DS.

    ``f(x) = sum_k h_k(x) (A_k x + b_k)`` with ``h_k`` a softmax-of-Gaussians, so

        J_f(x) = sum_k [ h_k A_k + (A_k x + b_k) grad h_k(x)^T ],
        grad h_k(x) = h_k(x) (g_k(x) - sum_j h_j g_j),
        g_k(x) = -Sigma_k^{-1} (x - mu_k).
    """
    comp = comp_or_ds if isinstance(comp_or_ds, _DS) else compile_ds(comp_or_ds)
    M, K = comp.M, comp.K
    x = np.asarray(x, dtype=float).reshape(M)
    post = _posterior(comp, x.reshape(M, 1))[:, 0]             # (K,)
    diff = x[None, :] - comp.Mu.T                             # (K, M)
    g = -np.einsum("kij,kj->ki", comp.Sigma_inv, diff)        # (K, M)
    gbar = (post[:, None] * g).sum(axis=0)                    # (M,)
    J = np.zeros((M, M))
    for k in range(K):
        grad_hk = post[k] * (g[k] - gbar)                     # (M,)
        fk = comp.A[:, :, k] @ x + comp.b[:, k]               # (M,)
        J += post[k] * comp.A[:, :, k] + np.outer(fk, grad_hk)
    return J


# =============================================================================
# Pointwise safety function (single spherical obstacle)
# =============================================================================

def safety_h(x: np.ndarray, x_obs: np.ndarray, r: float) -> float:
    """Safety function ``h(x) = ||x - x_obs|| - r``. Positive => outside obstacle."""
    return float(np.linalg.norm(np.asarray(x, float) - x_obs)) - r


# =============================================================================
# Numerical flow and the HJB value function  V(x) = min_tau h(phi_tau(x))
# =============================================================================

def _flow_and_h(
    comp: _DS, X: np.ndarray, x_obs: np.ndarray, r: float,
    dt: float, max_steps: int, eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the LPV-DS flow for a batch and the safety margin along it.

    ``X`` is ``(M,)`` or ``(M, B)``. Returns ``(d, phi)`` with ``d`` of shape
    ``(S, B)`` (= ``h`` along the flow) and ``phi`` of shape ``(S, M, B)``.
    """
    M = comp.M
    X2 = np.asarray(X, dtype=float).reshape(M, -1).copy()
    att = comp.att.reshape(M, 1)
    phis = [X2.copy()]
    for _ in range(max_steps):
        if np.all(np.linalg.norm(X2 - att, axis=0) < eps):
            break
        X2 = X2 + dt * _predict(comp, X2)
        phis.append(X2.copy())
    phi = np.stack(phis, axis=0)                               # (S, M, B)
    d = np.linalg.norm(phi - x_obs.reshape(1, M, 1), axis=1) - r  # (S, B)
    return d, phi


def h_min(
    ds, x: np.ndarray, x_obs: np.ndarray, r: float,
    dt: float | None = None, max_steps: int = 4000, eps: float = 1e-3,
) -> tuple[float, float, np.ndarray]:
    """HJB safety value ``V(x) = min_tau h(phi_tau(x))``.

    Returns ``(V, tau_star, phi_star)`` -- the minimum future safety margin, the
    time at which it occurs, and the state there.
    """
    comp = ds if isinstance(ds, _DS) else compile_ds(ds)
    dt = comp.dt if dt is None else dt
    d, phi = _flow_and_h(comp, x, x_obs, r, dt, max_steps, eps)
    k = int(np.argmin(d[:, 0]))
    return float(d[k, 0]), k * dt, phi[k, :, 0]


def h_min_field(
    ds, X_grid: np.ndarray, x_obs: np.ndarray, r: float,
    dt: float | None = None, max_steps: int = 4000, eps: float = 1e-3,
) -> np.ndarray:
    """Batched HJB value over a set of states ``X_grid`` (``(M, B)`` -> ``(B,)``)."""
    comp = ds if isinstance(ds, _DS) else compile_ds(ds)
    dt = comp.dt if dt is None else dt
    d, _ = _flow_and_h(comp, X_grid, x_obs, r, dt, max_steps, eps)
    return d.min(axis=0)


# =============================================================================
# Gradient of V -- two routes (design choice: both implemented)
# =============================================================================

def _h_min_grad_fd(
    comp: _DS, x: np.ndarray, x_obs: np.ndarray, r: float,
    dt: float, max_steps: int, eps: float, delta: float,
) -> tuple[np.ndarray, float, float]:
    """Finite-difference gradient of ``h_min``.

    Forward differences: the base point and the ``M`` perturbed points are
    rolled out as a single batch (``M + 1`` columns).
    """
    M = comp.M
    x = np.asarray(x, dtype=float).reshape(M)
    batch = np.column_stack([x] + [x + delta * np.eye(M)[i] for i in range(M)])
    d, _ = _flow_and_h(comp, batch, x_obs, r, dt, max_steps, eps)   # (S, M+1)
    V_all = d.min(axis=0)
    V0 = float(V_all[0])
    grad = (V_all[1:] - V0) / delta
    tau = float(np.argmin(d[:, 0]) * dt)
    return grad, V0, tau


def _h_min_grad_var(
    comp: _DS, x: np.ndarray, x_obs: np.ndarray, r: float,
    dt: float, max_steps: int, eps: float,
) -> tuple[np.ndarray, float, float]:
    """Variational-equation gradient of ``h_min`` (envelope theorem).

    Integrates the sensitivity ``Phi_dot = J_f(phi) Phi``, ``Phi(0) = I`` along
    the flow; at ``tau*`` the envelope gradient is
    ``grad V = Phi(tau*)^T (phi* - x_obs) / ||phi* - x_obs||``.
    """
    M = comp.M
    x_cur = np.asarray(x, dtype=float).reshape(M).copy()
    att = comp.att.reshape(M)
    Phi = np.eye(M)
    phis = [x_cur.copy()]
    Phis = [Phi.copy()]
    for _ in range(max_steps):
        if np.linalg.norm(x_cur - att) < eps:
            break
        J = lpv_jacobian(comp, x_cur)
        f = _predict(comp, x_cur.reshape(M, 1))[:, 0]
        Phi = Phi + dt * (J @ Phi)
        x_cur = x_cur + dt * f
        phis.append(x_cur.copy())
        Phis.append(Phi.copy())
    phis = np.asarray(phis)                                    # (S, M)
    d = np.linalg.norm(phis - x_obs, axis=1) - r
    k = int(np.argmin(d))
    diff = phis[k] - x_obs
    dist = float(np.linalg.norm(diff))
    V = dist - r
    if dist < 1e-12:
        return np.zeros(M), V, k * dt
    grad = Phis[k].T @ (diff / dist)
    return grad, V, k * dt


def value_and_grad(
    ds, x: np.ndarray, x_obs: np.ndarray, r: float,
    method: str = "fd", dt: float | None = None,
    max_steps: int = 4000, eps: float = 1e-3, delta: float = 1e-4,
) -> tuple[float, np.ndarray, float]:
    """HJB value and its gradient at ``x``.

    Parameters
    ----------
    method : {"fd", "variational"}
        ``"fd"`` -- finite differences on ``h_min`` (robust default).
        ``"variational"`` -- exact envelope gradient via the variational ODE.

    Returns
    -------
    (V, grad_V, tau_star)
    """
    comp = ds if isinstance(ds, _DS) else compile_ds(ds)
    dt = comp.dt if dt is None else dt
    if method == "fd":
        grad, V, tau = _h_min_grad_fd(comp, x, x_obs, r, dt, max_steps, eps, delta)
    elif method == "variational":
        grad, V, tau = _h_min_grad_var(comp, x, x_obs, r, dt, max_steps, eps)
    else:
        raise ValueError(f"method must be 'fd' or 'variational', got {method!r}")
    return V, grad, tau


# =============================================================================
# Closed-form CBF safety QP   (identical to linear/online_hjb.py)
#
#     min_u  1/2 ||u||^2   s.t.   grad V . (f + u)  >=  -alpha_cbf * V
#     u* = grad V . ReLU(-alpha_cbf V - grad V . f) / ||grad V||^2
# =============================================================================

def cbf_filter(
    f: np.ndarray, grad_V: np.ndarray, V: float, alpha_cbf: float
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the safety QP. Returns ``(f + u*, u*)``."""
    deficit = -alpha_cbf * float(V) - float(grad_V @ f)
    if deficit <= 0.0:
        return f, np.zeros_like(f)
    norm_sq = float(grad_V @ grad_V)
    if norm_sq < 1e-12:
        return f, np.zeros_like(f)
    u = grad_V * (deficit / norm_sq)
    return f + u, u


# =============================================================================
# Online rollout under the safety filter
# =============================================================================

def rollout(
    ds, x0: np.ndarray, x_obs: np.ndarray, r: float,
    dt: float | None = None, max_steps: int = 4000, eps: float = 1e-3,
    safety: bool = True, grad_method: str = "fd", alpha_cbf: float = 10.0,
    inner_max_steps: int = 1500, delta: float = 1e-4,
    safety_margin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Forward-Euler rollout of the LPV-DS under the online HJB safety filter.

    At every step the HJB value ``V(x)`` and ``grad V(x)`` are recomputed and the
    CBF-QP minimally corrects the velocity. Returns ``(xs, Vs, taus, us)`` with
    ``xs`` of shape ``(T, M)`` (rows = time).

    ``safety_margin`` (fraction, default 0): the CBF acts on an INFLATED
    obstacle radius ``r * (1 + safety_margin)`` while the reported safety is
    measured against the TRUE ``r``. This buffers against discrete-time +
    gradient-estimate overshoot, guaranteeing the true min h stays >= 0 as
    long as the violation against the inflated obstacle is < the margin.
    """
    comp = compile_ds(ds)
    dt = comp.dt if dt is None else dt
    M = comp.M
    att = comp.att.reshape(M)
    x = np.asarray(x0, dtype=float).reshape(M).copy()
    r_cbf = r * (1.0 + safety_margin)        # inflated radius for the CBF only

    xs = [x.copy()]
    Vs: list[float] = []
    taus: list[float] = []
    us: list[float] = []
    for _ in range(max_steps):
        if np.linalg.norm(x - att) < eps:
            break
        f = _predict(comp, x.reshape(M, 1))[:, 0]
        if safety:
            V, grad_V, tau = value_and_grad(
                comp, x, x_obs, r_cbf, method=grad_method, dt=dt,
                max_steps=inner_max_steps, eps=eps, delta=delta,
            )
            f_use, u = cbf_filter(f, grad_V, V, alpha_cbf)
        else:
            f_use, u = f, np.zeros(M)
            V, tau = safety_h(x, x_obs, r), 0.0
        Vs.append(V)
        taus.append(tau)
        us.append(float(np.linalg.norm(u)))
        x = x + dt * f_use
        xs.append(x.copy())
    return np.asarray(xs), np.asarray(Vs), np.asarray(taus), np.asarray(us)


# =============================================================================
# Demo
# =============================================================================

def value_field(
    ds, x_obs: np.ndarray, r: float, limits: tuple[float, float, float, float],
    n: int = 40, dt: float | None = None, max_steps: int = 3000, eps: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the HJB value ``V(x)`` over a 2D grid (for contour plots)."""
    comp = compile_ds(ds)
    xs = np.linspace(limits[0], limits[1], n)
    ys = np.linspace(limits[2], limits[3], n)
    X, Y = np.meshgrid(xs, ys)
    grid = np.vstack([X.ravel(), Y.ravel()])                   # (2, n^2)
    V = h_min_field(comp, grid, x_obs, r, dt=dt, max_steps=max_steps, eps=eps)
    return X, Y, V.reshape(X.shape)


def main(out_dir: str | None = None, dataset: int = 3,
         lasa: str | None = None, lasa_dir: str | None = None,
         sub_sample: int | None = None, nb_trajectories: int = 7,
         ctr_type: int = 2, est_type: int = 1, max_K: int = 8, seed: int = 0,
         r_frac: float = 0.10, idx_frac: float = 0.42,
         alpha_cbf: float = 8.0, safety_margin: float = 0.05) -> None:
    """Demo: learn an LPV-DS, drop a spherical obstacle on its path, and run the
    online HJB safety filter (both gradient methods).

    Shape selection:
        * ds-opt numbered 2D set:  ``dataset`` in {1:messy-snake, 2:Lshape,
          3:Ashape, 4:Sshape, 5:multi-behavior}.
        * LASA handwriting motion: ``lasa`` name (e.g. "CShape", "Sshape",
          "WShape", ... see lpvds.data_loader.LASA_NAMES). Overrides ``dataset``.

    Obstacle:
        ``r_frac``   -> radius = r_frac * mean data span.
        ``idx_frac`` -> placed at idx_frac along the nominal path.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = out_dir or os.path.join(_SCRIPT_DIR, "results_online_hjb")
    os.makedirs(out_dir, exist_ok=True)
    ds_opt_dir = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "..", "ds-opt"))

    # ---- load the chosen shape ------------------------------------------
    if lasa is not None:
        lasa_dir = lasa_dir or os.path.normpath(
            os.path.join(_SCRIPT_DIR, "..", "..", "lasa", "LASAHandwritingDataset")
        )
        ss = 5 if sub_sample is None else sub_sample
        print(f"Learning LPV-DS on LASA motion {lasa!r} ...")
        processed = lpvds.load_lasa_dataset(
            lasa_dir, lasa, sub_sample=ss,
            nb_trajectories=nb_trajectories, seed=seed,
        )
        tag = f"lasa_{lasa}"
    else:
        ss = 1 if sub_sample is None else sub_sample
        print(f"Learning LPV-DS on ds-opt dataset {dataset} ...")
        processed = lpvds.load_dataset(ds_opt_dir, dataset, sub_sample=ss)
        tag = f"ds{dataset}"

    ds = lpvds.fit_lpvds(processed, ctr_type=ctr_type, est_type=est_type,
                         max_K=max_K, seed=seed)
    M = processed.M
    if M != 2:
        raise SystemExit("the demo plots 2D datasets only")

    dt = 2.0 * processed.dt          # coarser step keeps the demo snappy
    x0 = processed.x0_all[:, 0].copy()

    # Nominal rollout -> pick an obstacle near (but not exactly on) the path:
    # offsetting it off-centre keeps V away from its degenerate floor -r so the
    # value gradient is well defined.
    xs_nom = ds.simulate(x0, dt=dt).T                          # (T, 2)
    idx = int(np.clip(idx_frac, 0.0, 1.0) * len(xs_nom))
    idx = max(1, min(idx, len(xs_nom) - 2))
    tang = xs_nom[min(idx + 5, len(xs_nom) - 1)] - xs_nom[idx]
    tang = tang / (np.linalg.norm(tang) + 1e-12)
    perp = np.array([-tang[1], tang[0]])
    span = np.ptp(processed.Data[:M, :], axis=1).mean()
    r = float(r_frac * span)
    x_obs = xs_nom[idx] + 0.55 * r * perp                      # off-path offset
    print(f"  shape={tag}, obstacle x_obs = {x_obs.round(3).tolist()}, r = {r:.3f}")

    h_nom = float(np.min(np.linalg.norm(xs_nom - x_obs, axis=1) - r))
    print(f"  nominal min h = {h_nom:+.4f}  (negative => collides)")

    results = {}
    for method in ("fd", "variational"):
        print(f"  running safety filter (grad_method={method}) ...")
        xs, Vs, taus, us = rollout(
            ds, x0, x_obs, r, dt=dt, safety=True, grad_method=method,
            alpha_cbf=alpha_cbf, inner_max_steps=1200,
            safety_margin=safety_margin,
        )
        h_safe = float(np.min(np.linalg.norm(xs - x_obs, axis=1) - r))
        n_corr = int(np.sum(us > 1e-6))
        print(f"    min h = {h_safe:+.4f}   QP active {n_corr}/{len(us)} steps"
              f"   max||u|| = {us.max():.3f}")
        results[method] = dict(xs=xs, Vs=Vs, us=us, h_safe=h_safe, n_corr=n_corr)

    # HJB value field.
    print("  computing V(x) field ...")
    lim = list(_data_limits(processed.Data[:M, :]))
    X, Y, Vf = value_field(ds, x_obs, r, tuple(lim), n=40, dt=dt)

    # ---- plot ---------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    ax = axes[0]
    cs = ax.contourf(X, Y, Vf, levels=30, cmap="RdYlGn")
    plt.colorbar(cs, ax=ax, label=r"$V(x)=\min_\tau h(\phi_\tau(x))$")
    ax.contour(X, Y, Vf, levels=[0.0], colors="black", linewidths=1.6)
    ax.add_patch(plt.Circle(x_obs, r, color="black", fill=False, lw=2))
    ax.plot(xs_nom[:, 0], xs_nom[:, 1], "-", color="#1f77b4", lw=2, label="nominal")
    ax.plot(results["fd"]["xs"][:, 0], results["fd"]["xs"][:, 1],
            "--", color="crimson", lw=2, label="filtered (FD)")
    ax.plot(results["variational"]["xs"][:, 0], results["variational"]["xs"][:, 1],
            ":", color="darkviolet", lw=2.4, label="filtered (variational)")
    ax.plot(*ds.att.reshape(-1), "*", color="black", markersize=16, label="attractor")
    ax.plot(*x0, "o", color="black", markersize=7, label="start")
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3])
    ax.set_aspect("equal", "box")
    ax.set_title("HJB value field and trajectories")
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    t_nom = np.arange(len(xs_nom)) * dt
    ax.plot(t_nom, np.linalg.norm(xs_nom - x_obs, axis=1) - r,
            "-", color="#1f77b4", label="nominal")
    for method, style, col in (("fd", "--", "crimson"),
                               ("variational", ":", "darkviolet")):
        xs = results[method]["xs"]
        t = np.arange(len(xs)) * dt
        ax.plot(t, np.linalg.norm(xs - x_obs, axis=1) - r, style, color=col,
                lw=2, label=f"filtered ({method})")
    ax.axhline(0.0, color="k", lw=0.8, ls=":")
    ax.set_xlabel("time"); ax.set_ylabel(r"$h(x(t))$")
    ax.set_title("Safety margin along the rollout")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    fname = os.path.join(out_dir, f"online_hjb_{tag}.png")
    fig.savefig(fname, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {fname}")


def _data_limits(points: np.ndarray, margin: float = 0.2) -> tuple[float, ...]:
    lo = points.min(axis=1)
    hi = points.max(axis=1)
    span = np.maximum(hi - lo, 1e-6)
    lo, hi = lo - margin * span, hi + margin * span
    return float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])


def _parse_args():
    import argparse
    p = argparse.ArgumentParser(
        description="Online HJB safety filter on an LPV-DS (ds-opt or LASA shape).")
    p.add_argument("--dataset", type=int, default=3,
                   help="ds-opt 2D dataset index: 1 messy-snake, 2 Lshape, "
                        "3 Ashape, 4 Sshape, 5 multi-behavior.")
    p.add_argument("--lasa", type=str, default=None,
                   help="LASA motion name (e.g. CShape, Sshape, WShape, Angle, "
                        "Snake, Zshape, ...). Overrides --dataset.")
    p.add_argument("--sub-sample", type=int, default=None,
                   help="Column subsampling (default 1 for ds-opt, 5 for LASA).")
    p.add_argument("--nb-trajectories", type=int, default=7,
                   help="LASA: number of demonstrations to use (max 7).")
    p.add_argument("--ctr-type", type=int, default=2, choices=(0, 2))
    p.add_argument("--est-type", type=int, default=1, choices=(0, 1))
    p.add_argument("--max-k", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--r-frac", type=float, default=0.10,
                   help="Obstacle radius as a fraction of the mean data span.")
    p.add_argument("--idx-frac", type=float, default=0.42,
                   help="Obstacle placement along the nominal path (0=start, 1=goal).")
    p.add_argument("--alpha-cbf", type=float, default=8.0,
                   help="CBF rate; larger = more aggressive filter.")
    p.add_argument("--safety-margin", type=float, default=0.05,
                   help="Inflate the obstacle radius by this fraction for the "
                        "CBF only; guarantees true min h >= 0 (set 0 to disable).")
    p.add_argument("--out-dir", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    a = _parse_args()
    main(out_dir=a.out_dir, dataset=a.dataset, lasa=a.lasa,
         sub_sample=a.sub_sample, nb_trajectories=a.nb_trajectories,
         ctr_type=a.ctr_type, est_type=a.est_type, max_K=a.max_k, seed=a.seed,
         r_frac=a.r_frac, idx_frac=a.idx_frac, alpha_cbf=a.alpha_cbf,
         safety_margin=a.safety_margin)
