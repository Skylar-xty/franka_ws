"""Online HJB safety filter for linear DS  ẋ = A (x - x*),  A Hurwitz.

Two regimes are supported:

  (a) Pure radial decay (A = -α I).
      Trajectory is a straight line; substitute u = e^{-ατ} to turn the
      inner minimisation into a 1-D quadratic in u with a closed-form
      vertex / clipped-vertex solution.  No grid, no Newton.

  (b) General Hurwitz A.
      Closed-form trajectory φ_τ(x) = x* + e^{Aτ} (x - x*) via matrix
      exponential.  Inner minimisation is a sum of complex exponentials,
      so we fall back to grid + Newton on  d/dτ ||φ_τ - x_obs||^2 = 0.

In both cases the Lyapunov sandwich  c1‖x-x*‖² ≤ V_lyap(x) ≤ c2‖x-x*‖²
gives a finite horizon
        T*(x) = (2/α) log( √κ(P) ‖x-x*‖ / ε )
inside which the minimiser must lie.

The safety filter then projects  f(x) = A(x-x*)  onto  {f' : ∇V·f' ≥ 0}
in closed form (single linear constraint).
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


# =============================================================================
# Lyapunov: solve A^T P + P A = -Q for P (used for T* and value fields)
# =============================================================================

def lyap_PQ(A, Q=None, alpha=None):
    """Return (P, alpha, c1, c2) for V_lyap(x) = (x-x*)^T P (x-x*).

    If `alpha` is supplied we set Q = alpha * P (so V̇ ≤ -α V holds with
    equality of the achieved decay rate).  Otherwise Q = I and α is
    derived from the Rayleigh bound  α = λmin(Q)/λmax(P).
    """
    n = A.shape[0]
    if alpha is not None:
        # solve A^T P + P A + α P = 0  →  Ã = A + (α/2) I, then standard Lyap
        A_shift = A + 0.5 * alpha * np.eye(n)
        P = la.solve_continuous_lyapunov(A_shift.T, -np.eye(n))
        Q_eff = alpha * P
        achieved_alpha = float(alpha)
    else:
        Q = np.eye(n) if Q is None else np.asarray(Q, float)
        P = la.solve_continuous_lyapunov(A.T, -Q)
        Q_eff = Q
        eigP = np.linalg.eigvalsh(0.5 * (P + P.T))
        eigQ = np.linalg.eigvalsh(0.5 * (Q_eff + Q_eff.T))
        achieved_alpha = float(eigQ.min() / eigP.max())
    eigP = np.linalg.eigvalsh(0.5 * (P + P.T))
    c1 = float(eigP.min())
    c2 = float(eigP.max())
    return P, achieved_alpha, c1, c2


# =============================================================================
# Linear DS: dynamics, flow, jacobian
# =============================================================================

def lin_f(x, x_star, A):
    return (A @ (x - x_star).T).T if x.ndim > 1 else A @ (x - x_star)


def lin_flow(x, x_star, A, tau):
    """φ_τ(x) = x* + e^{A τ} (x - x*).  τ scalar; x is (n,)."""
    return x_star + la.expm(A * float(tau)) @ (x - x_star)


def lin_flow_grid(x, x_star, A, taus):
    """Vectorised over a τ-grid.  Returns (K, n)."""
    return np.stack([lin_flow(x, x_star, A, t) for t in taus], axis=0)


def lin_jacobian(A, tau):
    """∂φ_τ/∂x = e^{A τ}."""
    return la.expm(A * float(tau))


def time_to_eq(x, x_star, alpha, c1, c2, eps):
    r0 = float(np.linalg.norm(x - x_star))
    if r0 <= eps:
        return 0.0
    return float((2.0 / alpha) * np.log(np.sqrt(c2 / c1) * r0 / eps))


# =============================================================================
# Pointwise safety function
# =============================================================================

def h(x, x_obs, r):
    """Safety function:  h(x) = ‖x - x_obs‖ - r.   Positive ⇒ outside obstacle."""
    return float(np.linalg.norm(x - x_obs)) - r


# =============================================================================
# Inner optimization:  τ*(x) = argmin_{τ ∈ [0, T*]} ‖φ_τ(x) - x_obs‖²
# =============================================================================

def is_pure_decay(A, tol=1e-10):
    n = A.shape[0]
    if A.shape != (n, n):
        return False
    diag = float(A[0, 0])
    if diag >= 0:
        return False
    return np.allclose(A, diag * np.eye(n), atol=tol)


def _tau_star_pure_decay(x, x_star, x_obs, alpha, eps):
    """Closed form for A = -α I.  Reparam τ → u = e^{-ατ} reduces inner
    objective to a quadratic  g(u) = a u² + b u + c  on [u_min, 1]."""
    d_star = x - x_star
    a = float(d_star @ d_star)
    if a < 1e-16:
        return 0.0
    b = 2.0 * float(d_star @ (x_star - x_obs))
    T_star = float(np.log(np.sqrt(a) / eps) / alpha)
    u_min = float(np.exp(-alpha * T_star))
    u_star = float(np.clip(-b / (2.0 * a), u_min, 1.0))
    return -np.log(max(u_star, 1e-300)) / alpha


def _gprime(tau, x, x_star, A, x_obs):
    """d/dτ ‖φ_τ - x_obs‖² = 2 (φ_τ - x_obs) · f(φ_τ)."""
    phi = lin_flow(x, x_star, A, tau)
    f = A @ (phi - x_star)
    return 2.0 * float((phi - x_obs) @ f)


def _tau_star_general(x, x_star, A, x_obs, r, alpha, c1, c2,
                     eps=1e-3, K=300, n_newton=4, tau_warm=None):
    """Grid search + Newton refinement on g'(τ) = 0."""
    T_star = time_to_eq(x, x_star, alpha, c1, c2, eps)
    if T_star <= 0.0:
        return 0.0
    taus = np.linspace(0.0, T_star, K)
    g_grid = np.array([
        float((lin_flow(x, x_star, A, t) - x_obs) @
              (lin_flow(x, x_star, A, t) - x_obs)) - r * r
        for t in taus])
    tau = float(taus[int(np.argmin(g_grid))])
    if tau_warm is not None and 0.0 <= tau_warm <= T_star:
        phi_w = lin_flow(x, x_star, A, tau_warm)
        if float((phi_w - x_obs) @ (phi_w - x_obs)) - r * r <= g_grid.min() + 1e-6:
            tau = float(tau_warm)
    h_fd = max(1e-5, T_star * 1e-6)
    for _ in range(n_newton):
        gp = _gprime(tau, x, x_star, A, x_obs)
        if abs(gp) < 1e-12:
            break
        gpp = (_gprime(tau + h_fd, x, x_star, A, x_obs)
               - _gprime(tau - h_fd, x, x_star, A, x_obs)) / (2 * h_fd)
        if abs(gpp) < 1e-12:
            break
        tau_new = float(np.clip(tau - gp / gpp, 0.0, T_star))
        if abs(tau_new - tau) < 1e-9:
            return tau_new
        tau = tau_new
    return tau


def tau_star(x, x_star, A, x_obs, r,
             alpha=None, c1=None, c2=None, eps=1e-3, K=300,
             n_newton=4, tau_warm=None):
    """Solve the inner optimization
            τ*(x) = argmin_{τ ∈ [0, T*(x)]} ‖φ_τ(x) - x_obs‖.
    Auto-routes to the closed-form quadratic-in-u path when A = -α I."""
    if is_pure_decay(A):
        return _tau_star_pure_decay(x, x_star, x_obs, -float(A[0, 0]), eps)
    if alpha is None or c1 is None or c2 is None:
        _, alpha, c1, c2 = lyap_PQ(A)
    return _tau_star_general(x, x_star, A, x_obs, r, alpha, c1, c2,
                             eps=eps, K=K, n_newton=n_newton, tau_warm=tau_warm)


# =============================================================================
# Value function  V(x) = h_min(x)  and its gradient ∇_x h_min(x)
# =============================================================================

def h_min(x, x_star, A, x_obs, r,
          alpha=None, c1=None, c2=None, eps=1e-3, K=300,
          n_newton=4, tau_warm=None):
    """V(x) = min_{τ ∈ [0, T*]} h(φ_τ(x)) = h(φ_{τ*(x)}(x)).

    The HJB safety value: minimum future safety margin under nominal flow."""
    tau = tau_star(x, x_star, A, x_obs, r, alpha=alpha, c1=c1, c2=c2,
                   eps=eps, K=K, n_newton=n_newton, tau_warm=tau_warm)
    phi = lin_flow(x, x_star, A, tau)
    return h(phi, x_obs, r)


def h_min_grad(x, x_star, A, x_obs, r,
               alpha=None, c1=None, c2=None, eps=1e-3, K=300,
               n_newton=4, tau_warm=None):
    """∇_x h_min(x) via the envelope theorem:

        ∇_x h_min(x) = (∂φ_τ*/∂x)^T · (φ_τ* - x_obs)/‖φ_τ* - x_obs‖

    where ∂φ_τ/∂x = e^{Aτ}.  At τ* (a stationary point of the inner
    problem), the τ-derivative term vanishes, leaving only the x-derivative."""
    tau = tau_star(x, x_star, A, x_obs, r, alpha=alpha, c1=c1, c2=c2,
                   eps=eps, K=K, n_newton=n_newton, tau_warm=tau_warm)
    phi = lin_flow(x, x_star, A, tau)
    diff = phi - x_obs
    dist = float(np.linalg.norm(diff))
    if dist < 1e-12:
        return np.zeros_like(x)
    J = lin_jacobian(A, tau)
    return J.T @ (diff / dist)


# =============================================================================
# CBF-style safety QP (closed form)
#
#     min_u   ½ ‖u‖²
#     s.t.    ∇V(x)ᵀ (f(x) + u)  ≥  -α_cbf · V(x)
#
# KKT solution (single linear constraint):
#     u* = ∇V · ReLU(-α_cbf V - ∇Vᵀ f) / ‖∇V‖²
# When V(x) < 0 the RHS is positive even for ∇Vᵀ f = 0, so the filter
# *actively pulls toward the safe set* at rate α_cbf · |V|.
# When V(x) > 0 the filter is permissive: V may decrease at rate up to
# α_cbf V before the QP intervenes (standard CBF relaxation).
# =============================================================================

def cbf_filter(f, gradV, V, alpha_cbf):
    """Solve the safety QP.  Returns (f + u*, u*)."""
    deficit = -alpha_cbf * float(V) - float(gradV @ f)
    if deficit <= 0.0:
        return f, np.zeros_like(f)
    norm_sq = float(gradV @ gradV)
    if norm_sq < 1e-12:
        return f, np.zeros_like(f)
    u = gradV * (deficit / norm_sq)
    return f + u, u


# =============================================================================
# Online rollout
# =============================================================================

def rollout(x0, x_star, A, x_obs, r,
            dt=0.01, T=80.0, eps=1e-3, safety=True, K=300, alpha_cbf=1.0):
    """Forward-Euler rollout.

    When safety=True, at every step we solve the CBF QP
        u*(x) = argmin ½‖u‖²  s.t.  ∇V(x)·(f+u) ≥ -α_cbf · V(x)
    and integrate ẋ = f(x) + u*(x).
    """
    P, alpha, c1, c2 = lyap_PQ(A)
    n_steps = int(round(T / dt))
    n = x0.shape[0]
    xs = np.zeros((n_steps + 1, n))
    Vs = np.zeros(n_steps + 1)
    taus = np.zeros(n_steps + 1)
    us = np.zeros(n_steps + 1)
    x = np.asarray(x0, dtype=float).copy()
    xs[0] = x
    tau_prev = None
    end = n_steps
    for k in range(n_steps):
        f = A @ (x - x_star)
        if safety:
            tau_s = tau_star(x, x_star, A, x_obs, r,
                             alpha=alpha, c1=c1, c2=c2,
                             eps=eps, K=K, tau_warm=tau_prev)
            phi = lin_flow(x, x_star, A, tau_s)
            V = h(phi, x_obs, r)
            diff = phi - x_obs
            dist = float(np.linalg.norm(diff))
            gV = (lin_jacobian(A, tau_s).T @ (diff / max(dist, 1e-12))
                  if dist > 1e-12 else np.zeros_like(x))
            f_use, u = cbf_filter(f, gV, V, alpha_cbf)
            Vs[k] = V
            taus[k] = tau_s
            us[k] = float(np.linalg.norm(u))
            tau_prev = tau_s
        else:
            f_use = f
            Vs[k] = h(x, x_obs, r)
        x = x + dt * f_use
        xs[k + 1] = x
        if np.linalg.norm(x - x_star) < eps:
            end = k + 1
            break
    return xs[: end + 1], Vs[: end + 1], taus[: end + 1], us[: end + 1]


# =============================================================================
# Demo
# =============================================================================

def _value_field(x_star, A, x_obs, r, bbox, alpha, c1, c2, n=60, eps=1e-3, K=200):
    xs = np.linspace(bbox[0], bbox[1], n)
    ys = np.linspace(bbox[2], bbox[3], n)
    X, Y = np.meshgrid(xs, ys)
    V = np.zeros_like(X)
    for i in range(n):
        for j in range(n):
            x = np.array([X[i, j], Y[i, j]])
            V[i, j] = h_min(x, x_star, A, x_obs, r,
                            alpha=alpha, c1=c1, c2=c2, eps=eps, K=K)
    return X, Y, V


def _run_one_case(name, A, x0, x_obs, r, x_star, out_dir, T=40.0, dt=0.01):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 60)
    print(f"Case: {name}")
    print(f"A =\n{A}")
    eig = np.linalg.eigvals(A)
    print(f"eig(A) = {eig}")
    print(f"x0 = {x0.tolist()}, goal = {x_star.tolist()}, "
          f"obs = {x_obs.tolist()}, r = {r}")
    P, alpha, c1, c2 = lyap_PQ(A)
    print(f"Lyapunov: α = {alpha:.4f}, c1 = {c1:.4f}, c2 = {c2:.4f}, "
          f"√κ(P) = {np.sqrt(c2/c1):.4f}")
    print(f"Pure-decay shortcut available? {is_pure_decay(A)}")

    V0 = h_min(x0, x_star, A, x_obs, r, alpha=alpha, c1=c1, c2=c2)
    gV0 = h_min_grad(x0, x_star, A, x_obs, r, alpha=alpha, c1=c1, c2=c2)
    tau0 = tau_star(x0, x_star, A, x_obs, r, alpha=alpha, c1=c1, c2=c2)
    f0 = A @ (x0 - x_star)
    print(f"V(x0)         = {V0:+.4f}   (>0 means nominal is safe)")
    print(f"∇V(x0)        = [{gV0[0]:+.4f}, {gV0[1]:+.4f}]")
    print(f"τ*(x0)        = {tau0:.3f}")
    print(f"∇V·f at x0   = {float(gV0 @ f0):+.4f}")

    xs_nom, _, _, _ = rollout(x0, x_star, A, x_obs, r,
                              dt=dt, T=T, safety=False)
    xs_safe, Vs, taus, us = rollout(x0, x_star, A, x_obs, r,
                                    dt=dt, T=T, safety=True, alpha_cbf=10.0)
    h_nom = float((np.linalg.norm(xs_nom-x_obs, axis=1)-r).min())
    h_safe = float((np.linalg.norm(xs_safe-x_obs, axis=1)-r).min())
    print(f"\nmin h, nominal      = {h_nom:+.4f}")
    print(f"min h, with filter  = {h_safe:+.4f}  "
          f"(QP active steps {int((us>1e-6).sum())}/{len(us)},  "
          f"max ‖u‖ = {us.max():.3f})")

    bbox = (-2.5, 2.5, -2.5, 2.5)
    print("Computing V(x) field ...")
    X, Y, Vf = _value_field(x_star, A, x_obs, r, bbox, alpha, c1, c2,
                            n=50, eps=1e-3, K=150)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax = axes[0]
    cs = ax.contourf(X, Y, Vf, levels=30, cmap="RdYlGn")
    plt.colorbar(cs, ax=ax, label=r"$V(x)$")
    ax.contour(X, Y, Vf, levels=[0.0], colors="black", linewidths=1.5)
    ax.add_patch(plt.Circle(x_obs, r, color="black", fill=False, linewidth=2))
    ax.plot(*x_star, "k*", markersize=14, label="goal")
    ax.plot(*x0, "bo", markersize=8, label="$x_0$")
    ax.plot(xs_nom[:, 0], xs_nom[:, 1], "g-", lw=1.5, label="nominal")
    ax.plot(xs_safe[:, 0], xs_safe[:, 1], "b--", lw=1.5, label="with filter")
    ax.set_xlim(bbox[0], bbox[1]); ax.set_ylim(bbox[2], bbox[3])
    ax.set_aspect("equal")
    ax.set_title(f"{name}\n$V$ field, contour $V=0$")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(np.arange(len(xs_nom))*dt, np.linalg.norm(xs_nom-x_obs, axis=1)-r,
            "g-",  label="nominal")
    ax.plot(np.arange(len(xs_safe))*dt, np.linalg.norm(xs_safe-x_obs, axis=1)-r,
            "b--", label="with filter")
    ax.axhline(0.0, color="k", lw=0.8, ls=":")
    ax.set_xlabel("time"); ax.set_ylabel(r"$h(x)$")
    ax.set_title("Safety margin"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fname = out / f"linear_{name.replace(' ', '_')}.png"
    fig.savefig(fname, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Plot saved: {fname}")
    return {"name": name, "h_nom": h_nom, "h_safe": h_safe,
            "n_corrections": int((us > 1e-6).sum())}


def plot_h_min_and_grad(name, A, x_star, x_obs, r, out_dir,
                        bbox=(-2.5, 2.5, -2.5, 2.5), n=60, eps=1e-3, K=200):
    """Visualise h_min(x) (contours) and ∇_x h_min(x) (3D surface)."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)

    P, alpha, c1, c2 = lyap_PQ(A)
    xs = np.linspace(bbox[0], bbox[1], n)
    ys = np.linspace(bbox[2], bbox[3], n)
    X, Y = np.meshgrid(xs, ys)

    V    = np.zeros_like(X)
    GVx  = np.zeros_like(X)
    GVy  = np.zeros_like(X)
    for i in range(n):
        for j in range(n):
            x = np.array([X[i, j], Y[i, j]])
            V[i, j] = h_min(x, x_star, A, x_obs, r,
                            alpha=alpha, c1=c1, c2=c2, eps=eps, K=K)
            gV = h_min_grad(x, x_star, A, x_obs, r,
                            alpha=alpha, c1=c1, c2=c2, eps=eps, K=K)
            GVx[i, j], GVy[i, j] = gV[0], gV[1]
    GMag = np.sqrt(GVx ** 2 + GVy ** 2)

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16, 6.5))

    # --- Panel 1: h_min(x) as filled contours with V=0 border ----------------
    ax1 = fig.add_subplot(1, 2, 1)
    levels = np.linspace(V.min(), V.max(), 30)
    cs = ax1.contourf(X, Y, V, levels=levels, cmap="RdYlGn")
    plt.colorbar(cs, ax=ax1, label=r"$h_{\min}(x)$")
    # extra contour lines for shape readability
    ax1.contour(X, Y, V, levels=12, colors="k", linewidths=0.4, alpha=0.5)
    # zero-level set boundary (border between safe and unsafe)
    ax1.contour(X, Y, V, levels=[0.0], colors="black", linewidths=2.0)
    ax1.add_patch(plt.Circle(x_obs, r, color="black", fill=False, linewidth=2))
    ax1.plot(*x_star, "k*", markersize=14, label="goal")
    # gradient quiver overlay (subsampled) so direction is visible
    s = max(1, n // 18)
    ax1.quiver(X[::s, ::s], Y[::s, ::s], GVx[::s, ::s], GVy[::s, ::s],
               color="white", alpha=0.85, scale=20, width=0.003)
    ax1.set_xlim(bbox[0], bbox[1]); ax1.set_ylim(bbox[2], bbox[3])
    ax1.set_aspect("equal")
    ax1.set_title(r"$h_{\min}(x)$ contours, black = $\{h_{\min}=0\}$ border"
                  "\n(white arrows: $\\nabla h_{\\min}$)")
    ax1.legend(loc="lower left", fontsize=9); ax1.grid(alpha=0.3)

    # --- Panel 2: ‖∇h_min(x)‖ as 3D surface ---------------------------------
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    surf = ax2.plot_surface(X, Y, GMag, cmap="viridis",
                            linewidth=0, antialiased=True, alpha=0.92)
    fig.colorbar(surf, ax=ax2, shrink=0.6, pad=0.08,
                 label=r"$\|\nabla h_{\min}(x)\|$")
    ax2.set_xlabel("$x_1$"); ax2.set_ylabel("$x_2$")
    ax2.set_zlabel(r"$\|\nabla h_{\min}\|$")
    ax2.set_title(r"$\|\nabla h_{\min}(x)\|$  (envelope-theorem gradient)"
                  "\n3D surface over state space")
    ax2.view_init(elev=30, azim=-60)

    fig.suptitle(f"{name}: HJB safety value and its gradient",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fname = out / f"linear_{name}_h_min_field.png"
    fig.savefig(fname, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"✓ Plot saved: {fname}")
    return fname


def main(out_dir="./results_online_hjb"):
    x_star = np.array([0.0, 0.0])
    # x_obs = np.array([1.0, 0.1])
    # r = 0.25
    x_obs = np.array([1.6, -0.5])   # 卡在 trajectory 第一段下行路径上
    r = 0.30
    x0 = np.array([2.0, 0.0])

    # Single case: pure radial decay (A = -α I), exercising the closed-form
    # quadratic-in-u shortcut.
    # cases = [("pure_decay", -0.5 * np.eye(2))]
    cases = [
        ("pure_decay", -0.5 * np.eye(2)),
        ("rotated",    np.array([[-0.5,  1.0],
                                [-1.0, -0.5]])),
    ]

    summary = []
    for name, A in cases:
        res = _run_one_case(name, A, x0, x_obs, r, x_star, out_dir)
        # plot_h_min_and_grad(name, A, x_star, x_obs, r, out_dir)
        summary.append(res)

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"{'case':22s}  {'nominal':>9s}  {'+filter':>9s}  {'corrects':>9s}")
    for s in summary:
        print(f"  {s['name']:20s}  {s['h_nom']:+9.4f}  {s['h_safe']:+9.4f}  "
              f"{s['n_corrections']:9d}")
    return summary


if __name__ == "__main__":
    main()
