"""Online HJB safety filter for the 2-D spiral DS.

Spiral dynamics:
    A = [[-σ,  ω],
         [-ω, -σ]]
    f(x) = A (x - x*)

Closed-form flow:
    φ_τ(x0) = x* + e^(-στ) R(-ωτ) (x0 - x*)
    R(α) = [[cos α, -sin α], [sin α, cos α]]

HJB value function (viability of obstacle ball):
    h(x)     = ||x - x_obs|| - r          # safety margin (positive = safe)
    h_min(x) = min_{τ ∈ [0, T*]} h(φ_τ(x))
    T*(x)    = (1/σ) log(||x - x*|| / ε)  # Lyapunov-derived horizon

h_min is the unique viscosity solution of the stationary HJ-VI
    min{ ∇h_min · f ,  h - h_min } = 0.

CBF-style safety filter at every control step:
    min_u ½‖u‖²   s.t.   ∇h_min(x) · (f(x) + u) ≥ -α_cbf · h_min(x)
Closed form:
    u* = ∇h_min · ReLU(-α_cbf h_min - ∇h_min·f) / ‖∇h_min‖²
Then  ẋ = f(x) + u*(x).
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


# =============================================================================
# Spiral DS: dynamics, flow, jacobian
# =============================================================================

def spiral_f(x, x_star, sigma, omega):
    """f(x) = A(x - x*).  x: (..., 2)."""
    d = x - x_star
    return np.stack([-sigma * d[..., 0] + omega * d[..., 1],
                     -omega * d[..., 0] - sigma * d[..., 1]], axis=-1)


def spiral_flow(x0, x_star, sigma, omega, tau):
    """Analytic flow φ_τ(x0).  τ may be scalar or shape-(K,)."""
    d = x0 - x_star
    decay = np.exp(-sigma * tau)
    c = np.cos(omega * tau)
    s = np.sin(omega * tau)
    rx = c * d[..., 0] + s * d[..., 1]
    ry = -s * d[..., 0] + c * d[..., 1]
    return np.stack([x_star[0] + decay * rx,
                     x_star[1] + decay * ry], axis=-1)


def spiral_jacobian(sigma, omega, tau):
    """∂φ_τ/∂x = e^(-στ) R(-ωτ).  Returns (2, 2)."""
    decay = float(np.exp(-sigma * tau))
    c = float(np.cos(omega * tau))
    s = float(np.sin(omega * tau))
    return decay * np.array([[c, s], [-s, c]])


def time_to_eq(x, x_star, sigma, eps):
    r0 = float(np.linalg.norm(x - x_star))
    if r0 <= eps:
        return 0.0
    return float(np.log(r0 / eps) / sigma)


# =============================================================================
# Pointwise safety function
# =============================================================================

def h(x, x_obs, r):
    """h(x) = ||x - x_obs|| - r.   Positive ⇒ outside obstacle."""
    return float(np.linalg.norm(x - x_obs)) - r


# =============================================================================
# Inner optimization:  τ*(x) = argmin_{τ ∈ [0, T*]} ‖φ_τ(x) - x_obs‖²
# Grid search + Newton refinement (transcendental, no closed form for spiral).
# =============================================================================

def _g_squared(tau, x, x_star, x_obs, r, sigma, omega):
    phi = spiral_flow(x, x_star, sigma, omega, tau)
    return np.sum((phi - x_obs) ** 2, axis=-1) - r * r


def _gprime(tau, x, x_star, x_obs, sigma, omega):
    """d/dτ ||φ_τ - x_obs||² = 2 (φ - x_obs) · f(φ)."""
    phi = spiral_flow(x, x_star, sigma, omega, tau)
    f = spiral_f(phi, x_star, sigma, omega)
    return 2.0 * float(np.sum((phi - x_obs) * f, axis=-1))


def tau_star(x, x_star, x_obs, r, sigma, omega,
             eps=1e-3, K=300, n_newton=4, tau_warm=None):
    """Solve  τ*(x) = argmin_{τ ∈ [0, T*(x)]} ‖φ_τ(x) - x_obs‖.

    Coarse grid (K points) handles the multiple local minima from the
    rotation; Newton refines on g'(τ) = 0.  τ_warm warm-starts to keep
    the optimizer on the same branch across rollout steps.
    """
    T_star = time_to_eq(x, x_star, sigma, eps)
    if T_star <= 0.0:
        return 0.0

    tau_grid = np.linspace(0.0, T_star, K)
    g_grid = _g_squared(tau_grid, x, x_star, x_obs, r, sigma, omega)
    i = int(np.argmin(g_grid))
    tau = float(tau_grid[i])

    if tau_warm is not None and 0.0 <= tau_warm <= T_star:
        if _g_squared(tau_warm, x, x_star, x_obs, r, sigma, omega) <= g_grid[i] + 1e-6:
            tau = float(tau_warm)

    h_fd = max(1e-5, T_star * 1e-6)
    for _ in range(n_newton):
        gp = _gprime(tau, x, x_star, x_obs, sigma, omega)
        if abs(gp) < 1e-12:
            break
        gpp = (_gprime(tau + h_fd, x, x_star, x_obs, sigma, omega)
               - _gprime(tau - h_fd, x, x_star, x_obs, sigma, omega)) / (2 * h_fd)
        if abs(gpp) < 1e-12:
            break
        tau_new = float(np.clip(tau - gp / gpp, 0.0, T_star))
        if abs(tau_new - tau) < 1e-9:
            return tau_new
        tau = tau_new
    return tau


# =============================================================================
# Value function  V(x) = h_min(x)  and its gradient ∇_x h_min(x)
# =============================================================================

def h_min(x, x_star, x_obs, r, sigma, omega,
          eps=1e-3, K=300, n_newton=4, tau_warm=None):
    """V(x) = min_{τ ∈ [0, T*]} h(φ_τ(x)) = h(φ_{τ*(x)}(x))."""
    tau = tau_star(x, x_star, x_obs, r, sigma, omega,
                   eps=eps, K=K, n_newton=n_newton, tau_warm=tau_warm)
    phi = spiral_flow(x, x_star, sigma, omega, tau)
    return h(phi, x_obs, r)


def h_min_grad(x, x_star, x_obs, r, sigma, omega,
               eps=1e-3, K=300, n_newton=4, tau_warm=None):
    """∇_x h_min via envelope theorem:
        ∇_x h_min = (∂φ_τ*/∂x)^T · (φ_τ* - x_obs)/‖φ_τ* - x_obs‖
    where ∂φ_τ/∂x = e^(-στ) R(-ωτ)."""
    tau = tau_star(x, x_star, x_obs, r, sigma, omega,
                   eps=eps, K=K, n_newton=n_newton, tau_warm=tau_warm)
    phi = spiral_flow(x, x_star, sigma, omega, tau)
    diff = phi - x_obs
    dist = float(np.linalg.norm(diff))
    if dist < 1e-12:
        return np.zeros_like(x)
    J = spiral_jacobian(sigma, omega, tau)
    return J.T @ (diff / dist)


# =============================================================================
# CBF safety QP (closed form)
#
#     min_u   ½ ‖u‖²
#     s.t.    ∇V(x)ᵀ (f(x) + u)  ≥  -α_cbf · V(x)
#
# Closed form (single linear constraint, KKT):
#     u* = ∇V · ReLU(-α_cbf V - ∇Vᵀ f) / ‖∇V‖²
# When V(x) < 0 the RHS is positive even for ∇Vᵀ f = 0, so the filter
# *actively pulls toward the safe set* at rate α_cbf · |V|.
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

def rollout(x0, x_star, x_obs, r, sigma, omega,
            dt=0.01, T=40.0, eps=1e-3, safety=True, K=300, alpha_cbf=10.0):
    """Forward-Euler rollout.

    When safety=True, at every step we solve the CBF QP
        u*(x) = argmin ½‖u‖²  s.t.  ∇h_min(x)·(f+u) ≥ -α_cbf · h_min(x)
    and integrate ẋ = f(x) + u*(x).
    """
    n_steps = int(round(T / dt))
    xs = np.zeros((n_steps + 1, 2))
    Vs = np.zeros(n_steps + 1)
    taus = np.zeros(n_steps + 1)
    us = np.zeros(n_steps + 1)
    x = np.asarray(x0, dtype=float).copy()
    xs[0] = x
    tau_prev = None
    end = n_steps
    for k in range(n_steps):
        f = spiral_f(x, x_star, sigma, omega)
        if safety:
            tau_s = tau_star(x, x_star, x_obs, r, sigma, omega,
                             eps=eps, K=K, tau_warm=tau_prev)
            phi = spiral_flow(x, x_star, sigma, omega, tau_s)
            V = h(phi, x_obs, r)
            diff = phi - x_obs
            dist = float(np.linalg.norm(diff))
            gV = (spiral_jacobian(sigma, omega, tau_s).T @ (diff / max(dist, 1e-12))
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
# Visualization helpers
# =============================================================================

def _h_min_field(x_star, x_obs, r, sigma, omega, bbox, n=50, eps=1e-3, K=180):
    xs = np.linspace(bbox[0], bbox[1], n)
    ys = np.linspace(bbox[2], bbox[3], n)
    X, Y = np.meshgrid(xs, ys)
    V = np.zeros_like(X)
    for i in range(n):
        for j in range(n):
            x = np.array([X[i, j], Y[i, j]])
            V[i, j] = h_min(x, x_star, x_obs, r, sigma, omega, eps=eps, K=K)
    return X, Y, V


def plot_h_min_and_grad(x_star, x_obs, r, sigma, omega, out_dir,
                        bbox=(-2.5, 2.5, -2.5, 2.5), n=50, eps=1e-3, K=180):
    """Plot h_min(x) as filled contours with the {h_min=0} border, and
    ‖∇h_min(x)‖ as a 3D surface.  White quiver overlay shows ∇h_min."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    xs = np.linspace(bbox[0], bbox[1], n)
    ys = np.linspace(bbox[2], bbox[3], n)
    X, Y = np.meshgrid(xs, ys)
    V    = np.zeros_like(X)
    GVx  = np.zeros_like(X)
    GVy  = np.zeros_like(X)
    for i in range(n):
        for j in range(n):
            x = np.array([X[i, j], Y[i, j]])
            V[i, j] = h_min(x, x_star, x_obs, r, sigma, omega, eps=eps, K=K)
            gV = h_min_grad(x, x_star, x_obs, r, sigma, omega, eps=eps, K=K)
            GVx[i, j], GVy[i, j] = gV[0], gV[1]
    GMag = np.sqrt(GVx ** 2 + GVy ** 2)

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16, 6.5))

    # --- Panel 1: h_min(x) contours + V=0 border + ∇h_min quiver ------------
    ax1 = fig.add_subplot(1, 2, 1)
    levels = np.linspace(V.min(), V.max(), 30)
    cs = ax1.contourf(X, Y, V, levels=levels, cmap="RdYlGn")
    plt.colorbar(cs, ax=ax1, label=r"$h_{\min}(x)$")
    ax1.contour(X, Y, V, levels=12, colors="k", linewidths=0.4, alpha=0.5)
    ax1.contour(X, Y, V, levels=[0.0], colors="black", linewidths=2.0)
    ax1.add_patch(plt.Circle(x_obs, r, color="black", fill=False, linewidth=2))
    ax1.plot(*x_star, "k*", markersize=14, label="goal")
    s = max(1, n // 18)
    ax1.quiver(X[::s, ::s], Y[::s, ::s], GVx[::s, ::s], GVy[::s, ::s],
               color="white", alpha=0.85, scale=25, width=0.003)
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

    fig.suptitle("Spiral DS: HJB safety value and its gradient",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fname = out / "spiral_h_min_field.png"
    fig.savefig(fname, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"✓ Plot saved: {fname}")
    return fname


# =============================================================================
# Demo
# =============================================================================

def main(out_dir="./results_online_hjb"):
    sigma, omega = 0.4, 1.0
    x_star = np.array([0.0, 0.0])
    # Obstacle placed on the spiral's natural arc (≈ φ_{0.5}((2,0))) so the
    # nominal trajectory crashes (V(x0) < 0), mirroring the linear demo.
    x_obs = np.array([1.27, -0.69])
    r = 0.30
    x0 = np.array([2.0, 0.0])
    alpha_cbf = 10.0
    dt = 0.01
    T = 40.0

    print("=" * 60)
    print("Online HJB safety filter, spiral DS")
    print(f"σ={sigma}  ω={omega}  obstacle=({x_obs[0]},{x_obs[1]}) r={r}")
    print(f"x0 = {x0.tolist()},  goal = {x_star.tolist()},  α_cbf = {alpha_cbf}")
    print("=" * 60)

    V0 = h_min(x0, x_star, x_obs, r, sigma, omega)
    gV0 = h_min_grad(x0, x_star, x_obs, r, sigma, omega)
    tau0 = tau_star(x0, x_star, x_obs, r, sigma, omega)
    f0 = spiral_f(x0, x_star, sigma, omega)
    print(f"V(x0)        = {V0:+.4f}      (>0 ⇔ nominal trajectory is safe)")
    print(f"∇V(x0)       = [{gV0[0]:+.4f}, {gV0[1]:+.4f}]")
    print(f"τ*(x0)       = {tau0:.3f}")
    print(f"∇V·f at x0  = {float(gV0 @ f0):+.4f}")

    xs_nom, _, _, _ = rollout(x0, x_star, x_obs, r, sigma, omega,
                              dt=dt, T=T, safety=False)
    xs_safe, Vs, taus, us = rollout(x0, x_star, x_obs, r, sigma, omega,
                                    dt=dt, T=T, safety=True, alpha_cbf=alpha_cbf)
    h_nom = float((np.linalg.norm(xs_nom-x_obs, axis=1)-r).min())
    h_safe = float((np.linalg.norm(xs_safe-x_obs, axis=1)-r).min())
    print(f"\nmin h, nominal      = {h_nom:+.4f}")
    print(f"min h, with filter  = {h_safe:+.4f}  "
          f"(QP active steps {int((us>1e-6).sum())}/{len(us)},  "
          f"max ‖u‖ = {us.max():.3f})")

    print("\nComputing V(x) field for trajectory plot ...")
    bbox = (-2.5, 2.5, -2.5, 2.5)
    X, Y, Vf = _h_min_field(x_star, x_obs, r, sigma, omega, bbox,
                            n=50, eps=1e-3, K=180)

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax = axes[0]
    cs = ax.contourf(X, Y, Vf, levels=30, cmap="RdYlGn")
    plt.colorbar(cs, ax=ax, label=r"$V(x)$")
    ax.contour(X, Y, Vf, levels=[0.0], colors="black", linewidths=1.5)
    ax.add_patch(plt.Circle(x_obs, r, color="black", fill=False, linewidth=2))
    ax.plot(*x_star, "k*", markersize=14, label="goal")
    ax.plot(*x0, "bo", markersize=8, label="$x_0$")
    ax.plot(xs_nom[:, 0], xs_nom[:, 1], "g-",  lw=1.5, label="nominal")
    ax.plot(xs_safe[:, 0], xs_safe[:, 1], "b--", lw=1.5, label="with filter")
    ax.set_xlim(bbox[0], bbox[1]); ax.set_ylim(bbox[2], bbox[3])
    ax.set_aspect("equal")
    ax.set_title("Spiral DS\n$V$ field, contour $V=0$")
    ax.legend(loc="lower left", fontsize=9); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(np.arange(len(xs_nom))*dt, np.linalg.norm(xs_nom-x_obs, axis=1)-r,
            "g-",  label="nominal")
    ax.plot(np.arange(len(xs_safe))*dt, np.linalg.norm(xs_safe-x_obs, axis=1)-r,
            "b--", label="with filter")
    ax.axhline(0.0, color="k", lw=0.8, ls=":")
    ax.set_xlabel("time"); ax.set_ylabel(r"$h(x)$")
    ax.set_title("Safety margin"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fname = out / "spiral_online_hjb.png"
    fig.savefig(fname, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"✓ Plot saved: {fname}")

    # Separate h_min / ∇h_min visualization
    plot_h_min_and_grad(x_star, x_obs, r, sigma, omega, out_dir, bbox=bbox)

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  spiral                   nominal   +filter   active")
    print(f"                           {h_nom:+9.4f}  {h_safe:+9.4f}  "
          f"{int((us>1e-6).sum()):9d}")
    return {"V0": V0, "h_nom": h_nom, "h_safe": h_safe,
            "n_corrections": int((us > 1e-6).sum())}


if __name__ == "__main__":
    main()
