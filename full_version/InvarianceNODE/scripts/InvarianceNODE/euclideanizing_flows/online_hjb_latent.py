"""Online HJB safety filter in the LATENT space of an Euclideanizing Flow.

Hybrid implementation:
  • One-shot cache of the deformed obstacle boundary  ψ(∂B(x_c, r)) ∈ R²
  • Per-step minimisation done on the cached polyline (no ψ-evals)
  • Re-evaluated at the optimum with autograd ON, so PyTorch's automatic
    differentiation produces ∇_y V via the envelope theorem -- no manual
    chain rule, no Jacobian extraction.

Latent dynamics under the unit-norm potential gradient:
    y* = 0   (by the origin shift in NaturalGradientDescentVelNet)
    ẏ = -y/‖y‖
    y(τ) = y_0 · max(1 - τ/L, 0),   L = ‖y_0‖

Value function (signed distance from latent trajectory to deformed obstacle):
    V(y_0) = sgn · min_{τ ∈ [0, L]}  min_k  ‖y(τ) - y'_k‖

CBF QP in latent space:
    min ½‖u_y‖²   s.t.   ∇_y V · (ẏ + u_y) ≥ -α_cbf · V
    closed form:  u_y = ∇V · ReLU(-α V - ∇V·ẏ) / ‖∇V‖²

State integrated in y; task-space trajectory recovered via ψ⁻¹ post-hoc.

Run:
    cd euclideanizing_flows
    python3 online_hjb_latent.py                          # default SShape
    python3 online_hjb_latent.py --data-name JShape --obs-r 0.08 --obs-loc 0.4

If the checkpoint is missing, train it first:
    python3 main.py --data-name SShape                    # writes models/SShape.pt
"""

from __future__ import annotations
import os, sys, math, argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Make the local package importable when running from this directory
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from euclideanizing_flows.flows import BijectionNet, NaturalGradientDescentVelNet
from euclideanizing_flows.data_utils import LASA


# =============================================================================
# Model loading  (must match the architecture in main.py)
# =============================================================================

def build_model(x_star_np: np.ndarray, device='cpu') -> NaturalGradientDescentVelNet:
    """Recreate the trained network architecture (RFFN, num_blocks=10, h=200)."""
    bijection = BijectionNet(
        num_dims=2, num_blocks=10, num_hidden=200,
        s_act=None, t_act=None, sigma=0.45,
        coupling_network_type='rffn',
    )
    model = NaturalGradientDescentVelNet(
        taskmap_fcn=bijection,
        grad_potential_fcn=lambda y: F.normalize(y),
        origin=torch.from_numpy(x_star_np).float(),
        n_dim_x=2, n_dim_y=2,
        scale_vel=True, is_diffeomorphism=True,
        device=device,
    )
    return model


def load_checkpoint(model: NaturalGradientDescentVelNet, ckpt_path: Path):
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Train it first:\n"
            f"   cd {_HERE}\n"
            f"   python3 main.py --data-name {ckpt_path.stem}"
        )
    state = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(state)
    model.eval()
    return model


# =============================================================================
# Diffeomorphism helpers   ψ : task-space  ↔  latent-space  (origin shifted)
# =============================================================================

def psi(x: torch.Tensor, model: NaturalGradientDescentVelNet) -> torch.Tensor:
    """Forward map.  x: (..., 2) → y: (..., 2) with y* = 0 by construction."""
    if x.dim() == 1:
        x = x.unsqueeze(0); squeeze = True
    else:
        squeeze = False
    y_x, _ = model.taskmap_fcn(x, mode='direct')
    y_star, _ = model.taskmap_fcn(model.origin, mode='direct')
    y = y_x - y_star
    return y.squeeze(0) if squeeze else y


def psi_inv(y: torch.Tensor, model: NaturalGradientDescentVelNet) -> torch.Tensor:
    """Inverse map.  y → x via taskmap_fcn(·, mode='inverse')."""
    if y.dim() == 1:
        y = y.unsqueeze(0); squeeze = True
    else:
        squeeze = False
    y_star, _ = model.taskmap_fcn(model.origin, mode='direct')
    x_back, _ = model.taskmap_fcn(y + y_star, mode='inverse')
    return x_back.squeeze(0) if squeeze else x_back


# =============================================================================
# Pre-compute deformed obstacle  (one-shot per (x_c, r))
# =============================================================================

def precompute_deformed_obstacle(model, x_c: torch.Tensor, r: float, K: int = 200):
    """Return cached  (y'_k, x'_k, θ_k)  on the obstacle boundary.

    NOTE: BijectionNet.forward always computes its Jacobian via autograd, so
    we must NOT wrap this call in torch.no_grad().  We just detach after.
    """
    thetas = torch.linspace(0, 2 * math.pi, K + 1)[:-1]      # (K,)
    bx = x_c.unsqueeze(0) + r * torch.stack([torch.cos(thetas),
                                              torch.sin(thetas)], dim=-1)  # (K, 2)
    by = psi(bx, model).detach()                             # (K, 2)
    return by, bx.detach(), thetas


# =============================================================================
# Circle fit + analytical value function
# =============================================================================

def fit_circle_to_polyline(boundary_y, safety: float = 1e-3) -> tuple:
    """Smallest *enclosing* circle of K boundary points (1-center / minimax).

    The Kåsa algebraic fit minimises Σ(‖y_k-c‖²-r²)², which biases r
    *down* — the resulting circle does NOT enclose every boundary point.
    Here we instead minimise  max_k ‖y_k - c‖  over c, which is the
    classical smallest-enclosing-circle problem and *does* contain every
    sample by construction.

    Strategy:
        1.  Kåsa fit gives a good starting center.
        2.  Refine the center with Nelder-Mead on f(c) = max_k ‖y_k - c‖.
        3.  Set r = f(c★) · (1 + safety)  so r strictly encloses.
    Returns (y_c: torch (2,), r: float).
    """
    from scipy.optimize import minimize

    pts = (boundary_y.detach().cpu().numpy()
           if torch.is_tensor(boundary_y) else np.asarray(boundary_y))

    # 1. Kåsa initial guess for the center
    A = np.column_stack([2.0 * pts, np.ones(len(pts))])
    b = (pts ** 2).sum(axis=1)
    x_kasa, *_ = np.linalg.lstsq(A, b, rcond=None)
    c0 = np.array([x_kasa[0], x_kasa[1]], dtype=float)

    # 2. Minimise max ‖y_k - c‖ over c (1-center / Chebyshev)
    def max_dist(c):
        return float(np.max(np.linalg.norm(pts - c, axis=1)))

    res = minimize(max_dist, c0, method='Nelder-Mead',
                   options={'xatol': 1e-7, 'fatol': 1e-9, 'maxiter': 1000})
    c_opt = res.x

    # 3. r = max distance, with a tiny inflation so it strictly contains all points
    r_opt = max_dist(c_opt) * (1.0 + safety)

    return torch.tensor(c_opt, dtype=torch.float32), float(r_opt)


def value_and_grad_latent_circle(y_0: torch.Tensor,
                                  y_c: torch.Tensor, r_y: float):
    """Closed-form  V(y_0) and ∇_{y_0} V  using a circular obstacle in latent
    space.

        h(y)   = ‖y − y_c‖ − r_y
        y(τ)   = y_0 − τ·(y_0/‖y_0‖),    τ ∈ [0, L=‖y_0‖]
        τ★    = clip(  ê·(y_0 − y_c),  0,  L  )
        V      = ‖y(τ★) − y_c‖ − r_y      (signed:  >0 outside, <0 inside)

    PyTorch's clamp is autograd-friendly (passes gradient through where
    unclamped, zeros it at the boundary), so the envelope theorem is
    handled automatically.
    """
    y0 = y_0.detach().clone().requires_grad_(True)
    L  = torch.norm(y0)
    if L < 1e-9:
        # at goal: trajectory is a single point, V = h(0)
        d0 = -y_c
        V0 = torch.norm(d0) - r_y
        return V0.detach(), torch.zeros_like(y_0)
    e_hat   = y0 / L
    delta   = y0 - y_c
    tau_unc = (e_hat * delta).sum()
    tau_star = torch.clamp(tau_unc, min=torch.zeros((), dtype=y0.dtype),
                           max=L.detach())
    y_tau   = y0 - tau_star * e_hat
    V       = torch.norm(y_tau - y_c) - r_y
    gV,     = torch.autograd.grad(V, y0)
    return V.detach(), gV.detach()


# =============================================================================
# (legacy) polygon point-in test  -- kept for the deformed-polygon overlay
# =============================================================================

from matplotlib.path import Path as _MplPath


def _point_in_polygon(p: np.ndarray, poly: np.ndarray) -> bool:
    """Single-point inside test (kept for back-compat).  Use the batched
    `_points_in_polygon` for hot-loop calls."""
    return bool(_MplPath(poly, closed=True).contains_point(p))


def _points_in_polygon(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorised inside test:  points (M, 2) → bool array (M,).
    Uses matplotlib's path-trace test which handles closure and edge cases
    correctly (the hand-rolled ray-cast was returning False for interior
    points on this deformed JShape obstacle)."""
    return _MplPath(poly, closed=True).contains_points(points)


# =============================================================================
# Hybrid value-and-grad  (cached polyline argmin + autograd at optimum)
# =============================================================================

def value_and_grad_latent(y_0: torch.Tensor, boundary_y: torch.Tensor,
                          N_tau: int = 80):
    """Return (V, ∇_y V) for the current latent state y_0.

    V(y_0) = min_{τ ∈ [0, L]}  h_signed(y(τ))
        with h_signed(y) = ±  min_k ‖y - y'_k‖,
             sign  = +1 outside the deformed obstacle, −1 inside.

    NOTE: the correct outer argmin is over the *signed* h, NOT over the
    unsigned distance.  When the trajectory crosses the deformed obstacle,
    unsigned-distance argmin lands on the boundary (V≈0, chattering sign);
    signed-h argmin lands at the deepest interior point (V = −max depth).
    """
    L0 = float(torch.norm(y_0).item())
    boundary_np = boundary_y.detach().numpy()

    if L0 < 1e-9:
        # at goal: V = h_signed(0)
        d2 = (boundary_y ** 2).sum(-1)
        k_star = int(d2.argmin())
        d = float(d2[k_star].sqrt().item())
        inside = _point_in_polygon(np.zeros(2), boundary_np)
        sign = -1.0 if inside else +1.0
        return torch.tensor(sign * d), torch.zeros_like(y_0)

    # ----- Cached scan over τ-grid; signed h per τ; min over τ -----
    with torch.no_grad():
        L = torch.norm(y_0)
        e_hat = y_0 / L
        taus = torch.linspace(0.0, L.item(), N_tau)              # (N,)
        ys = y_0.unsqueeze(0) - taus.unsqueeze(-1) * e_hat        # (N, 2)

        # inner: per-τ closest boundary point
        diff = ys.unsqueeze(1) - boundary_y.unsqueeze(0)          # (N, K, 2)
        d2 = (diff ** 2).sum(-1)                                  # (N, K)
        d2_min, k_per_tau = d2.min(dim=-1)                        # (N,) each
        d_per_tau = d2_min.sqrt()                                 # (N,)

        # sign per τ via polygon inside test  (batched for the whole τ-grid)
        inside_mask = _points_in_polygon(ys.numpy(), boundary_np)   # (N,) bool
        signs = np.where(inside_mask, -1.0, +1.0).astype(np.float32)
        signs_t = torch.from_numpy(signs)

        h_signed_per_tau = signs_t * d_per_tau                    # (N,)
        j_star    = int(h_signed_per_tau.argmin().item())
        tau_star  = float(taus[j_star].item())
        k_star    = int(k_per_tau[j_star].item())
        sign_star = float(signs[j_star])

    # ----- Autograd at the optimum (τ*, k*) -----
    y0 = y_0.detach().clone().requires_grad_(True)
    L  = torch.norm(y0)
    e  = y0 / L
    y_tau   = y0 - tau_star * e                # smooth in y_0
    y_obs   = boundary_y[k_star]               # constant (cached)
    diff_v  = y_tau - y_obs
    d       = torch.sqrt((diff_v ** 2).sum() + 1e-18)
    V_signed = sign_star * d

    gV, = torch.autograd.grad(V_signed, y0)
    return V_signed.detach(), gV.detach()


# =============================================================================
# CBF safety filter (closed form)
# =============================================================================

def cbf_filter_latent(f_y: torch.Tensor, gV: torch.Tensor, V: torch.Tensor,
                       alpha_cbf: float):
    deficit = -alpha_cbf * float(V.item()) - float((gV * f_y).sum().item())
    if deficit <= 0.0:
        return torch.zeros_like(f_y)
    norm_sq = float((gV ** 2).sum().item())
    if norm_sq < 1e-12:
        return torch.zeros_like(f_y)
    return gV * (deficit / norm_sq)


# =============================================================================
# Rollouts
# =============================================================================

def rollout_nominal_latent(y_0: torch.Tensor, dt: float, T: float, eps: float = 1e-3):
    """Just  ẏ = -y/‖y‖  in latent space (radial straight line to 0)."""
    n_steps = int(T / dt)
    ys = [y_0.detach().clone()]
    y = y_0.detach().clone()
    for _ in range(n_steps):
        L = torch.norm(y)
        if L < eps:
            break
        y = y - dt * (y / L)
        ys.append(y.clone())
    return torch.stack(ys)


def rollout_filtered_latent(y_0, boundary_y, alpha_cbf, dt, T, eps=1e-3,
                            y_c=None, r_y=None):
    """ẏ = -y/‖y‖ + u_y* where u_y* solves the CBF QP every step.

    If (y_c, r_y) are supplied, V is computed with the analytical
    circle approximation; otherwise the polyline value function.
    """
    n_steps = int(T / dt)
    ys = [y_0.detach().clone()]
    Vs, us = [], []
    y = y_0.detach().clone()
    use_circle = (y_c is not None) and (r_y is not None)
    for _ in range(n_steps):
        L = torch.norm(y)
        if L < eps:
            break
        f_y = -y / L
        if use_circle:
            V, gV = value_and_grad_latent_circle(y, y_c, r_y)
        else:
            V, gV = value_and_grad_latent(y, boundary_y)
        u_y   = cbf_filter_latent(f_y, gV, V, alpha_cbf)
        y     = y + dt * (f_y + u_y)
        ys.append(y.clone())
        Vs.append(V.item()); us.append(float(torch.norm(u_y).item()))
    return torch.stack(ys), torch.tensor(Vs), torch.tensor(us)


# =============================================================================
# Latent-space V and ∇V field visualization
# =============================================================================

def plot_value_field(boundary_y: torch.Tensor, x_c: torch.Tensor, r: float,
                      out_path, y0=None, n_grid: int = 60, padding: float = 0.6,
                      y_c=None, r_y=None):
    """Sweep V(y) and ∇V(y) over a 2-D grid in latent space.

    Uses the analytical circle-approximation value function when y_c and r_y
    are supplied (recommended).  Falls back to the polyline value function
    otherwise.

    Color = V(y);  black contour at V=0;  white arrows = ∇V/‖∇V‖.
    """
    # ---- bounding box ---------------------------------------------------
    pts = [boundary_y, torch.zeros(1, 2)]
    if y0 is not None:
        pts.append(y0.detach().unsqueeze(0))
    if y_c is not None:
        pts.append(y_c.detach().unsqueeze(0))
    P = torch.cat(pts, dim=0).numpy()
    xmin, ymin = P.min(axis=0) - padding
    xmax, ymax = P.max(axis=0) + padding

    xs = np.linspace(xmin, xmax, n_grid)
    ys = np.linspace(ymin, ymax, n_grid)
    X, Y = np.meshgrid(xs, ys)

    V_grid   = np.zeros_like(X)
    GVx_grid = np.zeros_like(X)
    GVy_grid = np.zeros_like(X)

    use_circle = (y_c is not None) and (r_y is not None)
    print(f"  evaluating V on {n_grid}x{n_grid} latent grid"
          f"  ({'analytic circle' if use_circle else 'polyline'}) ...")
    for i in range(n_grid):
        for j in range(n_grid):
            y = torch.tensor([X[i, j], Y[i, j]], dtype=torch.float32)
            if use_circle:
                V_val, gV_val = value_and_grad_latent_circle(y, y_c, r_y)
            else:
                V_val, gV_val = value_and_grad_latent(y, boundary_y)
            V_grid[i, j]   = float(V_val.item())
            GVx_grid[i, j] = float(gV_val[0].item())
            GVy_grid[i, j] = float(gV_val[1].item())

    # Normalise gradient arrows for visibility (direction only)
    Gmag = np.sqrt(GVx_grid ** 2 + GVy_grid ** 2)
    Gmag_safe = np.where(Gmag > 1e-9, Gmag, 1.0)
    UX = GVx_grid / Gmag_safe
    UY = GVy_grid / Gmag_safe

    fig, ax = plt.subplots(figsize=(10, 8))
    levels = np.linspace(V_grid.min(), V_grid.max(), 40)
    cs = ax.contourf(X, Y, V_grid, levels=levels, cmap='RdYlGn')
    plt.colorbar(cs, ax=ax, label=r"$V(y) = \min_\tau\,h_{\rm signed}(y(\tau))$")

    # extra contour lines for shape readability
    ax.contour(X, Y, V_grid, levels=15, colors='k', linewidths=0.4, alpha=0.5)
    # zero level set (boundary of safe set in latent space)
    ax.contour(X, Y, V_grid, levels=[0.0], colors='black', linewidths=2.0)

    # deformed obstacle polygon (true shape, for reference)
    by = boundary_y.detach().numpy()
    ax.fill(by[:, 0], by[:, 1], color='red', alpha=0.25,
            label=r'true deformed obstacle $\psi(B(x_c, r))$')
    ax.plot(np.append(by[:, 0], by[0, 0]),
            np.append(by[:, 1], by[0, 1]), 'k-', lw=1.0, alpha=0.6)
    # fitted circle (the V-function actually uses this)
    if y_c is not None and r_y is not None:
        circ = plt.Circle(y_c.detach().numpy(), r_y, color='blue',
                          fill=False, linewidth=2.0, linestyle='--',
                          label=r'fitted latent circle $B(y_c, r_y)$')
        ax.add_patch(circ)
        ax.plot(*y_c.detach().numpy(), 'b+', markersize=12, mew=2)

    # ∇V quiver (direction only, sub-sampled)
    s = max(1, n_grid // 22)
    ax.quiver(X[::s, ::s], Y[::s, ::s],
              UX[::s, ::s], UY[::s, ::s],
              color='white', alpha=0.9, scale=30, width=0.003,
              edgecolor='k', linewidth=0.3)

    # markers
    ax.plot(0, 0, 'k*', markersize=18, label=r'$y^* = 0$ (latent goal)')
    if y0 is not None:
        ax.plot(*y0.detach().numpy(), 'bo', markersize=10, label=r'$y_0$')

    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax.set_xlabel(r'$y_1$'); ax.set_ylabel(r'$y_2$')
    ax.legend(loc='best', fontsize=10)
    ax.set_title('Latent-space value function $V(y)$\n'
                 r'colour = $V$, black = $\{V=0\}$, white arrows = $\nabla V / \|\nabla V\|$')
    fig.tight_layout()

    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ V field plot saved: {out_path}")
    return V_grid, GVx_grid, GVy_grid


# =============================================================================
# Plot (rollout)
# =============================================================================

def plot_all(model, x_star, x_c, r, x_demo,
             ys_nom_lat, ys_filt_lat, Vs_filt, us_filt,
             boundary_y, boundary_x, out_path):
    # Map latent rollouts back to task space
    # (BijectionNet computes its Jacobian internally via autograd, so we
    # cannot wrap this in torch.no_grad(); .detach() afterwards instead.)
    xs_nom  = psi_inv(ys_nom_lat,  model).detach().numpy()
    xs_filt = psi_inv(ys_filt_lat, model).detach().numpy()

    fig = plt.figure(figsize=(16, 10))

    # ------------- Panel A: task-space trajectories ----------------------
    ax = fig.add_subplot(2, 2, 1)
    ax.plot(x_demo[:, 0], x_demo[:, 1], 'k:', lw=1.5, alpha=0.6,
            label='demonstration')
    ax.add_patch(plt.Circle(x_c.numpy(), r, color='red', fill=True, alpha=0.3))
    ax.add_patch(plt.Circle(x_c.numpy(), r, color='black', fill=False, lw=2))
    ax.plot(*x_star.squeeze(0).numpy(), 'k*', markersize=14, label='goal')
    ax.plot(xs_nom[0, 0], xs_nom[0, 1], 'bo', markersize=8, label='$x_0$')
    ax.plot(xs_nom[:, 0], xs_nom[:, 1], 'g-',  lw=1.6, label='nominal')
    ax.plot(xs_filt[:, 0], xs_filt[:, 1], 'b--', lw=1.8, label='CBF-filtered')
    ax.set_title('Task space:  $\\psi^{-1}(y(t))$ trajectories\n'
                 f'obstacle centre={x_c.tolist()}, r={r}')
    ax.legend(loc='best', fontsize=9); ax.grid(alpha=0.3); ax.set_aspect('equal')

    # ------------- Panel B: latent-space trajectories --------------------
    ax = fig.add_subplot(2, 2, 2)
    by = boundary_y.numpy()
    ax.fill(by[:, 0], by[:, 1], color='red', alpha=0.3,
            label='deformed obstacle  $\\psi(B(x_c,r))$')
    ax.plot(by[:, 0], by[:, 1], 'k-', lw=1.5)
    ax.plot(0, 0, 'k*', markersize=14, label='$y^* = 0$')
    yn = ys_nom_lat.numpy(); yf = ys_filt_lat.numpy()
    ax.plot(yn[0, 0], yn[0, 1], 'bo', markersize=8, label='$y_0$')
    ax.plot(yn[:, 0], yn[:, 1], 'g-',  lw=1.6, label='nominal (straight)')
    ax.plot(yf[:, 0], yf[:, 1], 'b--', lw=1.8, label='CBF-filtered')
    ax.set_title('Latent space:  $y(t)$  with deformed obstacle')
    ax.legend(loc='best', fontsize=9); ax.grid(alpha=0.3); ax.set_aspect('equal')

    # ------------- Panel C: V along filtered trajectory ------------------
    ax = fig.add_subplot(2, 2, 3)
    t = np.arange(len(Vs_filt))
    ax.plot(t, Vs_filt.numpy(), 'b-', lw=1.5)
    ax.axhline(0.0, color='k', lw=0.8, ls=':')
    ax.set_xlabel('step'); ax.set_ylabel(r'$V(y(t))$')
    ax.set_title('Latent-space safety value along filtered rollout')
    ax.grid(alpha=0.3)

    # ------------- Panel D: ‖u_y‖ along filtered trajectory --------------
    ax = fig.add_subplot(2, 2, 4)
    ax.plot(t, us_filt.numpy(), 'r-', lw=1.5)
    ax.set_xlabel('step'); ax.set_ylabel(r'$\|u_y(t)\|$')
    ax.set_title('CBF correction magnitude in latent space')
    ax.grid(alpha=0.3)

    fig.suptitle('JShape — online HJB CBF in latent space',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Plot saved: {out_path}")


# =============================================================================
# Main
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='Online HJB latent safety filter for Euclideanizing Flows (SDSEF).')
    parser.add_argument('--data-name', type=str, default='SShape',
                        help="LASA shape; must have a trained models/<name>.pt "
                             "(train with: python main.py --data-name <name>)")
    parser.add_argument('--obs-r', type=float, default=0.05,
                        help='task-space obstacle radius')
    parser.add_argument('--obs-loc', type=float, default=0.5,
                        help='obstacle location as a fraction [0, 1] along the '
                             'first demonstration (0=start, 1=goal)')
    return parser.parse_args()


def main():
    args = parse_args()
    # Run from the package directory so LASA's relative dataset_path works
    os.chdir(_HERE)
    torch.manual_seed(0)

    data_name = args.data_name
    print(f"Loading LASA dataset '{data_name}'...")
    dataset = LASA(data_name=data_name)
    x_star_np = dataset.goal[0]                      # (2,) — last point of demos
    x_star = torch.from_numpy(dataset.goal).float()  # (1, 2)

    # Build the model and load the trained checkpoint
    print('Building model and loading checkpoint...')
    model = build_model(x_star_np)
    ckpt_path = _HERE / 'models' / f'{data_name}.pt'
    load_checkpoint(model, ckpt_path)

    # ---- Pick a starting state (first demo's first point) and an obstacle ----
    n_demos = len(dataset.idx) - 1
    x0_np = dataset.x[dataset.idx[0]]                # (2,)
    x_demo_full = dataset.x[dataset.idx[0]:dataset.idx[1]]   # the demo trace

    # Place the obstacle along the demonstration trajectory (default ≈ midway)
    # so the nominal rollout would hit it and the filter has work to do.
    obs_idx = int(np.clip(args.obs_loc, 0.0, 1.0) * (len(x_demo_full) - 1))
    x_c = torch.from_numpy(x_demo_full[obs_idx]).float()
    r = float(args.obs_r)                             # task-space radius
    print(f"  x0      = {x0_np.tolist()}")
    print(f"  x_star  = {x_star_np.tolist()}")
    print(f"  x_c, r  = {x_c.tolist()}, {r}")

    x0 = torch.from_numpy(x0_np).float()
    y_0 = psi(x0, model).detach()
    print(f"  y_0     = {y_0.tolist()}  (‖y_0‖ = {y_0.norm().item():.4f})")

    # Pre-compute deformed obstacle in latent space
    print('Pre-computing deformed obstacle in latent space (K=200)...')
    boundary_y, boundary_x, thetas = precompute_deformed_obstacle(
        model, x_c, r, K=200)

    # Fit a circle  B(y_c, r_y)  in latent space to the deformed boundary
    # so that V can be computed in closed form (same as linear/online_hjb.py).
    y_c, r_y = fit_circle_to_polyline(boundary_y)
    # Coverage check: every boundary sample should be inside (≤ r_y).
    dists = (boundary_y - y_c).norm(dim=-1)
    print(f"  fitted enclosing circle:  y_c = {y_c.tolist()},  r_y = {r_y:.4f}")
    print(f"  coverage:  max ‖y_k - y_c‖ = {dists.max().item():.4f}  "
          f"(should be ≤ r_y),  min = {dists.min().item():.4f}")
    if dists.max().item() > r_y:
        print('  ⚠ circle does NOT enclose all samples — increase safety margin')

    # Diagnostic: V, ∇V at y_0  (analytical circle version)
    V0, gV0 = value_and_grad_latent_circle(y_0, y_c, r_y)
    print(f"  V(y_0)        = {V0.item():+.4f}   (>0 ⇔ nominal trajectory is safe)")
    print(f"  ∇V(y_0)       = {gV0.tolist()}")

    # ---- Plot V and ∇V over the latent state space FIRST (before rollout) ----
    field_path = _HERE / 'results_online_hjb_latent' / f'{data_name}_value_field.png'
    print('\nPlotting V and ∇V field over latent space ...')
    plot_value_field(boundary_y, x_c, r, field_path, y0=y_0,
                     n_grid=60, y_c=y_c, r_y=r_y)

    # ---- Rollouts in latent space ----
    dt, T, alpha_cbf = 0.01, 5.0, 10.0
    print(f"\nRolling out: dt={dt}, T={T}, α_cbf={alpha_cbf} ...")

    ys_nom = rollout_nominal_latent(y_0, dt, T)
    ys_filt, Vs_filt, us_filt = rollout_filtered_latent(
        y_0, boundary_y, alpha_cbf, dt, T, y_c=y_c, r_y=r_y)

    # Diagnostics  (no torch.no_grad() — BijectionNet computes Jacobians)
    xs_nom_task  = psi_inv(ys_nom,  model).detach().numpy()
    xs_filt_task = psi_inv(ys_filt, model).detach().numpy()
    h_nom  = float(np.linalg.norm(xs_nom_task  - x_c.numpy(), axis=1).min() - r)
    h_filt = float(np.linalg.norm(xs_filt_task - x_c.numpy(), axis=1).min() - r)
    n_active = int((us_filt > 1e-6).sum().item())
    print(f"\n  task-space min h, nominal       = {h_nom:+.4f}")
    print(f"  task-space min h, with CBF filter = {h_filt:+.4f}  "
          f"(QP active {n_active}/{len(us_filt)} steps,  "
          f"max ‖u_y‖ = {us_filt.max():.3f})")

    # ---- Plot ----
    out_path = _HERE / 'results_online_hjb_latent' / f'{data_name}_latent.png'
    plot_all(model, x_star, x_c, r, x_demo_full,
             ys_nom, ys_filt, Vs_filt, us_filt,
             boundary_y, boundary_x, out_path)

    print('\n' + '=' * 60)
    print('Summary')
    print('=' * 60)
    print(f"  shape={data_name}  α_cbf={alpha_cbf}  obs r={r}")
    print(f"  min h:  nominal={h_nom:+.4f}   filtered={h_filt:+.4f}")
    print(f"  CBF QP active in {n_active}/{len(us_filt)} steps")


if __name__ == '__main__':
    main()
