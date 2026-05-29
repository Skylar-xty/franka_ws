"""Limit-cycle extension of the polyhedral safety framework.

For ImitationFlow with LinearLimitCycle dynamics, the framework's
transient HJ-reachability value function admits a closed-form solution
in the radial-deviation coordinate r = ρ − ρ*:

    h(r)    = r² − r_c²                       (radial pointwise safety)
    V(r)    = β r² − r_c²,  β = e^{2 a_φ T_lim}   ∈ (0, 1)
    u_ρ*(r) = (1/(2β r))·[γ r_c² − (2 a_φ + γ) β r²]_active

Stage 2 collapses to closed form because the radial dynamics are 1-D
linear.  This is a clean instance of the framework, not an extension.

The forbidden region is the *entire radial tube* {|r| < r_c}, which is
geometrically conservative (the actual obstacle is one disc on the
cycle, not the whole annulus) but analytically tractable.  The closed-
loop trajectory pins to a displaced pseudo-cycle at radius ρ* ± r_c/√β.

Default γ = −2a_φ collapses the bracket to γ r_c²; the filter is then
always active and reduces to u_ρ*(r) = −a_φ r_c²/(β r).

Stochastic version (Itô-corrected drift CBF):
    u_ρ*(r) = (1/(2β r))·[γ r_c² − (2 a_φ + γ) β r² − 2β σ_{1φ}²]_active

Run:
    python3 iflow/online_radial_transient.py --shape RShape

Requires a checkpoint at  iflow/examples/checkpoints/<shape>/final.pt
produced by  iflow/examples/train_iros.py  (which now writes one).
"""

from __future__ import annotations
import os, sys, math, argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from iflow import model
from iflow.dataset import iros_dataset


# =============================================================================
# Model construction & checkpoint loading
# =============================================================================

def _resnet_layer(dim):
    return model.ResNetCouplingLayer(dim)


def _create_lc_flow_seq(dim, depth):
    chain = []
    for _ in range(depth):
        chain.append(_resnet_layer(dim))
        chain.append(model.RandomPermutation(dim))
        chain.append(model.LULinear(dim))
    chain.append(_resnet_layer(dim))
    return model.SequentialFlow(chain)


def build_iflow_lc(cfg, device):
    """Reconstruct architecture matching the LinearLimitCycle checkpoint."""
    dynamics = model.LinearLimitCycle(
        cfg["dim"], device, dt=cfg["dt"], T_period=cfg["T_period"])
    flow = _create_lc_flow_seq(cfg["dim"], cfg["depth"])
    iflow = model.ContinuousDynamicFlow(
        dynamics=dynamics, model=flow, dim=cfg["dim"]).to(device)
    return iflow


def load_iflow_lc(ckpt_path, device="cpu"):
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(
            f"IROS checkpoint not found: {ckpt_path}\n"
            f"Train first:  python3 {_HERE}/examples/train_iros.py")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    iflow = build_iflow_lc(ckpt["config"], device)
    iflow.load_state_dict(ckpt["state_dict"])
    iflow.eval()
    return iflow, ckpt["config"]


# =============================================================================
# Diffeomorphism wrappers (latent ↔ observation space)
# =============================================================================

def psi(y, iflow):
    """Observation y → cartesian latent z."""
    if y.dim() == 1:
        y = y.unsqueeze(0); squeeze = True
    else:
        squeeze = False
    z = iflow.flow_forward(y)
    return z.squeeze(0) if squeeze else z


def psi_inv(z, iflow):
    """Cartesian latent z → observation y."""
    if z.dim() == 1:
        z = z.unsqueeze(0); squeeze = True
    else:
        squeeze = False
    y = iflow.flow_backward(z)
    return y.squeeze(0) if squeeze else y


# =============================================================================
# Polar parameter extraction
# =============================================================================

def push_latent_circle_to_obs(iflow, rho, K=200):
    """Push a latent-cartesian circle of radius `rho` through ψ⁻¹ to get a
    closed curve in observation space.  Returns (K, 2) numpy array."""
    psi_grid = torch.linspace(0, 2.0 * math.pi, K + 1)[:-1]
    z = torch.stack([rho * torch.cos(psi_grid),
                     rho * torch.sin(psi_grid)], dim=-1).float()
    with torch.no_grad():
        y = psi_inv(z, iflow).detach()
    return y.cpu().numpy()


def min_dist_circle_to_point(iflow, rho, y_obs_t, K=200):
    """min over ψ of  ‖ψ⁻¹(rho cos ψ, rho sin ψ) − y_obs‖, with the
    angular index of the closest point.  Used for the auto-rc bisection."""
    y_curve = push_latent_circle_to_obs(iflow, rho, K)
    if torch.is_tensor(y_obs_t):
        y_o = y_obs_t.detach().cpu().numpy()
    else:
        y_o = np.asarray(y_obs_t)
    dists = np.linalg.norm(y_curve - y_o[None, :], axis=1)
    idx = int(np.argmin(dists))
    return float(dists[idx]), idx, y_curve


def find_min_rc(iflow, y_obs_t, r_obs, rho_star, beta_prime, K=200,
                rc_lo=1e-3, rc_hi=None, tol=1e-3, max_iter=30,
                safety=1.02, verbose=True, side="both"):
    """Bisect to find the smallest r_c such that the requested
    pseudo-cycle(s) in observation space clear B(y_obs, r_obs).

    side ∈ {'both', 'outer', 'inner'} — one-sided avoidance is useful
    when ψ collapses one side of the cycle near the obstacle (so 'both'
    is infeasible).  For one-sided modes, the bisection only checks
    the requested pseudo-cycle and the unrequested side is ignored.

    Pseudo-cycles in latent sit at  ρ* ± r_c/β'; each maps to a closed
    curve in observation via ψ⁻¹.  We require the requested clearance
    distance(s) ≥ safety · r_obs.

    Returns (r_c_min, d_in, d_out).  Unused-side values may be NaN-like
    placeholders in one-sided modes (still returned for diagnostics).
    """
    if rc_hi is None:
        rc_hi = float(rho_star) * 0.95   # don't push pseudo-cycle to origin

    def clearances(rc):
        rho_in  = max(rho_star - rc / beta_prime, 1e-6)
        rho_out =     rho_star + rc / beta_prime
        d_in,  _, _ = min_dist_circle_to_point(iflow, rho_in,  y_obs_t, K)
        d_out, _, _ = min_dist_circle_to_point(iflow, rho_out, y_obs_t, K)
        return d_in, d_out

    def feasible(rc):
        d_in, d_out = clearances(rc)
        target = float(safety) * float(r_obs)
        if side == "both":
            return (d_in >= target and d_out >= target), d_in, d_out
        elif side == "outer":
            return (d_out >= target), d_in, d_out
        elif side == "inner":
            return (d_in >= target), d_in, d_out
        else:
            raise ValueError(f"unknown side='{side}'")

    feas_hi, d_in_hi, d_out_hi = feasible(rc_hi)
    if not feas_hi:
        if verbose:
            print(f"  ⚠ even r_c={rc_hi:.3f} can't clear the obstacle disc "
                  f"in obs (side={side}, inner {d_in_hi:.3f}, outer "
                  f"{d_out_hi:.3f}, need ≥ {safety*r_obs:.3f}).  "
                  f"Falling back to rc_hi.")
        return rc_hi, d_in_hi, d_out_hi

    for _ in range(max_iter):
        if rc_hi - rc_lo < tol:
            break
        mid = 0.5 * (rc_lo + rc_hi)
        feas, _, _ = feasible(mid)
        if feas:
            rc_hi = mid
        else:
            rc_lo = mid

    _, d_in_final, d_out_final = feasible(rc_hi)
    return rc_hi, d_in_final, d_out_final


def fit_latent_obstacle_circle(iflow, y_obs, r_obs, K=200, safety=1e-3):
    """Pull obstacle disc through ψ; fit smallest-enclosing CIRCLE in latent.

    The user-specified obstacle is a circle B(y_obs, r_obs) in observation
    space.  Its image ψ(B) is generally a non-circular blob in latent.  We
    fit a circle B(c_y, r_y) that *encloses* the deformed blob:

        c_y = arg min_c  max_k ‖ψ(y_k) - c‖
        r_y = max_k ‖ψ(y_k) - c_y‖   (with a small safety inflation)

    Anchor radius c_norm := ‖c_y‖ — the *latent radial location* of the
    obstacle's centre.  When the trained ψ places the obstacle disc near
    the cycle, c_norm ≈ ρ*; for non-isometric flows, c_norm can be off-
    cycle.  The CBF is anchored at c_norm (not ρ*), so the forbidden
    radial tube is {ρ : c_norm − r_y ≤ ρ ≤ c_norm + r_y}.

    Returns (c_y, r_y, c_norm, boundary_z, rho_boundary).
    """
    from scipy.optimize import minimize

    thetas = torch.linspace(0, 2.0 * math.pi, K + 1)[:-1]
    if not torch.is_tensor(y_obs):
        y_obs = torch.tensor(y_obs, dtype=torch.float32)
    by = y_obs.unsqueeze(0) + float(r_obs) * torch.stack(
        [torch.cos(thetas), torch.sin(thetas)], dim=-1)
    with torch.no_grad():
        bz = iflow.flow_forward(by).detach()
    pts = bz.cpu().numpy()

    # Kåsa initial centre
    A_lsq = np.column_stack([2.0 * pts, np.ones(len(pts))])
    b_lsq = (pts ** 2).sum(axis=1)
    x_kasa, *_ = np.linalg.lstsq(A_lsq, b_lsq, rcond=None)
    c0 = np.array([x_kasa[0], x_kasa[1]], dtype=float)

    # Minimax (Chebyshev) refinement
    def _max_dist(c):
        return float(np.max(np.linalg.norm(pts - c, axis=1)))

    res = minimize(_max_dist, c0, method="Nelder-Mead",
                   options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 1000})
    c_y = res.x.astype(float)
    r_y = _max_dist(c_y) * (1.0 + safety)
    c_norm = float(np.linalg.norm(c_y))
    return c_y, float(r_y), c_norm, bz, bz.norm(dim=-1)


def extract_lc_params(dynamics):
    """Extract (a_φ, ρ*, b_φ, σ_r²) from the LinearLimitCycle dynamics.

      v_r is positive in the IFlow convention (ρ̇ = −v_r·(ρ − ρ*)),
      so a_φ := −v_r is negative (Hurwitz on the radial deviation).
      σ_r² is the radial diffusion variance from log_var[0].
    """
    v_r = float(dynamics.v_r.item())
    r_des = float(dynamics.r_des.item())
    w = float(dynamics.w.item())
    sigma_r_sq = float(torch.exp(dynamics.log_var[0]).item())
    return -v_r, r_des, w, sigma_r_sq


# =============================================================================
# Closed-form radial CBF correction
# =============================================================================

def radial_cbf_correction(rho, rho_star, c_norm, r_y, a_phi, gamma, T_lim,
                           sigma_r_sq=0.0, s_T_eps=1e-3, u_max_factor=50.0,
                           side="both"):
    """Closed-form scalar u_ρ*(ρ) for the off-cycle transient-V CBF.

    side ∈ {'both', 'outer', 'inner'}:
      - 'both':  symmetric tube  V = s_T² − r_y²  (forbid both sides).
      - 'outer': forbid only the inside; safe iff  ρ_T ≥ c_norm + r_y.
                 Half-plane CBF  h_T = s_T − r_y; pushes outward.
      - 'inner': forbid only the outside; safe iff ρ_T ≤ c_norm − r_y.
                 h_T = −s_T − r_y; pushes inward.

    One-sided modes are useful when ψ collapses one side of the cycle
    near the obstacle (the symmetric tube becomes infeasible) — pick the
    side that's geometrically reachable from the IC support.

    Singularities / degenerate cases return 0:
      - |s_T| < ε  (predicted to land on the obstacle radius)
      - bracket ≤ 0  (constraint already satisfied by nominal).
      - 'both' only: sign(s_0) ≠ sign(s_T)  (V degenerate across crossing)
    """
    beta_prime = math.exp(a_phi * T_lim)
    rho_T = rho_star + (rho - rho_star) * beta_prime
    s_T = rho_T - c_norm

    u_max = u_max_factor * abs(a_phi) * float(r_y)

    if side == "both":
        s_0 = rho - c_norm
        if (s_0 > 0.0) != (s_T > 0.0):
            return 0.0
        if abs(s_T) < s_T_eps:
            return 0.0
        V = s_T * s_T - r_y * r_y
        nominal_term = 2.0 * beta_prime * s_T * a_phi * (rho - rho_star)
        ito_term = beta_prime * beta_prime * sigma_r_sq
        bracket = -gamma * V - nominal_term - ito_term
        if bracket <= 0.0:
            return 0.0
        u_raw = bracket / (2.0 * beta_prime * s_T)
        return float(max(-u_max, min(u_raw, u_max)))

    elif side == "outer":
        # h_T = s_T − r_y ≥ 0 required.  Active when h_T < 0.
        h_T = s_T - r_y
        if h_T >= 0.0:
            return 0.0
        # CBF: dh_T/dρ · ρ̇ + γ h_T ≥ 0, with dh_T/dρ = β'.
        # ρ̇ = a_φ(ρ − ρ*) + u  ⇒  β'·u ≥ −β' a_φ(ρ−ρ*) − γ h_T
        #                       ⇒  u ≥ −a_φ(ρ−ρ*) − γ h_T / β'
        bracket = -a_phi * (rho - rho_star) - gamma * h_T / beta_prime
        if bracket <= 0.0:
            return 0.0
        return float(min(bracket, u_max))

    elif side == "inner":
        # h_T = (−s_T) − r_y ≥ 0 required.  Active when h_T < 0.
        h_T = -s_T - r_y
        if h_T >= 0.0:
            return 0.0
        # dh_T/dρ = −β'.  −β'·u ≥ β' a_φ(ρ−ρ*) − γ h_T
        # ⇒  u ≤ −a_φ(ρ−ρ*) + γ h_T / β'
        bracket = -a_phi * (rho - rho_star) + gamma * h_T / beta_prime
        if bracket >= 0.0:
            return 0.0
        return float(max(bracket, -u_max))

    else:
        raise ValueError(f"unknown side='{side}'")


# =============================================================================
# Single-step Euler-Maruyama in polar with optional radial CBF
# =============================================================================

def step_lc(z_cart, dynamics, dt, params, *,
            apply_cbf=True, noise=False, noise_scale=1.0, side="both"):
    """One step of the LinearLimitCycle dynamics (in polar) starting from
    cartesian latent z_cart.  If `apply_cbf=True`, adds the radial CBF
    correction u_ρ to the polar velocity before integrating.

    `params` is a tuple (a_φ, ρ*, c_norm, r_y, γ, T_lim, σ_r²).  σ_r² is
    used by the Itô-corrected stochastic CBF when noise=True.

    `side` selects the CBF half-plane (see radial_cbf_correction).

    Returns (z_cart_new, u_rho).
    """
    a_phi, r_des, c_norm, r_y, gamma, T_lim, sigma_r_sq = params

    squeeze_out = z_cart.dim() == 1
    z_b = z_cart.unsqueeze(0) if squeeze_out else z_cart           # (1, D)

    # Cartesian → polar
    z_polar = dynamics.transform(z_b, reverse=False)                # (1, D)
    rho = z_polar[0, 0].item()

    # Radial CBF (drift-only when no noise, Itô-corrected otherwise)
    if apply_cbf:
        sigma_eff = sigma_r_sq * (noise_scale ** 2) if noise else 0.0
        u_rho = radial_cbf_correction(rho, r_des, c_norm, r_y,
                                      a_phi, gamma, T_lim, sigma_eff,
                                      side=side)
    else:
        u_rho = 0.0

    vel_polar = dynamics.velocity(z_polar).clone()                  # (1, D)
    vel_polar[0, 0] = vel_polar[0, 0] + u_rho

    # Euler-Maruyama in polar
    z_polar_new = z_polar + vel_polar * dt
    if noise:
        sigma_step = torch.sqrt(torch.exp(dynamics.log_var) * dt) * float(noise_scale)
        z_polar_new = z_polar_new + sigma_step * torch.randn_like(z_polar_new)

    # Polar → cartesian
    z_cart_new = dynamics.transform(z_polar_new, reverse=True)
    return (z_cart_new.squeeze(0) if squeeze_out else z_cart_new), u_rho


# =============================================================================
# Rollouts
# =============================================================================

def rollout_lc(z_0, iflow, dt, T, params, *,
               apply_cbf=True, noise=False, noise_scale=1.0, side="both"):
    """Forward Euler-Maruyama rollout in latent space.  Returns (zs, us).

    Wrapped in torch.no_grad() because dynamics.log_var has requires_grad=True,
    and we don't want every step's graph kept around.
    """
    n_steps = int(T / dt)
    with torch.no_grad():
        z = z_0.detach().clone()
        zs = [z.clone()]
        us = []
        for _ in range(n_steps):
            z, u = step_lc(z, iflow.dynamics, dt, params,
                           apply_cbf=apply_cbf, noise=noise,
                           noise_scale=noise_scale, side=side)
            z = z.detach()
            zs.append(z.clone())
            us.append(u)
    return torch.stack(zs).detach(), torch.tensor(us)


# =============================================================================
# Plotting
# =============================================================================

def _polar_grid_for_cycle(rho, n=200):
    """Return cartesian (x, y) of the latent circle of radius `rho`."""
    psi = np.linspace(0, 2 * np.pi, n + 1)
    return rho * np.cos(psi), rho * np.sin(psi)


def plot_results(iflow, params, T_lim, beta, r_des, r_c, a_phi,
                 demo0, y_obs, z_obs_polar,
                 zs_nom, zs_filt_det, zs_noise_filt_list,
                 us_filt, multi_ic, out_path,
                 alpha_cbf, gamma_eff, n_safe, n_total,
                 noise_vis_scale=1.0,
                 r_c_lat=None, boundary_z=None, c_norm=None, c_y=None,
                 y_tube_outer=None, y_tube_inner=None,
                 y_pc_outer=None, y_pc_inner=None,
                 pc_closest=None, r_obs_target=None,
                 auto_rc_used=False, side="both"):
    """Plotting.  `r_c` is the observation-space disc radius (used for
    the obs panels and the safety check).  `r_c_lat` is the latent
    enclosing-circle radius r_y; `c_norm = ‖c_y‖` is the latent obstacle
    centre's distance from origin (anchor of the forbidden tube).  When
    c_norm ≠ ρ*, the forbidden tube is centred *off* the cycle.  If the
    latent quantities are unset, falls back to a cycle-anchored tube."""
    if r_c_lat is None:
        r_c_lat = r_c
    if c_norm is None:
        c_norm = r_des
    beta_prime = math.sqrt(beta)   # β = β'² in the original convention
    """2x2 figure: observation-space, latent-space, multi-IC ensemble, r(t)."""
    with torch.no_grad():
        ys_nom = psi_inv(zs_nom, iflow).detach().numpy()
        ys_filt = psi_inv(zs_filt_det, iflow).detach().numpy()

    fig = plt.figure(figsize=(16, 11))

    # ---------- (0, 0) Observation space ----------
    ax = fig.add_subplot(2, 2, 1)
    ax.plot(demo0[:, 0], demo0[:, 1], "k:", lw=1.0, alpha=0.20,
            label="demonstration")
    # Forbidden tube image in observation: ψ⁻¹({ρ* - r_c ≤ ρ ≤ ρ* + r_c})
    if y_tube_outer is not None and y_tube_inner is not None:
        yo = np.asarray(y_tube_outer); yi = np.asarray(y_tube_inner)
        ax.fill(np.concatenate([yo[:, 0], yi[::-1, 0]]),
                np.concatenate([yo[:, 1], yi[::-1, 1]]),
                color="red", alpha=0.18,
                label=fr"forbidden tube image  $\psi^{{-1}}\{{\rho^*\!\pm\!r_c\}}$")
    # Obstacle DISC in observation space.  This is what auto-rc tries to
    # avoid; it's the geometric primitive the user specifies.
    r_disc = float(r_obs_target) if r_obs_target is not None else float(r_c)
    ax.add_patch(plt.Circle(y_obs, r_disc, color="black", fill=True,
                            facecolor="darkred", alpha=0.55,
                            label=fr"obstacle disc  $B(y_\mathrm{{obs}}, r_\mathrm{{obs}}={r_disc:.3f})$"))
    ax.add_patch(plt.Circle(y_obs, r_disc, color="black", fill=False, lw=2.0))
    # Pseudo-cycle images in obs — closed-loop attractor curves.
    # In one-sided modes only the active pseudo-cycle is shown.
    if y_pc_outer is not None and side in ("both", "outer"):
        yo_pc = np.asarray(y_pc_outer)
        ax.plot(np.append(yo_pc[:, 0], yo_pc[0, 0]),
                np.append(yo_pc[:, 1], yo_pc[0, 1]),
                "--", color="darkgoldenrod", lw=1.6, alpha=0.9,
                label=r"outer pseudo-cycle  $\psi^{-1}(\rho^*+r_c/\beta')$")
    if y_pc_inner is not None and side in ("both", "inner"):
        yi_pc = np.asarray(y_pc_inner)
        ax.plot(np.append(yi_pc[:, 0], yi_pc[0, 0]),
                np.append(yi_pc[:, 1], yi_pc[0, 1]),
                "--", color="goldenrod", lw=1.6, alpha=0.9,
                label=r"inner pseudo-cycle  $\psi^{-1}(\rho^*-r_c/\beta')$")
    # Auto-rc visual cue: clearance arrow from y_obs to closest active
    # pseudo-cycle point.
    if pc_closest is not None and auto_rc_used:
        for pc_side, (pt, dist) in pc_closest.items():
            if side == "outer" and pc_side != "outer":
                continue
            if side == "inner" and pc_side != "inner":
                continue
            ax.annotate("", xy=tuple(pt), xytext=tuple(y_obs),
                        arrowprops=dict(arrowstyle="<->", color="black",
                                        lw=1.0, shrinkA=0, shrinkB=0))
            mid = 0.5 * (np.asarray(y_obs) + np.asarray(pt))
            ax.text(mid[0], mid[1], f"  {dist:.3f}", fontsize=8,
                    color="black",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.85,
                              ec="none"))
    # Multi-IC nominal (dashed) + filtered det (solid) trajectories in obs.
    if multi_ic is not None and len(multi_ic) > 0:
        n_ic = len(multi_ic)
        cmap_ic = plt.cm.tab10
        for i, mic in enumerate(multi_ic):
            color = (cmap_ic(i % 10) if n_ic <= 10
                     else plt.cm.viridis(i / max(n_ic - 1, 1)))
            with torch.no_grad():
                ys_det_i = psi_inv(mic["zs_det"], iflow).detach().numpy()
                ys_nom_i = psi_inv(mic["zs_nom"], iflow).detach().numpy()
            ax.plot(ys_nom_i[:, 0], ys_nom_i[:, 1], "--", color=color,
                    lw=1.4, alpha=0.6)
            ax.plot(ys_det_i[:, 0], ys_det_i[:, 1], "-", color=color, lw=1.8)
            ax.plot(ys_det_i[0, 0], ys_det_i[0, 1], "o",
                    color=color, markersize=6, markeredgecolor="black",
                    markeredgewidth=0.8)
    ax.plot(ys_nom[:, 0], ys_nom[:, 1], "--", color="darkgreen",
            lw=1.4, alpha=0.7, label="nominal (unfiltered)")
    ax.plot(ys_filt[:, 0], ys_filt[:, 1], "-", color="navy",
            lw=2.4, label="filtered det. mean")
    ax.plot(ys_filt[0, 0], ys_filt[0, 1], "o",
            color="navy", markersize=8, label=r"$y_0$")
    ax.set_title(r"Observation space  $\psi^{-1}(z(t))$")
    ax.set_xlabel(r"$y_1$ (norm)"); ax.set_ylabel(r"$y_2$ (norm)")
    ax.legend(loc="best", fontsize=8); ax.grid(alpha=0.3); ax.set_aspect("equal")

    # ---------- (0, 1) Latent (cartesian): cycle + forbidden annulus ----------
    ax = fig.add_subplot(2, 2, 2)
    cx, cy = _polar_grid_for_cycle(r_des)
    ax.plot(cx, cy, "k-", lw=1.5, alpha=0.7, label=f"limit cycle ρ*={r_des:.2f}")
    # Actual deformed obstacle  ψ(∂B(y_obs, r_obs))  in latent
    if boundary_z is not None:
        bz = boundary_z.detach().cpu().numpy() if torch.is_tensor(boundary_z) else np.asarray(boundary_z)
        ax.fill(bz[:, 0], bz[:, 1], color="firebrick", alpha=0.6,
                label=fr"deformed obstacle  $\psi(\partial B(y_\mathrm{{obs}}, r_c={r_c:.2f}))$")
        ax.plot(np.append(bz[:, 0], bz[0, 0]),
                np.append(bz[:, 1], bz[0, 1]),
                "k-", lw=1.0, alpha=0.7)
    # Fitted enclosing circle B(c_y, r_y) — the latent obstacle the CBF uses
    if c_y is not None and r_c_lat is not None:
        c_y_np = (c_y.detach().cpu().numpy() if torch.is_tensor(c_y)
                  else np.asarray(c_y))
        circ = plt.Circle(c_y_np, float(r_c_lat), color="blue",
                          fill=False, linewidth=1.8, linestyle="--",
                          label=fr"latent obstacle circle $B(c_y, r_y={r_c_lat:.3f})$")
        ax.add_patch(circ)
        ax.plot(c_y_np[0], c_y_np[1], "b+", markersize=10, mew=1.8)
    # Forbidden radial tube  (annulus of half-width r_c_lat, centred on cycle)
    inner = max(c_norm - r_c_lat, 0.0)
    outer = c_norm + r_c_lat
    psi_grid = np.linspace(0, 2 * np.pi, 200)
    xo = outer * np.cos(psi_grid); yo = outer * np.sin(psi_grid)
    xi = inner * np.cos(psi_grid); yi = inner * np.sin(psi_grid)
    ax.fill(np.concatenate([xo, xi[::-1]]),
            np.concatenate([yo, yi[::-1]]),
            color="red", alpha=0.18,
            label=fr"forbidden tube $|r|<r_c^{{\mathrm{{lat}}}}={r_c_lat:.3f}$")
    # Inner / outer pseudo-cycles at radius ρ* ± r_c/√β
    # Pseudo-cycles: ρ such that V(ρ)=0  ⇒  s_T = ±r_y
    # ⇒ ρ = ρ* + (c_norm − ρ* ± r_y)/β'
    pc_outer = r_des + (c_norm - r_des + r_c_lat) / beta_prime
    pc_inner = r_des + (c_norm - r_des - r_c_lat) / beta_prime
    pc_inner = max(pc_inner, 0.0)
    if side in ("both", "outer"):
        px_o = pc_outer * np.cos(psi_grid); py_o = pc_outer * np.sin(psi_grid)
        ax.plot(px_o, py_o, "-", color="darkgoldenrod", lw=1.3, alpha=0.8,
                label=fr"outer pseudo-cycle ρ={pc_outer:.3f}  (closed-loop attractor from outside)")
    if side in ("both", "inner") and pc_inner > 1e-3:
        px_i = pc_inner * np.cos(psi_grid); py_i = pc_inner * np.sin(psi_grid)
        ax.plot(px_i, py_i, "-", color="darkgoldenrod", lw=1.3, alpha=0.8,
                label=fr"inner pseudo-cycle ρ={pc_inner:.3f}  (closed-loop attractor from inside)")
    # Trajectories
    zn = zs_nom.numpy(); zf = zs_filt_det.numpy()
    for zs_n in zs_noise_filt_list:
        zn_arr = zs_n.numpy()
        ax.plot(zn_arr[:, 0], zn_arr[:, 1], "-", color="cyan",
                lw=0.6, alpha=0.30)
    ax.plot(zn[:, 0], zn[:, 1], "--", color="darkgreen", lw=1.4,
            alpha=0.7, label="nominal")
    ax.plot(zf[:, 0], zf[:, 1], "-", color="navy", lw=2.2,
            label="filtered det. mean")
    ax.plot(zf[0, 0], zf[0, 1], "o", color="navy", markersize=8,
            label=r"$z_0$")
    ax.plot(0, 0, "k*", markersize=10, label="origin")
    ax.set_title(r"Latent space  $z(t)$  (cartesian)")
    ax.set_xlabel(r"$z_1$"); ax.set_ylabel(r"$z_2$")
    # Place the legend outside the axes so it doesn't cover the trajectory.
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0),
              fontsize=7, borderaxespad=0.)
    ax.grid(alpha=0.3); ax.set_aspect("equal")

    # ---------- (1, 0) Multi-IC ensemble in observation space ----------
    ax = fig.add_subplot(2, 2, 3)
    if y_tube_outer is not None and y_tube_inner is not None:
        yo = np.asarray(y_tube_outer); yi = np.asarray(y_tube_inner)
        ax.fill(np.concatenate([yo[:, 0], yi[::-1, 0]]),
                np.concatenate([yo[:, 1], yi[::-1, 1]]),
                color="red", alpha=0.18,
                label=fr"forbidden tube image  $\psi^{{-1}}\{{\rho^*\!\pm\!r_c\}}$")
        ax.plot(np.append(yo[:, 0], yo[0, 0]),
                np.append(yo[:, 1], yo[0, 1]),
                color="darkred", lw=1.0, alpha=0.6)
        ax.plot(np.append(yi[:, 0], yi[0, 0]),
                np.append(yi[:, 1], yi[0, 1]),
                color="darkred", lw=1.0, alpha=0.6)
    # Obstacle disc B(y_obs, r_obs_target) — what auto-rc is sized against.
    r_disc = float(r_obs_target) if r_obs_target is not None else float(r_c)
    ax.add_patch(plt.Circle(y_obs, r_disc, color="black", fill=True,
                            facecolor="darkred", alpha=0.55,
                            label=fr"obstacle disc  $B(y_\mathrm{{obs}}, r_\mathrm{{obs}}={r_disc:.3f})$"))
    ax.add_patch(plt.Circle(y_obs, r_disc, color="black", fill=False, lw=2.0))
    # Inner / outer pseudo-cycle obs-space images — only the active side
    # is drawn in one-sided modes.
    if y_pc_outer is not None and side in ("both", "outer"):
        yo_pc = np.asarray(y_pc_outer)
        ax.plot(np.append(yo_pc[:, 0], yo_pc[0, 0]),
                np.append(yo_pc[:, 1], yo_pc[0, 1]),
                "--", color="darkgoldenrod", lw=1.6, alpha=0.9,
                label=r"outer pseudo-cycle  $\psi^{-1}(\rho^*+r_c/\beta')$")
    if y_pc_inner is not None and side in ("both", "inner"):
        yi_pc = np.asarray(y_pc_inner)
        ax.plot(np.append(yi_pc[:, 0], yi_pc[0, 0]),
                np.append(yi_pc[:, 1], yi_pc[0, 1]),
                "--", color="goldenrod", lw=1.6, alpha=0.9,
                label=r"inner pseudo-cycle  $\psi^{-1}(\rho^*-r_c/\beta')$")
    # Auto-rc clearance arrows (only on the active side).
    if pc_closest is not None and auto_rc_used:
        for pc_side, (pt, dist) in pc_closest.items():
            if side == "outer" and pc_side != "outer":
                continue
            if side == "inner" and pc_side != "inner":
                continue
            ax.annotate("", xy=tuple(pt), xytext=tuple(y_obs),
                        arrowprops=dict(arrowstyle="<->", color="black",
                                        lw=1.0, shrinkA=0, shrinkB=0))
            mid = 0.5 * (np.asarray(y_obs) + np.asarray(pt))
            ax.text(mid[0], mid[1], f"  {dist:.3f}", fontsize=8,
                    color="black",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.85,
                              ec="none"))
    if multi_ic is not None and len(multi_ic) > 0:
        n_ic = len(multi_ic)
        cmap_ic = plt.cm.tab10
        for i, mic in enumerate(multi_ic):
            color = (cmap_ic(i % 10) if n_ic <= 10
                     else plt.cm.viridis(i / max(n_ic - 1, 1)))
            with torch.no_grad():
                ys_det = psi_inv(mic["zs_det"], iflow).detach().numpy()
                ys_nom_i = psi_inv(mic["zs_nom"], iflow).detach().numpy()
            ax.plot(ys_nom_i[:, 0], ys_nom_i[:, 1], "--", color=color,
                    lw=1.4, alpha=0.7)
            ax.plot(ys_det[:, 0], ys_det[:, 1], "-", color=color, lw=1.8)
            ax.plot(ys_det[0, 0], ys_det[0, 1], "o",
                    color=color, markersize=6, markeredgecolor="black",
                    markeredgewidth=0.8)
        ax.plot([], [], "k-",  lw=1.8, label="filtered det. mean")
        ax.plot([], [], "k--", lw=1.4, alpha=0.7, label="nominal")
    ax.set_title(f"Multi-IC ensemble (obs space, "
                 f"n_IC={len(multi_ic) if multi_ic else 0})")
    ax.set_xlabel(r"$y_1$ (norm)"); ax.set_ylabel(r"$y_2$ (norm)")
    ax.legend(loc="best", fontsize=8); ax.grid(alpha=0.3); ax.set_aspect("equal")

    # ---------- (1, 1) Multi-IC latent space, deterministic only --------
    ax = fig.add_subplot(2, 2, 4)
    # cycle + forbidden tube + pseudo-cycles (same overlay as top-right)
    cx, cy = _polar_grid_for_cycle(r_des)
    ax.plot(cx, cy, "k-", lw=1.5, alpha=0.7,
            label=fr"limit cycle $\rho^*={r_des:.2f}$")
    # Actual deformed obstacle  ψ(∂B(y_obs, r_obs))  in latent
    if boundary_z is not None:
        bz = boundary_z.detach().cpu().numpy() if torch.is_tensor(boundary_z) else np.asarray(boundary_z)
        ax.fill(bz[:, 0], bz[:, 1], color="firebrick", alpha=0.6,
                label=fr"deformed obstacle  $\psi(\partial B(y_\mathrm{{obs}}, r_c={r_c:.2f}))$")
        ax.plot(np.append(bz[:, 0], bz[0, 0]),
                np.append(bz[:, 1], bz[0, 1]),
                "k-", lw=1.0, alpha=0.7)
    # Fitted enclosing circle B(c_y, r_y) — the latent obstacle the CBF uses
    if c_y is not None and r_c_lat is not None:
        c_y_np = (c_y.detach().cpu().numpy() if torch.is_tensor(c_y)
                  else np.asarray(c_y))
        circ = plt.Circle(c_y_np, float(r_c_lat), color="blue",
                          fill=False, linewidth=1.8, linestyle="--",
                          label=fr"latent obstacle circle $B(c_y, r_y={r_c_lat:.3f})$")
        ax.add_patch(circ)
        ax.plot(c_y_np[0], c_y_np[1], "b+", markersize=10, mew=1.8)
    inner = max(c_norm - r_c_lat, 0.0)
    outer = c_norm + r_c_lat
    psi_grid = np.linspace(0, 2 * np.pi, 200)
    xo = outer * np.cos(psi_grid); yo = outer * np.sin(psi_grid)
    xi = inner * np.cos(psi_grid); yi = inner * np.sin(psi_grid)
    ax.fill(np.concatenate([xo, xi[::-1]]),
            np.concatenate([yo, yi[::-1]]),
            color="red", alpha=0.18,
            label=fr"forbidden tube $|r|<r_c^{{\mathrm{{lat}}}}={r_c_lat:.3f}$")
    # Pseudo-cycles: ρ such that V(ρ)=0  ⇒  s_T = ±r_y
    # ⇒ ρ = ρ* + (c_norm − ρ* ± r_y)/β'
    pc_outer = r_des + (c_norm - r_des + r_c_lat) / beta_prime
    pc_inner = r_des + (c_norm - r_des - r_c_lat) / beta_prime
    pc_inner = max(pc_inner, 0.0)
    if side in ("both", "outer"):
        px_o = pc_outer * np.cos(psi_grid); py_o = pc_outer * np.sin(psi_grid)
        ax.plot(px_o, py_o, "-", color="darkgoldenrod", lw=1.2, alpha=0.7,
                label=fr"$\rho_\infty^+={pc_outer:.3f}$")
    if side in ("both", "inner") and pc_inner > 1e-3:
        px_i = pc_inner * np.cos(psi_grid); py_i = pc_inner * np.sin(psi_grid)
        ax.plot(px_i, py_i, "-", color="darkgoldenrod", lw=1.2, alpha=0.7,
                label=fr"$\rho_\infty^-={pc_inner:.3f}$")
    # multi-IC trajectories: nominal (dashed) + filtered det. (solid),
    # NO noisy ensemble — this panel is the clean deterministic story.
    if multi_ic is not None and len(multi_ic) > 0:
        n_ic = len(multi_ic)
        cmap_ic = plt.cm.tab10
        for i, mic in enumerate(multi_ic):
            color = (cmap_ic(i % 10) if n_ic <= 10
                     else plt.cm.viridis(i / max(n_ic - 1, 1)))
            zn_arr = mic["zs_nom"].numpy()
            zf_arr = mic["zs_det"].numpy()
            ax.plot(zn_arr[:, 0], zn_arr[:, 1], "--", color=color,
                    lw=1.4, alpha=0.7,
                    label=f"IC {i} nominal (unfiltered, dashed)")
            ax.plot(zf_arr[:, 0], zf_arr[:, 1], "-", color=color, lw=1.8,
                    label=f"IC {i} filtered det. (solid)")
            ax.plot(zf_arr[0, 0], zf_arr[0, 1], "o", color=color,
                    markersize=10, markeredgecolor="black",
                    markeredgewidth=1.2)
        ax.plot([], [], "o", color="white", markersize=10,
                markeredgecolor="black", markeredgewidth=1.2,
                label="IC start (black-edged)")
    ax.plot(0, 0, "k*", markersize=10, label="origin")
    ax.set_title(r"Latent space  $z(t)$  (deterministic, multi-IC)")
    ax.set_xlabel(r"$z_1$"); ax.set_ylabel(r"$z_2$")
    # Place the legend outside the axes so it doesn't cover the trajectory.
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0),
              fontsize=7, borderaxespad=0.)
    ax.grid(alpha=0.3); ax.set_aspect("equal")

    fig.suptitle(
        f"IFlow + radial-transient CBF   "
        f"T_lim={T_lim}, β={beta:.4f}, γ_eff={gamma_eff:.3f}, "
        f"r_c={r_c:.3f}, r_y_lat={r_c_lat:.3f}, side={side}, "
        f"noise_vis_scale={noise_vis_scale} | "
        f"empirical safe = {n_safe}/{n_total}",
        fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Plot saved: {out_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Closed-form radial-transient CBF for limit-cycle IFlow")
    parser.add_argument("--shape", default="RShape")
    parser.add_argument("--ckpt", default=None,
                        help="path to IFlow .pt; default: examples/checkpoints/<shape>/final.pt")
    parser.add_argument("--T", type=float, default=5.0,
                        help="rollout horizon (s)")
    parser.add_argument("--T-lim", type=float, default=0.005,
                        help="CBF lookahead horizon T_lim (s).  β = exp(2 a_φ T_lim). "
                             "Default 0.005 with v_r=10 gives β≈0.90, inflation "
                             "r_c/√β ≈ 1.05 — pseudo-cycle hugs the safe boundary "
                             "ρ* ± r_c.  Larger T_lim ⇒ smaller β ⇒ more conservative "
                             "(pseudo-cycle pushed further from the cycle).  T_lim → 0 "
                             "recovers the direct CBF on h(r) = r² − r_c².")
    parser.add_argument("--gamma-cbf", type=float, default=3.0,
                        help="CBF rate γ (default 3.0).  Set to 0 to fall back "
                             "to the -2 a_φ always-active simplification.")
    parser.add_argument("--r-c", type=float, default=0.30,
                        help="obstacle radius (latent radial half-width = obs disc radius).")
    parser.add_argument("--obs-psi", type=float, default=0.0,
                        help="angular position of the obstacle on the cycle, radians.")
    parser.add_argument("--auto-rc-side", choices=["both", "outer", "inner"],
                        default="both",
                        help="Which pseudo-cycle(s) the bisection AND the "
                             "CBF must keep safe.  'outer' forbids the inside "
                             "(ρ_T < c_norm + r_y) — trajectories pin to the "
                             "outer pseudo-cycle.  'inner' forbids the outside. "
                             "'both' uses the symmetric tube.  Use one-sided "
                             "when ψ collapses one side of the cycle near the "
                             "obstacle (then 'both' is infeasible).")
    parser.add_argument("--auto-rc", action="store_true",
                        help="Override --r-c by bisecting for the smallest "
                             "latent tube half-width such that both the inner "
                             "and outer pseudo-cycles clear the obs-space "
                             "obstacle disc B(y_obs, r_obs).")
    parser.add_argument("--obs-r", type=float, default=None,
                        help="Obstacle disc radius in OBSERVATION space.  Used "
                             "by --auto-rc as the safety target (the disc the "
                             "trajectory must avoid in obs space).  If unset, "
                             "defaults to the value of --r-c.")
    parser.add_argument("--n-noise", type=int, default=20,
                        help="number of stochastic rollouts for the chance check.")
    parser.add_argument("--noise-vis-scale", type=float, default=1.0,
                        help="scalar multiplier on diffusion sqrt(Q) in noisy rollouts.")
    parser.add_argument("--n-ic", type=int, default=5,
                        help="number of ICs for the multi-IC panel.")
    parser.add_argument("--n-noise-per-ic", type=int, default=5,
                        help="noisy rollouts per IC.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)

    ckpt_path = (Path(args.ckpt) if args.ckpt else
                 _HERE / "examples" / "checkpoints" / args.shape / "final.pt")
    print(f"Loading IROS-IFlow checkpoint: {ckpt_path}")
    iflow, cfg = load_iflow_lc(ckpt_path, device="cpu")
    dt = cfg["dt"]
    print(f"  dim={cfg['dim']}  depth={cfg['depth']}  dt={dt}  shape={cfg['filename']}")
    if cfg["dim"] != 2:
        raise NotImplementedError("radial-transient CBF is dim=2 only")

    # ---- Polar parameters ----
    a_phi, r_des, w, sigma_r_sq = extract_lc_params(iflow.dynamics)
    beta = math.exp(2.0 * a_phi * args.T_lim)
    # γ = 0 routes to the always-active simplification (-2 a_φ); any other
    # non-zero value is used directly.  Default 3.0.
    gamma = (-2.0 * a_phi) if abs(float(args.gamma_cbf)) < 1e-9 else float(args.gamma_cbf)
    print(f"\n  Polar parameters:")
    print(f"    a_φ        = {a_phi:+.4f}    (= -v_r, must be < 0)")
    print(f"    ρ*         = {r_des:+.4f}")
    print(f"    b_φ (ω)    = {w:+.4f}")
    print(f"    σ_r²       = {sigma_r_sq:.6f}")
    print(f"    T_lim      = {args.T_lim}")
    print(f"    β          = {beta:.6g}    (= exp(2 a_φ T_lim))")
    if beta < 1e-3:
        print(f"    ⚠ WARNING: β is very small.  Inflation r_c/√β will be "
              f"huge and the CBF is ill-conditioned.  Reduce --T-lim "
              f"(try {0.5/abs(a_phi):.3f}).")
    print(f"    γ          = {gamma:+.4f}  "
          f"({'always-active -2a_φ (γ=0)' if abs(float(args.gamma_cbf)) < 1e-9 else 'user value'})")
    print(f"    r_obs (obs-space disc radius)  = {args.r_c}")

    # ---- Data + ICs ----
    data = iros_dataset.IROS(filename=cfg["filename"])
    demo0 = np.asarray(data.train_data[0])         # (T_demo, 2)
    y0_np = demo0[0].copy()
    y0 = torch.from_numpy(y0_np).float()
    with torch.no_grad():
        z_0 = psi(y0, iflow).detach()
    print(f"\n  y_0 (obs)   = {y0.tolist()}")
    print(f"  z_0 (latent) = {z_0.tolist()}    (||z_0|| = {z_0.norm().item():.3f})")

    # ---- Obstacle placement ----
    # On-cycle latent point at angle obs_psi
    z_obs_lat = torch.tensor([r_des * math.cos(args.obs_psi),
                              r_des * math.sin(args.obs_psi)],
                             dtype=torch.float32)
    with torch.no_grad():
        y_obs_t = psi_inv(z_obs_lat, iflow).detach()
    y_obs_np = y_obs_t.numpy()
    print(f"\n  Obstacle: on-cycle at angular position ψ_obs = {args.obs_psi:.3f} rad")
    print(f"    z_obs (latent center) = {z_obs_lat.tolist()}")
    print(f"    y_obs (obs center)    = {y_obs_np.tolist()}")
    print(f"    r_obs (obs disc radius) = {args.r_c}")

    # SIMPLE FORMULATION: r_c is treated as a *latent constant* — the
    # half-width of the avoidance tube around the cycle ρ*.  No pull-back
    # through ψ; no fitted enclosing circle.  c_norm := ρ* (cycle anchor).
    # The "obstacle" is by definition the radial annulus
    #   {ρ : ρ* − r_c ≤ ρ ≤ ρ* + r_c}
    # which, mapped through ψ⁻¹, becomes a curved tube in observation space.
    c_norm = float(r_des)
    # If --auto-rc, bisect for the smallest r_y_lat such that both
    # pseudo-cycles in obs space clear the disc B(y_obs, r_obs).  Otherwise
    # use the user-supplied --r-c directly as the latent half-width.
    r_obs_target = float(args.obs_r) if args.obs_r is not None else float(args.r_c)
    if args.auto_rc:
        beta_prime_pre = math.exp(a_phi * args.T_lim)
        print(f"\n  --auto-rc: bisecting for smallest r_y_lat (side="
              f"{args.auto_rc_side}) such that the requested pseudo-cycle(s) "
              f"clear B(y_obs, r_obs={r_obs_target:.3f}) in obs ...")
        r_y_lat, d_in_auto, d_out_auto = find_min_rc(
            iflow, y_obs_t, r_obs_target, r_des, beta_prime_pre,
            K=200, tol=1e-3, max_iter=30, safety=1.02,
            side=args.auto_rc_side)
        print(f"    r_y_lat (auto-rc)  = {r_y_lat:.4f}")
        print(f"    inner pseudo-cycle clearance = {d_in_auto:.4f}  (target ≥ {1.02*r_obs_target:.4f})")
        print(f"    outer pseudo-cycle clearance = {d_out_auto:.4f}")
    else:
        r_y_lat = float(args.r_c)
    c_y = None
    print(f"    using r_c as latent tube half-width (no pull-back)")
    print(f"    c_norm = ρ*                       = {c_norm:.4f}")
    print(f"    r_y    = r_c (latent constant)    = {r_y_lat:.4f}")

    # Pre-compute the latent tube → observation image curves for plotting.
    # Sample (ρ* ± r_c, ψ) at K angles and push back through ψ⁻¹.
    K_tube = 200
    psi_grid_tube = torch.linspace(0, 2.0 * math.pi, K_tube + 1)[:-1]
    rho_outer = r_des + r_y_lat
    rho_inner = max(r_des - r_y_lat, 1e-6)
    z_outer_polar = torch.stack(
        [rho_outer * torch.cos(psi_grid_tube),
         rho_outer * torch.sin(psi_grid_tube)], dim=-1)
    z_inner_polar = torch.stack(
        [rho_inner * torch.cos(psi_grid_tube),
         rho_inner * torch.sin(psi_grid_tube)], dim=-1)
    with torch.no_grad():
        y_outer = psi_inv(z_outer_polar, iflow).detach().numpy()
        y_inner = psi_inv(z_inner_polar, iflow).detach().numpy()
    # No deformed-obstacle polygon in this formulation; the latent panels
    # rely on the radial-tube annulus alone for the obstacle visualization.
    boundary_z = None

    # Pseudo-cycle obs-space images — where the closed-loop trajectory PINS.
    # Latent circle of radius ρ* ± r_c/β' pushed through ψ⁻¹.  These are the
    # actual safety-relevant curves in obs space.
    beta_prime_vis = math.exp(a_phi * args.T_lim)
    rho_pc_outer = r_des + r_y_lat / beta_prime_vis
    rho_pc_inner = max(r_des - r_y_lat / beta_prime_vis, 1e-6)
    y_pc_outer = push_latent_circle_to_obs(iflow, rho_pc_outer, K=K_tube)
    y_pc_inner = push_latent_circle_to_obs(iflow, rho_pc_inner, K=K_tube)
    # Closest points on each pseudo-cycle to y_obs (for the auto-rc cue).
    d_pc_in_min, idx_in_min, _ = min_dist_circle_to_point(
        iflow, rho_pc_inner, y_obs_t, K=K_tube)
    d_pc_out_min, idx_out_min, _ = min_dist_circle_to_point(
        iflow, rho_pc_outer, y_obs_t, K=K_tube)
    pc_closest_pts = {
        "inner": (y_pc_inner[idx_in_min], d_pc_in_min),
        "outer": (y_pc_outer[idx_out_min], d_pc_out_min),
    }
    print(f"  Pseudo-cycle clearances in obs space:")
    print(f"    inner pseudo-cycle min ‖y − y_obs‖ = {d_pc_in_min:.4f}")
    print(f"    outer pseudo-cycle min ‖y − y_obs‖ = {d_pc_out_min:.4f}")
    print(f"    obstacle disc radius r_obs         = {r_obs_target:.4f}")

    # Forbidden radial tube
    inner_safe = max(c_norm - r_y_lat, 0.0)
    outer_safe = c_norm + r_y_lat
    print(f"    forbidden radial tube  ρ ∈ [{inner_safe:.4f}, {outer_safe:.4f}]")
    print(f"    cycle ρ*={r_des:.3f} is INSIDE the tube by construction (anchor = ρ*); "
          f"trajectory will pin to displaced pseudo-cycle.")

    # Pseudo-cycle radii (closed-loop steady-state of the filter):
    # solve  V(ρ_∞) = 0  ⇒  s_T = ±r_y  ⇒  ρ(T_lim, ρ_∞) = c_norm ± r_y
    # ρ_∞ = ρ* + (c_norm − ρ* ± r_y) / β'
    beta_prime = math.exp(a_phi * args.T_lim)   # single exponent
    pseudo_outer = r_des + (c_norm - r_des + r_y_lat) / beta_prime
    pseudo_inner = r_des + (c_norm - r_des - r_y_lat) / beta_prime
    inflation = 1.0 / beta_prime
    safe_inner = max(r_des - r_y_lat, 0.0)
    safe_outer = r_des + r_y_lat
    print(f"    β' = e^(a_φ T_lim)                = {beta_prime:.4f}")
    print(f"    safe boundary  ρ* ± r_c           = ({safe_inner:.4f}, {safe_outer:.4f})")
    print(f"    pseudo-cycle   ρ* ± r_c/β'        = ({pseudo_inner:.4f}, {pseudo_outer:.4f})")
    print(f"    inflation factor 1/β'             = {inflation:.4f}  "
          f"(=1 ⇒ trajectory pins exactly at the safe boundary; "
          f">1 ⇒ trajectory settles further from the cycle, lookahead-conservative)")
    if inflation > 1.5:
        print(f"    ⚠ inflation > 1.5 — trajectory will settle noticeably further "
              f"from the cycle than the safe boundary.  Reduce --T-lim "
              f"(try {args.T_lim/5:.3f}) for tighter behaviour.")

    # ---- Output dir ----
    out_dir = Path(args.out_dir or
                   _HERE.parent / "results_iflow_radial_transient" / args.shape)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  Output directory: {out_dir}")

    # ---- Diagnostic on z_0 ----
    z_polar0 = iflow.dynamics.transform(z_0.unsqueeze(0), reverse=False)
    rho0 = float(z_polar0[0, 0].item())
    s_T0 = (r_des - c_norm) + (rho0 - r_des) * beta_prime
    V0 = s_T0 * s_T0 - r_y_lat * r_y_lat
    u0 = radial_cbf_correction(rho0, r_des, c_norm, r_y_lat, a_phi, gamma,
                               args.T_lim, sigma_r_sq=0.0,
                               side=args.auto_rc_side)
    print(f"  ρ(z_0)     = {rho0:+.4f}")
    print(f"  s_T(z_0)   = {s_T0:+.4f}        (predicted distance from c_norm at T_lim)")
    print(f"  V(z_0)     = {V0:+.4f}        (>0 ⇔ predicted safe over T_lim)")
    print(f"  u_ρ*(z_0)  = {u0:+.4f}")

    # ---- Rollouts ----
    params = (a_phi, r_des, c_norm, r_y_lat, gamma, args.T_lim, sigma_r_sq)
    print(f"\n  Rolling out: T={args.T}s, dt={dt}, n_noise={args.n_noise}, "
          f"noise_vis_scale={args.noise_vis_scale} ...")
    zs_nom, _ = rollout_lc(z_0, iflow, dt, args.T, params,
                            apply_cbf=False, noise=False)
    zs_filt_det, us_filt = rollout_lc(z_0, iflow, dt, args.T, params,
                                       apply_cbf=True, noise=False,
                                       side=args.auto_rc_side)
    zs_noise_filt_list = []
    for _ in range(args.n_noise):
        zs_n, _ = rollout_lc(z_0, iflow, dt, args.T, params,
                              apply_cbf=True, noise=True,
                              noise_scale=args.noise_vis_scale,
                              side=args.auto_rc_side)
        zs_noise_filt_list.append(zs_n)

    # ---- Multi-IC ensemble ----
    # Sample ICs as a RING in latent space rather than from demo starts
    # (demo starts in IROS data are nearly identical, giving overlapping
    # trajectories).  Half of the ICs sit *inside* the cycle at radius
    # ρ_in = max(ρ* − 0.5, 0.1), half *outside* at radius ρ_out = ρ* + 0.5.
    # Evenly-spaced angles, with inside/outside angles staggered.
    n_ic_eff = max(2, args.n_ic)
    n_inside = n_ic_eff // 2
    n_outside = n_ic_eff - n_inside
    rho_in  = max(r_des - 0.5, 0.1)
    rho_out = r_des + 0.5
    angles_in  = torch.linspace(0, 2.0 * math.pi, n_inside  + 1)[:-1]
    angles_out = (torch.linspace(0, 2.0 * math.pi, n_outside + 1)[:-1]
                  + math.pi / max(n_outside, 1))   # stagger from inner ring
    z0_inside  = torch.stack([rho_in  * torch.cos(angles_in),
                              rho_in  * torch.sin(angles_in)], dim=-1)
    z0_outside = torch.stack([rho_out * torch.cos(angles_out),
                              rho_out * torch.sin(angles_out)], dim=-1)
    # Three extra ICs *inside the danger zone* itself:
    #  - on the limit cycle           (ρ = ρ*)
    #  - just outside the cycle       (ρ = ρ* + 0.4 r_c)  ← inside outer half
    #  - just inside the cycle        (ρ = ρ* − 0.4 r_c)  ← inside inner half
    # All three are in the forbidden tube and let you see the recovery
    # behaviour from a danger-zone IC.  Angles chosen distinct from the
    # ring ICs so trajectories don't overlap visually.
    danger_ic_specs = [
        ("on cycle",        r_des,                  0.0),               # right side
        ("just outside",    r_des + 0.4 * r_y_lat,  2.0 * math.pi / 3), # upper-left
        ("just inside",     r_des - 0.4 * r_y_lat,  4.0 * math.pi / 3), # lower-left
    ]
    z0_danger = torch.tensor(
        [[rho * math.cos(psi), rho * math.sin(psi)]
         for (_, rho, psi) in danger_ic_specs], dtype=torch.float32)

    z0_ring = torch.cat([z0_inside, z0_outside, z0_danger], dim=0).float()
    n_ic_eff = z0_ring.shape[0]
    print(f"  Multi-IC ensemble (ring + danger sampling): "
          f"{n_inside} inside ρ={rho_in:.2f} + {n_outside} outside ρ={rho_out:.2f} "
          f"+ 3 in-tube  → {n_ic_eff} ICs × "
          f"(1 nom + 1 det + {args.n_noise_per_ic} noisy) ...")
    for label, rho, psi_a in danger_ic_specs:
        print(f"    danger IC '{label}'  at  ρ={rho:.3f}, ψ={psi_a:.3f}rad  "
              f"(inside tube [{r_des - r_y_lat:.3f}, {r_des + r_y_lat:.3f}])")
    multi_ic = []
    for i in range(n_ic_eff):
        z0_i = z0_ring[i]
        with torch.no_grad():
            y0_i_np = psi_inv(z0_i, iflow).detach().numpy()
        zs_det_i, _ = rollout_lc(z0_i, iflow, dt, args.T, params,
                                  apply_cbf=True, noise=False,
                                  side=args.auto_rc_side)
        zs_nom_i, _ = rollout_lc(z0_i, iflow, dt, args.T, params,
                                  apply_cbf=False, noise=False)
        zs_noise_i = []
        for _ in range(args.n_noise_per_ic):
            zs_n_i, _ = rollout_lc(z0_i, iflow, dt, args.T, params,
                                    apply_cbf=True, noise=True,
                                    noise_scale=args.noise_vis_scale,
                                    side=args.auto_rc_side)
            zs_noise_i.append(zs_n_i)
        multi_ic.append({"y0_np": y0_i_np,
                         "zs_det": zs_det_i,
                         "zs_nom": zs_nom_i,
                         "zs_noise": zs_noise_i})

    # ---- Diagnostics ----
    # Empirical safety check uses the side-appropriate latent constraint:
    #   both:  |ρ − ρ*| − r_y ≥ 0  (outside symmetric tube)
    #   outer: ρ − (ρ* + r_y) ≥ 0   (above outer half-plane)
    #   inner: (ρ* − r_y) − ρ ≥ 0   (below inner half-plane)
    def _radial_min_h(zs):
        with torch.no_grad():
            zp = iflow.dynamics.transform(zs, reverse=False).numpy()
        rho_t = zp[:, 0]
        if args.auto_rc_side == "both":
            return float(np.abs(rho_t - r_des).min() - r_y_lat)
        elif args.auto_rc_side == "outer":
            return float((rho_t - (r_des + r_y_lat)).min())
        else:  # inner
            return float(((r_des - r_y_lat) - rho_t).min())

    h_nom  = _radial_min_h(zs_nom)
    h_filt = _radial_min_h(zs_filt_det)
    n_safe = 0
    for zs_n in zs_noise_filt_list:
        if _radial_min_h(zs_n) >= 0.0:
            n_safe += 1
    n_active = int((us_filt.abs() > 1e-9).sum().item())

    h_label = {"both":  "min |ρ - ρ*| - r_y",
               "outer": "min ρ - (ρ* + r_y)",
               "inner": "min (ρ* - r_y) - ρ"}[args.auto_rc_side]
    print(f"\n  latent  min h, unfiltered    = {h_nom:+.4f}    ({h_label})")
    print(f"  latent  min h, filtered det. = {h_filt:+.4f}  "
          f"(CBF active {n_active}/{len(us_filt)} steps, side={args.auto_rc_side})")
    print(f"  stochastic safe trajectories = {n_safe}/{args.n_noise}  "
          f"({100*n_safe/max(args.n_noise,1):.0f}%)")

    plot_results(iflow, params, args.T_lim, beta, r_des, args.r_c, a_phi,
                 demo0, y_obs_np, z_obs_lat,
                 zs_nom, zs_filt_det, zs_noise_filt_list,
                 us_filt, multi_ic,
                 out_dir / f"{args.shape}_iflow_radial_transient.png",
                 args.gamma_cbf if args.gamma_cbf is not None else gamma,
                 gamma, n_safe, args.n_noise,
                 noise_vis_scale=args.noise_vis_scale,
                 r_c_lat=r_y_lat, c_norm=c_norm, c_y=c_y,
                 boundary_z=boundary_z,
                 y_tube_outer=y_outer, y_tube_inner=y_inner,
                 y_pc_outer=y_pc_outer, y_pc_inner=y_pc_inner,
                 pc_closest=pc_closest_pts, r_obs_target=r_obs_target,
                 auto_rc_used=args.auto_rc, side=args.auto_rc_side)

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"  shape={args.shape}  T_lim={args.T_lim}  β={beta:.4f}  "
          f"γ={gamma:.3f}  r_c={args.r_c}")
    print(f"  obs-space  min h:  unfiltered={h_nom:+.4f}   filtered det.={h_filt:+.4f}")
    print(f"  CBF active in {n_active}/{len(us_filt)} steps")
    print(f"  stochastic empirical safe = {n_safe}/{args.n_noise}")


if __name__ == "__main__":
    main()
