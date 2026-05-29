"""Stochastic safety filter for ImitationFlow via polyhedral reachability.

Mirrors `euclideanizing_flows/online_hjb_latent.py`, but for the *stochastic*
LASA story (Imitation.pdf, Urain et al. IROS 2020):

    deterministic eflow:  dz = -z/||z|| dt
    ImitationFlow:        dz =  Kv·tanh(Kp·z) dt + sqrt(Q) dB        (latent)
                          y  = h_θ(z)                                 (emission)

Pipeline:
  1. Load a trained ImitationFlow checkpoint (config + weights).
  2. Linearize the latent drift at z=0:  A = Kv · Kp  (diagonal, Hurwitz).
     Diffusion covariance: Q = diag(exp(log_var)).
  3. Stationary covariance Σ_∞ via continuous-time Lyapunov:
        A Σ_∞ + Σ_∞ Aᵀ + Q = 0   (scipy.linalg.solve_continuous_lyapunov).
  4. Push task-space obstacle ∂B(y_c, r) through h_θ to get the deformed
     boundary in latent space; fit a smallest-enclosing-circle (c_y, r_y).
  5. Polyhedral safety value
        V(z₀) = min_{x ∈ P(z₀)}  ||x - c_y||² - r_y²
     where P(z₀) is the half-strip from polyhedral_reachability_safety.md
     oriented along the chord z₀ → 0 with k σ_v cross-thickness.
     Computed in closed form as a min over 5 candidates (3 face projections
     + 2 vertices), each a smooth tensor expression in z₀ → autograd handles
     ∇_{z₀} V via the envelope theorem at the active candidate.
  6. CBF QP in latent space:
        u_z* = ∇V · ReLU(-α·V - ∇V·f) / ||∇V||²
     and integrate dz/dt = f(z) + u_z*  (deterministic), or with stochastic
     noise dz = (f+u_z*)dt + sqrt(Q dt)·ξ to validate the chance bound
     empirically.
  7. Recover task-space trajectory via h_θ^{-1}.

Sign-convention note for n_3.  polyhedral_reachability_safety.md gives the
intrinsic form `-û·x ≤ 0`, but with û = -z₀/||z₀|| (pointing TOWARD the goal
from z₀) that puts the strip on the wrong side of the cap line.  Geometric
re-derivation gives n_3 = +û with `û·x ≤ 0` ⇔ x is on the z₀ side of the
goal.  The vertex formulas V_{13} = -kσ_v v̂ and V_{23} = +kσ_v v̂ are
unchanged because they depend only on the orthogonal cap-line equation
n_3·x = 0, not on the sign of n_3.

Caveat on the chance bound.  Σ_∞ is the *stationary* covariance.  During
transit the instantaneous variance can exceed Σ_∞ (saturated drift, slower
contraction), so the per-instant chance bound Φ(-k) is only asymptotically
tight.  Increase --k-cbf to inflate the strip if empirical safety dips
below the stated level.

Run:
    python3 iflow/online_polyhedral.py --shape Sshape --obs-r 0.05

If the IFlow checkpoint is missing, train it first:
    python3 iflow/examples/train_lasa.py     # writes examples/checkpoints/<shape>/final.pt
"""

from __future__ import annotations
import os, sys, math, argparse
from pathlib import Path

import numpy as np
import scipy.linalg as la
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from iflow import model
from iflow.dataset import lasa_dataset


# =============================================================================
# Model construction & checkpoint loading  (mirrors examples/rollout_lasa.py)
# =============================================================================

def _coupling_layer(dim):
    return model.CouplingLayer(dim)


def _create_flow_seq(dim, depth):
    chain = []
    for _ in range(depth):
        chain.append(_coupling_layer(dim))
        chain.append(model.RandomPermutation(dim))
        chain.append(model.LULinear(dim))
    chain.append(_coupling_layer(dim))
    return model.SequentialFlow(chain)


def build_iflow(cfg, device):
    """Reconstruct architecture matching the trained checkpoint.

    Dispatches the latent dynamics class on cfg['dynamics']:
      - 'tanh'   (default for backward compat) → TanhStochasticDynamics
      - 'linear' → LinearStochasticDynamics  (smooth exponential, tight Σ_∞)
    """
    dyn_type = cfg.get("dynamics", "tanh")
    if dyn_type == "linear":
        dynamics = model.LinearStochasticDynamics(
            cfg["dim"], dt=cfg["dt"], T_to_stable=cfg["T_to_stable"])
    elif dyn_type == "tanh":
        dynamics = model.TanhStochasticDynamics(
            cfg["dim"], dt=cfg["dt"], T_to_stable=cfg["T_to_stable"])
    else:
        raise ValueError(f"unknown cfg['dynamics']={dyn_type!r}; "
                         "expected 'tanh' or 'linear'")
    flow = _create_flow_seq(cfg["dim"], cfg["depth"])
    iflow = model.ContinuousDynamicFlow(
        dynamics=dynamics, model=flow, dim=cfg["dim"]).to(device)
    return iflow


def load_iflow(ckpt_path, device="cpu"):
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(
            f"IFlow checkpoint not found: {ckpt_path}\n"
            f"Train first:  python3 {_HERE}/examples/train_lasa.py")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    iflow = build_iflow(ckpt["config"], device)
    iflow.load_state_dict(ckpt["state_dict"])
    iflow.eval()
    return iflow, ckpt["config"], ckpt.get("data_norm", None)


# =============================================================================
# Diffeomorphism wrappers
# =============================================================================

def psi(y, iflow):
    """Forward map y → z (task → latent)."""
    if y.dim() == 1:
        y = y.unsqueeze(0); squeeze = True
    else:
        squeeze = False
    z = iflow.flow_forward(y)
    return z.squeeze(0) if squeeze else z


def psi_inv(z, iflow):
    """Inverse map z → y (latent → task)."""
    if z.dim() == 1:
        z = z.unsqueeze(0); squeeze = True
    else:
        squeeze = False
    y = iflow.flow_backward(z)
    return y.squeeze(0) if squeeze else y


# =============================================================================
# Latent linearization & stationary covariance
# =============================================================================

def extract_linearization(dynamics):
    """Return (A, Q) for the latent SDE  dz = A z dt + L dB  near z=0.

    Dispatch on dynamics class:
      LinearStochasticDynamics:  f(z) = A z       →  A = dynamics.A   (exact)
      TanhStochasticDynamics:    f(z) = Kv·tanh(Kp z)
                                 ∂f/∂z|_{z=0} = Kv · Kp               (linearization)

    Q = diag(exp(log_var)) for both.

    Caveat for the Tanh case: the linearization is tight only for ||Kp z|| ≲ 1
    (i.e. ||z|| ≲ 1/Kp[0,0] ≈ 0.01).  For larger z the drift saturates to
    constant velocity Kv·sign(z), which contracts SLOWER than the linearization
    predicts.  As a result Σ_∞ from this A is the ASYMPTOTIC variance bound;
    transient variance during long transits may exceed it (see module docstring).
    The Linear case is exact at every z, so Σ_∞ is a tight upper bound on
    Σ(t) for all finite t — recommended for safety guarantees.
    """
    if isinstance(dynamics, model.LinearStochasticDynamics):
        A = dynamics.A.detach().cpu().numpy().astype(float)
    elif isinstance(dynamics, model.TanhStochasticDynamics):
        Kv = dynamics.Kv.detach().cpu().numpy().astype(float)
        Kp = dynamics.Kp.detach().cpu().numpy().astype(float)
        A = Kv @ Kp
    else:
        raise NotImplementedError(
            f"extract_linearization: unsupported dynamics class "
            f"{type(dynamics).__name__}")
    var = torch.diag(torch.exp(dynamics.log_var)).detach().cpu().numpy()
    return A, var.astype(float)


def compute_sigma_inf(A, Q):
    """Solve  A Σ + Σ Aᵀ + Q = 0  for the stationary covariance."""
    return la.solve_continuous_lyapunov(A, -Q)


# =============================================================================
# Push obstacle into latent space; fit smallest enclosing circle
# =============================================================================

def precompute_deformed_obstacle(iflow, y_c, r, K=200):
    """Return (boundary_z, boundary_y, thetas) — deformed obstacle in latent."""
    thetas = torch.linspace(0, 2 * math.pi, K + 1)[:-1]
    by = y_c.unsqueeze(0) + r * torch.stack(
        [torch.cos(thetas), torch.sin(thetas)], dim=-1)
    with torch.no_grad():
        bz = psi(by, iflow).detach()
    return bz, by.detach(), thetas


def fit_enclosing_circle(boundary_z, safety=1e-3):
    """Smallest-enclosing-circle: minimise  max_k ||z_k - c||  over c.

    1. Kåsa algebraic LSQ for an initial centre.
    2. Nelder-Mead minimax refinement.
    3. Inflate r by (1+safety) so the disc strictly contains every sample.
    """
    from scipy.optimize import minimize
    pts = (boundary_z.detach().cpu().numpy() if torch.is_tensor(boundary_z)
           else np.asarray(boundary_z))
    A = np.column_stack([2.0 * pts, np.ones(len(pts))])
    b = (pts ** 2).sum(axis=1)
    x_kasa, *_ = np.linalg.lstsq(A, b, rcond=None)
    c0 = np.array([x_kasa[0], x_kasa[1]], dtype=float)

    def max_dist(c):
        return float(np.max(np.linalg.norm(pts - c, axis=1)))

    res = minimize(max_dist, c0, method="Nelder-Mead",
                   options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 1000})
    c_opt = res.x
    r_opt = max_dist(c_opt) * (1.0 + safety)
    return torch.tensor(c_opt, dtype=torch.float32), float(r_opt)


# =============================================================================
# Auto-locate the vertical segment of a demo (for J-shape obstacle placement)
# =============================================================================

def find_vertical_midpoint(demo, ratio=2.0):
    """Index of the middle of the longest near-vertical run in a 2-D demo.

    A step (y_{i+1} - y_i) is "near-vertical" when |Δy_2| > ratio · |Δy_1|
    (i.e. the path-tangent angle is within atan(1/ratio) of vertical).
    Returns the demo index at the midpoint of the longest such contiguous run.
    Falls back to the geometric midpoint if no vertical segment is detected.

    For the LASA J-shape this picks out the long downward stroke; with the
    default ratio=2 the cutoff is ≈ 63° from horizontal.
    """
    demo = np.asarray(demo, dtype=float)
    if len(demo) < 3:
        return len(demo) // 2
    diffs = np.diff(demo, axis=0)
    eps = 1e-12
    is_vert = np.abs(diffs[:, 1]) > ratio * (np.abs(diffs[:, 0]) + eps)
    if not is_vert.any():
        return len(demo) // 2
    best_len, best_mid = 0, len(demo) // 2
    cur_start = 0
    for i in range(len(is_vert) + 1):
        if i == len(is_vert) or not is_vert[i]:
            run_len = i - cur_start
            if run_len > best_len:
                best_len = run_len
                best_mid = (cur_start + i) // 2
            cur_start = i + 1
    return int(best_mid)


# =============================================================================
# Polyhedral V and ∇V via autograd  (the new piece)
# =============================================================================

def polyhedral_value_and_grad(z_0, c_y, r_y, Sigma_inf, k=2.0,
                              eps_norm=1e-6, eps_feas=1e-7):
    """Closed-form V(z) = min_{x ∈ P(z)} ||x - c_y||² - r_y²,  via 8-candidate
    enumeration; ∇V by autograd at the active candidate (envelope theorem).

    Polyhedron P(z) is now a CLOSED RECTANGLE running along the chord
    z → 0, with k σ_v cross-thickness and BOTH end-caps:
        n_1 = -v̂,  d_1 = k σ_v        ─┐  ─┐
        n_2 = +v̂,  d_2 = k σ_v         ├─   │   half-strip thickness
        n_3 = +û,  d_3 = 0             ─┘   │   cap at the goal end (origin)
        n_4 = -û,  d_4 = ||z||              ─┘   cap at the start end (z)
    where  û = -z/||z||,  v̂ = R_{+90}·û = (-û₂, û₁),  σ_v² = v̂ᵀ Σ_∞ v̂.

    The new 4th face passes through z (the query state) perpendicular to the
    chord, so the rectangle covers exactly the chord from the current state
    to the goal.  As the rollout progresses (z → 0), the rectangle shrinks.
    Trajectories beyond z (further from the origin than the current state)
    are no longer counted as inside the reach tube — that's the correct
    forward-reachable set for an autonomous contracting flow.

    Candidate set (8 total):
        face i ∈ {1,2,3,4}:  x_i* = c + s_i n_i,  s_i = d_i - n_iᵀc
                              (used iff s_i < 0 AND projection feasible
                               against the other 3 faces)
        vertex V_{13} = -k σ_v v̂          (top-goal corner)
        vertex V_{23} = +k σ_v v̂          (bottom-goal corner)
        vertex V_{14} = -k σ_v v̂ - ||z|| û   (top-start corner; on z's line)
        vertex V_{24} = +k σ_v v̂ - ||z|| û   (bottom-start corner; on z's line)
        ( L_1 ∥ L_2 and L_3 ∥ L_4 → no V_{12} or V_{34} )
    All 4 vertices are always feasible against their two non-incident faces
    by orthogonality (v̂ ⊥ û), so we only filter face projections.

    Special cases:
        c ∈ P  (all s_i ≥ 0) → x* = c, V = -r_y² with ∇V = 0.
        ||z|| < eps_norm    → at goal, trajectory is a point; V = ||c||−r_y.

    Returns (V_detached, gradV_detached) — both 2-D tensors on z's device.
    """
    if z_0.shape[-1] != 2:
        raise ValueError("polyhedral V is constructed for dim=2 only")
    Sig = (Sigma_inf if torch.is_tensor(Sigma_inf)
           else torch.tensor(Sigma_inf, dtype=z_0.dtype, device=z_0.device))

    z = z_0.detach().clone().requires_grad_(True)
    L = z.norm()

    if float(L.item()) < eps_norm:
        # at goal: trajectory is a single point at origin
        V0 = (torch.zeros_like(z) - c_y).norm() - r_y
        return V0.detach(), torch.zeros_like(z_0)

    u_hat   = -z / L.clamp_min(eps_norm)
    v_hat   = torch.stack([-u_hat[1], u_hat[0]])               # R_{+90} û
    sigma_v = torch.sqrt((v_hat @ Sig @ v_hat).clamp_min(1e-18))
    half_w  = k * sigma_v                                       # k σ_v
    chord   = L                                                 # ||z||

    # Stack normals & RHS for all 4 faces
    zero_t = torch.zeros((), dtype=z.dtype, device=z.device)
    n = torch.stack([-v_hat, v_hat, u_hat, -u_hat], dim=0)      # (4, 2)
    d = torch.stack([half_w, half_w, zero_t, chord])            # (4,)

    # Signed slacks of c against each face
    s = d - n @ c_y                                             # (4,)

    # Case 0: c ∈ P  →  V = -r²
    if bool((s.detach() >= -eps_feas).all()):
        return (torch.tensor(-r_y * r_y, dtype=z.dtype, device=z.device),
                torch.zeros_like(z_0))

    # ---------- Face projections (4 candidates) ----------
    cand_face = c_y.unsqueeze(0) + s.unsqueeze(-1) * n          # (4, 2)
    d2_face   = (s ** 2)                                        # (4,)
    nx_face   = cand_face @ n.T                                 # (4, 4)

    feas_face = []
    for i in range(4):
        ok = bool(s[i].detach().item() < eps_feas)
        if ok:
            for j in range(4):
                if j == i:
                    continue
                if not bool((nx_face[i, j] <= d[j] + eps_feas).item()):
                    ok = False; break
        feas_face.append(ok)
    feas_face = torch.tensor(feas_face, dtype=torch.bool, device=z.device)

    # ---------- Vertex projections (4 candidates) ----------
    # v̂ ⊥ û, so V_{ij} = d_i n_i + d_j n_j collapses cleanly.
    chord_u = chord * u_hat
    V13 = -half_w * v_hat                                       # top-goal
    V23 =  half_w * v_hat                                       # bottom-goal
    V14 = -half_w * v_hat - chord_u                             # top-start (on z)
    V24 =  half_w * v_hat - chord_u                             # bottom-start (on z)
    cand_vert = torch.stack([V13, V23, V14, V24])               # (4, 2)
    # All 4 corners are always feasible against the two non-incident faces
    # (v̂ ⊥ û plus chord ≥ 0); no boolean mask needed.
    feas_vert = torch.ones(4, dtype=torch.bool, device=z.device)
    d2_vert = ((cand_vert - c_y) ** 2).sum(-1)                  # (4,)

    # ---------- Envelope-theorem min over feasible candidates ----------
    INF = torch.tensor(1e12, dtype=z.dtype, device=z.device)
    d2_face_m = torch.where(feas_face, d2_face, INF)
    d2_vert_m = torch.where(feas_vert, d2_vert, INF)
    d2_all = torch.cat([d2_face_m, d2_vert_m])                  # (8,)

    if not bool(torch.isfinite(d2_all).any().item()):
        d2_min = d2_face.min()
    else:
        d2_min = d2_all.min()

    V = d2_min - r_y * r_y
    gV, = torch.autograd.grad(V, z, retain_graph=False)
    return V.detach(), gV.detach()


# =============================================================================
# Monte-Carlo + sigmoid-surrogate value function
# =============================================================================

def sample_uniform_disc(c_y, r_y, n_samples, seed=0):
    """Uniform samples inside the disc B(c_y, r_y).  Returns (N, 2) tensor.

    Sampling via polar (r = r_y·√U, θ ~ U[0, 2π)) — this gives uniform
    *area* density (vs. naive r ~ U[0, r_y] which over-samples the centre).
    """
    g = torch.Generator().manual_seed(int(seed))
    dtype = c_y.dtype if torch.is_tensor(c_y) else torch.float32
    u = torch.rand(n_samples, generator=g, dtype=dtype)
    theta = torch.rand(n_samples, generator=g, dtype=dtype) * (2.0 * math.pi)
    r_samp = float(r_y) * torch.sqrt(u)
    offsets = torch.stack([r_samp * torch.cos(theta),
                           r_samp * torch.sin(theta)], dim=-1)
    if not torch.is_tensor(c_y):
        c_y = torch.tensor(c_y, dtype=dtype)
    return c_y.unsqueeze(0) + offsets


def sample_obstacle_in_latent(iflow, y_c, r_task, n_samples, seed=0):
    """Sample inside the TRUE deformed obstacle in latent space.

    Sample uniformly in the TASK-space obstacle disc B(y_c, r_task), then
    push each sample through ψ.  The returned latent samples land inside
    the actual deformed obstacle ψ(B(y_c, r_task)) — not its convex
    enclosing circle.  This eliminates the enclosing-circle approximation
    error from the MC value function.

    Distribution note: task-uniform samples become latent samples weighted
    by 1/|det J_{ψ⁻¹}| (i.e. NOT uniform in latent area, but uniform in
    task-space area).  This is actually the right measure for a task-space
    chance bound — latent regions get weighted by how much task-space
    probability mass they carry.
    """
    g = torch.Generator().manual_seed(int(seed))
    dtype = y_c.dtype if torch.is_tensor(y_c) else torch.float32
    u = torch.rand(n_samples, generator=g, dtype=dtype)
    theta = torch.rand(n_samples, generator=g, dtype=dtype) * (2.0 * math.pi)
    r_samp = float(r_task) * torch.sqrt(u)
    offsets = torch.stack([r_samp * torch.cos(theta),
                           r_samp * torch.sin(theta)], dim=-1)
    if not torch.is_tensor(y_c):
        y_c = torch.tensor(y_c, dtype=dtype)
    y_samples = y_c.unsqueeze(0) + offsets                  # (N, 2) in task
    with torch.no_grad():
        z_samples = psi(y_samples, iflow).detach()           # (N, 2) in latent
    return z_samples


def polyhedral_value_and_grad_mc(z_0, c_y, r_y, Sigma_inf, samples,
                                  k=2.0, beta=10.0,
                                  eps_norm=1e-6):
    """MC + sigmoid-surrogate value function.

    Definition.  Sample {x_i}_{i=1}^N ~ Uniform(B(c_y, r_y)).  For each
    sample, compute the signed depth into the rectangle P(z):
        margin_i(z) = min_j (d_j(z) - n_j(z)·x_i)
            > 0  ⇔ x_i strictly inside P(z)
            = 0  ⇔ x_i on ∂P(z)
            < 0  ⇔ x_i outside P(z), distance |margin_i| from nearest face.
    Smoothed indicator via sigmoid:
        soft_in_i(z) = σ(β · margin_i(z)) ∈ (0, 1)
    Aggregate as a fraction-of-disc-inside-rectangle:
        overlap(z) = (1/N) Σ_i soft_in_i(z) ∈ [0, 1]
        V_MC(z)    = -r_y² · overlap(z) ∈ [-r_y², 0]

    Sign convention.  V_MC ≤ 0 always: V_MC = 0 when no sample is inside
    (or near) P(z); V_MC = -r_y² when the disc is fully inside P(z).
    The CBF QP (∇V·u ≥ -γV) still works: with V ≤ 0, the right-hand-side
    is non-negative, so the filter activates whenever overlap > 0.
    Compared to the analytical V (which provides a positive ramp BEFORE
    overlap begins), the MC version is reactive: it only sees gradient
    once samples start crossing the polyhedron — controlled by β.

    β trade-off.
        large β  → sharp threshold, gradient concentrated at face crossings,
                   essentially counts samples already inside.
        small β  → broad transition zone, samples just OUTSIDE P also
                   contribute (early warning) at the cost of bias when
                   no actual overlap exists.
    Recommended: β ≈ 1/σ_v so the transition zone matches the noise scale.

    Autograd path.  `samples` is a fixed constant tensor; gradient flows
    through n_j(z), d_j(z) → z via autograd over the smooth tensor ops
    (norm, sigmoid, min — autograd routes the inner min through the active
    face per sample, the outer mean is linear).

    Returns (V_detached, gradV_detached) — both 2-D tensors on z's device.
    """
    if z_0.shape[-1] != 2:
        raise ValueError("polyhedral V is constructed for dim=2 only")
    Sig = (Sigma_inf if torch.is_tensor(Sigma_inf)
           else torch.tensor(Sigma_inf, dtype=z_0.dtype, device=z_0.device))
    if not torch.is_tensor(c_y):
        c_y = torch.tensor(c_y, dtype=z_0.dtype, device=z_0.device)
    samples = samples.to(dtype=z_0.dtype, device=z_0.device)

    z = z_0.detach().clone().requires_grad_(True)
    L = z.norm()
    if float(L.item()) < eps_norm:
        return (torch.tensor(0.0, dtype=z.dtype, device=z.device),
                torch.zeros_like(z_0))

    u_hat   = -z / L.clamp_min(eps_norm)
    v_hat   = torch.stack([-u_hat[1], u_hat[0]])
    sigma_v = torch.sqrt((v_hat @ Sig @ v_hat).clamp_min(1e-18))
    half_w  = k * sigma_v
    chord   = L

    zero_t = torch.zeros((), dtype=z.dtype, device=z.device)
    n = torch.stack([-v_hat, v_hat, u_hat, -u_hat], dim=0)      # (4, 2)
    d = torch.stack([half_w, half_w, zero_t, chord])            # (4,)

    # Per-sample slacks against each face: (N, 4); margin = inner-min.
    slacks  = d.unsqueeze(0) - samples @ n.T                     # (N, 4)
    margins = slacks.min(dim=1).values                            # (N,)

    soft_in = torch.sigmoid(beta * margins)                       # (N,)
    overlap = soft_in.mean()                                      # scalar in [0,1]
    V = -(r_y * r_y) * overlap                                    # in [-r², 0]

    gV, = torch.autograd.grad(V, z, retain_graph=False)
    return V.detach(), gV.detach()


# =============================================================================
# CBF safety filter (closed form, single linear constraint)
# =============================================================================

def cbf_filter_latent(f_z, gV, V, alpha_cbf):
    """min ½‖u‖²  s.t.  ∇V·(f+u) ≥ -α V.   Closed form via KKT."""
    deficit = -alpha_cbf * float(V.item()) - float((gV * f_z).sum().item())
    if deficit <= 0.0:
        return torch.zeros_like(f_z)
    norm_sq = float((gV ** 2).sum().item())
    if norm_sq < 1e-12:
        return torch.zeros_like(f_z)
    return gV * (deficit / norm_sq)


# =============================================================================
# Latent rollouts  (deterministic + stochastic)
# =============================================================================

def _drift(z, dynamics):
    """Deterministic drift f(z) from the IFlow dynamics."""
    z_b = z.unsqueeze(0) if z.dim() == 1 else z
    with torch.no_grad():
        v = dynamics.velocity(z_b)
    return v.squeeze(0) if z.dim() == 1 else v


def rollout_nominal_latent(z_0, dynamics, dt, T, eps_stop=1e-3,
                           noise=False, Q=None, noise_scale=1.0):
    """No filter.  noise=True uses Euler-Maruyama with diffusion sqrt(Q)·noise_scale."""
    n_steps = int(T / dt)
    z = z_0.detach().clone()
    zs = [z.clone()]
    if noise:
        if Q is None:
            raise ValueError("noise=True requires Q (diffusion covariance)")
        L_chol = (torch.tensor(np.linalg.cholesky(Q + 1e-12 * np.eye(Q.shape[0])),
                               dtype=z.dtype) * float(noise_scale))
    sqrt_dt = math.sqrt(dt)
    for _ in range(n_steps):
        if z.norm().item() < eps_stop:
            break
        f = _drift(z, dynamics)
        if noise:
            xi = torch.randn_like(z)
            dz = f * dt + sqrt_dt * (L_chol @ xi)
        else:
            dz = f * dt
        z = z + dz
        zs.append(z.clone())
    return torch.stack(zs)


def rollout_filtered_latent(z_0, dynamics, value_fn, alpha_cbf, dt, T,
                            eps_stop=1e-3, noise=False, Q=None, noise_scale=1.0):
    """CBF safety filter every step using `value_fn(z) → (V, ∇V)`.

    `value_fn` can be either the analytical 8-candidate V (closure over
    c_y, r_y, Σ_∞, k) or the MC + sigmoid surrogate (closure also over
    pre-sampled obstacle points).  noise=True for SDE rollout via
    Euler-Maruyama; noise_scale > 1 stress-tests the chance bound.
    """
    n_steps = int(T / dt)
    z = z_0.detach().clone()
    zs, Vs, us = [z.clone()], [], []
    if noise:
        if Q is None:
            raise ValueError("noise=True requires Q (diffusion covariance)")
        L_chol = (torch.tensor(np.linalg.cholesky(Q + 1e-12 * np.eye(Q.shape[0])),
                               dtype=z.dtype) * float(noise_scale))
    sqrt_dt = math.sqrt(dt)
    for _ in range(n_steps):
        if z.norm().item() < eps_stop:
            break
        f = _drift(z, dynamics)
        V, gV = value_fn(z)
        u = cbf_filter_latent(f, gV, V, alpha_cbf)
        if noise:
            xi = torch.randn_like(z)
            dz = (f + u) * dt + sqrt_dt * (L_chol @ xi)
        else:
            dz = (f + u) * dt
        z = z + dz
        zs.append(z.clone())
        Vs.append(V.item()); us.append(float(u.norm().item()))
    return torch.stack(zs), torch.tensor(Vs), torch.tensor(us)


# =============================================================================
# Plotting
# =============================================================================

def _polyhedron_outline(z, Sigma_inf, k):
    """Compute the rectangle P(z) corners for plotting.

    Returns (rect, hw) where rect is a (5, 2) numpy array of vertices in
    plot order V13 → V14 → V24 → V23 → V13 (closes the loop), and hw is
    k·σ_v (the strip half-width).  Returns (None, 0.0) if ||z|| ≈ 0.
    """
    z_np = (z.detach().cpu().numpy() if torch.is_tensor(z)
            else np.asarray(z, dtype=float))
    L = float(np.linalg.norm(z_np))
    if L < 1e-9:
        return None, 0.0
    u_h = -z_np / L
    v_h = np.array([-u_h[1], u_h[0]])
    Sig_np = (Sigma_inf.detach().cpu().numpy() if torch.is_tensor(Sigma_inf)
              else np.asarray(Sigma_inf, dtype=float))
    sigma_v = float(np.sqrt(v_h @ Sig_np @ v_h))
    hw = k * sigma_v
    V13 = -hw * v_h
    V23 = +hw * v_h
    V14 = z_np - hw * v_h
    V24 = z_np + hw * v_h
    return np.array([V13, V14, V24, V23, V13]), hw


def plot_value_field(value_fn, c_y, r_y, boundary_z, out_path,
                     z0=None, n_grid=50, padding=0.6, title_suffix="",
                     Sigma_inf=None, k_cbf=None):
    """Sweep `value_fn(z) → (V, ∇V)` over a 2-D latent grid and plot.

    If z0, Sigma_inf, and k_cbf are all supplied, also overlays the
    reach-tube rectangle P(z0) — the polyhedron the V function is built
    on — so it's visually clear what's being avoided.
    """
    pts_list = [boundary_z, torch.zeros(1, 2)]
    if z0 is not None:
        pts_list.append(z0.detach().unsqueeze(0))
    pts_list.append(c_y.detach().unsqueeze(0))
    P = torch.cat(pts_list, dim=0).numpy()
    xmin, ymin = P.min(axis=0) - padding
    xmax, ymax = P.max(axis=0) + padding

    xs = np.linspace(xmin, xmax, n_grid)
    ys = np.linspace(ymin, ymax, n_grid)
    X, Y = np.meshgrid(xs, ys)
    V_grid = np.zeros_like(X)
    GVx = np.zeros_like(X); GVy = np.zeros_like(X)

    print(f"  evaluating V on {n_grid}x{n_grid} latent grid ...")
    for i in range(n_grid):
        for j in range(n_grid):
            z = torch.tensor([X[i, j], Y[i, j]], dtype=torch.float32)
            V, gV = value_fn(z)
            V_grid[i, j] = float(V.item())
            GVx[i, j] = float(gV[0].item())
            GVy[i, j] = float(gV[1].item())

    Gmag = np.sqrt(GVx ** 2 + GVy ** 2)
    Gs = np.where(Gmag > 1e-9, Gmag, 1.0)
    UX, UY = GVx / Gs, GVy / Gs

    fig, ax = plt.subplots(figsize=(10, 8))
    levels = np.linspace(V_grid.min(), V_grid.max(), 40)
    cs = ax.contourf(X, Y, V_grid, levels=levels, cmap="RdYlGn")
    plt.colorbar(cs, ax=ax,
                 label=r"$V(z) = \min_{x\in\mathcal{P}(z)}\,\|x-c\|^2 - r^2$")
    ax.contour(X, Y, V_grid, levels=12, colors="k", linewidths=0.4, alpha=0.5)
    ax.contour(X, Y, V_grid, levels=[0.0], colors="black", linewidths=2.0)

    bz = boundary_z.detach().numpy()
    ax.fill(bz[:, 0], bz[:, 1], color="red", alpha=0.25,
            label=r"deformed obstacle  $\psi(\partial B(y_c, r))$")
    ax.plot(np.append(bz[:, 0], bz[0, 0]),
            np.append(bz[:, 1], bz[0, 1]), "k-", lw=1.0, alpha=0.6)

    s = max(1, n_grid // 22)
    ax.quiver(X[::s, ::s], Y[::s, ::s], UX[::s, ::s], UY[::s, ::s],
              color="white", alpha=0.9, scale=30, width=0.003,
              edgecolor="k", linewidth=0.3)

    ax.plot(0, 0, "k*", markersize=18, label=r"$z^* = 0$ (latent goal)")
    if z0 is not None:
        ax.plot(*z0.detach().numpy(), "bo", markersize=10, label=r"$z_0$")

        # Reach-tube rectangle P(z_0)
        if Sigma_inf is not None and k_cbf is not None:
            rect, hw = _polyhedron_outline(z0, Sigma_inf, k_cbf)
            if rect is not None:
                ax.fill(rect[:, 0], rect[:, 1], color="blue",
                        alpha=0.08, zorder=2)
                ax.plot(rect[:, 0], rect[:, 1], "-", color="blue",
                        lw=2.0, alpha=0.9, zorder=3,
                        label=r"reach-tube rect.  $\mathcal{P}(z_0)$"
                              f"  (k={k_cbf}, kσ_v={hw:.3f})")

    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    # Auto aspect so the panel stays roughly square and readable on
    # anisotropic IFlow latents.  Trade-off: right angles between the
    # rectangle's long and short sides are not preserved visually,
    # only mathematically (in the data coords).
    ax.set_aspect("auto"); ax.grid(alpha=0.3)
    ax.set_xlabel(r"$z_1$"); ax.set_ylabel(r"$z_2$  (scale not equal to $z_1$)")
    ax.legend(loc="best", fontsize=10)
    ax.set_title(f"Latent stochastic polyhedral V {title_suffix}\n"
                 r"colour = $V$, black = $\{V=0\}$, white arrows = $\nabla V/\|\nabla V\|$")
    fig.tight_layout()
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ V field plot saved: {out_path}")


def plot_results(iflow, y_c, r, y_demo,
                 zs_filt_det, zs_noise_filt_list,
                 Vs_filt, us_filt, boundary_z,
                 out_path, k_cbf, alpha_cbf, n_safe, n_total,
                 noise_vis_scale=1.0, Sigma_inf=None,
                 c_y_lat=None, r_y_lat=None,
                 multi_ic=None):
    """2×2 figure mirroring the IFlow Fig. 4 idiom for our filtered system.

      ┌─────────────────────────┬─────────────────────────┐
      │  Task space             │  Latent space           │
      │   demo (faint)          │   deformed obstacle     │
      │   obstacle              │   fitted enclosing circ │
      │   filtered DET. mean    │   filtered DET. mean    │
      │   filtered noise (×N)   │   filtered noise (×N)   │
      ├─────────────────────────┼─────────────────────────┤
      │  V(z(t))   det. mean    │  ‖u(t)‖    det. mean    │
      └─────────────────────────┴─────────────────────────┘

    All translucent cyan curves are the SAME stochastic rollouts in latent
    space, with the task-space panel showing them after ψ⁻¹.  Dark blue is
    the deterministic mean trajectory under the same CBF filter.
    """
    with torch.no_grad():
        ys_filt_det = psi_inv(zs_filt_det, iflow).detach().numpy()
        ys_noise_list = [psi_inv(zs_n, iflow).detach().numpy()
                         for zs_n in zs_noise_filt_list]

    fig = plt.figure(figsize=(16, 11))

    # ----- (0, 0) Task space: dark mean + translucent noise -----
    ax = fig.add_subplot(2, 2, 1)
    ax.plot(y_demo[:, 0], y_demo[:, 1], "k:", lw=1.0, alpha=0.20,
            label="demonstration")
    ax.add_patch(plt.Circle(y_c.numpy(), r, color="red",
                            fill=True, alpha=0.30))
    ax.add_patch(plt.Circle(y_c.numpy(), r, color="black",
                            fill=False, lw=2.0))
    for ys_n in ys_noise_list:
        ax.plot(ys_n[:, 0], ys_n[:, 1], "-", color="cyan",
                lw=0.6, alpha=0.35)
    ax.plot(ys_filt_det[:, 0], ys_filt_det[:, 1], "-",
            color="navy", lw=2.4, label="expected (filtered det.)")
    ax.plot(ys_filt_det[0, 0], ys_filt_det[0, 1], "o",
            color="navy", markersize=8, label=r"$y_0$")
    ax.plot([], [], "-", color="cyan", lw=1.0, alpha=0.7,
            label=f"noisy filtered (n={len(ys_noise_list)})")
    ax.set_title(r"Task space  $\psi^{-1}(z(t))$")
    ax.set_xlabel(r"$y_1$ (norm)"); ax.set_ylabel(r"$y_2$ (norm)")
    ax.legend(loc="best", fontsize=9); ax.grid(alpha=0.3); ax.set_aspect("equal")

    # ----- (0, 1) Latent space: dark mean + translucent noise -----
    ax = fig.add_subplot(2, 2, 2)
    bz = boundary_z.numpy()
    ax.fill(bz[:, 0], bz[:, 1], color="red", alpha=0.30,
            label=r"deformed obstacle  $\psi(\partial B(y_c, r))$")
    ax.plot(np.append(bz[:, 0], bz[0, 0]),
            np.append(bz[:, 1], bz[0, 1]), "k-", lw=1.2)
    ax.plot(0, 0, "k*", markersize=14, label=r"$z^* = 0$")
    zf = zs_filt_det.numpy()
    for zs_n in zs_noise_filt_list:
        zn_arr = zs_n.numpy()
        ax.plot(zn_arr[:, 0], zn_arr[:, 1], "-", color="cyan",
                lw=0.6, alpha=0.35)
    ax.plot(zf[:, 0], zf[:, 1], "-",
            color="navy", lw=2.4, label="expected (filtered det.)")
    ax.plot(zf[0, 0], zf[0, 1], "o",
            color="navy", markersize=8, label=r"$z_0$")
    ax.plot([], [], "-", color="cyan", lw=1.0, alpha=0.7,
            label=f"noisy filtered (n={len(zs_noise_filt_list)})")

    # Reach-tube rectangle dynamics:  overlay N snapshots of P(z_t) along
    # the filtered deterministic trajectory at evenly-spaced V-levels in
    # [V_min, min(0, V_max)].  Colour-coded red (most negative V) → green
    # (V near 0) so the rectangle's lifecycle is visible: as the rollout
    # progresses, ||z_t|| shrinks → rectangle shortens, reorients, and the
    # obstacle eventually exits it.
    if Sigma_inf is not None and len(Vs_filt) > 0:
        Vs_arr = (Vs_filt.numpy() if torch.is_tensor(Vs_filt)
                  else np.asarray(Vs_filt))
        V_min = float(Vs_arr.min())
        V_max = float(Vs_arr.max())
        target_high = min(0.0, V_max)
        n_rects = 5
        if V_max > V_min + 1e-9:
            v_targets = np.linspace(V_min, target_high, n_rects)
        else:
            v_targets = np.array([V_min])
        # Find trajectory indices whose V is closest to each target.
        indices = sorted({int(np.argmin(np.abs(Vs_arr - t))) for t in v_targets})
        cmap = plt.cm.RdYlGn
        denom = max(target_high - V_min, 1e-9)
        for idx in indices:
            z_t = zs_filt_det[idx]
            rect, hw = _polyhedron_outline(z_t, Sigma_inf, k_cbf)
            if rect is None:
                continue
            v_val = float(Vs_arr[idx])
            t_norm = (v_val - V_min) / denom        # 0 at V_min (red), 1 at V≈0 (green)
            color = cmap(t_norm)
            ax.fill(rect[:, 0], rect[:, 1], color=color,
                    alpha=0.08, zorder=1)
            ax.plot(rect[:, 0], rect[:, 1], linestyle="--",
                    color=color, lw=1.5, alpha=0.85, zorder=2)
            # Mark the corresponding state on the trajectory
            ax.plot(z_t[0].item() if torch.is_tensor(z_t) else z_t[0],
                    z_t[1].item() if torch.is_tensor(z_t) else z_t[1],
                    "x", color=color, markersize=8, mew=1.5, zorder=4)
        # Legend entries (representative)
        ax.plot([], [], "--", color=cmap(0.0), lw=1.5,
                label=fr"$\mathcal{{P}}(z_t)$  V={V_min:+.3f}  (red)")
        ax.plot([], [], "--", color=cmap(1.0), lw=1.5,
                label=fr"$\mathcal{{P}}(z_t)$  V={target_high:+.3f}  (green)")

    ax.set_title(r"Latent space  $z(t)$")
    ax.set_xlabel(r"$z_1$"); ax.set_ylabel(r"$z_2$  (scale not equal to $z_1$)")
    # auto aspect so the panel stays square and readable on anisotropic
    # IFlow latents.  Visual distortion: the rectangle's right angles
    # are honest in data coords but rendered as a parallelogram.
    ax.legend(loc="best", fontsize=9); ax.grid(alpha=0.3); ax.set_aspect("auto")

    # ----- (1, 0) Multi-IC ensemble in task space ----------------------
    ax = fig.add_subplot(2, 2, 3)
    ax.add_patch(plt.Circle(y_c.numpy(), r, color="red",
                            fill=True, alpha=0.30))
    ax.add_patch(plt.Circle(y_c.numpy(), r, color="black",
                            fill=False, lw=2.0))
    if multi_ic is not None and len(multi_ic) > 0:
        n_ic = len(multi_ic)
        cmap_ic = plt.cm.tab10
        for i, mic in enumerate(multi_ic):
            color = cmap_ic(i % 10) if n_ic <= 10 else plt.cm.viridis(
                i / max(n_ic - 1, 1))
            with torch.no_grad():
                ys_det = psi_inv(mic["zs_det"], iflow).detach().numpy()
            # nominal (unfiltered) rollout — dashed
            if "zs_nom" in mic:
                with torch.no_grad():
                    ys_nom = psi_inv(mic["zs_nom"], iflow).detach().numpy()
                ax.plot(ys_nom[:, 0], ys_nom[:, 1], "--", color=color,
                        lw=1.4, alpha=0.7)
            # filtered noisy rollouts — translucent solid
            for zs_n in mic["zs_noise"]:
                with torch.no_grad():
                    ys_n = psi_inv(zs_n, iflow).detach().numpy()
                ax.plot(ys_n[:, 0], ys_n[:, 1], "-", color=color,
                        lw=0.6, alpha=0.30)
            # filtered deterministic mean — bold solid
            ax.plot(ys_det[:, 0], ys_det[:, 1], "-", color=color, lw=1.8)
            ax.plot(ys_det[0, 0], ys_det[0, 1], "o",
                    color=color, markersize=6)
        n_noise_per = len(multi_ic[0]["zs_noise"])
        ax.plot([], [], "k-",  lw=1.8, label="expected (filtered det.)")
        ax.plot([], [], "k--", lw=1.4, alpha=0.7, label="nominal (unfiltered det.)")
        ax.plot([], [], "k-",  lw=1.0, alpha=0.4,
                label=f"noisy filtered ({n_noise_per}/IC)")
    ax.set_title(f"Multi-IC ensemble (task space, "
                 f"n_IC={len(multi_ic) if multi_ic else 0})")
    ax.set_xlabel(r"$y_1$ (norm)"); ax.set_ylabel(r"$y_2$ (norm)")
    ax.legend(loc="best", fontsize=8); ax.grid(alpha=0.3); ax.set_aspect("equal")

    # ----- (1, 1) ‖u(t)‖ along the filtered deterministic mean -----
    ax = fig.add_subplot(2, 2, 4)
    t = np.arange(len(us_filt))
    ax.plot(t, us_filt.numpy(), "-", color="firebrick", lw=1.6)
    ax.set_xlabel("step"); ax.set_ylabel(r"$\|u_z(t)\|$")
    ax.set_title("CBF correction magnitude (latent)")
    ax.grid(alpha=0.3)

    Phi_neg_k = 0.5 * (1.0 - math.erf(k_cbf / math.sqrt(2)))
    suptitle = (f"IFlow + polyhedral CBF   "
                f"α={alpha_cbf}, k={k_cbf}, noise_vis_scale={noise_vis_scale} | "
                f"empirical safe = {n_safe}/{n_total}   "
                f"(per-instant chance bound $1-\\Phi(-k)={1-Phi_neg_k:.3f}$)")
    fig.suptitle(suptitle, fontsize=12, fontweight="bold")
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
        description="Stochastic safety filter for IFlow via polyhedral reachability")
    parser.add_argument("--shape", default="JShape")
    parser.add_argument("--ckpt", default=None,
                        help="path to IFlow .pt; default: examples/checkpoints/<shape>/final.pt")
    parser.add_argument("--T", type=float, default=5.0,
                        help="rollout horizon (s)")
    parser.add_argument("--alpha-cbf", type=float, default=3.0,
                        help="CBF class-K rate γ (∇V·u ≥ -γV).  Larger ⇒ "
                             "more aggressive recovery; lower ⇒ smoother "
                             "but may leak below V=0 in discrete time.")
    parser.add_argument("--k-cbf", type=float, default=2.0,
                        help="strip half-width multiplier; k=2 ≈ 95.4%, 3 ≈ 99.7%")
    parser.add_argument("--obs-r", type=float, default=0.32,
                        help="task-space obstacle radius (normalized units)")
    parser.add_argument("--obs-loc", type=float, default=None,
                        help="obstacle position along demo, in [0, 1]. "
                             "If unset, auto-locates the longest near-vertical "
                             "segment of the demo (good for J/L/Z shapes).")
    parser.add_argument("--no-auto-obs", action="store_true",
                        help="disable vertical-midpoint auto-detection; force "
                             "--obs-loc (defaulting to 0.5 if also unset).")
    parser.add_argument("--n-noise", type=int, default=20,
                        help="number of stochastic rollouts (used for both "
                             "the visualization ensemble and the chance-bound check)")
    parser.add_argument("--n-ic", type=int, default=5,
                        help="number of distinct ICs (one per demo start) for "
                             "the multi-IC ensemble panel.")
    parser.add_argument("--n-noise-per-ic", type=int, default=5,
                        help="number of noisy rollouts per IC for the multi-IC "
                             "panel.")
    parser.add_argument("--noise-vis-scale", type=float, default=1.0,
                        help="multiplier on diffusion sqrt(Q) for the noisy "
                             "rollouts; >1 cranks up the spread for visibility "
                             "(stress-test the chance bound).")
    parser.add_argument("--mc-samples", type=int, default=1024,
                        help="N>0 → MC + sigmoid surrogate V (default).  Samples "
                             "N points uniformly in the obstacle disc; "
                             "V = -r²·mean σ(β·margin).  Set to 0 to use the "
                             "analytical 8-candidate V instead.")
    parser.add_argument("--mc-beta", type=float, default=10.0,
                        help="sigmoid sharpness β for --mc-samples.  Recommend "
                             "β ≈ 1/σ_v so the transition zone matches the noise "
                             "scale; large β = sharp count, small β = early warning.")
    parser.add_argument("--mc-source", default="obstacle",
                        choices=["obstacle", "disc"],
                        help="MC sampling source: "
                             "'obstacle' (default) samples uniformly in the "
                             "TASK-space disc B(y_c, r) and pushes through ψ — "
                             "matches the true deformed obstacle; "
                             "'disc' samples uniformly in the LATENT enclosing "
                             "circle B(c_y, r_y) — more conservative.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt_path = (Path(args.ckpt) if args.ckpt else
                 _HERE / "examples" / "checkpoints" / args.shape / "final.pt")
    print(f"Loading IFlow checkpoint: {ckpt_path}")
    iflow, cfg, _ = load_iflow(ckpt_path, device="cpu")
    dt = cfg["dt"]
    print(f"  dim={cfg['dim']}  depth={cfg['depth']}  dt={dt}  shape={cfg['filename']}")
    if cfg["dim"] != 2:
        raise NotImplementedError("polyhedral V is implemented for dim=2 only")

    # ---- Linear latent dynamics (linearization at z=0) ----
    A, Q = extract_linearization(iflow.dynamics)
    Sigma_inf = compute_sigma_inf(A, Q)
    eigs = np.linalg.eigvals(A)
    print(f"\n  Latent A (∂f/∂z|_0) =\n{A}")
    print(f"  eig(A) = {eigs}    (Re < 0 required: {bool((eigs.real < 0).all())})")
    print(f"  Diffusion Q =\n{Q}")
    print(f"  Σ_∞ (continuous-time Lyapunov) =\n{Sigma_inf}")
    Sigma_t = torch.tensor(Sigma_inf, dtype=torch.float32)

    # ---- LASA demos for IC + obstacle placement ----
    data = lasa_dataset.LASA(filename=cfg["filename"], device="cpu")
    demo0 = data.train_data[0]                        # (T_demo, 2) normalized
    y0_np = demo0[0].copy()

    # Obstacle index: explicit --obs-loc wins; otherwise auto-detect the
    # longest near-vertical segment unless --no-auto-obs is set.
    if args.obs_loc is not None:
        obs_idx = int(np.clip(args.obs_loc, 0.0, 1.0) * (len(demo0) - 1))
        obs_loc_str = f"{100*args.obs_loc:.0f}% of demo (manual)"
    elif args.no_auto_obs:
        obs_idx = (len(demo0) - 1) // 2
        obs_loc_str = "50% of demo (default fallback)"
    else:
        obs_idx = find_vertical_midpoint(demo0)
        obs_loc_str = (f"step {obs_idx}/{len(demo0)} ≈ "
                       f"{100*obs_idx/max(len(demo0)-1,1):.0f}% (auto: vertical mid)")
    y_c_np = demo0[obs_idx].copy()
    r_task = float(args.obs_r)

    y0  = torch.from_numpy(y0_np).float()
    y_c = torch.from_numpy(y_c_np).float()
    with torch.no_grad():
        z_0 = psi(y0, iflow).detach()
    print(f"\n  y_0     = {y0.tolist()}")
    print(f"  y_c, r  = {y_c.tolist()}, {r_task}    (obs @ {obs_loc_str})")
    print(f"  z_0     = {z_0.tolist()}    (||z_0|| = {z_0.norm().item():.4f})")

    # ---- Push obstacle to latent; fit enclosing circle ----
    print("\n  Pre-computing deformed obstacle in latent space (K=200) ...")
    boundary_z, boundary_y, _ = precompute_deformed_obstacle(
        iflow, y_c, r_task, K=200)
    c_y_t, r_y = fit_enclosing_circle(boundary_z)
    coverage = (boundary_z - c_y_t).norm(dim=-1)
    print(f"  fitted latent enclosing circle:  c_y = {c_y_t.tolist()},  r_y = {r_y:.4f}")
    print(f"  coverage:  max ||z_k - c_y|| = {coverage.max().item():.4f}  "
          f"(should ≤ r_y)")

    # ---- Build value_fn:  analytical 8-candidate or MC + sigmoid surrogate
    if args.mc_samples > 0:
        if args.mc_source == "obstacle":
            obs_samples = sample_obstacle_in_latent(
                iflow, y_c, r_task, args.mc_samples, seed=args.seed)
            src_lbl = "true obstacle ψ(B(y_c,r))"
        else:  # "disc"
            obs_samples = sample_uniform_disc(
                c_y_t, r_y, args.mc_samples, seed=args.seed)
            src_lbl = "enclosing disc B(c_y,r_y)"
        value_fn = lambda z: polyhedral_value_and_grad_mc(
            z, c_y_t, r_y, Sigma_t, obs_samples,
            k=args.k_cbf, beta=args.mc_beta)
        v_label = (f"MC+sigmoid (N={args.mc_samples}, β={args.mc_beta}, "
                   f"src={src_lbl})")
        print(f"\n  V mode: {v_label}  — V_MC ∈ [-r_y², 0]; "
              f"V<0 ⇔ samples overlap rectangle")
    else:
        value_fn = lambda z: polyhedral_value_and_grad(
            z, c_y_t, r_y, Sigma_t, k=args.k_cbf)
        v_label = "analytical (8 candidates)"
        print(f"\n  V mode: {v_label}")

    # ---- Diagnostic at z_0 ----
    V0, gV0 = value_fn(z_0)
    f0 = _drift(z_0, iflow.dynamics)
    print(f"  V(z_0)    = {V0.item():+.4f}    "
          f"(>0 ⇔ reach-tube clear; MC mode: V≤0 always)")
    print(f"  ∇V(z_0)   = {gV0.tolist()}")
    print(f"  ∇V·f(z_0) = {(gV0 * f0).sum().item():+.4f}")

    # ---- Output dir ----
    out_dir = Path(args.out_dir or
                   _HERE.parent / "results_iflow_polyhedral" / args.shape)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  Output directory: {out_dir}")

    # ---- V-field plot (latent) ----
    plot_value_field(value_fn, c_y_t, r_y, boundary_z,
                     out_dir / f"{args.shape}_V_field.png",
                     z0=z_0, n_grid=50,
                     title_suffix=f"[{v_label}]",
                     Sigma_inf=Sigma_t, k_cbf=args.k_cbf)

    # ---- Rollouts ----
    print(f"\n  Rolling out: T={args.T}s, dt={dt}, α_cbf={args.alpha_cbf}, "
          f"k={args.k_cbf}, n_noise={args.n_noise}, "
          f"noise_vis_scale={args.noise_vis_scale} ...")
    zs_nom = rollout_nominal_latent(
        z_0, iflow.dynamics, dt, args.T, noise=False)
    zs_filt_det, Vs_filt, us_filt = rollout_filtered_latent(
        z_0, iflow.dynamics, value_fn,
        args.alpha_cbf, dt, args.T, noise=False)

    zs_noise_filt_list = []
    for _ in range(args.n_noise):
        zs_n, _, _ = rollout_filtered_latent(
            z_0, iflow.dynamics, value_fn,
            args.alpha_cbf, dt, args.T,
            noise=True, Q=Q, noise_scale=args.noise_vis_scale)
        zs_noise_filt_list.append(zs_n)

    # ---- Multi-IC ensemble for the bottom-left panel ----
    n_ic_eff = min(args.n_ic, len(data.train_data))
    print(f"  Multi-IC ensemble: {n_ic_eff} ICs × (1 det + {args.n_noise_per_ic} noisy) "
          f"= {n_ic_eff * (1 + args.n_noise_per_ic)} extra rollouts ...")
    multi_ic = []
    for i in range(n_ic_eff):
        y0_i_np = data.train_data[i][0].copy()
        y0_i = torch.from_numpy(y0_i_np).float()
        with torch.no_grad():
            z0_i = psi(y0_i, iflow).detach()
        zs_det_i, _, _ = rollout_filtered_latent(
            z0_i, iflow.dynamics, value_fn,
            args.alpha_cbf, dt, args.T, noise=False)
        zs_nom_i = rollout_nominal_latent(
            z0_i, iflow.dynamics, dt, args.T, noise=False)
        zs_noise_i = []
        for _ in range(args.n_noise_per_ic):
            zs_n_i, _, _ = rollout_filtered_latent(
                z0_i, iflow.dynamics, value_fn,
                args.alpha_cbf, dt, args.T,
                noise=True, Q=Q, noise_scale=args.noise_vis_scale)
            zs_noise_i.append(zs_n_i)
        multi_ic.append({"y0_np": y0_i_np,
                         "zs_det": zs_det_i,
                         "zs_nom": zs_nom_i,
                         "zs_noise": zs_noise_i})

    # ---- Task-space safety diagnostics ----
    with torch.no_grad():
        ys_nom_task      = psi_inv(zs_nom,      iflow).detach().numpy()
        ys_filt_det_task = psi_inv(zs_filt_det, iflow).detach().numpy()
    h_nom  = float(np.linalg.norm(ys_nom_task     - y_c.numpy(), axis=1).min() - r_task)
    h_filt = float(np.linalg.norm(ys_filt_det_task - y_c.numpy(), axis=1).min() - r_task)
    n_safe = 0
    for zs_n in zs_noise_filt_list:
        with torch.no_grad():
            ys_n_task = psi_inv(zs_n, iflow).detach().numpy()
        if np.linalg.norm(ys_n_task - y_c.numpy(), axis=1).min() >= r_task:
            n_safe += 1
    n_active = int((us_filt > 1e-6).sum().item())
    Phi_neg_k = 0.5 * (1.0 - math.erf(args.k_cbf / math.sqrt(2)))

    print(f"\n  task-space  min h, unfiltered    = {h_nom:+.4f}    "
          f"(reference: would the unfiltered IFlow hit the obstacle?)")
    print(f"  task-space  min h, filtered det. = {h_filt:+.4f}  "
          f"(QP active {n_active}/{len(us_filt)} steps,  "
          f"max ||u|| = {us_filt.max():.3f})")
    print(f"  stochastic safe trajectories     = {n_safe}/{args.n_noise}  "
          f"({100*n_safe/max(args.n_noise,1):.0f}%)")
    print(f"  per-instant chance bound from k  = {1-Phi_neg_k:.4f}  "
          f"({'stress-tested at scale '+str(args.noise_vis_scale)+'x' if args.noise_vis_scale != 1.0 else 'asymptotic, transient may exceed'})")

    plot_results(iflow, y_c, r_task, demo0,
                 zs_filt_det, zs_noise_filt_list,
                 Vs_filt, us_filt, boundary_z,
                 out_dir / f"{args.shape}_iflow_polyhedral.png",
                 args.k_cbf, args.alpha_cbf, n_safe, args.n_noise,
                 noise_vis_scale=args.noise_vis_scale,
                 Sigma_inf=Sigma_t,
                 c_y_lat=c_y_t, r_y_lat=r_y,
                 multi_ic=multi_ic)

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"  shape={args.shape}  α={args.alpha_cbf}  k={args.k_cbf}  "
          f"obs_r={r_task}  noise_vis_scale={args.noise_vis_scale}")
    print(f"  min h:  unfiltered={h_nom:+.4f}   filtered det.={h_filt:+.4f}")
    print(f"  CBF QP active in {n_active}/{len(us_filt)} steps")
    print(f"  stochastic empirical safe = {n_safe}/{args.n_noise}")


if __name__ == "__main__":
    main()
