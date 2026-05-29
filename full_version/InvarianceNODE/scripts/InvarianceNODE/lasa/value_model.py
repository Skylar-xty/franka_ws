"""
SIREN value function V_θ(x) for safe forward invariance — fixed-obstacle
formulation with Lyapunov-shadow decomposition.

Per safe_stable_neural_odes_method_new.pdf §1.4–1.6:

  V(x) = h(x)                          for x in Region A (V_ICNN(x) < c*)
  V(x) = min_{τ ∈ [0, T_*(x)]} h(φ_τ(x))   for x in Region B (V_ICNN(x) ≥ c*)

where c* = V_ICNN(x_critical), x_critical = x_obs − r·(x* − x_obs)/‖x* − x_obs‖.

By Lyapunov monotonicity, trajectories starting in Region A can never reach
the obstacle; V is exact and closed-form there.  Only Region B requires
learning, and the rollout horizon T_*(x) = (2/α)·log(κ·‖x − x*‖/ε) is bounded
by the GES rate from Stage 1.

SIREN init borrowed from deepreach/utils/modules.py (Sitzmann et al., MIT).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# SIREN primitives
# -----------------------------------------------------------------------------
class Sine(nn.Module):
    """sin(omega_0 * x).  omega_0=30 is the SIREN paper default."""

    def __init__(self, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0

    def forward(self, x):
        return torch.sin(self.omega_0 * x)


def sine_init(m, omega_0=30.0):
    with torch.no_grad():
        if hasattr(m, "weight") and m.weight is not None:
            n = m.weight.size(-1)
            bound = math.sqrt(6.0 / n) / omega_0
            m.weight.uniform_(-bound, bound)


def first_layer_sine_init(m):
    with torch.no_grad():
        if hasattr(m, "weight") and m.weight is not None:
            n = m.weight.size(-1)
            m.weight.uniform_(-1.0 / n, 1.0 / n)


# -----------------------------------------------------------------------------
# V_θ: SIREN MLP over Region B only.  Single-obstacle, no x_obs augmentation.
# -----------------------------------------------------------------------------
class V_Net(nn.Module):
    """V_θ(x) → scalar.   Trained on Region B only via supervised MSE.

    Composed at inference with the closed-form Region A value (see
    `safety_filter`).  For multi-obstacle, train one V_Net per obstacle and
    take min; for varying obstacles, fall back to (x, x_obs) augmentation
    (out of scope for this paper).

    Default activation is ReLU.  SIREN (`activation="sine"`) is available but
    not recommended for this smooth target — the high-frequency init at
    omega_0=30 fits noise rather than the value function.
    """

    def __init__(self, state_dim=2, hidden=256, depth=4,
                 activation="relu", omega_0=30.0):
        super().__init__()
        self.state_dim = state_dim
        self.activation_name = activation
        self.omega_0 = omega_0

        if activation == "sine":
            make_act = lambda: Sine(omega_0)
        elif activation == "relu":
            make_act = lambda: nn.ReLU(inplace=True)
        elif activation == "tanh":
            make_act = lambda: nn.Tanh()
        else:
            raise ValueError(f"unknown activation: {activation!r}")

        # LayerNorm before each activation keeps preactivations in the
        # non-saturated regime (especially relevant for tanh).  Skip the norm
        # for sine since SIREN init carefully sets preactivation magnitudes.
        use_ln = activation != "sine"

        def block(d_in, d_out):
            layers_b = [nn.Linear(d_in, d_out)]
            if use_ln:
                layers_b.append(nn.LayerNorm(d_out))
            layers_b.append(make_act())
            return layers_b

        layers = block(state_dim, hidden)
        for _ in range(depth - 1):
            layers += block(hidden, hidden)
        layers.append(nn.Linear(hidden, 1))     # outermost linear
        self.net = nn.Sequential(*layers)

        linear_layers = [m for m in self.net if isinstance(m, nn.Linear)]
        if activation == "sine":
            first_layer_sine_init(linear_layers[0])
            for m in linear_layers[1:]:
                sine_init(m, omega_0)
        else:
            # Kaiming/He for ReLU; works fine for tanh too.
            for m in linear_layers:
                nn.init.kaiming_normal_(m.weight, a=0, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# -----------------------------------------------------------------------------
# Geometry
# -----------------------------------------------------------------------------
def safety_h(x, x_obs, r):
    """h(x) = ‖(x − x_obs) ⊘ r‖ − 1.   Positive ⇔ safe.

    `r` may be a scalar, a (state_dim,) per-axis vector, or (B, state_dim).
    Used for both target generation (rollout min) and Region A closed-form V.
    """
    if not isinstance(r, torch.Tensor):
        r = torch.tensor(r, dtype=x.dtype, device=x.device)
    return ((x - x_obs) / r).norm(dim=-1) - 1.0


def compute_critical_point(x_star, x_obs, r):
    """x_critical = x_obs − r · û, where û = (x* − x_obs)/‖x* − x_obs‖.

    The obstacle-boundary point closest to x* along the line from x_obs to x*.
    For per-axis r the construction generalizes to: x_obs + the inward
    intersection of the obstacle's ellipse boundary with the line x_obs → x*,
    which we compute by scaling the unit direction by r along each axis.

    Returns x_critical (state_dim,).
    """
    if not isinstance(r, torch.Tensor):
        r = torch.tensor(r, dtype=x_star.dtype, device=x_star.device)
    diff = x_star - x_obs
    diff_norm = diff.norm()
    u_hat = diff / diff_norm.clamp_min(1e-12)
    # For ellipse: solve t such that ‖(t·û)/r‖ = 1 → t = 1 / ‖û/r‖.
    t = 1.0 / (u_hat / r).norm().clamp_min(1e-12)
    return x_obs + t * u_hat


def compute_c_star(V_ICNN, x_critical, x_star):
    """c* = V_ICNN(x_critical).  Scalar.  Computed once before training."""
    x_critical_b = x_critical.unsqueeze(0)
    x_star_b = x_star.unsqueeze(0)
    with torch.no_grad():
        c_star = V_ICNN(x_critical_b, x_star_b).squeeze().item()
    return c_star


# -----------------------------------------------------------------------------
# Region A: closed form — V(x) = h(x)
# -----------------------------------------------------------------------------
def region_a_value_and_grad(x, x_obs, r):
    """Closed-form V and ∇V for Region A.

    V(x)  = ‖(x − x_obs) ⊘ r‖ − 1
    ∇V(x) = ((x − x_obs) ⊘ r²) / ‖(x − x_obs) ⊘ r‖

    Args:
        x:     (B, state_dim)
        x_obs: (state_dim,) or broadcastable
        r:     scalar or (state_dim,)

    Returns:
        V:  (B,)
        gV: (B, state_dim)
    """
    if not isinstance(r, torch.Tensor):
        r = torch.tensor(r, dtype=x.dtype, device=x.device)
    diff = x - x_obs
    scaled = diff / r
    norm = scaled.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    V = norm.squeeze(-1) - 1.0
    gV = (diff / (r * r)) / norm
    return V, gV


# -----------------------------------------------------------------------------
# Inference: parameter-projection (output-projection variant of the QP)
# -----------------------------------------------------------------------------
def safety_filter(f_theta, V_net, V_ICNN, x, x_obs, r, c_star, x_star,
                  gamma_cbf=1.0, slack_w=1e3,
                  c_V=0.5, w_clf=100.0, use_clf=True,
                  cbf_buffer=0.1):
    """Region-routed safety filter (gated class-K CBF).

    Restoring CBF — only active inside the unsafe region (V < cbf_buffer).
    When active, enforces

        ∇V·u  ≥  γ · (cbf_buffer − V)

    The RHS is 0 at V=cbf_buffer (smooth handoff) and grows as V drops, so
    V is exponentially driven back toward the buffer.  Outside the gate
    (V ≥ cbf_buffer) no projection occurs.

    Why the restoring term matters in discrete time:  the slack-QP closed
    form  δ = ReLU(−∇V·f)·∇V/(1/w + ‖∇V‖²)  gives  ∇V·u = −a/(1+w‖∇V‖²),
    which is slightly negative for any finite w.  Without a positive RHS,
    V leaks downward and the trajectory rides a contour of V tangentially
    inside the obstacle (contour-locking).  The +γV term provides strict
    upward pressure that closes this gap.

    With auxiliary CLF (use_clf=True) — 2-constraint slack QP:

        min     ‖δ_u‖²  +  w_clf · δ_clf²
        s.t.    ∇V_θ    · (f + δ_u) + γ(V_θ − buf) ≥ 0   (CBF, only if V<buf)
                ∇V_ICNN · (f + δ_u) + c_V V_ICNN  ≤ δ_clf (CLF, soft)
                δ_clf ≥ 0

    Without CLF — slack-CBF closed form, gated by V < buffer:

        δ_u = 1[V<buf] · ReLU(γ(buf−V) − ∇V·f) · ∇V / (1/slack_w + ‖∇V‖²)

    Args:
        gamma_cbf:  CBF restoring rate (class-K slope).  γ·buffer is the
                    minimum upward push at V=0.  Tune in [0.5, 5.0].
        slack_w:    slack penalty for CBF-only fallback.
        c_V:        CLF rate (V_ICNN should decay at rate ≥ c_V·V_ICNN).
        w_clf:      CLF slack penalty.
        use_clf:    if True, solve 2-constraint QP; else CBF-only.
        cbf_buffer: gate threshold — CBF active iff V < cbf_buffer.

    Returns:
        u, delta, V_θ_val, s_raw, in_A
        where delta = u − f is the projection modification (zero where the
        filter is inactive).
    """
    B = x.shape[0]
    x_obs_b = x_obs if x_obs.ndim == x.ndim else x_obs.unsqueeze(0).expand_as(x)
    x_star_b = x_star.unsqueeze(0).expand(B, -1)

    # Region classification
    with torch.no_grad():
        c_x = V_ICNN(x, x_star_b).squeeze(-1)         # (B,)
    in_A = c_x < c_star                                # bool (B,)

    # Region B: learned V via SIREN + autograd
    x_b = x.detach().requires_grad_(True)
    V_b = V_net(x_b)
    gV_b = torch.autograd.grad(V_b.sum(), x_b, create_graph=False)[0]

    # Region A: closed-form V and ∇V
    V_a, gV_a = region_a_value_and_grad(x.detach(), x_obs_b, r)

    # Compose by region
    in_A_f = in_A.unsqueeze(-1).float()
    V_val = torch.where(in_A, V_a, V_b.detach())
    gV = in_A_f * gV_a + (1.0 - in_A_f) * gV_b.detach()

    # Stage-1 dynamics (projection mode needs requires_grad on its own leaf)
    x_for_f = x.detach().requires_grad_(True)
    f = f_theta(None, x_for_f).detach()

    s = (gV * f).sum(dim=-1, keepdim=True)                  # ∇V·f
    # Recovery gate + class-K restoring term.
    # Active when V<buffer; required ∇V·u ≥ γ·(buffer − V) ≡ push.
    unsafe = V_val < cbf_buffer                             # (B,) bool
    push = gamma_cbf * (cbf_buffer - V_val).clamp_min(0.0)  # (B,) ≥ 0
    if not use_clf:
        # ---- Closed-form CBF-only with slack, gated + restoring ----
        # Need ∇V·(f+δ) ≥ push  ⇔  ∇V·δ ≥ push − s.
        margin = s.squeeze(-1) - push                       # need ≥ 0
        A_amt = F.relu(-margin) * unsafe.float()
        norm_sq = (gV * gV).sum(dim=-1).clamp_min(1e-12)
        delta_mag = A_amt / (1.0 / slack_w + norm_sq)
        delta = gV * delta_mag.unsqueeze(-1)
        return ((f + delta).detach(), delta.detach(), V_val.detach(),
                s.squeeze(-1).detach(), in_A.detach())

    # ---- 2-constraint slack QP (CBF on V_θ, CLF on V_ICNN with slack) ----
    # ∇V_ICNN(x) and V_ICNN(x) for the goal-convergence CLF.
    x_clf = x.detach().requires_grad_(True)
    Vi = V_ICNN(x_clf, x_star_b).squeeze(-1)
    gVi = torch.autograd.grad(Vi.sum(), x_clf, create_graph=False)[0]
    Vi_val = Vi.detach()                                    # (B,)

    a = gV                                                   # CBF gradient
    b = gVi                                                  # CLF gradient
    # Constraint margins:  c1 = a·δ_u ≥ p1     (CBF active iff p1 > 0)
    #                      c2 = b·δ_u − δ_clf ≤ p2  (CLF active iff p2 < 0)
    # CBF: ∇V·u ≥ push  ⇒  ∇V·δ_u ≥ push − ∇V·f.  Gated: outside, p1 = -∞.
    p1_raw = push - (a * f).sum(-1)
    p1 = torch.where(unsafe, p1_raw, torch.full_like(p1_raw, -1e9))
    p2 = -((b * f).sum(-1) + c_V * Vi_val)

    a_n2 = (a * a).sum(-1).clamp_min(1e-12)
    b_n2 = (b * b).sum(-1)
    ab   = (a * b).sum(-1)
    D    = b_n2 + 1.0 / w_clf                                # > 0 always

    # Case 1: both constraints satisfied at u=f (no projection)
    case1 = (p1 <= 0) & (p2 >= 0)
    u1 = f

    # Case 2: only CBF binds.  u = f + (p1/‖a‖²)·a
    u2 = f + (p1 / a_n2).unsqueeze(-1) * a
    feas2 = (p1 > 0) & ((b * (u2 - f)).sum(-1) <= p2 + 1e-9)

    # Case 3: only CLF binds.  u = f + (p2/D)·b
    u3 = f + (p2 / D).unsqueeze(-1) * b
    feas3 = (p2 < 0) & ((a * (u3 - f)).sum(-1) >= p1 - 1e-9)

    # Case 4: both bind.  Lagrange multipliers from 2×2 system.
    det = a_n2 * D - ab * ab                                 # > 0 since 1/w > 0
    lam1 = 2.0 * (p1 * D - p2 * ab) / det
    lam2 = 2.0 * (p1 * ab - p2 * a_n2) / det
    u4 = f + (lam1.unsqueeze(-1) * a - lam2.unsqueeze(-1) * b) / 2.0

    # Priority: Case 1 > Case 2 > Case 3 > Case 4
    s1 = case1
    s2 = (~s1) & feas2
    s3 = (~s1) & (~s2) & feas3

    u = torch.where(s1.unsqueeze(-1), u1,
        torch.where(s2.unsqueeze(-1), u2,
        torch.where(s3.unsqueeze(-1), u3, u4)))

    delta_u = u - f
    return (u.detach(), delta_u.detach(), V_val.detach(),
            s.squeeze(-1).detach(), in_A.detach())
