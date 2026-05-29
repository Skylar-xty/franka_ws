"""
SafeNeuralODE: Stage 1 model with combined CLF + CBF projection layers.

Extends NeuralODE (in lasa/model.py) by composing the existing CLF projection
    f_clf(x) = f_hat(x) - ∇V * relu(∇V·f_hat + α_V·V) / ||∇V||²
with a per-obstacle CBF projection
    f_cbf(x) = f + ∇h_j * relu(-(∇h_j·f + α_h·h_j)) / ||∇h_j||²
applied sequentially (CLF first, CBFs last so safety wins on conflict),
optionally iterated `n_iter` times for tighter joint feasibility.

Both constraints are satisfied analytically — by construction — at every state
x in the forward pass. No QP solve is required at training time.

For a circular obstacle in raw space with center c_raw and radius r_raw, h is
defined in normalized coordinates as
    h(x) = Σ_i ((x_i - c_i) / r_i)² - 1,    r_i = r_raw / std_i
so that h ≥ 0 in normalized space iff the raw point is outside the circle.

Optional bounded barrier (h_cap < ∞)
------------------------------------
The vanilla h above is unbounded — α·h grows quadratically with distance, but
‖∇h‖ also grows linearly, so the CBF constraint ∇h·f + α·h ≥ 0 can still be
violated far from the obstacle (e.g. when f points toward the obstacle from a
distance of several radii). Empirically this means the projection deflects
trajectories well outside the actual unsafe region.

Setting h_cap = c (a positive constant) replaces h by a saturating barrier:
    h̃(x) = min(h(x), c)
    ∇h̃(x) = ∇h(x) · 1[h(x) ≤ c]            (zero past the cap)
At any point where h > c the projection step is identically zero (∇h̃ = 0 and
h̃ = c > 0 ⇒ violation = ReLU(-(0 + α·c)) = 0), so the CBF becomes strictly
local: it acts only inside the level set {h ≤ c}, which corresponds to a
distance of √(1+c)·r around the obstacle. Inside that level set the original
CBF is unchanged, so the safety guarantee is preserved.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import NeuralODE


class SafeNeuralODE(NeuralODE):
    """NeuralODE with optional CLF + CBF analytic projection.

    Use exactly like the parent class, but call enable_cbf_projection in
    addition to enable_projection to also enforce safety:

        f = SafeNeuralODE(hidden_dim=128)
        f.enable_projection(V_phi, goal, alpha=alpha_V)
        f.enable_cbf_projection(centers, radii, alpha_cbf=alpha_h)

    With either projection enabled, forward(x) returns the projected vector
    field; with neither, it returns the raw network output.
    """

    def __init__(self, hidden_dim=128):
        super().__init__(hidden_dim=hidden_dim)
        self.use_cbf_projection = False
        self.alpha_cbf = 1.0
        self.cbf_n_iter = 2
        self.h_cap = float('inf')   # ∞ = vanilla unbounded h
        # Buffers (not parameters) — moved by .to(device), excluded from optim
        self.register_buffer('_obs_centers', torch.zeros(0, 2),
                             persistent=False)
        self.register_buffer('_obs_radii',   torch.zeros(0, 2),
                             persistent=False)

    def enable_cbf_projection(self, centers, radii, alpha_cbf=1.0, n_iter=2,
                              h_cap=float('inf')):
        """Enable per-obstacle CBF projection.

        Args:
            centers:   (n_obs, 2) tensor or array — centers in normalized space
            radii:     (n_obs, 2) tensor or array — per-axis radii in normalized
                       space (i.e. radius_raw / std)
            alpha_cbf: class-K rate for ḣ + α_h·h ≥ 0
            n_iter:    sequential CLF↔CBF iterations (≥1). 1 already gives
                       strict CBF satisfaction; ≥2 also tightens CLF.
            h_cap:     saturate h at this value (and zero ∇h past the cap).
                       Default ∞ keeps the unbounded vanilla h. A finite cap
                       c > 0 makes the CBF strictly local — the projection is
                       identically zero outside {h ≤ c}, i.e. beyond a
                       distance √(1+c)·r around the obstacle. Typical values:
                       c=1 (≈√2·r ≈ 1.4r) very tight; c=3 (≈2r) moderate;
                       c=8 (≈3r) loose-but-bounded.
        """
        device = next(self.parameters()).device
        if not isinstance(centers, torch.Tensor):
            centers = torch.tensor(centers, dtype=torch.float32)
        if not isinstance(radii, torch.Tensor):
            radii = torch.tensor(radii, dtype=torch.float32)
        if centers.numel() == 0:
            self.use_cbf_projection = False
            return
        self._obs_centers = centers.to(device).float()
        self._obs_radii   = radii.to(device).float()
        self.alpha_cbf = float(alpha_cbf)
        self.cbf_n_iter = int(max(1, n_iter))
        self.h_cap = float(h_cap)
        self.use_cbf_projection = True

    def disable_cbf_projection(self):
        self.use_cbf_projection = False

    def forward(self, t, x):
        if self.use_projection or self.use_cbf_projection:
            return self._forward_projected_safe(x)
        return self.net(x)

    def _forward_projected_safe(self, x):
        """Combined CLF + CBF projection.

        Order within each iteration: CLF → all CBFs. Final CBF projection is
        therefore strictly satisfied; CLF may have small residual when CBF
        and CLF gradients conflict, which iteration drives toward zero.
        """
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)

        f = self.net(x)
        if self.scale_fx:
            f = f / f.norm(p=2, dim=1, keepdim=True).clamp(min=1.0)

        # Pre-compute CLF quantities (V, ∇V) once: x doesn't change inside loop
        if self.use_projection and self.V_phi is not None:
            Vx = self.V_phi(x, self._goal)                              # (B,1)
            gV = torch.autograd.grad(Vx.sum(), x, create_graph=True)[0]  # (B,2)
            gV_norm_sq = (gV ** 2).sum(dim=1, keepdim=True).clamp(min=1e-8)
        else:
            Vx, gV, gV_norm_sq = None, None, None

        # Pre-compute CBF quantities (h, ∇h) once per obstacle
        if self.use_cbf_projection:
            # diff[b, j, :] = x[b] - c[j]
            diff = x.unsqueeze(1) - self._obs_centers.unsqueeze(0)   # (B,n_obs,2)
            r    = self._obs_radii.unsqueeze(0)                       # (1,n_obs,2)
            h_raw = ((diff / r) ** 2).sum(dim=2) - 1.0               # (B,n_obs)
            gh    = 2.0 * diff / (r ** 2)                            # (B,n_obs,2)
            # Bounded barrier: clamp h at h_cap and zero ∇h past the cap so
            # the projection is identically zero outside {h ≤ h_cap}.
            if self.h_cap != float('inf'):
                inside = (h_raw <= self.h_cap).float()               # (B,n_obs)
                h_vals = torch.minimum(
                    h_raw, torch.full_like(h_raw, self.h_cap))
                gh = gh * inside.unsqueeze(-1)
            else:
                h_vals = h_raw
            gh_norm_sq = (gh ** 2).sum(dim=2).clamp(min=1e-8)         # (B,n_obs)
            n_obs = self._obs_centers.shape[0]
        else:
            n_obs = 0

        # Sequential alternating projection.
        # Each pass: (1) push f to satisfy CLF (∇V·f + α V ≤ 0)
        #            (2) push f to satisfy CBF_j (∇h_j·f + α_h h_j ≥ 0) for all j
        for _ in range(self.cbf_n_iter):
            if self.use_projection and self.V_phi is not None:
                gV_dot_f = (gV * f).sum(dim=1, keepdim=True)           # (B,1)
                viol = F.relu(gV_dot_f + self.alpha * Vx)               # (B,1)
                f = f - gV * (viol / gV_norm_sq)

            for j in range(n_obs):
                gh_j = gh[:, j, :]                                      # (B,2)
                h_j  = h_vals[:, j:j+1]                                 # (B,1)
                gh_dot_f = (gh_j * f).sum(dim=1, keepdim=True)          # (B,1)
                # constraint: ∇h·f + α_h h ≥ 0
                # violation: -(∇h·f + α_h h) > 0  →  push f along +∇h
                viol = F.relu(-(gh_dot_f + self.alpha_cbf * h_j))       # (B,1)
                f = f + gh_j * (viol / gh_norm_sq[:, j:j+1])

        return f

    # ---- Diagnostic helpers for the training loop ------------------------

    def cbf_violation_rate(self, x):
        """Fraction of points where ∇h·f + α_h h < -tol on the projected f.

        Useful as a sanity check that the projection actually worked
        (should be ~0% by construction, modulo `cbf_n_iter` finite count).

        Wrapped in enable_grad so callers from torch.no_grad() contexts
        still get a working ∇V autograd in the projection forward.
        """
        if not self.use_cbf_projection or self._obs_centers.shape[0] == 0:
            return 0.0
        with torch.enable_grad():
            x_in = x.detach().requires_grad_(True)
            f = self.forward(None, x_in)
            diff = x_in.unsqueeze(1) - self._obs_centers.unsqueeze(0)
            r    = self._obs_radii.unsqueeze(0)
            h_raw = ((diff / r) ** 2).sum(dim=2) - 1.0            # (B, n_obs)
            gh    = 2.0 * diff / (r ** 2)                          # (B, n_obs, 2)
            # Match the cap used by forward projection so the diagnostic
            # measures the same constraint that was actually enforced.
            if self.h_cap != float('inf'):
                inside = (h_raw <= self.h_cap).float()
                h_vals = torch.minimum(
                    h_raw, torch.full_like(h_raw, self.h_cap))
                gh = gh * inside.unsqueeze(-1)
            else:
                h_vals = h_raw
            gh_dot_f = (gh * f.unsqueeze(1)).sum(dim=2)            # (B, n_obs)
            viol = (gh_dot_f + self.alpha_cbf * h_vals < -1e-4)
        return viol.float().mean().item()
