"""
Time-varying CBF projection for SafeNeuralODE — inference-time only.

For a moving obstacle with center c(t) and per-axis radius r (constant),
    h(x, t) = sum_i ((x_i - c_i(t)) / r_i)^2 - 1
    ∂h/∂x  = 2 (x - c(t)) / r^2          (same as static)
    ∂h/∂t  = -2 (x - c(t)) / r^2 · ċ(t)  = -∇_x h · ċ(t)
The CBF condition ∂h/∂x · f + ∂h/∂t + α h >= 0 reduces to
    ∇h · (f - ċ) + α h >= 0,
so the analytic half-space projection has the same form as the static case
with the simple substitution f -> f - ċ inside the slack:
    slack = ∇h · f - ∇h · ċ + α h
    f_proj = f + ∇h · ReLU(-slack) / ||∇h||^2

We re-implement BOTH the CLF and CBF projection steps here (instead of relying
on f_theta's static projection layer), so the iteration order matches
SafeNeuralODE: n_iter * (CLF; CBF). The bounded-barrier h_cap is supported.
"""

import torch
import torch.nn as nn


class DynamicCBFProjector(nn.Module):
    """Wraps a trained SafeNeuralODE for inference under moving obstacles.

    Args:
        f_theta:       trained SafeNeuralODE (its raw network f_theta.net is used).
        V_phi:         trained Lyapunov network.
        goal:          (D,) tensor in normalized space.
        obs_traj_fn:   callable t -> (centers, vel) where each is np.ndarray /
                       tensor of shape (n_obs, D), in normalized space.
        radii:         (n_obs, D) per-axis radii in normalized space (constant).
        alpha:         CLF class-K gain (matches training).
        alpha_cbf:     CBF class-K gain.
        n_iter:        iterations of (CLF; CBF) projection.
        h_cap:         bounded-barrier cap (∞ = vanilla unbounded).
    """

    def __init__(self, f_theta, V_phi, goal, obs_traj_fn, radii,
                 alpha=0.01, alpha_cbf=1.0, n_iter=2,
                 h_cap=float('inf')):
        super().__init__()
        self.f_theta = f_theta
        self.V_phi = V_phi
        self.register_buffer('goal',
                             torch.as_tensor(goal, dtype=torch.float32))
        self.register_buffer('radii',
                             torch.as_tensor(radii, dtype=torch.float32))
        self.obs_traj_fn = obs_traj_fn
        self.alpha = float(alpha)
        self.alpha_cbf = float(alpha_cbf)
        self.n_iter = int(n_iter)
        self.h_cap = float(h_cap)
        # Make sure the wrapped net does not also apply its own static
        # CBF/CLF in forward — we drive everything from the raw net here.
        if hasattr(f_theta, 'use_cbf_projection'):
            f_theta.use_cbf_projection = False
        if hasattr(f_theta, 'use_projection'):
            f_theta.use_projection = False

    # ------------------------------------------------------------------
    def _clf_step(self, x, f):
        """One analytic CLF projection step (mirrors SafeNeuralODE)."""
        Vx = self.V_phi(x, self.goal)
        if Vx.dim() == 1:
            Vx = Vx.unsqueeze(-1)
        gV = torch.autograd.grad(Vx.sum(), x, create_graph=False,
                                 retain_graph=True)[0]
        gV_dot_f = (gV * f).sum(dim=1, keepdim=True)
        gV_norm_sq = (gV ** 2).sum(dim=1, keepdim=True).clamp(min=1e-8)
        viol = torch.relu(gV_dot_f + self.alpha * Vx)
        return f - gV * viol / gV_norm_sq

    # ------------------------------------------------------------------
    def _cbf_step(self, x, f, centers, vel):
        """One analytic CBF projection step with moving obstacles.

        x:       (N, D)
        f:       (N, D)
        centers: (no, D)  current obstacle centers in normalized space
        vel:     (no, D)  current obstacle velocities ċ in normalized space
        """
        diff = x.unsqueeze(1) - centers.unsqueeze(0)         # (N, no, D)
        r = self.radii.unsqueeze(0)                           # (1, no, D)
        h_raw = ((diff / r) ** 2).sum(dim=2) - 1.0           # (N, no)
        gh = 2.0 * diff / (r ** 2)                            # (N, no, D)
        if self.h_cap != float('inf'):
            inside = (h_raw <= self.h_cap).float()
            h_vals = torch.minimum(h_raw, torch.full_like(h_raw, self.h_cap))
            gh = gh * inside.unsqueeze(-1)
        else:
            h_vals = h_raw
        gh_norm_sq = (gh ** 2).sum(dim=2).clamp(min=1e-8)    # (N, no)
        gh_dot_f    = (gh * f.unsqueeze(1)).sum(dim=2)        # (N, no)
        gh_dot_cdot = (gh * vel.unsqueeze(0)).sum(dim=2)      # (N, no)
        slack = gh_dot_f - gh_dot_cdot + self.alpha_cbf * h_vals  # (N, no)
        viol = torch.relu(-slack)                             # (N, no)
        # Sum corrections across obstacles (sequential single-shot is also
        # valid; summing is the standard relaxation when ∇h's are nearly
        # orthogonal — close enough for n_iter > 1 to clean up).
        corr = (gh * (viol / gh_norm_sq).unsqueeze(-1)).sum(dim=1)  # (N, D)
        return f + corr

    # ------------------------------------------------------------------
    def _resolve_obs(self, t, device):
        c, v = self.obs_traj_fn(t)
        c = torch.as_tensor(c, dtype=torch.float32, device=device)
        v = torch.as_tensor(v, dtype=torch.float32, device=device)
        return c, v

    def forward(self, x, t):
        """Projected vector field at state x and time t (scalar).

        x: (N, D) tensor — must have requires_grad=True for the CLF step
        t: float
        """
        centers, vel = self._resolve_obs(t, x.device)
        f = self.f_theta.net(x)
        for _ in range(self.n_iter):
            f = self._clf_step(x, f)
            f = self._cbf_step(x, f, centers, vel)
        return f

    # ------------------------------------------------------------------
    def h_values(self, x, t):
        """Return per-obstacle barrier values h(x, t), shape (..., no).
        Useful for safety post-hoc reporting; uses raw h (no h_cap)."""
        centers, _ = self._resolve_obs(t, x.device)
        diff = x.unsqueeze(-2) - centers                       # (..., no, D)
        return ((diff / self.radii) ** 2).sum(dim=-1) - 1.0    # (..., no)
