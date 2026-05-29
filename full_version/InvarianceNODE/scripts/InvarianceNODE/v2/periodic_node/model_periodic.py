"""
Phase-conditioned NeuralODE with analytic CLF (phase-locked) + CBF projection.

Math
----
State is lifted to (x, phi) in R^D x S^1. Phase dynamics is fixed:
    dphi/dt = omega_0
The vector field f_theta : R^D x S^1 -> R^D and a *learned* limit cycle
    gamma_theta : S^1 -> R^D
parametrized as a finite Fourier series, define a phase-locked Lyapunov
function
    V(x, phi) = W(x - gamma_theta(phi))            (W: WarpedICNN, target=0)
The CLF condition dV/dt + alpha V <= 0 expands to
    grad_x V . f + (dV/dphi) * omega_0 + alpha V <= 0
    grad_x V . (f - omega_0 * gamma'(phi)) + alpha V <= 0
because dV/dphi = grad_y W . (-gamma'(phi)) = -grad_x V . gamma'(phi).

This is *linear in f*, so the v2 analytic half-space projection still works
verbatim with the slack
    s(x, phi) = -omega_0 * (grad_x V . gamma'(phi)) + alpha V
            ( = omega_0 * (dV/dphi) + alpha V , equivalent forms )
and the projection step
    f <- f - grad_x V * relu(grad_x V . f + s) / ||grad_x V||^2.

Geometric reading: omega_0 * gamma'(phi) is the ideal tangent velocity along
the limit cycle at phase phi. Subtracting it isolates the "deviation field"
that should drive x toward gamma(phi); CLF is enforced on the deviation, not
on f directly. As phi rolls forward the target gamma(phi) shifts, hence
"phase-locked".

CBF projection on x-space obstacles (ellipsoidal h, with h_cap option) is
unchanged from v2.

Usage
-----
    f_net  = PhaseConditionedNet(dim=2, hidden_dim=128)
    gamma  = LimitCycleFourier(dim=2, K=8)
    V_warp = WarpedICNN(input_dim=2, hidden_dims=[128, 128])  # from lasa/model.py
    V_lock = PhaseLockedLyapunov(V_warp, gamma)

    proj = PhaseConditionedProjector(
        f_net, gamma, V_lock, omega_0,
        obs_centers=centers_t, obs_radii=radii_t,
        alpha=0.01, alpha_cbf=1.0, n_iter=2, h_cap=1.0)
    f = proj(x, phi)                 # x: (N, D), phi: (N,) tensor with requires_grad
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # lasa/

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
class LimitCycleFourier(nn.Module):
    """gamma : S^1 -> R^D parametrized as Fourier series of order K.

        gamma(phi) = a_0 + sum_{k=1..K} a_k cos(k phi) + b_k sin(k phi)
    """

    def __init__(self, dim=2, K=8, init_scale=0.05):
        super().__init__()
        self.dim = dim
        self.K = K
        self.a0 = nn.Parameter(torch.zeros(dim))
        # small random init so the cycle is not degenerate at epoch 0
        self.ak = nn.Parameter(torch.randn(K, dim) * init_scale)
        self.bk = nn.Parameter(torch.randn(K, dim) * init_scale)

    def _basis(self, phi):
        """Return (cos kphi, sin kphi, ks) shapes (N, K), (N, K), (K,)."""
        ks = torch.arange(1, self.K + 1, dtype=phi.dtype, device=phi.device)
        kphi = phi.unsqueeze(-1) * ks                         # (N, K)
        return torch.cos(kphi), torch.sin(kphi), ks

    def forward(self, phi):
        """phi: (N,) -> (N, dim)."""
        c, s, _ = self._basis(phi)
        return self.a0 + c @ self.ak + s @ self.bk

    def derivative(self, phi):
        """gamma'(phi). phi: (N,) -> (N, dim).
        d/dphi[ a_k cos(k phi) + b_k sin(k phi) ] = -k a_k sin + k b_k cos
        """
        c, s, ks = self._basis(phi)
        return (-(s * ks) @ self.ak) + ((c * ks) @ self.bk)


# ---------------------------------------------------------------------------
class PhaseConditionedNet(nn.Module):
    """f_theta(x, phi): MLP on [x, cos phi, sin phi]. Output: dx/dt in R^D."""

    def __init__(self, dim=2, hidden_dim=128, n_hidden=2):
        super().__init__()
        self.dim = dim
        layers = [nn.Linear(dim + 2, hidden_dim), nn.Tanh()]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, phi):
        if phi.dim() == 0:
            phi = phi.expand(x.shape[0])
        feat = torch.cat([x,
                          torch.cos(phi).unsqueeze(-1),
                          torch.sin(phi).unsqueeze(-1)], dim=-1)
        return self.net(feat)


# ---------------------------------------------------------------------------
class PhaseLockedLyapunov(nn.Module):
    """V(x, phi) = W(x - gamma(phi)), with W taking (y, target=0)."""

    def __init__(self, V_warped, gamma):
        super().__init__()
        self.V = V_warped       # WarpedICNN-like: forward(x, goal) -> (N, 1)
        self.gamma = gamma
        # zero target buffer (matches the dim of gamma's output)
        self.register_buffer('zero_target',
                             torch.zeros(gamma.dim), persistent=False)

    def forward(self, x, phi):
        """x: (N, D), phi: (N,) -> V: (N, 1)."""
        y = x - self.gamma(phi)
        # WarpedICNN expects a single goal vector — broadcast OK (it's all zeros)
        return self.V(y, self.zero_target)


# ---------------------------------------------------------------------------
class PhaseConditionedProjector(nn.Module):
    """Forward gives projected dx/dt under phase-locked CLF + static CBF.

    n_iter * (CLF; CBF) sequential analytic projection.
    """

    def __init__(self, f_net, gamma, V_lock, omega_0,
                 obs_centers=None, obs_radii=None,
                 alpha=0.01, alpha_cbf=1.0, n_iter=2,
                 h_cap=float('inf')):
        super().__init__()
        self.f_net = f_net
        self.gamma = gamma
        self.V_lock = V_lock
        self.omega_0 = float(omega_0)
        self.alpha = float(alpha)
        self.alpha_cbf = float(alpha_cbf)
        self.n_iter = int(n_iter)
        self.h_cap = float(h_cap)
        # Obstacles: optional, in x-space (normalized)
        if obs_centers is None or obs_radii is None or len(obs_centers) == 0:
            self.has_obstacles = False
            self.register_buffer('_obs_centers',
                                 torch.zeros(0, gamma.dim), persistent=False)
            self.register_buffer('_obs_radii',
                                 torch.zeros(0, gamma.dim), persistent=False)
        else:
            self.has_obstacles = True
            self.register_buffer('_obs_centers',
                                 torch.as_tensor(obs_centers, dtype=torch.float32),
                                 persistent=False)
            self.register_buffer('_obs_radii',
                                 torch.as_tensor(obs_radii, dtype=torch.float32),
                                 persistent=False)

    # ---------------- CLF (phase-locked) ------------------------------------
    def _clf_step(self, x, phi, f):
        """One CLF projection step. x and phi must require grad.

        create_graph follows torch.is_grad_enabled(): True at training time
        (so V_phi parameter grads flow back through the projection), False
        at inference (saves memory).
        """
        Vxp = self.V_lock(x, phi)                                # (N, 1)
        if Vxp.dim() == 1:
            Vxp = Vxp.unsqueeze(-1)
        cg = torch.is_grad_enabled()
        gV_x, gV_phi = torch.autograd.grad(
            Vxp.sum(), (x, phi), create_graph=cg, retain_graph=True)
        # slack = omega_0 * dV/dphi + alpha * V
        slack = self.omega_0 * gV_phi.unsqueeze(-1) + self.alpha * Vxp
        gV_dot_f = (gV_x * f).sum(dim=-1, keepdim=True)
        gV_norm_sq = (gV_x ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-8)
        viol = F.relu(gV_dot_f + slack)
        return f - gV_x * viol / gV_norm_sq

    # ---------------- CBF (static, ellipsoidal) -----------------------------
    def _cbf_step(self, x, f):
        if not self.has_obstacles:
            return f
        diff = x.unsqueeze(1) - self._obs_centers.unsqueeze(0)   # (N, no, D)
        r = self._obs_radii.unsqueeze(0)                          # (1, no, D)
        h_raw = ((diff / r) ** 2).sum(dim=2) - 1.0               # (N, no)
        gh = 2.0 * diff / (r ** 2)                                # (N, no, D)
        if self.h_cap != float('inf'):
            inside = (h_raw <= self.h_cap).float()
            h_vals = torch.minimum(h_raw, torch.full_like(h_raw, self.h_cap))
            gh = gh * inside.unsqueeze(-1)
        else:
            h_vals = h_raw
        gh_norm_sq = (gh ** 2).sum(dim=2).clamp(min=1e-8)
        gh_dot_f = (gh * f.unsqueeze(1)).sum(dim=2)
        slack = gh_dot_f + self.alpha_cbf * h_vals
        viol = F.relu(-slack)                                     # (N, no)
        corr = (gh * (viol / gh_norm_sq).unsqueeze(-1)).sum(dim=1)
        return f + corr

    # ---------------- forward ----------------------------------------------
    def forward(self, x, phi):
        """x: (N, D) requires_grad. phi: (N,) requires_grad."""
        f = self.f_net(x, phi)
        for _ in range(self.n_iter):
            f = self._clf_step(x, phi, f)
            f = self._cbf_step(x, f)
        return f

    def cbf_violation_rate(self, x):
        """Fraction of points violating any CBF (h<0)."""
        if not self.has_obstacles:
            return 0.0
        with torch.no_grad():
            diff = x.unsqueeze(1) - self._obs_centers.unsqueeze(0)
            r = self._obs_radii.unsqueeze(0)
            h = ((diff / r) ** 2).sum(dim=2) - 1.0                # (N, no)
            return (h.min(dim=1).values < 0).float().mean().item()
