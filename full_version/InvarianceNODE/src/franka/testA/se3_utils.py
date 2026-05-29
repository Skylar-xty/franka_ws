"""SE(3) Lie group utilities for testA — PyTorch implementation.

Conventions:
  xi = [v, omega] in R^6 with v linear, omega angular (axis-angle vector).
  hat_se3(xi) = [[hat(omega), v], [0, 0]]  (4x4 sl(3+1) matrix)
  exp(hat(xi)) gives an SE(3) element.

Implementations follow the standard closed forms (Modern Robotics, Lynch
& Park) with small-angle Taylor expansion near the identity for stability.
"""

from __future__ import annotations

import torch

_EPS = 1e-7


# ---------------------------------------------------------------------------
# hat / vee
# ---------------------------------------------------------------------------

def hat_so3(w: torch.Tensor) -> torch.Tensor:
    """w: (..., 3) -> (..., 3, 3) skew-symmetric."""
    O = torch.zeros_like(w[..., 0])
    row0 = torch.stack([O, -w[..., 2], w[..., 1]], dim=-1)
    row1 = torch.stack([w[..., 2], O, -w[..., 0]], dim=-1)
    row2 = torch.stack([-w[..., 1], w[..., 0], O], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def vee_so3(W: torch.Tensor) -> torch.Tensor:
    """W: (..., 3, 3) skew-symmetric -> (..., 3)."""
    return torch.stack([W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]], dim=-1)


def hat_se3(xi: torch.Tensor) -> torch.Tensor:
    """xi: (..., 6) [v, omega] -> (..., 4, 4)."""
    v, w = xi[..., :3], xi[..., 3:]
    W = hat_so3(w)
    out = torch.zeros(*xi.shape[:-1], 4, 4, dtype=xi.dtype, device=xi.device)
    out[..., :3, :3] = W
    out[..., :3, 3] = v
    return out


# ---------------------------------------------------------------------------
# exp / log
# ---------------------------------------------------------------------------

def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """xi: (..., 6) -> g: (..., 4, 4). Closed form, Taylor near identity."""
    v, w = xi[..., :3], xi[..., 3:]
    theta = w.norm(dim=-1, keepdim=True)
    theta_safe = theta.clamp_min(_EPS)
    W = hat_so3(w)
    W2 = W @ W

    sin_t, cos_t = torch.sin(theta_safe), torch.cos(theta_safe)
    a = (sin_t / theta_safe).unsqueeze(-1)                       # ~1
    b = ((1 - cos_t) / theta_safe.pow(2)).unsqueeze(-1)          # ~1/2
    c = ((theta_safe - sin_t) / theta_safe.pow(3)).unsqueeze(-1) # ~1/6

    small = (theta < _EPS).squeeze(-1)
    if small.any():
        ones = torch.ones_like(a)
        small_e = small.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        a = torch.where(small_e, ones, a)
        b = torch.where(small_e, 0.5 * ones, b)
        c = torch.where(small_e, ones / 6.0, c)

    eye3 = torch.eye(3, dtype=xi.dtype, device=xi.device).expand_as(W)
    R = eye3 + a * W + b * W2
    V = eye3 + b * W + c * W2
    t = (V @ v.unsqueeze(-1)).squeeze(-1)

    g = torch.zeros(*xi.shape[:-1], 4, 4, dtype=xi.dtype, device=xi.device)
    g[..., :3, :3] = R
    g[..., :3, 3] = t
    g[..., 3, 3] = 1.0
    return g


def se3_log(g: torch.Tensor) -> torch.Tensor:
    """g: (..., 4, 4) -> xi: (..., 6) [v, omega]."""
    R = g[..., :3, :3]
    t = g[..., :3, 3]

    # so(3) log via trace
    trace = R.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cos_theta = ((trace - 1.0) / 2.0).clamp(-1.0 + _EPS, 1.0 - _EPS)
    theta = torch.acos(cos_theta)

    R_skew = (R - R.transpose(-1, -2)) / 2.0
    small = theta < 1e-3
    sin_theta = torch.sin(theta)
    denom = sin_theta.where(~small, torch.ones_like(sin_theta))
    omega = vee_so3(R_skew / denom.unsqueeze(-1).unsqueeze(-1)) * \
            theta.where(~small, torch.zeros_like(theta)).unsqueeze(-1)
    omega_small = vee_so3(R_skew)
    omega = torch.where(small.unsqueeze(-1), omega_small, omega)

    # V^{-1} t -> v
    W = hat_so3(omega)
    W2 = W @ W
    th = omega.norm(dim=-1).clamp_min(_EPS)
    coeff = (1.0 - th / (2.0 * torch.tan(th / 2.0))) / th.pow(2)
    very_small = omega.norm(dim=-1) < 1e-3
    coeff = torch.where(very_small, torch.full_like(coeff, 1.0 / 12.0), coeff)

    eye3 = torch.eye(3, dtype=g.dtype, device=g.device).expand_as(R)
    V_inv = eye3 - 0.5 * W + coeff.unsqueeze(-1).unsqueeze(-1) * W2
    v = (V_inv @ t.unsqueeze(-1)).squeeze(-1)

    return torch.cat([v, omega], dim=-1)


def se3_inv(g: torch.Tensor) -> torch.Tensor:
    """Closed-form SE(3) inverse: [R^T | -R^T t; 0 | 1]."""
    R = g[..., :3, :3]
    t = g[..., :3, 3]
    Rt = R.transpose(-1, -2)
    out = torch.zeros_like(g)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -(Rt @ t.unsqueeze(-1)).squeeze(-1)
    out[..., 3, 3] = 1.0
    return out


def relative_log(g: torch.Tensor, g_star: torch.Tensor) -> torch.Tensor:
    """xi = log(g^{-1} g_star). 'distance to goal' tangent vector."""
    if g_star.dim() < g.dim():
        g_star = g_star.expand_as(g)
    return se3_log(se3_inv(g) @ g_star)
