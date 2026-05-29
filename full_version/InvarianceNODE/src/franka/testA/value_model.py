"""Path A: minimal safety filter.

Provides the same call signatures as franka/value_model.py so the rest of
the pipeline can plug in unchanged.

Two methods:
  - 'no_filter': passthrough — returns nominal twist from f_theta.
  - 'cbf':       simple position-only barrier. If h(g) < buffer, project
                 the linear velocity to remove any inward component
                 toward p_obs and add an outward push proportional to
                 (buffer - h).

This is NOT the HJB filter. It exists to verify ROS plumbing only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .model import ICNNLyapunov, SE3NeuralODE
from .se3_utils import relative_log


# ---------------------------------------------------------------------------
# V_theta — trivial MLP, just so checkpoint loading works.
# ---------------------------------------------------------------------------
class VTheta(nn.Module):
    def __init__(self, hidden: int = 256, depth: int = 3, activation: str = 'relu'):
        super().__init__()
        self.hidden = hidden
        self.depth = depth
        self.activation = activation
        layers = []
        in_dim = 6
        for _ in range(depth):
            layers.extend([nn.Linear(in_dim, hidden), nn.ReLU()])
            in_dim = hidden
        layers.append(nn.Linear(hidden, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, g: torch.Tensor, g_star: torch.Tensor) -> torch.Tensor:
        xi = relative_log(g, g_star)
        return self.mlp(xi).squeeze(-1)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def safety_h(g: torch.Tensor, p_obs: torch.Tensor, r: float) -> torch.Tensor:
    """h(g) = ||p - p_obs|| - r."""
    p = g[..., :3, 3]
    return (p - p_obs).norm(dim=-1) - r


# ---------------------------------------------------------------------------
# FilterInfo
# ---------------------------------------------------------------------------
@dataclass
class FilterInfo:
    V: float
    h: float
    in_A: bool
    xi_nominal: torch.Tensor
    delta_norm: float
    push: float
    cbf_active: bool


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def safety_filter_se3(
    g: torch.Tensor,
    g_star: torch.Tensor,
    f_theta: SE3NeuralODE,
    V_phi: ICNNLyapunov,
    V_theta: Optional[VTheta],
    p_obs: torch.Tensor,
    r: float,
    *,
    mode: str = 'supervised',
    method: str = 'cbf',
    gamma_cbf: float = 1.0,
    cbf_buffer: float = 0.05,
    use_clf: bool = True,
    **_unused,
) -> tuple[torch.Tensor, FilterInfo]:
    """Path A: passthrough (method='no_filter') or simple position CBF."""
    g_b = g.unsqueeze(0) if g.dim() == 2 else g
    g_star_b = g_star.unsqueeze(0) if g_star.dim() == 2 else g_star

    with torch.no_grad():
        xi_nominal = f_theta(None, g_b)[0]
        V = float(V_phi(g_b, g_star_b)[0])
        h = float(safety_h(g_b, p_obs, r)[0])

    in_A = h > 0.0
    xi_safe = xi_nominal.clone()
    cbf_active = False
    push = 0.0

    if method != 'no_filter' and h < cbf_buffer:
        cbf_active = True
        p = g_b[0, :3, 3]
        out = p - p_obs                                # outward direction
        n = out / out.norm().clamp_min(1e-9)
        v_lin = xi_safe[:3]
        # Remove inward component (along -n)
        inward = (v_lin * (-n)).sum().clamp(min=0.0)
        v_lin = v_lin + inward * n
        # Add outward push proportional to violation
        push = float(gamma_cbf * (cbf_buffer - h))
        v_lin = v_lin + push * n
        xi_safe = torch.cat([v_lin, xi_safe[3:]])

    delta = float((xi_safe - xi_nominal).norm())

    info = FilterInfo(
        V=V, h=h, in_A=bool(in_A),
        xi_nominal=xi_nominal,
        delta_norm=delta, push=push,
        cbf_active=cbf_active,
    )
    return xi_safe, info


# ---------------------------------------------------------------------------
# Stubs preserved for API compatibility (not used in Path A)
# ---------------------------------------------------------------------------
def region_a_value_and_grad(g, p_obs, r):
    raise NotImplementedError("region_a_value_and_grad is Path B only")


def online_value_and_grad(g, g_star, f_theta, p_obs, r, **kw):
    raise NotImplementedError("online_value_and_grad is Path B only")
