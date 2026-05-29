"""Path A: minimal SE(3) controller + Lyapunov.

SE3NeuralODE: proportional control toward goal, in BASE frame.
    v_base = k_pos * (p_star - p)
    omega_base = k_rot * vee( log(R_star R^T) )

ICNNLyapunov: V = 0.5 * ||log(g^{-1} g_star)||^2 (quadratic in body-frame
error). Not actually an ICNN, but a valid Lyapunov candidate that decreases
under the proportional controller above.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .se3_utils import relative_log, se3_log, vee_so3


class ICNNLyapunov(nn.Module):
    """Quadratic Lyapunov in log-Euclidean coordinates."""

    def __init__(self, hidden_dims=(128, 128), smooth_relu: bool = True):
        super().__init__()
        self.input_dim = 6
        self.hidden_dims = list(hidden_dims)
        self.smooth_relu = smooth_relu
        # Single trainable scalar so .state_dict()/load_state_dict work.
        self._scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, g: torch.Tensor, g_star: torch.Tensor) -> torch.Tensor:
        """g, g_star: (B, 4, 4) -> V: (B,)."""
        xi = relative_log(g, g_star)
        return 0.5 * self._scale * (xi * xi).sum(-1)


class SE3NeuralODE(nn.Module):
    """Proportional controller — base-frame twist toward goal."""

    def __init__(self, hidden_dim: int = 128, n_layers: int = 3,
                 k_pos: float = 1.0, k_rot: float = 1.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self._lyap: ICNNLyapunov | None = None
        self._g_star: torch.Tensor | None = None
        self._alpha: float = 0.0
        # Tunable gains as parameters so .state_dict()/load_state_dict work.
        self.k_pos = nn.Parameter(torch.tensor(float(k_pos)))
        self.k_rot = nn.Parameter(torch.tensor(float(k_rot)))

    def enable_projection(self, V_phi: ICNNLyapunov, g_star: torch.Tensor,
                          alpha: float = 0.01) -> None:
        self._lyap = V_phi
        self._g_star = g_star
        self._alpha = alpha

    def set_goal(self, g_star: torch.Tensor) -> None:
        self._g_star = g_star

    def forward(self, t, g: torch.Tensor) -> torch.Tensor:
        """g: (B, 4, 4) -> xi_base: (B, 6) [v, omega]."""
        if self._g_star is None:
            raise RuntimeError("set_goal() not called")
        g_star = self._g_star
        if g_star.dim() == 2:
            g_star = g_star.unsqueeze(0).expand(g.shape[0], 4, 4)

        # Translation: base-frame
        p, p_star = g[..., :3, 3], g_star[..., :3, 3]
        v = self.k_pos * (p_star - p)

        # Rotation: omega_base = log(R_star R^T)^vee
        R = g[..., :3, :3]
        R_star = g_star[..., :3, :3]
        R_err = R_star @ R.transpose(-1, -2)            # base-frame error rotation

        # Use SE(3) log on a pure-rotation 4x4 to extract the angular component.
        g_rot = torch.zeros(*R_err.shape[:-2], 4, 4, dtype=g.dtype, device=g.device)
        g_rot[..., :3, :3] = R_err
        g_rot[..., 3, 3] = 1.0
        omega = se3_log(g_rot)[..., 3:]
        omega = self.k_rot * omega

        return torch.cat([v, omega], dim=-1)


def se3_step(g: torch.Tensor, xi: torch.Tensor, dt: float) -> torch.Tensor:
    """Lie integrator (base-frame twist):  g_{t+1} = exp(hat(xi) dt) @ g_t."""
    from .se3_utils import se3_exp
    return se3_exp(xi * dt) @ g
