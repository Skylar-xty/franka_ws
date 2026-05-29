"""SE(3) Stage-1: Neural ODE + log-Euclidean ICNN Lyapunov.

Architecture (port from ../lasa/model.py, adapt input dim to R^6 via the
log-Euclidean trick xi = log(g^{-1} g_star)):

  f_theta : SE(3) -> se(3)      (body twist output)
  V_phi   : R^6 -> R_+          (ICNN over xi)

Manek-Kolter projection on body twist:
  xi <- xi_hat - dV/dxi * ReLU(<dV/dxi, xi_hat> + alpha V) / ||dV/dxi||^2
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .se3_utils import relative_log


# ---------------------------------------------------------------------------
# log-Euclidean ICNN Lyapunov
# ---------------------------------------------------------------------------
class ICNNLyapunov(nn.Module):
    """ICNN on xi = log(g^{-1} g_star) in R^6.

    Args:
        hidden_dims: list of hidden layer widths.
        smooth_relu: use a soft-plus-style activation for differentiability.
    """

    def __init__(self, hidden_dims=(128, 128), smooth_relu: bool = True):
        super().__init__()
        self.input_dim = 6
        self.hidden_dims = list(hidden_dims)
        self.smooth_relu = smooth_relu
        # TODO: instantiate ICNN layers with non-negative weight constraint.
        raise NotImplementedError("TODO: build ICNN layers")

    def forward(self, g: torch.Tensor, g_star: torch.Tensor) -> torch.Tensor:
        """g, g_star: (B, 4, 4). Returns V: (B,)."""
        xi = relative_log(g, g_star)            # (B, 6)
        # TODO: pass xi through ICNN layers
        raise NotImplementedError("TODO: ICNN forward over xi")


# ---------------------------------------------------------------------------
# SE(3) Neural ODE — outputs body twist
# ---------------------------------------------------------------------------
class SE3NeuralODE(nn.Module):
    """f_theta(g) -> body twist xi in se(3)~R^6.

    Internally:
      - encode g via xi = log(g^{-1} g_star)
      - MLP on xi -> raw body twist xi_hat
      - if projection enabled, apply Manek-Kolter onto {xi : dV/dxi . xi <= -alpha V}
    """

    def __init__(self, hidden_dim: int = 128, n_layers: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self._lyap: ICNNLyapunov | None = None
        self._g_star: torch.Tensor | None = None
        self._alpha: float = 0.0
        # TODO: build MLP body
        raise NotImplementedError("TODO: build SE(3) NODE MLP")

    def enable_projection(self, V_phi: ICNNLyapunov, g_star: torch.Tensor,
                           alpha: float = 0.01) -> None:
        self._lyap = V_phi
        self._g_star = g_star
        self._alpha = alpha

    def set_goal(self, g_star: torch.Tensor) -> None:
        self._g_star = g_star

    def forward(self, t, g: torch.Tensor) -> torch.Tensor:
        """g: (B, 4, 4). Returns body twist xi: (B, 6)."""
        # TODO:
        # 1. xi = log(g^{-1} g_star)
        # 2. xi_hat = MLP(xi)
        # 3. if self._lyap is not None: project per Manek-Kolter
        raise NotImplementedError("TODO: SE(3) NODE forward + optional projection")


# ---------------------------------------------------------------------------
# Lie integrator — explicit one-step Euler on the group
# ---------------------------------------------------------------------------
def se3_step(g: torch.Tensor, xi: torch.Tensor, dt: float) -> torch.Tensor:
    """g_{t+1} = g_t @ exp(hat(xi) * dt). Body-frame twist convention."""
    from .se3_utils import se3_exp, hat_se3
    # TODO: assemble Lie integrator
    raise NotImplementedError("TODO: implement se3_step using se3_exp")
