"""
Cartpole models — Neural ODE + Lyapunov function for 4D state.

Parallel to lasa/model.py but parametrized by state_dim (default 4 for cartpole).
Kept self-contained so cartpole/ does not need to import from lasa/.

Classes:
    NeuralODE       — f_theta(x), supports Lyapunov projection mode
    ICNN            — Input Convex NN (convex in (x - goal))
    PosDefICNN      — ICNN variant with leaky_relu + relu on output
    WarpedICNN      — warp → ICNN (for complex geometry, overkill for cartpole)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralODE(nn.Module):
    """Neural ODE dynamics f_theta(x) with optional Lyapunov projection.

    Architecture: Linear(state_dim → H) → Tanh → Linear(H → H) → Tanh
                  → Linear(H → state_dim)  (linear output layer; Stage 2 CBF
                  modifies this last layer).

    Projection mode: f(x) = f_hat(x) - grad_V * relu(grad_V · f_hat + α V) / ||grad_V||²
    Guarantees V̇ ≤ -α V everywhere (Manek & Kolter 2019).
    """
    def __init__(self, state_dim=4, hidden_dim=128):
        super().__init__()
        self.state_dim = state_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, state_dim),  # linear output — Stage 2 modifies
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.1)
                nn.init.constant_(m.bias, val=0)

        self.use_projection = False
        self.scale_fx = False
        self.V_phi = None
        self._goal = None
        self.alpha = 0.01

    def enable_projection(self, V_phi, goal, alpha=0.01, scale_fx=False):
        self.use_projection = True
        self.V_phi = V_phi
        self._goal = goal
        self.alpha = alpha
        self.scale_fx = scale_fx

    def disable_projection(self):
        self.use_projection = False

    def forward(self, t, x):
        if self.use_projection and self.V_phi is not None:
            return self._forward_projected(x)
        return self.net(x)

    def _forward_projected(self, x):
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)

        fx = self.net(x)
        if self.scale_fx:
            fx = fx / fx.norm(p=2, dim=1, keepdim=True).clamp(min=1.0)

        Vx = self.V_phi(x, self._goal)                       # (B, 1)
        gV = torch.autograd.grad(Vx.sum(), x, create_graph=True)[0]  # (B, D)

        gV_dot_fx = (gV * fx).sum(dim=1, keepdim=True)
        gV_norm_sq = (gV ** 2).sum(dim=1, keepdim=True)
        correction = gV * (F.relu(gV_dot_fx + self.alpha * Vx)
                           / (gV_norm_sq + 1e-8))
        return fx - correction


class ICNN(nn.Module):
    """Input Convex Neural Network for Lyapunov function.

    V(x) = ICNN(x - x*) - ICNN(0) + ε ||x - x*||²   (convex, V(x*)=0, V > 0 elsewhere)
    """
    def __init__(self, input_dim=4, hidden_dims=[128, 128], epsilon=0.01):
        super().__init__()
        self.epsilon = epsilon
        self.input_dim = input_dim

        layers = [input_dim] + hidden_dims + [1]
        self.W = nn.ParameterList([
            nn.Parameter(torch.Tensor(layers[i+1], input_dim))
            for i in range(len(layers) - 1)
        ])
        self.U = nn.ParameterList([
            nn.Parameter(torch.Tensor(layers[i+1], layers[i]))
            for i in range(1, len(layers) - 1)
        ])
        self.bias = nn.ParameterList([
            nn.Parameter(torch.Tensor(layers[i+1]))
            for i in range(len(layers) - 1)
        ])
        self._reset_parameters()

    def _reset_parameters(self):
        for W in self.W:
            nn.init.kaiming_uniform_(W, a=5**0.5)
        for U in self.U:
            nn.init.kaiming_uniform_(U, a=5**0.5)
        for i, b in enumerate(self.bias):
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.W[i])
            bound = 1 / (fan_in ** 0.5)
            nn.init.uniform_(b, -bound, bound)

    def icnn_forward(self, x):
        z = F.softplus(F.linear(x, self.W[0], self.bias[0]))
        for W, b, U in zip(self.W[1:-1], self.bias[1:-1], self.U[:-1]):
            z = F.linear(x, W, b) + F.linear(z, F.softplus(U)) / U.shape[0]
            z = F.softplus(z)
        z = (F.linear(x, self.W[-1], self.bias[-1])
             + F.linear(z, F.softplus(self.U[-1])) / self.U[-1].shape[0])
        return z

    def forward(self, x, goal):
        diff = x - goal
        zero = torch.zeros_like(diff[:1])
        V = (self.icnn_forward(diff)
             - self.icnn_forward(zero)
             + self.epsilon * (diff ** 2).sum(dim=-1, keepdim=True))
        return V


class PosDefICNN(nn.Module):
    """ICNN with leaky_relu + relu(V)+ε‖x-x*‖² form. Directly positive definite."""
    def __init__(self, input_dim=4, hidden_dims=[128, 128], epsilon=0.1,
                 negative_slope=0.05):
        super().__init__()
        self.epsilon = epsilon
        self.negative_slope = negative_slope

        layers = [input_dim] + hidden_dims + [1]
        self.W = nn.ParameterList([
            nn.Parameter(torch.Tensor(l, input_dim)) for l in layers[1:]
        ])
        self.U = nn.ParameterList([
            nn.Parameter(torch.Tensor(layers[i+1], layers[i]))
            for i in range(1, len(layers) - 1)
        ])
        for W in self.W:
            nn.init.kaiming_uniform_(W, a=5**0.5)
        for U in self.U:
            nn.init.kaiming_uniform_(U, a=5**0.5)

    def icnn_forward(self, x):
        z = F.leaky_relu(F.linear(x, self.W[0]),
                         negative_slope=self.negative_slope)
        for W, U in zip(self.W[1:-1], self.U[:-1]):
            z = F.leaky_relu(
                F.linear(x, W) + F.linear(z, F.softplus(U)) * self.negative_slope,
                negative_slope=self.negative_slope)
        z = F.linear(x, self.W[-1]) + F.linear(z, F.softplus(self.U[-1]))
        return z

    def forward(self, x, goal):
        diff = x - goal
        return (F.relu(self.icnn_forward(diff))
                + self.epsilon * (diff ** 2).sum(dim=-1, keepdim=True))


class WarpedICNN(nn.Module):
    """Residual warp F_ψ followed by ICNN in the warped space.

    V(x) = relu(ICNN(F(x-x*)) - ICNN(F(0))) + ε ||x-x*||²
    Residual warp initialized to ≈ identity; learns curvature gradually.
    """
    def __init__(self, input_dim=4, warp_dim=64, hidden_dims=[64, 64], epsilon=0.1):
        super().__init__()
        self.epsilon = epsilon
        self.warp_in = nn.Linear(input_dim, warp_dim)
        self.warp_res1 = nn.Linear(warp_dim, warp_dim)
        self.warp_res2 = nn.Linear(warp_dim, warp_dim)
        nn.init.zeros_(self.warp_res1.weight); nn.init.zeros_(self.warp_res1.bias)
        nn.init.zeros_(self.warp_res2.weight); nn.init.zeros_(self.warp_res2.bias)
        self.core = ICNN(input_dim=warp_dim, hidden_dims=hidden_dims, epsilon=0.0)

    def _warp(self, x):
        z = self.warp_in(x)
        z = z + F.silu(self.warp_res1(z))
        z = z + F.silu(self.warp_res2(z))
        return z

    def forward(self, x, goal):
        diff = x - goal
        z = self._warp(diff)
        z0 = self._warp(torch.zeros_like(diff[:1]))
        V_raw = self.core.icnn_forward(z)
        V_raw_0 = self.core.icnn_forward(z0)
        return (F.relu(V_raw - V_raw_0)
                + self.epsilon * (diff ** 2).sum(dim=-1, keepdim=True))


LYAP_CLASSES = {
    'icnn':    ICNN,
    'posdef':  PosDefICNN,
    'warped':  WarpedICNN,
}
