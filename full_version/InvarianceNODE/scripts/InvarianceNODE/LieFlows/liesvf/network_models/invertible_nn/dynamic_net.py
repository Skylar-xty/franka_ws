import torch
import torch.nn as nn


class DynamicNet(nn.Module):
    def __init__(self, flowdynamics, steps=10, dim=2):
        super(DynamicNet, self).__init__()
        self.dt = 1./steps

        self.num_dims = dim
        self.flowdynamics = flowdynamics

        self.steps = steps

    def forward(self, x, context=None):
        for t in range(self.steps):
            dx = self.flowdynamics(x)
            x = x + dx*self.dt
        return x

    def inverse(self, z, context=None, fp_iters=15):
        """True inverse of the forward-Euler integration. The forward step
        ``x_{k+1} = x_k + dt * h(x_k)`` has implicit inverse
        ``x_k = x_{k+1} - dt * h(x_k)`` (note: ``h`` evaluated at ``x_k``,
        not ``x_{k+1}``). Solve by fixed-point iteration:
            x_k^{(m+1)} = x_{k+1} - dt * h(x_k^{(m)}),  x_k^{(0)} = x_{k+1}.
        Converges when ``dt * Lip(h) < 1`` — the same condition that makes
        the forward Euler step stable. Naive reverse-Euler ``x = x - dt*h(x)``
        evaluates ``h`` at the wrong point and is not an inverse for non-tiny
        ``h`` (errors scale with ``||h||``)."""
        x_curr = z
        for _ in range(self.steps):
            x_prev = x_curr
            for _ in range(fp_iters):
                x_prev = x_curr - self.dt * self.flowdynamics(x_prev)
            x_curr = x_prev
        return x_curr

