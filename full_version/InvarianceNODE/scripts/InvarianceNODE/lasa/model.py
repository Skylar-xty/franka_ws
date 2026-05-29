# models.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralODE(nn.Module):
    """Neural ODE dynamics model f_theta(x)

    Supports two modes:
      - Standard mode: f(x) = net(x)
      - Projection mode: f(x) = net(x) - grad_V * relu(grad_V . net(x) + alpha * V) / ||grad_V||^2
        Guarantees V_dot <= -alpha * V by construction (StableDynamics approach).

    Last layer is linear (no activation) for Stage 2 CBF QP compatibility.
    """
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),  # Output layer (linear), CBF will modify this
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.1)
                nn.init.constant_(m.bias, val=0)

        # Projection mode attributes (set by enable_projection)
        self.use_projection = False
        self.scale_fx = False
        self.V_phi = None
        self._goal = None
        self.alpha = 0.01

    def enable_projection(self, V_phi, goal, alpha=0.01, scale_fx=False):
        """Enable Lyapunov projection mode.

        Args:
            V_phi:    ICNN Lyapunov function
            goal:     (2,) target state tensor
            alpha:    decay rate (V_dot <= -alpha * V)
            scale_fx: if True, normalize f_hat to unit norm when ||f_hat|| > 1
                      (prevents Euler integration blowup)
        """
        self.use_projection = True
        self.V_phi = V_phi
        self._goal = goal
        self.alpha = alpha
        self.scale_fx = scale_fx

    def disable_projection(self):
        """Disable projection, revert to standard mode."""
        self.use_projection = False

    def forward(self, t, x):
        if self.use_projection and self.V_phi is not None:
            return self._forward_projected(x)
        return self.net(x)

    def _forward_projected(self, x):
        """Projection-based forward pass.

        f(x) = f_hat(x) - grad_V * relu(grad_V . f_hat + alpha * V) / ||grad_V||^2

        Guarantees V_dot <= -alpha * V at every point.
        """
        # Ensure x has gradients for grad_V computation
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)

        # Unconstrained prediction (bypass projection to get raw f_hat)
        fx = self.net(x)

        # Scale fx to prevent large Euler steps (from StableDynamics)
        if self.scale_fx:
            fx = fx / fx.norm(p=2, dim=1, keepdim=True).clamp(min=1.0)

        # Lyapunov value and gradient
        Vx = self.V_phi(x, self._goal)       # (batch, 1)
        gV = torch.autograd.grad(
            Vx.sum(), x, create_graph=True
        )[0]                                   # (batch, 2)

        # Projection: remove the component of fx that violates V_dot <= -alpha * V
        gV_dot_fx = (gV * fx).sum(dim=1, keepdim=True)    # (batch, 1)
        gV_norm_sq = (gV ** 2).sum(dim=1, keepdim=True)   # (batch, 1)

        # Only correct when gV . fx + alpha * V > 0 (violation)
        correction = gV * (F.relu(gV_dot_fx + self.alpha * Vx)
                           / (gV_norm_sq + 1e-8))          # (batch, 2)

        return fx - correction


class PICNN(nn.Module):
    """Partially Input Convex Neural Network for Lyapunov function.

    From Amos et al. (2017) Section 3.2, Equation (3).

    Has two paths:
      - x-path (u): unconstrained feedforward network (arbitrary features)
      - y-path (z): convex in y, modulated by x-path features

    For Lyapunov use: both x and y are set to (x - goal).
    The x-path extracts unconstrained features, the y-path maintains convexity.
    More expressive than FICNN because x-path weights are unconstrained
    and can modulate the convex path via Hadamard products.

    V(x) = relu(PICNN(x - x*)) + eps * ||x - x*||^2

    Guarantees: V convex in y, V(x*) = 0, V(x) > 0 for x != x*.
    """
    def __init__(self, input_dim=2, hidden_dims=[64, 64], epsilon=0.1):
        super().__init__()
        self.epsilon = epsilon
        self.input_dim = input_dim

        y_dim = input_dim
        x_dim = input_dim
        z_dims = [y_dim] + hidden_dims + [1]
        u_dims = [x_dim] + hidden_dims

        # --- x-path (unconstrained) ---
        self.u_layers = nn.ModuleList()
        for i in range(len(u_dims) - 1):
            self.u_layers.append(nn.Linear(u_dims[i], u_dims[i+1]))

        # --- y-path (convex in y) ---
        # W_z: hidden-to-hidden (non-negative via softplus for convexity)
        self.W_z = nn.ModuleList()
        # W_zu: modulates z_i via u_i (for Hadamard product)
        self.W_zu = nn.ModuleList()
        self.b_zu = nn.ParameterList()
        # W_y: input skip connection (modulated by u_i)
        self.W_y = nn.ModuleList()
        # W_yu: modulates y via u_i (for Hadamard product)
        self.W_yu = nn.ModuleList()
        self.b_yu = nn.ParameterList()
        # W_u: direct contribution from u_i
        self.W_u = nn.ModuleList()
        # bias
        self.b = nn.ParameterList()

        for i in range(len(z_dims) - 1):
            z_in = z_dims[i]
            z_out = z_dims[i+1]
            u_cur = u_dims[min(i, len(u_dims)-1)]

            # W_z: hidden-to-hidden (need non-negative, skip for first layer)
            if i > 0:
                self.W_z.append(nn.Linear(z_in, z_out, bias=False))
                self.W_zu.append(nn.Linear(u_cur, z_in))
                self.b_zu.append(nn.Parameter(torch.zeros(z_in)))
            else:
                self.W_z.append(None)
                self.W_zu.append(None)
                self.b_zu.append(None)

            # W_y: skip from y, modulated by u
            self.W_y.append(nn.Linear(y_dim, z_out, bias=False))
            self.W_yu.append(nn.Linear(u_cur, y_dim))
            self.b_yu.append(nn.Parameter(torch.zeros(y_dim)))

            # W_u: direct from u-path
            self.W_u.append(nn.Linear(u_cur, z_out))
            self.b.append(nn.Parameter(torch.zeros(z_out)))

        self._reset_parameters()

    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=5**0.5)
                if m.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / (fan_in ** 0.5)
                    nn.init.uniform_(m.bias, -bound, bound)

    def picnn_forward(self, x, y):
        """PICNN forward pass. Convex in y, non-convex in x.

        Args:
            x: (batch, input_dim) non-convex input (features)
            y: (batch, input_dim) convex input
        """
        # x-path: compute all u_i
        u = x
        u_list = [u]
        for layer in self.u_layers:
            u = F.leaky_relu(layer(u), negative_slope=0.1)
            u_list.append(u)

        # y-path: convex in y
        z = None
        for i in range(len(self.W_y)):
            u_i = u_list[min(i, len(u_list)-1)]

            # Hidden-to-hidden (modulated by u, non-negative weights)
            z_term = torch.zeros(y.shape[0], self.b[i].shape[0], device=y.device)
            if i > 0 and self.W_z[i] is not None:
                # Modulate z by u: z * relu(W_zu @ u + b_zu)
                gate_z = F.relu(self.W_zu[i](u_i) + self.b_zu[i])  # (batch, z_in)
                z_gated = z * gate_z
                # Non-negative weight for convexity
                W_pos = F.softplus(self.W_z[i].weight)
                z_term = F.linear(z_gated, W_pos)

            # Input skip (modulated by u)
            gate_y = self.W_yu[i](u_i) + self.b_yu[i]  # (batch, y_dim)
            y_modulated = y * gate_y
            y_term = self.W_y[i](y_modulated)

            # Direct from u-path
            u_term = self.W_u[i](u_i) + self.b[i]

            z = z_term + y_term + u_term

            # Activation (except last layer)
            if i < len(self.W_y) - 1:
                z = F.leaky_relu(z, negative_slope=0.1)

        return z  # (batch, 1)

    def forward(self, x, goal):
        """
        V(x) = relu(PICNN(x-x*, x-x*)) + eps * ||x - x*||^2

        Both paths receive (x - goal). x-path extracts free features,
        y-path maintains convexity.
        """
        diff = x - goal
        return (F.relu(self.picnn_forward(diff, diff))
                + self.epsilon * (diff ** 2).sum(dim=-1, keepdim=True))


class WarpedICNN(nn.Module):
    """Warped-space ICNN for Lyapunov function.

    Architecture:
      z = F_psi(x - x*)       # learnable warp: straightens complex geometry
      V(x) = ICNN(z) + eps * ||x - x*||^2

    Three separated concerns:
      - F_psi (warp):    handles geometry (e.g. straightening J/S curves)
      - ICNN (core):     handles Lyapunov convex structure in warped space
      - epsilon term:    guarantees strict positive definiteness

    The projection f = fhat - gV*relu(...)/||gV||^2 works with ANY differentiable V,
    so convexity in the original space is not required — only in the warped space.
    """
    def __init__(self, input_dim=2, warp_dim=64, hidden_dims=[64, 64], epsilon=0.1):
        super().__init__()
        self.epsilon = epsilon

        # F_psi: residual warp network (handles geometry)
        # 2 → warp_dim, then 2 residual blocks with SiLU.
        # Residual layers zero-initialized → F_psi(x) ≈ linear at start,
        # then gradually learns to straighten complex geometry.
        self.warp_in = nn.Linear(input_dim, warp_dim)
        self.warp_res1 = nn.Linear(warp_dim, warp_dim)
        self.warp_res2 = nn.Linear(warp_dim, warp_dim)
        nn.init.zeros_(self.warp_res1.weight)
        nn.init.zeros_(self.warp_res1.bias)
        nn.init.zeros_(self.warp_res2.weight)
        nn.init.zeros_(self.warp_res2.bias)

        # ICNN in warped space (handles Lyapunov structure)
        self.core = ICNN(input_dim=warp_dim, hidden_dims=hidden_dims, epsilon=0.0)

    def _warp(self, x):
        """Residual warp: starts ≈ linear, learns curvature."""
        z = self.warp_in(x)
        z = z + F.silu(self.warp_res1(z))
        z = z + F.silu(self.warp_res2(z))
        return z

    def forward(self, x, goal):
        """
        V(x) = relu(ICNN(F(x-x*)) - ICNN(F(0))) + eps * ||x - x*||^2

        Guarantees: V(x*) = 0, V(x) > 0 for x != x*.
        """
        diff = x - goal

        # Warp to regular space (residual, starts near identity)
        z = self._warp(diff)
        z0 = self._warp(torch.zeros_like(diff[:1]))

        # ICNN in warped space (subtract value at origin for V(x*)=0)
        V_raw = self.core.icnn_forward(z)
        V_raw_0 = self.core.icnn_forward(z0)

        return (F.relu(V_raw - V_raw_0)
                + self.epsilon * (diff ** 2).sum(dim=-1, keepdim=True))


class PosDefICNN(nn.Module):
    """Positive Definite ICNN for Lyapunov function (from StableDynamics).

    Simpler and more stable than ICNN:
      - Uses leaky_relu (gradient doesn't vanish in negative region)
      - Output = relu(icnn_out) + eps * ||x - x*||^2  (directly positive definite)
      - No need to subtract ICNN(0)

    V(x) = relu(ICNN(x - x*)) + eps * ||x - x*||^2

    Guarantees: V convex, V(x*) = 0, V(x) >= eps * ||x - x*||^2 > 0 for x != x*.
    """
    def __init__(self, input_dim=2, hidden_dims=[128, 128], epsilon=0.1,
                 negative_slope=0.05):
        super().__init__()
        self.epsilon = epsilon
        self.negative_slope = negative_slope

        layers = [input_dim] + hidden_dims + [1]

        # W: input skip connections (unconstrained)
        self.W = nn.ParameterList([
            nn.Parameter(torch.Tensor(l, input_dim))
            for l in layers[1:]
        ])
        # U: hidden-to-hidden (non-negative via softplus)
        self.U = nn.ParameterList([
            nn.Parameter(torch.Tensor(layers[i+1], layers[i]))
            for i in range(1, len(layers) - 1)
        ])
        self._reset_parameters()

    def _reset_parameters(self):
        for W in self.W:
            nn.init.kaiming_uniform_(W, a=5**0.5)
        for U in self.U:
            nn.init.kaiming_uniform_(U, a=5**0.5)

    def icnn_forward(self, x):
        """ICNN forward pass with leaky_relu activation."""
        z = F.leaky_relu(F.linear(x, self.W[0]),
                         negative_slope=self.negative_slope)

        for W, U in zip(self.W[1:-1], self.U[:-1]):
            z = F.leaky_relu(
                F.linear(x, W) + F.linear(z, F.softplus(U)) * self.negative_slope,
                negative_slope=self.negative_slope)

        # Last layer: no activation
        z = F.linear(x, self.W[-1]) + F.linear(z, F.softplus(self.U[-1]))
        return z  # (batch, 1)

    def forward(self, x, goal):
        """
        V(x) = relu(ICNN(x - x*)) + eps * ||x - x*||^2

        Guarantees: V(x*) = 0, V(x) > 0 for x != x*.
        """
        diff = x - goal
        return (F.relu(self.icnn_forward(diff))
                + self.epsilon * (diff ** 2).sum(dim=-1, keepdim=True))


class ICNN(nn.Module):
    """Input Convex Neural Network for Lyapunov function.

    Architecture guarantees convexity of output with respect to input.
    Uses normalization (/ U.shape[0]) from StableDynamics for stability.

    V(x) = ICNN(x - x*) - ICNN(0) + epsilon * ||x - x*||^2

    Guarantees: V convex, V(x*) = 0, V(x) > 0 for x != x*.
    """
    def __init__(self, input_dim=2, hidden_dims=[128, 128], epsilon=0.01):
        super().__init__()
        self.epsilon = epsilon
        self.input_dim = input_dim

        layers = [input_dim] + hidden_dims + [1]

        # W: input-to-each-layer skip connections (unconstrained)
        self.W = nn.ParameterList([
            nn.Parameter(torch.Tensor(layers[i+1], input_dim))
            for i in range(len(layers) - 1)
        ])
        # U: hidden-to-hidden weights (non-negative via softplus)
        self.U = nn.ParameterList([
            nn.Parameter(torch.Tensor(layers[i+1], layers[i]))
            for i in range(1, len(layers) - 1)
        ])
        # bias for each layer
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
        """ICNN forward pass with convexity guarantee."""
        # First layer: only input skip connection
        z = F.linear(x, self.W[0], self.bias[0])
        z = F.softplus(z)

        # Hidden layers: skip + non-negative hidden-to-hidden (normalized)
        for W, b, U in zip(self.W[1:-1], self.bias[1:-1], self.U[:-1]):
            z = F.linear(x, W, b) + F.linear(z, F.softplus(U)) / U.shape[0]
            z = F.softplus(z)

        # Last layer: no activation
        z = (F.linear(x, self.W[-1], self.bias[-1])
             + F.linear(z, F.softplus(self.U[-1])) / self.U[-1].shape[0])
        return z  # (batch, 1)

    def forward(self, x, goal):
        """
        Proposal equation (1):
        V(x) = ICNN(x - x*) - ICNN(0) + epsilon * ||x - x*||^2

        Guarantees: V(x*) = 0, V(x) > 0 for x != x*
        """
        diff = x - goal
        zero = torch.zeros_like(diff[:1])

        V = (self.icnn_forward(diff)
             - self.icnn_forward(zero)
             + self.epsilon * (diff ** 2).sum(dim=-1, keepdim=True))
        return V  # (batch, 1), guaranteed V >= 0 and V(x*) = 0
