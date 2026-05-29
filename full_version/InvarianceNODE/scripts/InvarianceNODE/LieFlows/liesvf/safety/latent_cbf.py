"""
Workspace-position Predictive-V CBF for LieFlow SE(3) pipeline.

V(z0) = -(1/beta) * logsumexp(-beta * d_k)             (smooth-min, spec §7)
   where d_k = ||p(tau_k) - c_world|| - r              (signed surface distance)
         tau_k uniform on [0, T_fin]                    (spec §6)
         T_fin = (1/alpha) * log(||z0|| / eta)
         z(tau) = z0 * exp(-alpha * tau)                (spec §5 closed-form)
         x_hat(tau) = bijective_map.inverse(z(tau))    # (B, 6) in se(3) tangent
         (rho, phi) = x_hat[:, :3], x_hat[:, 3:]
         t_local = V(phi) @ rho                         # SE(3) translation, manual
         p(tau) = H_origin[:3, :3] @ t_local + H_origin[:3, 3]

V(phi) is the SO(3) left Jacobian. We compute it directly from the Rodrigues
formula instead of going through `liesvf.riemannian_manifolds.liegroups.torch.SE3.exp`,
because that implementation does an in-place unsqueeze on a view of its input
(`rho.unsqueeze_(dim=2)` at se3.py:85) which version-bumps the saved tensor
and breaks autograd backward through `torch.autograd.grad`.

CBF inequality (V predictive): grad_V^T z_dot + alpha_v * V >= 0
Closed-form correction:
   z_dot_safe = z_dot + grad_V * ReLU(-(grad_V^T z_dot + alpha_v V)) / ||grad_V||^2

Returned value is -z_dot_safe so ManifoldSVF.forward's `dz = -dynamics(z)`
yields z_dot_safe.
"""

import torch
import torch.nn as nn


def _so3_left_jacobian(phi):
    """SO(3) left Jacobian V(phi) for a batched (B, 3) rotation vector.

    V(phi) = I + ((1 - cos a)/a^2) [phi]_x + ((a - sin a)/a^3) [phi]_x^2,
    with small-angle Taylor protection (V -> I + (1/2)[phi]_x + (1/6)[phi]_x^2).
    All ops non-inplace and autograd-safe.
    """
    a = phi.norm(dim=-1, keepdim=True)                              # (B, 1)

    zeros = torch.zeros_like(phi[:, 0])
    skew_row0 = torch.stack([zeros,         -phi[:, 2],  phi[:, 1]], dim=-1)
    skew_row1 = torch.stack([ phi[:, 2],     zeros,     -phi[:, 0]], dim=-1)
    skew_row2 = torch.stack([-phi[:, 1],     phi[:, 0],  zeros    ], dim=-1)
    skew = torch.stack([skew_row0, skew_row1, skew_row2], dim=-2)   # (B, 3, 3)
    skew_sq = torch.matmul(skew, skew)                              # (B, 3, 3)

    a3 = a.unsqueeze(-1)                                            # (B, 1, 1)
    a_safe = a3.clamp_min(1e-7)
    coef_A_full = (1.0 - torch.cos(a3)) / (a_safe * a_safe)
    coef_B_full = (a3 - torch.sin(a3)) / (a_safe * a_safe * a_safe)
    small = a3 < 1e-4
    coef_A = torch.where(small, torch.full_like(a3, 0.5),       coef_A_full)
    coef_B = torch.where(small, torch.full_like(a3, 1.0 / 6.0), coef_B_full)

    eye = torch.eye(3, dtype=phi.dtype, device=phi.device).expand(skew.shape)
    return eye + coef_A * skew + coef_B * skew_sq                   # (B, 3, 3)


def _so3_exp(phi):
    """SO(3) ExpMap (Rodrigues). phi: (B, 3) -> R: (B, 3, 3). Autograd-safe;
    no in-place ops."""
    a = phi.norm(dim=-1, keepdim=True)                               # (B, 1)
    zeros = torch.zeros_like(phi[:, 0])
    skew_row0 = torch.stack([zeros,         -phi[:, 2],  phi[:, 1]], dim=-1)
    skew_row1 = torch.stack([ phi[:, 2],     zeros,     -phi[:, 0]], dim=-1)
    skew_row2 = torch.stack([-phi[:, 1],     phi[:, 0],  zeros    ], dim=-1)
    skew = torch.stack([skew_row0, skew_row1, skew_row2], dim=-2)    # (B, 3, 3)
    skew_sq = torch.matmul(skew, skew)
    a3 = a.unsqueeze(-1)                                             # (B, 1, 1)
    a_safe = a3.clamp_min(1e-7)
    coef_A_full = torch.sin(a3) / a_safe
    coef_B_full = (1.0 - torch.cos(a3)) / (a_safe * a_safe)
    small = a3 < 1e-4
    coef_A = torch.where(small, torch.full_like(a3, 1.0), coef_A_full)
    coef_B = torch.where(small, torch.full_like(a3, 0.5), coef_B_full)
    eye = torch.eye(3, dtype=phi.dtype, device=phi.device).expand(skew.shape)
    return eye + coef_A * skew + coef_B * skew_sq                    # (B, 3, 3)


def _se3_exp(x_hat):
    """SE(3) ExpMap. x_hat: (B, 6) [rho, phi] -> H: (B, 4, 4). Autograd-safe."""
    rho = x_hat[:, :3]
    phi = x_hat[:, 3:]
    R = _so3_exp(phi)                                                # (B, 3, 3)
    V = _so3_left_jacobian(phi)                                      # (B, 3, 3)
    t = torch.matmul(V, rho.unsqueeze(-1))                           # (B, 3, 1)
    top = torch.cat([R, t], dim=-1)                                  # (B, 3, 4)
    B = x_hat.shape[0]
    last_row = torch.tensor([0., 0., 0., 1.], dtype=x_hat.dtype, device=x_hat.device)
    bottom = last_row.reshape(1, 1, 4).expand(B, 1, 4)
    return torch.cat([top, bottom], dim=-2)                          # (B, 4, 4)


def _se3_log(H):
    """SE(3) LogMap. H: (B, 4, 4) -> x_hat: (B, 6) [rho, phi]. Autograd-safe;
    uses small-angle Taylor near phi=0 for the SO(3) inverse-Jacobian path."""
    R = H[..., :3, :3]
    t = H[..., :3, 3]
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_a = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    a = torch.acos(cos_a)                                            # (B,)
    sin_a = torch.sin(a)
    a_b = a.unsqueeze(-1).unsqueeze(-1)                              # (B, 1, 1)
    sin_a_b = sin_a.unsqueeze(-1).unsqueeze(-1)
    coef_full = a_b / (2.0 * sin_a_b + 1e-12)
    small = a_b < 1e-4
    coef = torch.where(small, torch.full_like(a_b, 0.5), coef_full)
    skew = (R - R.transpose(-1, -2)) * coef                          # (B, 3, 3)
    phi = torch.stack([skew[..., 2, 1],
                        skew[..., 0, 2],
                        skew[..., 1, 0]], dim=-1)                    # (B, 3)
    V = _so3_left_jacobian(phi)
    V_inv = torch.inverse(V)
    rho = torch.matmul(V_inv, t.unsqueeze(-1)).squeeze(-1)
    return torch.cat([rho, phi], dim=-1)


def _se3_adjoint_of_H(H):
    """Adjoint of an SE(3) element. H: (4, 4) -> Adj: (6, 6). Autograd-safe."""
    R = H[:3, :3]
    t = H[:3, 3]
    zero = torch.zeros((), dtype=t.dtype, device=t.device)
    t_skew = torch.stack([
        torch.stack([zero,  -t[2],  t[1]]),
        torch.stack([ t[2],  zero, -t[0]]),
        torch.stack([-t[1],  t[0],  zero])
    ], dim=0)                                                        # (3, 3)
    top = torch.cat([R, torch.matmul(t_skew, R)], dim=-1)            # (3, 6)
    bot = torch.cat([torch.zeros_like(R), R], dim=-1)                # (3, 6)
    return torch.cat([top, bot], dim=-2)                             # (6, 6)


class WorkspaceVCBFWrapper(nn.Module):
    """Predictive-V CBF in workspace, applied at the LieFlow latent dynamics.

    Drop-in replacement for ``msvf.dynamics``. The minus sign in
    ``ManifoldSVF.forward`` is preserved by returning ``-z_dot_safe``.
    """

    def __init__(self, base_dynamics, msvf, center_world, radius_world,
                 alpha_v=2.0, beta_softmin=50.0,
                 alpha_latent=1.0, eta=1e-2, n_tau=20,
                 cbf_method='linearized', cbf_dt=1.0/240.0,
                 cbf_newton_iters=3,
                 v_mode='latent_line',
                 device='cpu', print_stride=20):
        super().__init__()

        # base_dynamics: the original latent dynamics (e.g. ScaledLinearDynamics) to correct with the CBF; should be a callable module that takes z and returns z_dot.
        self.base = base_dynamics

        # msvf: the ManifoldSVF instance, used for the bijective_map and H_origin
        self.msvf = msvf            # ManifoldSVF; used for bijective_map and H_origin

        # CBF parameters from spec
        self.alpha_v = float(alpha_v)
        self.beta_softmin = float(beta_softmin)   # smooth-min sharpness; larger = closer to hard min
        self.alpha_latent = float(alpha_latent)   # latent decay rate; spec §5 z(tau) = z0*exp(-alpha*tau)

        self.eta = float(eta)                     # terminal-ball radius; spec §6 T_fin = (1/alpha)*log(||z||/eta)

        # CBF evaluation parameters
        self.n_tau = int(n_tau)
        self.radius_world = float(radius_world)
        self.print_stride = int(print_stride)   # 0 disables; otherwise print every N steps
        self._step = 0

        # CBF method selector:
        #   'linearized'     — continuous-time CBF: ∇V·ż + αV ≥ 0 (closed-form Manek-Kolter)
        #   'discrete_latent' — discrete-time CBF: V(z + ż·dt) ≥ (1-α·dt)V(z), latent-Euler chain
        #   'discrete_full'   — discrete-time CBF: V(F(z, ż, dt)) ≥ (1-α·dt)V(z), F = chain_step_fn
        # The discrete forms use Newton iterations on ż to find min-norm ż_safe satisfying
        # the constraint. 'discrete_full' falls back to latent-Euler chain when no
        # chain_step_fn is registered (i.e., behaves identically to 'discrete_latent').
        if cbf_method not in ('linearized', 'discrete_latent', 'discrete_full'):
            raise ValueError("cbf_method must be one of: 'linearized', 'discrete_latent', "
                             "'discrete_full'. Got: {}".format(cbf_method))
        self.cbf_method = cbf_method
        self.cbf_dt = float(cbf_dt)
        self.cbf_newton_iters = int(cbf_newton_iters)
        # Optional callable: chain_step_fn(z, z_dot, dt) -> z_next
        # Used by 'discrete_full' to predict the actual next-step latent state
        # through the full actuation chain (latent → twist → joint → FK → latent).
        # If None, falls back to latent Euler: z_next = z + z_dot·dt.
        self.chain_step_fn = None
        # Joint-side chain context (set by Controller via set_chain_context()).
        # Used by the built-in `_chain_step_full`.
        self._J_world = None
        self._J_world_pinv = None

        # Optional ground-truth EE position/rotation from upstream (set by the
        # Controller via `set_actual_ee_pos()` each step). Used for the printed
        # d_obs / pos_dev / ori_dev diagnostics so they match the yellow sphere.
        self._actual_ee_pos = None
        self._actual_ee_R = None
        # Last-call diagnostics (populated each forward call), exposed as
        # attributes so the test loop can log them to CSV without re-deriving.
        self.last_V = None
        self.last_corr_norm = None
        self.last_d_obs = None
        self.register_buffer(
            'center_world',
            torch.as_tensor(center_world, dtype=msvf.H_origin.dtype, device=device),
        )

        # V-model mode: 'latent_line' (closed-form Φ⁻¹(z·exp(-α·τ)) + ExpMap;
        # consistent with Way-1 deployment) or 'pose_rollout' (SE(3) left-
        # composition rollout; consistent with reference-latent deployment).
        if v_mode not in ('latent_line', 'pose_rollout'):
            raise ValueError("v_mode must be 'latent_line' or 'pose_rollout'. Got: {}".format(v_mode))
        self.v_mode = v_mode

        # Cached torch tensors for the pose-rollout V (computed at init since
        # H_origin is a fixed buffer).
        H_origin_t = msvf.H_origin.to(device)
        self.register_buffer('H_origin_inv_t', torch.inverse(H_origin_t))
        self.register_buffer('Adj_H_origin', _se3_adjoint_of_H(H_origin_t))

    def set_chain_step_fn(self, fn):
        """Register a callable chain_step_fn(z, z_dot, dt) -> z_next that predicts
        the actual next-step latent state through the full actuation chain.
        Used only when cbf_method='discrete_full'. Must be torch-differentiable
        w.r.t. z_dot if Newton iterations are to converge to the correct projection."""
        self.chain_step_fn = fn

    def set_chain_context(self, J_world_np, J_world_pinv_np):
        """Register the joint-side chain context for this control step.

        Called by the Controller before each policy call when using
        cbf_method='discrete_full' with the built-in `_chain_step_full`. The
        passed numpy arrays are converted to torch tensors and treated as
        constants within the chain step (we don't differentiate through joint
        kinematics for one-step prediction).

        Args:
            J_world_np: (6, 7) link Jacobian in world body frame.
            J_world_pinv_np: (7, 6) Moore-Penrose pseudoinverse of J_world.
        """
        dtype = self.center_world.dtype
        device = self.center_world.device
        self._J_world = torch.as_tensor(J_world_np, dtype=dtype, device=device)
        self._J_world_pinv = torch.as_tensor(J_world_pinv_np, dtype=dtype, device=device)
        # If discrete_full was selected and no custom chain_step_fn was registered,
        # fall back to the built-in SE(3) chain step that uses this context.
        if self.cbf_method == 'discrete_full' and self.chain_step_fn is None:
            self.chain_step_fn = self._chain_step_full

    def _chain_step_full(self, z, z_dot, dt):
        """Built-in chain function: latent → body twist → joint pinv → tanh
        saturation → joint integration → FK → latent. All ops in torch,
        differentiable w.r.t. z_dot. Requires set_chain_context() to have been
        called this step. Falls back to latent Euler if context is missing.
        """
        if not hasattr(self, '_J_world') or self._J_world is None \
                or not hasattr(self, '_J_world_pinv') or self._J_world_pinv is None:
            return z + z_dot * dt   # fallback

        msvf = self.msvf
        z_b = z.unsqueeze(0) if z.dim() == 1 else z

        # === Recover x_hat at current pose (Φ⁻¹). No grad through it; this is a constant
        # of the step. ===
        with torch.no_grad():
            x_hat = msvf.bijective_map.inverse(z_b)                     # (B, 6)

        # === Compute J_pf = ∂z/∂x_hat at current x_hat (constant for this step). ===
        # `pushforward` internally does autograd to build J, so we must be in an
        # enable_grad context here. We then `.detach()` J_pf because it's only
        # used as a constant matrix in the chain step (we don't differentiate
        # through J_pf w.r.t. ż).
        with torch.enable_grad():
            x_hat_g = x_hat.detach().clone().requires_grad_(True)
            _, J_pf = msvf.bijective_map.pushforward(x_hat_g)
        J_pf = J_pf.detach()
        if J_pf.dim() == 2:
            J_pf = J_pf.unsqueeze(0)
        J_pf_inv = torch.linalg.inv(J_pf)                                # (B, 6, 6)

        # === Build SE(3) Adjoint of H_origin (and inverse). ===
        # Spatial-twist convention: Adj(H) = [[R, [t]_x R], [0, R]] for H = [[R, t], [0, 1]].
        H_origin = msvf.H_origin
        R_o = H_origin[:3, :3].to(z.dtype)
        t_o = H_origin[:3, 3].to(z.dtype)
        # Skew matrix [t]_x.
        zeros = torch.zeros((), dtype=z.dtype, device=z.device)
        skew_t = torch.stack([
            torch.stack([zeros,    -t_o[2],  t_o[1]]),
            torch.stack([t_o[2],   zeros,   -t_o[0]]),
            torch.stack([-t_o[1],  t_o[0],  zeros]),
        ])                                                                # (3, 3)
        zero33 = torch.zeros(3, 3, dtype=z.dtype, device=z.device)
        Adj_top = torch.cat([R_o, skew_t @ R_o], dim=1)                   # (3, 6)
        Adj_bot = torch.cat([zero33, R_o], dim=1)                         # (3, 6)
        Adj = torch.cat([Adj_top, Adj_bot], dim=0)                        # (6, 6)
        Adj_inv = torch.linalg.inv(Adj)                                   # (6, 6)

        # === Step 1: ż_safe → dx_local  (J_pf inverse) ===
        z_dot_b = z_dot.unsqueeze(0) if z_dot.dim() == 1 else z_dot
        dx_local = torch.einsum('bqx,bx->bq', J_pf_inv, z_dot_b)          # (B, 6)

        # === Step 2: dx_local → body twist  (Adjoint, Pullback) ===
        body_twist = torch.einsum('qx,bx->bq', Adj, dx_local)             # (B, 6)

        # === Step 3: body twist → joint dq → tanh-saturate ===
        # Match controller.step(): dq -> dq/||dq|| · tanh(||dq||/2) · 2.
        dq_unsat = torch.einsum('jq,bq->bj', self._J_world_pinv, body_twist)  # (B, 7)
        norm_dq = dq_unsat.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        dq_sat = dq_unsat / norm_dq * torch.tanh(norm_dq / 2.0) * 2.0     # (B, 7)

        # === Step 4: dq_sat → realized body twist  (J_world) ===
        body_twist_real = torch.einsum('qj,bj->bq', self._J_world, dq_sat)  # (B, 6)

        # === Step 5: realized body twist → realized dx_local  (Adjoint inverse) ===
        dx_local_real = torch.einsum('qx,bx->bq', Adj_inv, body_twist_real)  # (B, 6)

        # === Step 6: x_hat_new ≈ x_hat + dx_local_real · dt  (first-order) ===
        x_hat_new = x_hat + dx_local_real * dt                            # (B, 6)

        # === Step 7: x_hat_new → z_new  (Φ forward; differentiable in z_dot) ===
        z_new = msvf.bijective_map(x_hat_new)                             # (B, 6)

        if z.dim() == 1:
            z_new = z_new.squeeze(0)
        return z_new

    def set_actual_ee_pos(self, pos, R=None):
        """Set the actual EE position (and optionally orientation) for the current step.
        When provided, the predictive trajectory is rigidly shifted so its τ=0"""

        if pos is None:
            self._actual_ee_pos = None
            self._actual_ee_R = None
            return
        self._actual_ee_pos = torch.as_tensor(
            pos, dtype=self.center_world.dtype, device=self.center_world.device,
        )
        if R is not None:
            self._actual_ee_R = torch.as_tensor(
                R, dtype=self.center_world.dtype, device=self.center_world.device,
            )
        else:
            self._actual_ee_R = None

    def _workspace_positions(self, z):
        """Return (N, 3) world positions along the predicted future trajectory.

        Branches on self.v_mode:
          'latent_line'  -- closed-form Φ⁻¹(z·exp(-α·τ)) + H_origin·ExpMap
                            (matches Way-1 deployment geometry).
          'pose_rollout' -- SE(3) left-composition rollout under the reference-
                            latent dynamics dz=-α·z (matches reference_latent
                            deployment geometry).
        """
        if self.v_mode == 'pose_rollout':
            return self._workspace_positions_pose_rollout(z)
        # --- 'latent_line' (default): closed-form decay sampling --- #
        if z.dim() == 1:
            z0 = z.unsqueeze(0)                                     # (1, 6)
        else:
            z0 = z[0:1]                                             # (1, 6)
        # T_fin from spec §6; clamp ||z0|| safely above eta so log is finite.
        z0_norm = z0.norm(dim=-1, keepdim=True).clamp_min(self.eta * 1.01)  # (1, 1)
        T_fin = (1.0 / self.alpha_latent) * torch.log(z0_norm / self.eta)   # (1, 1)
        # Uniform tau grid on [0, T_fin].
        ts_unit = torch.linspace(0.0, 1.0, self.n_tau, dtype=z.dtype, device=z.device)
        taus = T_fin * ts_unit.unsqueeze(0)                          # (1, n_tau)
        decay = torch.exp(-self.alpha_latent * taus)                 # (1, n_tau)
        z_seq = (z0.unsqueeze(1) * decay.unsqueeze(-1)).squeeze(0)   # (n_tau, 6)

        x_hat = self.msvf.bijective_map.inverse(z_seq)              # (n_tau, 6)

        rho = x_hat[:, :3]                                          # (n_tau, 3)
        phi = x_hat[:, 3:]                                          # (n_tau, 3)

        V_jac = _so3_left_jacobian(phi)                             # (n_tau, 3, 3)
        t_local = torch.matmul(V_jac, rho.unsqueeze(-1)).squeeze(-1)  # (n_tau, 3)

        R_origin = self.msvf.H_origin[:3, :3].to(x_hat.dtype)       # (3, 3)
        t_origin = self.msvf.H_origin[:3,  3].to(x_hat.dtype)       # (3,)
        positions = torch.matmul(t_local, R_origin.transpose(-1, -2)) + t_origin
        return positions                                            # (n_tau, 3)

    def _workspace_positions_pose_rollout(self, z):
        """SE(3) left-composition rollout V. Traces the actual reference-latent
        deployment trajectory in pose space (matches Controller's
        integration_mode='reference_latent'):
            x_hat_0 = Φ⁻¹(z)
            H_0     = H_origin · ExpMap(x_hat_0)
            for k = 0..n_tau-1:
                x_hat   = LogMap(H_origin⁻¹ · H)
                z_k, J  = pushforward(x_hat)
                dz      = -alpha · z_k
                dx_hat  = J⁻¹ · dz
                twist   = Adj_{H_origin} · dx_hat
                H       = exp(twist · dt_pred) · H
        Time horizon T_fin matches the latent-line model so V's lookahead is
        consistent across modes; dt_pred = T_fin / n_tau (coarse but covers
        the full predictive window).
        Cost: 1× Φ⁻¹ + n_tau × pushforward(J via autograd) + n_tau × SE(3) ops.
        """
        if z.dim() == 1:
            z0_in = z.unsqueeze(0)
        else:
            z0_in = z[0:1]
        # `pushforward` requires its input to be in an autograd graph (it calls
        # torch.autograd.grad internally to build J). Force enable_grad and
        # ensure z0 is a leaf-with-grad so the rollout's pushforward calls
        # succeed even when the caller passed a detached z.
        with torch.enable_grad():
            if not z0_in.requires_grad:
                z0 = z0_in.detach().clone().requires_grad_(True)
            else:
                z0 = z0_in
            # Step size: match the deployment's control-loop dt so each V
            # rollout step has the same BCH drift as one actual control tick.
            # Total lookahead = n_tau · cbf_dt (e.g. 32 · 4ms = 128 ms). This
            # is a short-horizon predictive V, but every sample is faithful
            # to where the policy will actually be. Larger dt (e.g. T_fin/n_tau)
            # introduces O(dt²·||twist||) BCH errors per step that compound
            # to position drift of tens of cm — visually obvious and breaks
            # the consistency check.
            dt_pred = torch.as_tensor(self.cbf_dt, dtype=z0.dtype, device=z0.device)

            # H_0 = H_origin · ExpMap(Φ⁻¹(z))
            x_hat_0 = self.msvf.bijective_map.inverse(z0)                # (1, 6)
            H_origin_t = self.msvf.H_origin.to(z.dtype).unsqueeze(0)     # (1, 4, 4)
            H = torch.matmul(H_origin_t, _se3_exp(x_hat_0))              # (1, 4, 4)

            H_origin_inv = self.H_origin_inv_t.to(z.dtype).unsqueeze(0)  # (1, 4, 4)
            Adj = self.Adj_H_origin.to(z.dtype)                          # (6, 6)

            positions = [H[:, :3, 3]]                                    # list of (1, 3)
            for k in range(self.n_tau):
                Htl = torch.matmul(H_origin_inv, H)                      # (1, 4, 4)
                x_hat = _se3_log(Htl)                                    # (1, 6)
                z_k, J_k = self.msvf.bijective_map.pushforward(x_hat)    # (1,6), (1,6,6)
                dz = -self.alpha_latent * z_k                            # (1, 6)
                J_inv = torch.inverse(J_k)
                dx_hat = torch.einsum('bqx,bx->bq', J_inv, dz)           # (1, 6)
                twist = torch.einsum('qx,bx->bq', Adj, dx_hat)           # (1, 6) spatial
                delta = _se3_exp(twist * dt_pred)                        # (1, 4, 4)
                H = torch.matmul(delta, H)
                positions.append(H[:, :3, 3])

            return torch.cat(positions, dim=0)                           # (n_tau+1, 3)

    def reachability_V(self, z):
        positions = self._workspace_positions(z)                    # (n_tau, 3)
        # Note: previously we anchored τ=0 to ground-truth EE position to
        # compensate for reverse-Euler Φ⁻¹ approximation error. With the
        # fixed-point inverse (DynamicNet.inverse, fp_iters=15) the round-trip
        # is now accurate to ~mm, so the offset injection is unnecessary.
        diff = positions - self.center_world
        dists = diff.norm(dim=-1)                                   # (n_tau,)
        d_traj = dists - self.radius_world                          # (n_tau,) signed surface distance
        # Smooth-min via log-sum-exp (spec §7). NO bias correction: V_smooth is
        # a strict lower bound on min(d_traj), which is the safe direction —
        # V never claims more clearance than actually exists. The earlier
        # +log(K)/beta correction over-shoots when one sample dominates the
        # min (typical near an obstacle), making V *positive* even when the
        # current EE is inside the obstacle. To keep the unbiased gap small,
        # use a high beta (≥ 500): with K=64, beta=500, the worst-case
        # conservatism is log(64)/500 ≈ 8 mm — well below the obstacle radius.
        V = -(1.0 / self.beta_softmin) * torch.logsumexp(
            -self.beta_softmin * d_traj, dim=0
        )
        return V.reshape(1, 1)                                      # (1, 1)

    def _correction_linearized(self, z, z_dot_nom, V_now):
        """Continuous-time linearized CBF (closed-form Manek-Kolter).
        Constraint: ∇V(z)·ż + α·V(z) ≥ 0.
        """
        with torch.enable_grad():
            z_g = z.detach().clone().requires_grad_(True)
            V_g = self.reachability_V(z_g)
            grad_V, = torch.autograd.grad(V_g.sum(), z_g, create_graph=False)
        viol = -((grad_V * z_dot_nom).sum(-1, keepdim=True) + self.alpha_v * V_now)
        viol = torch.clamp(viol, min=0.0)
        # Regulariser on ||grad_V||^2 prevents projection blowup when grad_V is
        # near zero (V flat in z, e.g. far from obstacle).
        denom = (grad_V * grad_V).sum(-1, keepdim=True) + 1e-3
        return grad_V * (viol / denom)                              # (1, 6)

    def _correction_discrete(self, z, z_dot_nom, V_now, use_chain):
        """Discrete-time CBF: V(F(z, ż_nom + u, dt)) ≥ (1 - α·dt)·V(z).

        Newton iterations on u: at each step, evaluate g(u) = V(z_pred(u)) - decay
        and ∇_u g via autograd, project u onto the linearised feasibility boundary.

        If use_chain=False (Method 1) or no chain_step_fn registered, F is the
        latent-Euler step z_pred = z + (ż_nom + u)·dt. Otherwise chain_step_fn
        is invoked for F.
        """
        decay = (1.0 - self.alpha_v * self.cbf_dt) * V_now           # (1, 1)
        u = torch.zeros_like(z_dot_nom)
        for _ in range(self.cbf_newton_iters):
            # Predict z_pred(u) and compute V_pred + ∇_u V_pred via autograd.
            with torch.enable_grad():
                u_g = u.detach().clone().requires_grad_(True)
                if use_chain and self.chain_step_fn is not None:
                    z_pred = self.chain_step_fn(z, z_dot_nom + u_g, self.cbf_dt)
                else:
                    z_pred = z + (z_dot_nom + u_g) * self.cbf_dt
                V_pred = self.reachability_V(z_pred)
                grad_u_V, = torch.autograd.grad(V_pred.sum(), u_g, create_graph=False)
            g = V_pred.detach() - decay                              # (1, 1)
            if float(g.item()) >= -1e-6:
                break  # constraint satisfied (or near-tight)
            # Linearise constraint: g(u_old) + ∇_u g·(u_new - u_old) = 0
            # → u_new = c·n / ||n||²   where  c = ∇_u g·u_old - g(u_old),  n = ∇_u g
            n = grad_u_V                                             # (1, 6)
            c = (n * u).sum(-1, keepdim=True) - g                    # (1, 1)
            denom = (n * n).sum(-1, keepdim=True) + 1e-9
            u = c * n / denom
        return u                                                     # (1, 6)

    def forward(self, z):
        # Nominal latent velocity. Branch on v_mode so the CBF is consistent
        # with the deployment's integration scheme:
        #   'latent_line'  -- base radial-unit dynamics (-sc(z)·ẑ)
        #   'pose_rollout' -- closed-form radial-linear dynamics (-α·z)
        if self.v_mode == 'pose_rollout':
            raw = self.alpha_latent * z
        else:
            raw = self.base(z)
        z_dot = -raw                                                # actual latent velocity (unsafe)

        V = self.reachability_V(z).detach()                         # (1, 1)

        if self.cbf_method == 'linearized':
            correction = self._correction_linearized(z, z_dot, V)
        elif self.cbf_method == 'discrete_latent':
            correction = self._correction_discrete(z, z_dot, V, use_chain=False)
        elif self.cbf_method == 'discrete_full':
            correction = self._correction_discrete(z, z_dot, V, use_chain=True)
        else:
            # Defensive — __init__ already validates, but in case method is mutated.
            raise ValueError("Unknown cbf_method: {}".format(self.cbf_method))

        z_dot_safe = z_dot + correction

        self._step += 1
        # Cache diagnostics for upstream logging (regardless of print_stride).
        # Use the ground-truth EE position (pushed by the Controller) when
        # available, so the printed d_obs matches what the yellow sphere shows.
        # Falls back to the wrapper's reverse-Euler estimate only if no
        # ground-truth pose has been set yet.
        with torch.no_grad():
            if self._actual_ee_pos is not None:
                curr_p = self._actual_ee_pos
            else:
                curr_p = self._workspace_positions(z)[0]            # (3,) at tau=0
            self.last_d_obs = float((curr_p - self.center_world).norm() - self.radius_world)
        self.last_V = float(V.item())
        self.last_corr_norm = float(correction.detach().norm())

        if self.print_stride and (self._step % self.print_stride == 0):
            # Goal-frame deviations (using msvf.H_origin as the goal pose).
            with torch.no_grad():
                t_origin = self.msvf.H_origin[:3, 3].to(self.center_world.dtype)
                R_origin = self.msvf.H_origin[:3, :3].to(self.center_world.dtype)
                # Prefer the ground-truth EE pose pushed by a PyBullet Controller.
                # When absent (e.g. pure trajectory-rollout eval), recover the
                # current pose from the latent state z: x_hat = Phi^{-1}(z),
                # H = H_origin . ExpMap(x_hat). Avoids the nan placeholders.
                cur_p, cur_R = self._actual_ee_pos, self._actual_ee_R
                if cur_p is None or cur_R is None:
                    x_hat_cur = self.msvf.bijective_map.inverse(z[:1])      # (1,6)
                    H_cur = self.msvf.H_origin.to(x_hat_cur.dtype) @ _se3_exp(x_hat_cur)[0]
                    if cur_p is None:
                        cur_p = H_cur[:3, 3].to(self.center_world.dtype)
                    if cur_R is None:
                        cur_R = H_cur[:3, :3].to(self.center_world.dtype)
                pos_dev = float((cur_p - t_origin).norm())
                R_rel = R_origin.transpose(-1, -2) @ cur_R
                cos_t = torch.clamp((torch.diagonal(R_rel).sum() - 1.0) * 0.5, -1.0, 1.0)
                ori_dev_deg = float(torch.acos(cos_t)) * 180.0 / 3.14159265358979
            print('[CBF] step={:5d}  d_obs={:+.4f} m  V={:+.4f}  |corr|={:.4f}  '
                  'pos_dev={:.4f} m  ori_dev={:6.2f} deg'.format(
                      self._step, self.last_d_obs, self.last_V, self.last_corr_norm,
                      pos_dev, ori_dev_deg,
                  ))

        return -z_dot_safe
