"""
Stage 2 with Differentiable QP: Learn CBF-CLF Class K Parameters

Following Xiao et al. Section 4.3 and spiral/train_with_CBFs.py:
  1. Freeze trained f_theta and V_phi from Stage 1
  2. Learn class K function parameters (alpha_cbf per obstacle, c_V)
     via differentiable QP (qpth) so that parameter modifications are minimal
  3. Run inference (rollout) with the learned parameters

Usage:
  python stage2_train.py --shape Angle
  python stage2_train.py --shape Angle --no-obstacles  # pure CLF test
  python stage2_train.py --shape Angle --num-var 4 --n-iters 500
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import argparse
import copy

from qpth.qp import QPFunction, QPSolvers
from cvxopt import solvers, matrix

from model import NeuralODE, ICNN, PICNN, PosDefICNN, WarpedICNN
from data_loader.data import load_lasa_raw, load_lasa_numpy


# CBF safety buffer (in normalized h-units, h = ||x − c||² − r²).
# Enforces grad_h·ẋ + α·(h − ε) ≥ 0 so trajectories keep a margin from h = 0
# under Euler discretization. Set to 0 for the unbuffered original behaviour.
CBF_BUFFER = 0.05


# ---------------------------------------------------------------------------
# Helpers (shared with eval.py)
# ---------------------------------------------------------------------------

def get_normalization_params(shape_name, data_dir=None):
    demos_pos, _, _, _ = load_lasa_raw(shape_name, data_dir)
    positions = np.vstack(demos_pos)
    mean = positions.mean(axis=0)
    std = positions.std(axis=0) + 1e-8
    return mean, std


def load_trained_models(shape_name, checkpoint_dir, device='cpu',
                        hidden_dim=128, lyap_type='warped',
                        ckpt_prefix=None, alpha=0.01):
    """Load Stage 1 models (supports projection-mode saved state_dict).

    In projection mode, V_phi is a sub-module of f_theta, so its parameters
    are saved inside `{prefix}_ode.pt` under keys `V_phi.*`. We enable
    projection before loading so those keys are correctly placed, then
    disable it so Stage 2 sees raw f_hat from f_theta(None, x).
    """
    f_theta = NeuralODE(hidden_dim=hidden_dim).to(device)
    V_classes = {'icnn': ICNN, 'posdef': PosDefICNN,
                 'picnn': PICNN, 'warped': WarpedICNN}
    V_phi = V_classes[lyap_type](
        input_dim=2, hidden_dims=[hidden_dim, hidden_dim]).to(device)

    # Auto-detect checkpoint prefix if not provided
    if ckpt_prefix is None:
        import glob
        pattern = f'{checkpoint_dir}/{shape_name}_{lyap_type}_h{hidden_dim}_*_ode.pt'
        matches = sorted(glob.glob(pattern))
        if matches:
            ckpt_prefix = Path(matches[-1]).stem.replace('_ode', '')
            print(f"  Auto-detected checkpoint: {ckpt_prefix}")
        else:
            raise FileNotFoundError(
                f"No checkpoint found matching {pattern}")

    # Enable projection first so V_phi.* keys map correctly
    dummy_goal = torch.zeros(2, device=device)
    f_theta.enable_projection(V_phi, dummy_goal, alpha=alpha)
    f_theta.load_state_dict(torch.load(
        f'{checkpoint_dir}/{ckpt_prefix}_ode.pt', map_location=device))

    # Also load V_phi explicitly (redundant but robust)
    V_phi.load_state_dict(torch.load(
        f'{checkpoint_dir}/{ckpt_prefix}_lyapunov.pt', map_location=device))

    # Stage 2 QP uses raw f_hat, not projected — disable projection for forward
    f_theta.disable_projection()

    f_theta.eval()
    V_phi.eval()
    return f_theta, V_phi, ckpt_prefix


def place_obstacles(shape_name, data_dir=None,
                    fracs=(1/3, 2/3), radius_frac=0.08, centers_raw=None):
    """Place obstacles that are TRUE circles in raw space.

    The CBF / plot use must agree on what "obstacle" means. Storing a scalar
    radius in normalized space gives a normalized-circle that maps to a raw
    *ellipse* (because std is per-axis), but the plot draws a raw circle —
    the two disagree and trajectories can clip the drawn circle visually
    even when h ≥ 0. We instead store a per-axis normalized radius
    `radius_raw / std` so that `(diff/radius)² ≤ 1` in normalized space is
    equivalent to `‖x_raw − c_raw‖² ≤ radius_raw²` in raw space. CBF h
    becomes a weighted norm: h = Σ_i (diff_i / r_i)² − 1.

    Args:
        fracs:        positions along demos_pos[0] (used when centers_raw is None)
        centers_raw:  optional list of (x, y) in raw space; overrides fracs
    """
    demos_pos, _, _, _ = load_lasa_raw(shape_name, data_dir)
    mean, std = get_normalization_params(shape_name, data_dir)
    ref_traj = demos_pos[0]
    all_pos = np.vstack(demos_pos)
    bbox_diag = np.linalg.norm(all_pos.max(axis=0) - all_pos.min(axis=0))
    radius_raw = radius_frac * bbox_diag

    if centers_raw is not None:
        raw_pts = [np.asarray(c, dtype=np.float64) for c in centers_raw]
    else:
        raw_pts = []
        for frac in fracs:
            idx = min(int(len(ref_traj) * frac), len(ref_traj) - 1)
            raw_pts.append(np.asarray(ref_traj[idx], dtype=np.float64))

    obstacles = []
    for center_raw in raw_pts:
        center_norm = (center_raw - mean) / std
        radius_norm = radius_raw / std            # (2,) per-axis
        obstacles.append({'center': center_norm, 'radius': radius_norm,
                          'center_raw': center_raw, 'radius_raw': radius_raw})
    return obstacles


def extract_penultimate(model, x):
    layers = list(model.net.children())
    z = x
    for layer in layers[:-1]:
        z = layer(z)
    return z


# ---------------------------------------------------------------------------
# Stage 2a: Train class K parameters via differentiable QP
# ---------------------------------------------------------------------------

def train_class_k_params(f_theta, V_phi, positions, goal, obstacles,
                         num_var=1, n_iters=300, lr=0.01,
                         batch_size=256, w_slack=100.0,
                         stage1_alpha=0.01, device='cpu'):
    """
    Train CBF/CLF class K parameters using qpth differentiable QP.

    Following the paper's two-stage approach:
      - ODE weights are frozen
      - Class K params (alpha_cbf, c_V) are learned to minimize
        parameter modification while satisfying CBF+CLF constraints.

    Args:
        f_theta:    frozen Neural ODE
        V_phi:      frozen ICNN Lyapunov
        positions:  (N, 2) training positions (normalized)
        goal:       (2,) goal (normalized)
        obstacles:  list of obstacle dicts
        num_var:    number of last-layer columns to modify in QP
        n_iters:    training iterations
        lr:         learning rate for class K params
        batch_size: QP batch size
        w_slack:    CLF slack penalty weight
        device:     torch device

    Returns:
        learned_alpha_cbf: (n_obs,) array
        learned_c_V:       float
    """
    for p in f_theta.parameters():
        p.requires_grad = False
    for p in V_phi.parameters():
        p.requires_grad = False

    # Last layer info
    last_layer = list(f_theta.net.children())[-1]
    W_full = last_layer.weight.detach()   # (2, hidden_dim)
    b_full = last_layer.bias.detach()     # (2,)
    hidden_dim = W_full.shape[1]
    num_var = min(num_var, hidden_dim)

    n_obs = len(obstacles)
    goal_t = torch.tensor(goal, dtype=torch.float32, device=device)

    if not isinstance(positions, torch.Tensor):
        positions = torch.tensor(positions, dtype=torch.float32, device=device)

    # Obstacle tensors. radius is now per-axis (2,) so that the obstacle is a
    # true circle in raw space. h(x) = Σ_i (diff_i / r_i)² − 1.
    obs_centers = [torch.tensor(o['center'], dtype=torch.float32, device=device)
                   for o in obstacles]
    obs_radii = [torch.tensor(o['radius'], dtype=torch.float32, device=device)
                 for o in obstacles]

    # Filter out demo points that lie inside (or within the CBF buffer of) any
    # obstacle. On those points the CBF and CLF constraints are mutually
    # infeasible (CBF demands outward velocity, which the warped V often reads
    # as "V increasing" → δ blows up to absorb the CLF residual). Training on
    # them produces million-scale loss spikes that bias α downward.
    if n_obs > 0:
        mask = torch.ones(len(positions), dtype=torch.bool, device=device)
        for c, r in zip(obs_centers, obs_radii):
            h_demo = (((positions - c) / r) ** 2).sum(dim=1) - 1.0
            mask &= h_demo > CBF_BUFFER
        n_kept = int(mask.sum())
        print(f"  Filtered demo points: {n_kept}/{len(positions)} kept "
              f"(removed {len(positions) - n_kept} inside obstacles + buffer)")
        if n_kept < 32:
            print(f"  WARNING: very few safe points ({n_kept}), QP training "
                  f"may be ill-conditioned")
        positions = positions[mask]

    # Learnable class K parameters (raw -> softplus for positivity)
    # Following paper: alpha = scale * sigmoid(raw) + offset
    raw_alpha = nn.Parameter(torch.zeros(max(n_obs, 1), device=device))
    raw_c_V = nn.Parameter(torch.zeros(1, device=device))
    optimizer = torch.optim.Adam([raw_alpha, raw_c_V], lr=lr)

    # Column indices to modify
    chosen = list(range(num_var))

    # Reference weights for chosen columns
    W_chosen_ref = W_full[:, chosen]       # (2, num_var)
    w_ref = W_chosen_ref.T.reshape(-1)     # (2*num_var,)

    # Fixed part of last layer (non-chosen columns + bias)
    W_rest = W_full.clone()
    W_rest[:, chosen] = 0

    nz = 2 * num_var + 1  # decision variables: w_flat + delta
    n_ineq = n_obs + 2    # CBF per obstacle + CLF + delta>=0

    print(f"\n  Training class K params: num_var={num_var}, nz={nz}, "
          f"n_ineq={n_ineq}, batch={batch_size}")

    for itr in range(n_iters):
        optimizer.zero_grad()

        # Current class K values
        alpha_cbf = 40.0 * torch.sigmoid(raw_alpha) + 1.0   # range [1, 41]
        # CLF c_V capped at 5·α (Stage 1's natural decay rate). Larger caps
        # let CLF override the demo's bend (V allowed to rise transiently)
        # and produce shortcut trajectories.
        c_V_val = 5.0 * stage1_alpha * torch.sigmoid(raw_c_V)  # range (0, 5α)

        # Sample batch
        idx = torch.randint(0, len(positions), (batch_size,))
        x_batch = positions[idx]  # (B, 2)
        B = x_batch.shape[0]

        # Penultimate representation
        with torch.no_grad():
            z = extract_penultimate(f_theta, x_batch)  # (B, hidden_dim)

        z_chosen = z[:, chosen]                         # (B, num_var)
        rest = z @ W_rest.T + b_full                    # (B, 2)

        # --- Build Q and p ---
        Q_diag = torch.ones(nz, device=device)
        Q_diag[-1] = w_slack
        Q = (2.0 * torch.diag(Q_diag)).unsqueeze(0).expand(B, nz, nz).contiguous()

        x_ref = torch.zeros(nz, device=device)
        x_ref[:2*num_var] = w_ref
        p = (-2.0 * Q_diag * x_ref).unsqueeze(0).expand(B, nz).contiguous()

        # --- Build G and h ---
        G_list, h_list = [], []

        # CBF constraints: grad_h @ x_dot + alpha * h >= 0
        # h(x) = Σ_i (diff_i / r_i)² − 1   (anisotropic, see place_obstacles)
        for oi in range(n_obs):
            diff = x_batch - obs_centers[oi]                     # (B, 2)
            r = obs_radii[oi]                                     # (2,)
            h_val = ((diff / r) ** 2).sum(dim=1) - 1.0            # (B,)
            grad_h = 2.0 * diff / (r ** 2)                        # (B, 2)

            # Coefficient vector for linear-in-w part of grad_h @ x_dot
            coeff = torch.zeros(B, 2 * num_var, device=device)
            for i in range(num_var):
                coeff[:, 2*i]     = grad_h[:, 0] * z_chosen[:, i]
                coeff[:, 2*i + 1] = grad_h[:, 1] * z_chosen[:, i]

            G_row = torch.zeros(B, 1, nz, device=device)
            G_row[:, 0, :2*num_var] = -coeff           # negate for >= to <=
            # Safety buffer ε: enforce grad_h·ẋ + α·(h − ε) ≥ 0 so that
            # h stays bounded away from 0 under Euler discretization.
            h_row = alpha_cbf[oi] * (h_val - CBF_BUFFER) + (grad_h * rest).sum(dim=1)

            G_list.append(G_row)
            h_list.append(h_row.unsqueeze(1))

        # CLF constraint: grad_V @ x_dot + c_V * V <= delta
        x_grad = x_batch.detach().clone().requires_grad_(True)
        V = V_phi(x_grad, goal_t.unsqueeze(0).expand(B, -1))
        grad_V = torch.autograd.grad(V.sum(), x_grad)[0].detach()  # (B, 2)
        V_det = V.detach().squeeze(-1)                               # (B,)

        coeff_V = torch.zeros(B, 2 * num_var, device=device)
        for i in range(num_var):
            coeff_V[:, 2*i]     = grad_V[:, 0] * z_chosen[:, i]
            coeff_V[:, 2*i + 1] = grad_V[:, 1] * z_chosen[:, i]

        G_clf = torch.zeros(B, 1, nz, device=device)
        G_clf[:, 0, :2*num_var] = coeff_V
        G_clf[:, 0, -1] = -1.0                         # -delta
        h_clf = -(grad_V * rest).sum(dim=1) - c_V_val.squeeze() * V_det

        G_list.append(G_clf)
        h_list.append(h_clf.unsqueeze(1))

        # delta >= 0  =>  -delta <= 0
        G_delta = torch.zeros(B, 1, nz, device=device)
        G_delta[:, 0, -1] = -1.0
        h_delta = torch.zeros(B, 1, device=device)

        G_list.append(G_delta)
        h_list.append(h_delta)

        G = torch.cat(G_list, dim=1).contiguous()  # (B, n_ineq, nz)
        h = torch.cat(h_list, dim=1).contiguous()  # (B, n_ineq)

        # Empty equality constraints
        e = torch.empty(0, device=device)

        # --- Solve QP differentiably ---
        try:
            sol = QPFunction(verbose=-1, solver=QPSolvers.PDIPM_BATCHED)(
                Q, p, G, h, e, e)  # (B, nz)
        except Exception as ex:
            print(f"  Iter {itr}: QP failed ({ex}), skipping")
            continue

        # Loss follows paper eq (18): ||u||^2 + w_slack * ||delta||^2
        # This jointly trains CBF alpha (via weight modification term)
        # AND CLF c_V (via slack penalty term).
        # When delta is small, CLF is satisfied without relaxation →
        # learned c_V is a good fit for the actual dynamics.
        w_sol = sol[:, :2*num_var]
        delta_sol = sol[:, -1:]
        loss_w = torch.mean((w_sol - w_ref.unsqueeze(0)) ** 2)
        loss_delta = torch.mean(delta_sol ** 2)
        loss = loss_w + w_slack * loss_delta

        loss.backward()
        optimizer.step()

        if itr % 50 == 0:
            a = (40.0 * torch.sigmoid(raw_alpha) + 1.0).detach().cpu().numpy()
            c = (5.0 * stage1_alpha * torch.sigmoid(raw_c_V)).detach().cpu().item()
            print(f"  Iter {itr:4d}: loss={loss.item():.6f} "
                  f"(w={loss_w.item():.4f}, δ={loss_delta.item():.4f}), "
                  f"alpha_cbf={np.round(a, 3)}, c_V={c:.4f}")

    # Final values
    final_alpha = (40.0 * torch.sigmoid(raw_alpha) + 1.0).detach().cpu().numpy()
    final_c_V = (5.0 * stage1_alpha * torch.sigmoid(raw_c_V)).detach().cpu().item()
    print(f"\n  Learned: alpha_cbf={np.round(final_alpha, 4)}, c_V={final_c_V:.4f}")
    return final_alpha, final_c_V


# ---------------------------------------------------------------------------
# Stage 2b: Inference with cvxpy-style QP using learned parameters
# ---------------------------------------------------------------------------

def solve_qp_cvx(z_np, W_orig, b_orig, x_np, obstacles,
                 grad_V_np=None, V_val=None,
                 alpha_cbf_list=None, c_V=1.0, w_slack=100.0,
                 use_cbf=True, use_clf=True):
    """Solve CBF-CLF QP using cvxpy (same as eval.py but per-obstacle alpha)."""
    import cvxpy as cp

    hidden_dim = z_np.shape[0]
    W = cp.Variable((2, hidden_dim))
    b = cp.Variable(2)
    delta = cp.Variable()

    objective = cp.Minimize(
        cp.sum_squares(W - W_orig)
        + cp.sum_squares(b - b_orig)
        + w_slack * cp.square(delta))

    constraints = [delta >= 0]

    if use_cbf:
        for i, obs in enumerate(obstacles):
            c = obs['center']
            r = np.asarray(obs['radius'])           # (2,) per-axis
            diff = x_np - c
            h_val = float(np.sum((diff / r) ** 2) - 1.0)
            grad_h = 2.0 * diff / (r ** 2)
            alpha = alpha_cbf_list[i] if alpha_cbf_list is not None else 1.0
            constraints.append(
                grad_h @ (W @ z_np + b) + alpha * (h_val - CBF_BUFFER) >= 0)

    if use_clf and grad_V_np is not None:
        constraints.append(
            grad_V_np @ (W @ z_np + b) + c_V * V_val <= delta)

    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)
    except cp.SolverError:
        prob.solve(solver=cp.SCS, verbose=False)

    if prob.status in ('optimal', 'optimal_inaccurate'):
        return W.value, b.value, float(delta.value), True
    return W_orig.copy(), b_orig.copy(), 0.0, False


def rollout(f_theta, V_phi, x0, goal, obstacles,
            alpha_cbf_list, c_V, dt=0.01, n_steps=500,
            w_slack=100.0, use_cbf=True, use_clf=True, device='cpu'):
    """Euler rollout with CBF-CLF QP using learned class K params."""
    last_layer = list(f_theta.net.children())[-1]
    W_orig = last_layer.weight.detach().cpu().numpy()
    b_orig = last_layer.bias.detach().cpu().numpy()
    goal_t = torch.tensor(goal, dtype=torch.float32, device=device)

    traj = [x0.copy()]
    V_hist, delta_hist, W_mod_hist = [], [], []
    f_raw_hist, x_dot_hist = [], []
    feasible_count = 0
    x = x0.copy()
    need_qp = use_cbf or use_clf

    for step in range(n_steps):
        x_t = torch.tensor(x, dtype=torch.float32, device=device).unsqueeze(0)

        if need_qp:
            with torch.no_grad():
                z_t = extract_penultimate(f_theta, x_t)
            z_np = z_t.squeeze(0).cpu().numpy()

            if use_clf:
                x_grad = x_t.clone().requires_grad_(True)
                V = V_phi(x_grad, goal_t.unsqueeze(0))
                grad_V = torch.autograd.grad(V.sum(), x_grad)[0]
                V_val = V.item()
                grad_V_np = grad_V.squeeze(0).detach().cpu().numpy()
            else:
                with torch.no_grad():
                    V_val = V_phi(x_t, goal_t.unsqueeze(0)).item()
                grad_V_np = None

            W_mod, b_mod, delta, feasible = solve_qp_cvx(
                z_np, W_orig, b_orig, x, obstacles,
                grad_V_np=grad_V_np if use_clf else None,
                V_val=V_val if use_clf else None,
                alpha_cbf_list=alpha_cbf_list,
                c_V=c_V, w_slack=w_slack,
                use_cbf=use_cbf, use_clf=use_clf)
            x_dot = W_mod @ z_np + b_mod
            f_raw = W_orig @ z_np + b_orig              # raw MLP output (no QP)
            feasible_count += int(feasible)
            delta_hist.append(delta)
            W_mod_hist.append(np.linalg.norm(W_mod - W_orig))
        else:
            with torch.no_grad():
                x_dot = f_theta(None, x_t).squeeze(0).cpu().numpy()
                V_val = V_phi(x_t, goal_t.unsqueeze(0)).item()
            f_raw = x_dot.copy()                         # Baseline: f_raw == x_dot

        # Always record f_raw and x_dot for post-hoc geometry diagnostic
        f_raw_hist.append(f_raw.copy())
        x_dot_hist.append(x_dot.copy())

        x = x + x_dot * dt
        traj.append(x.copy())
        V_hist.append(V_val)

        if np.linalg.norm(x - goal) < 0.05:
            break

    n = len(V_hist)
    return {
        'trajectory': np.array(traj),
        'V_history': np.array(V_hist),
        'delta_history': np.array(delta_hist) if delta_hist else np.zeros(n),
        'W_mod_history': np.array(W_mod_hist) if W_mod_hist else np.zeros(n),
        'f_raw_history':  np.array(f_raw_hist) if f_raw_hist else np.zeros((n, 2)),
        'x_dot_history':  np.array(x_dot_hist) if x_dot_hist else np.zeros((n, 2)),
        'feasible_rate': feasible_count / max(n, 1) if need_qp else 1.0,
        'n_steps': n,
    }


# ---------------------------------------------------------------------------
# Boundary-sliding geometry diagnostic (for CBF-only stuck behaviour)
# ---------------------------------------------------------------------------

def plot_cbf_geometry_diagnostic(res, obstacles, goal, shape_name,
                                 output_dir, suffix='', label='CBF only'):
    """Diagnose why a CBF-only rollout may plateau on an obstacle boundary.

    Four panels (in normalised state space, as used inside rollout):
      (a) h_j(t) per obstacle  — shows which boundary trajectory is pinned to.
      (b) ||f_raw||, ||x_dot|| — if x_dot → 0 while f_raw stays finite, QP is
          zeroing the net velocity.
      (c) |cos∠(f_raw, ∇h_j)|  per obstacle — when ≈ 1, f_raw is almost purely
          radial wrt obstacle j, so CBF stripping radial leaves little tangent.
      (d) ||x(t) - goal||       — progress toward goal.
    """
    traj  = res['trajectory']
    f_raw = res['f_raw_history']
    x_dot = res['x_dot_history']
    n = min(len(f_raw), len(traj) - 1)
    if n == 0:
        print("  [diag] empty history, skipping"); return

    x_pts = traj[:n]               # state at each step before integration
    steps = np.arange(n)

    # Per-obstacle: h, grad_h, radial/tangent split of f_raw
    n_obs = len(obstacles)
    h_arr = np.zeros((n, n_obs))
    cos_arr = np.zeros((n, n_obs))
    for oi, obs in enumerate(obstacles):
        c = np.asarray(obs['center'])
        r = np.asarray(obs['radius'])                      # (2,) per-axis
        diff = x_pts - c                                   # (n, 2)
        h_arr[:, oi] = ((diff / r) ** 2).sum(axis=1) - 1.0
        gh = 2.0 * diff / (r ** 2)                         # ∇h outward
        gh_norm = np.linalg.norm(gh, axis=1) + 1e-12
        fr_norm = np.linalg.norm(f_raw, axis=1) + 1e-12
        cos_arr[:, oi] = np.abs(np.einsum('ij,ij->i', gh, f_raw)
                                / (gh_norm * fr_norm))

    fraw_mag = np.linalg.norm(f_raw, axis=1)
    xdot_mag = np.linalg.norm(x_dot, axis=1)
    d_goal   = np.linalg.norm(x_pts - np.asarray(goal), axis=1)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    ax = axes[0, 0]
    for oi in range(n_obs):
        ax.plot(steps, h_arr[:, oi], lw=2, label=f'obs {oi+1}')
    ax.axhline(0, color='red', ls='--', lw=1.2, label='h = 0 (boundary)')
    ax.set_xlabel('step'); ax.set_ylabel(r'$h_j(x_t)$')
    ax.set_title('Safety margin per obstacle', fontweight='bold')
    ax.grid(alpha=0.3); ax.legend()

    ax = axes[0, 1]
    ax.semilogy(steps, fraw_mag + 1e-12, lw=2, color='tab:blue',
                label=r'$\|f_\mathrm{raw}\|$ (pre-QP)')
    ax.semilogy(steps, xdot_mag + 1e-12, lw=2, color='tab:orange',
                label=r'$\|\dot x\|$ (post-QP)')
    ax.set_xlabel('step'); ax.set_ylabel('log magnitude')
    ax.set_title('Velocity magnitude: raw vs QP-modified',
                 fontweight='bold')
    ax.grid(alpha=0.3, which='both'); ax.legend()

    ax = axes[1, 0]
    for oi in range(n_obs):
        ax.plot(steps, cos_arr[:, oi], lw=2, label=f'obs {oi+1}')
    ax.axhline(1.0, color='red', ls='--', lw=1.2,
               label='1.0 (pure radial)')
    ax.axhline(0.0, color='green', ls='--', lw=1.2,
               label='0.0 (pure tangent)')
    ax.set_xlabel('step')
    ax.set_ylabel(r'$|\cos\angle(f_\mathrm{raw},\ \nabla h_j)|$')
    ax.set_title(r'Alignment of $f_\mathrm{raw}$ with obstacle normal',
                 fontweight='bold')
    ax.grid(alpha=0.3); ax.legend()

    ax = axes[1, 1]
    ax.plot(steps, d_goal, lw=2, color='tab:green')
    ax.set_xlabel('step'); ax.set_ylabel(r'$\|x - \mathrm{goal}\|$')
    ax.set_title('Progress toward goal', fontweight='bold')
    ax.grid(alpha=0.3)

    fig.suptitle(f'[{label}] boundary-sliding diagnostic — "{shape_name}"{suffix}',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    out = Path(output_dir) / f'{shape_name}_cbf_geom_diag{suffix}.png'
    fig.savefig(out, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved diagnostic: {out}")

    # Also print a one-line stuck summary from the last 10% of steps
    tail = max(1, n // 10)
    tail_cos = cos_arr[-tail:]
    tail_h   = h_arr[-tail:]
    near_obs = np.argmin(tail_h.mean(axis=0))
    print(f"  [diag] tail {tail} steps  near obs {near_obs+1}: "
          f"mean h={tail_h[:, near_obs].mean():.4f}, "
          f"mean |cos|={tail_cos[:, near_obs].mean():.3f}, "
          f"mean ||x_dot||={xdot_mag[-tail:].mean():.4f}, "
          f"mean ||f_raw||={fraw_mag[-tail:].mean():.4f}")


# ---------------------------------------------------------------------------
# Visualization (adapted from eval.py)
# ---------------------------------------------------------------------------

def plot_results(results, obstacles, goal, mean, std,
                 demos_pos_raw, shape_name, output_dir, suffix=''):
    Path(output_dir).mkdir(exist_ok=True)
    goal_raw = goal * std + mean

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    ax = axes[0]
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], 'k-', alpha=0.15, linewidth=1)
    colors = {'Baseline': 'blue', 'CBF only': 'orange', 'CBF + CLF': 'green'}
    # Style tuned so overlapping CBF-only / CBF+CLF segments both stay visible:
    # dashed orange sits on top of solid green via higher zorder.
    styles = {
        'Baseline':   dict(linestyle='-',  linewidth=2.5, alpha=0.9, zorder=2),
        'CBF only':   dict(linestyle='--', linewidth=2.2, alpha=1.0, zorder=4),
        'CBF + CLF':  dict(linestyle='-',  linewidth=3.0, alpha=0.7, zorder=3),
    }
    for label, res in results.items():
        traj_raw = res['trajectory'] * std + mean
        ax.plot(traj_raw[:, 0], traj_raw[:, 1], color=colors[label],
                label=label, **styles[label])
        ax.plot(traj_raw[0, 0], traj_raw[0, 1], 'o', color=colors[label],
                ms=8, zorder=5)
    for obs in obstacles:
        circle = patches.Circle(obs['center_raw'], obs['radius_raw'],
                                fill=True, fc='red', ec='darkred', lw=2, alpha=0.2)
        ax.add_patch(circle)
        ax.plot(obs['center_raw'][0], obs['center_raw'][1], 'r+', ms=12, mew=2)
    ax.plot(goal_raw[0], goal_raw[1], 'r*', ms=18,
            markeredgecolor='black', markeredgewidth=1.5, label='Goal', zorder=5)
    ax.set_xlabel(r'$x_1$'); ax.set_ylabel(r'$x_2$')
    ax.set_title(f'{shape_name}: Trajectories', fontweight='bold')
    ax.legend(fontsize=9); ax.set_aspect('equal'); ax.grid(True, alpha=0.3)

    ax = axes[1]
    for label, res in results.items():
        # +1e-8 to avoid log(0) when V is exactly zero
        ax.semilogy(res['V_history'] + 1e-8, color=colors[label], lw=2, label=label)
    ax.set_xlabel('Step'); ax.set_ylabel(r'$V_\phi(x)$ (log scale)')
    ax.set_title('Lyapunov Value Over Time', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, which='both')

    ax = axes[2]
    for label, res in results.items():
        if res['W_mod_history'].any():
            ax.semilogy(res['W_mod_history'] + 1e-8, color=colors[label], lw=2,
                        label=f'{label} (feas={res["feasible_rate"]:.0%})')
    ax.set_xlabel('Step'); ax.set_ylabel(r'$\|\theta^* - \theta^+\|$ (log scale)')
    ax.set_title('QP Modification Magnitude', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, which='both')

    fig.suptitle(f'Stage 2 (Learned Params) — "{shape_name}"{suffix}',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    out = Path(output_dir) / f'{shape_name}_stage2_learned{suffix}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(shape_name='Angle', data_dir=None,
        checkpoint_dir='./checkpoint', results_dir='./results',
        obs_radius=0.04, obs_fracs=(1/3, 2/3), obs_centers=None,
        no_obstacles=False,
        num_var=1, n_iters=300, lr=0.01, train_batch=256,
        dt=0.005, n_steps=2000, w_slack=100.0,
        hidden_dim=128, lyap_type='warped',
        ckpt_prefix=None, stage1_alpha=0.01,
        skip_train=False,
        device='cpu'):

    print(f"\n{'='*70}")
    print(f"Stage 2 with Differentiable QP — {shape_name}")
    print(f"{'='*70}")

    # Load models
    f_theta, V_phi, ckpt_prefix = load_trained_models(
        shape_name, checkpoint_dir, device=device,
        hidden_dim=hidden_dim, lyap_type=lyap_type,
        ckpt_prefix=ckpt_prefix, alpha=stage1_alpha)
    print(f"  Models loaded (hidden_dim={hidden_dim}, lyap={lyap_type}).")

    # Load data
    demos_pos_raw, _, _, _ = load_lasa_raw(shape_name, data_dir)
    mean, std = get_normalization_params(shape_name, data_dir)
    pos_norm, _, goal_norm = load_lasa_numpy(shape_name, data_dir)

    # Obstacles
    if no_obstacles:
        obstacles = []
        print("  No obstacles.")
    else:
        obstacles = place_obstacles(shape_name, data_dir,
                                    fracs=obs_fracs, radius_frac=obs_radius,
                                    centers_raw=obs_centers)
        src = "manual centers" if obs_centers is not None else f"fracs={obs_fracs}"
        print(f"  {len(obstacles)} obstacles placed ({src}).")
        for i, o in enumerate(obstacles):
            print(f"    obs {i+1}: center_raw=({o['center_raw'][0]:.2f}, "
                  f"{o['center_raw'][1]:.2f}), radius_raw={o['radius_raw']:.3f}")

    # Initial condition
    x0_raw = demos_pos_raw[2][0]
    x0_norm = (x0_raw - mean) / std

    # ---- Stage 2a: Train class K parameters (or load cached) ----
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    param_path = Path(results_dir) / f'{ckpt_prefix}_stage2_params.npz'

    if obstacles:
        if skip_train and param_path.exists():
            data = np.load(param_path)
            learned_alpha = data['alpha_cbf']
            learned_c_V = float(data['c_V'][0])
            print(f"\n  [Stage 2a] Skipped training, loaded cached params "
                  f"from {param_path}")
        else:
            if skip_train:
                print(f"\n  [Stage 2a] --skip-train set but {param_path} "
                      f"not found; training from scratch.")
            print("\n  [Stage 2a] Training class K parameters...")
            learned_alpha, learned_c_V = train_class_k_params(
                f_theta, V_phi, pos_norm, goal_norm, obstacles,
                num_var=num_var, n_iters=n_iters, lr=lr,
                batch_size=train_batch, w_slack=w_slack,
                stage1_alpha=stage1_alpha, device=device)
            np.savez(param_path,
                     alpha_cbf=learned_alpha, c_V=np.array([learned_c_V]))
            print(f"  Saved learned params to {param_path}")
    else:
        learned_alpha = np.array([1.0])
        learned_c_V = 0.3
        print("  No obstacles → using default params.")

    # ---- Stage 2b: Rollout with learned parameters ----
    print(f"\n  [Stage 2b] Inference with learned params...")
    print(f"    alpha_cbf = {learned_alpha}")
    print(f"    c_V       = {learned_c_V:.4f}")

    alpha_list = learned_alpha.tolist()

    print("\n  [1/3] Baseline...")
    res_baseline = rollout(
        f_theta, V_phi, x0_norm, goal_norm, obstacles,
        alpha_cbf_list=alpha_list, c_V=learned_c_V,
        dt=dt, n_steps=n_steps, w_slack=w_slack,
        use_cbf=False, use_clf=False, device=device)
    print(f"        {res_baseline['n_steps']} steps")

    print("  [2/3] CBF only (learned alpha)...")
    res_cbf = rollout(
        f_theta, V_phi, x0_norm, goal_norm, obstacles,
        alpha_cbf_list=alpha_list, c_V=learned_c_V,
        dt=dt, n_steps=n_steps, w_slack=w_slack,
        use_cbf=True, use_clf=False, device=device)
    print(f"        {res_cbf['n_steps']} steps, feas={res_cbf['feasible_rate']:.1%}")

    print("  [3/3] CBF + CLF (learned alpha + c_V)...")
    res_full = rollout(
        f_theta, V_phi, x0_norm, goal_norm, obstacles,
        alpha_cbf_list=alpha_list, c_V=learned_c_V,
        dt=dt, n_steps=n_steps, w_slack=w_slack,
        use_cbf=True, use_clf=True, device=device)
    print(f"        {res_full['n_steps']} steps, feas={res_full['feasible_rate']:.1%}")

    # Metrics
    print(f"\n  {'Method':<15} {'Steps':>6} {'Final V':>10} "
          f"{'Feas%':>7} {'||W mod|| avg':>14}")
    for label, res in [('Baseline', res_baseline),
                       ('CBF only', res_cbf),
                       ('CBF+CLF', res_full)]:
        fv = res['V_history'][-1] if len(res['V_history']) else float('nan')
        am = res['W_mod_history'].mean() if res['W_mod_history'].any() else 0.0
        print(f"  {label:<15} {res['n_steps']:>6} {fv:>10.4f} "
              f"{res['feasible_rate']:>6.1%} {am:>14.6f}")

    # Safety violations
    print("\n  Safety violations:")
    for label, res in [('Baseline', res_baseline),
                       ('CBF only', res_cbf),
                       ('CBF+CLF', res_full)]:
        violations = 0
        for pt in res['trajectory']:
            for obs in obstacles:
                r = np.asarray(obs['radius'])
                if np.sum(((pt - obs['center']) / r) ** 2) < 1.0:
                    violations += 1; break
        print(f"    {label:<15}: {violations} / {len(res['trajectory'])} points")

    # Plot (suffix includes Stage 1 prefix to distinguish experiments)
    results = {'Baseline': res_baseline, 'CBF only': res_cbf, 'CBF + CLF': res_full}
    plot_results(results, obstacles, goal_norm, mean, std,
                 demos_pos_raw, shape_name, results_dir,
                 suffix=f'_{ckpt_prefix}')

    # Boundary-sliding diagnostic: only meaningful when there are obstacles
    # and when CBF-only actually gets stuck (n_steps == max, V not near 0).
    if obstacles:
        plot_cbf_geometry_diagnostic(
            res_cbf, obstacles, goal_norm, shape_name, results_dir,
            suffix=f'_{ckpt_prefix}', label='CBF only')
        plot_cbf_geometry_diagnostic(
            res_full, obstacles, goal_norm, shape_name, results_dir,
            suffix=f'_{ckpt_prefix}_withCLF', label='CBF + CLF')

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Stage 2: Train CBF-CLF params via differentiable QP')
    parser.add_argument('--shape', type=str, default='Angle')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoint')
    parser.add_argument('--results-dir', type=str, default='./results')

    # Obstacle settings
    parser.add_argument('--obs-radius', type=float, default=0.04)
    parser.add_argument('--n-obs', type=int, default=0,
                        help='Number of obstacles (evenly spaced along demo). '
                             'If >0, overrides --obs-fracs. Default: use obs-fracs.')
    parser.add_argument('--obs-fracs', type=float, nargs='+', default=[1/3, 2/3],
                        help='Manual positions of obstacles along demo (fractions in [0,1]).')
    parser.add_argument('--obs-centers', type=float, nargs='+', default=None,
                        help='Explicit obstacle centers in raw space, flat: '
                             'x1 y1 x2 y2 ... Overrides --obs-fracs / --n-obs.')
    parser.add_argument('--no-obstacles', action='store_true')

    # Training settings
    parser.add_argument('--num-var', type=int, default=1,
                        help='Number of last-layer columns to modify in QP')
    parser.add_argument('--n-iters', type=int, default=300,
                        help='Training iterations for class K params')
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--train-batch', type=int, default=256)

    # Inference settings
    parser.add_argument('--dt', type=float, default=0.005)
    parser.add_argument('--n-steps', type=int, default=2000)
    parser.add_argument('--w-slack', type=float, default=100.0)

    # Stage 1 model architecture (must match training)
    parser.add_argument('--hidden-dim', type=int, default=128,
                        help='Stage 1 hidden_dim (must match training)')
    parser.add_argument('--lyap-type', type=str, default='warped',
                        choices=['icnn', 'posdef', 'picnn', 'warped'],
                        help='Stage 1 Lyapunov type (must match training)')
    parser.add_argument('--ckpt-prefix', type=str, default=None,
                        help='Exact checkpoint prefix (auto-detected if omitted)')
    parser.add_argument('--stage1-alpha', type=float, default=0.01,
                        help='Stage 1 projection alpha (for loading, any value ok)')

    # Skip training and reuse cached params (only re-run rollouts + plots)
    parser.add_argument('--skip-train', action='store_true',
                        help='Load cached {ckpt_prefix}_stage2_params.npz from '
                             '--results-dir and skip Stage 2a training. '
                             'Falls back to training if the file is missing.')

    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # If --obs-centers specified, take precedence over fracs / n-obs
    if args.obs_centers is not None:
        if len(args.obs_centers) % 2 != 0:
            raise ValueError("--obs-centers needs an even number of floats "
                             "(x1 y1 x2 y2 ...)")
        obs_centers = [(args.obs_centers[2*i], args.obs_centers[2*i+1])
                       for i in range(len(args.obs_centers) // 2)]
        obs_fracs = args.obs_fracs   # unused when centers given
    elif args.n_obs > 0:
        # Space obstacles evenly along the demo, avoiding endpoints
        obs_fracs = [(i + 1) / (args.n_obs + 1) for i in range(args.n_obs)]
        obs_centers = None
        print(f"  Using {args.n_obs} obstacles at fracs={obs_fracs}")
    else:
        obs_fracs = args.obs_fracs
        obs_centers = None

    run(shape_name=args.shape,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        obs_radius=args.obs_radius,
        obs_fracs=tuple(obs_fracs),
        obs_centers=obs_centers,
        no_obstacles=args.no_obstacles,
        num_var=args.num_var,
        n_iters=args.n_iters,
        lr=args.lr,
        train_batch=args.train_batch,
        dt=args.dt,
        n_steps=args.n_steps,
        w_slack=args.w_slack,
        hidden_dim=args.hidden_dim,
        lyap_type=args.lyap_type,
        ckpt_prefix=args.ckpt_prefix,
        stage1_alpha=args.stage1_alpha,
        skip_train=args.skip_train,
        device=device)
