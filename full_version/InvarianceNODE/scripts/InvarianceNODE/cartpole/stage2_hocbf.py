"""
Stage 2 HOCBF for CartPole — strict implementation of Xiao et al. eq (18).

Difference from stage2_train.py:
  - stage2_train.py treats the last-layer weight modification as the decision
    variable (eq 16 framework, first-order CBF). That's WRONG for CartPole
    because the position/angle constraints are relative-degree-2 (ḣ = -ṗ has
    no dependence on the modifiable output).
  - This file uses the paper's auxiliary-dynamics trick (Sec 3.2):
        θ̇ = A·θ + B·u   (A=0, B=I  →  θ̇ = u)
    and treats u as the decision variable. The HOCBF constraint ψ₂ ≥ 0 is
    then LINEAR in u, same QP structure as eq 18.

HOCBF derivation (h = c - aᵀx, linear halfspace, relative degree 2):
    ψ₀ = h
    ψ₁ = ḣ + k₁·h  = -aᵀf + k₁·(c - aᵀx)
    ψ₂ = ψ̇₁ + k₂·ψ₁
       = -aᵀ·(∂f/∂x)·f  -  aᵀ·(∂f/∂θ)·u  -  (k₁+k₂)·aᵀf  +  k₁·k₂·h
                              ^^^^^^^^^^^^^^^
                              linear in u  →  HOCBF constraint linear in u

Stage 2a: train k₁, k₂ (per halfspace) + ε (aux CLF rate) via diff QP (qpth).
Stage 2b: per-step cvxpy QP for u, integrate θ via θ += dt·u.

Usage:
    python stage2_hocbf.py --ckpt-prefix <Stage1 prefix>
    python stage2_hocbf.py --x0 0.95 0.0 0.5 0.0    # stress test
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from qpth.qp import QPFunction, QPSolvers

from model import NeuralODE, LYAP_CLASSES
from data import load_cartpole_raw
from stage2_train import (
    load_trained_models, build_halfspaces, extract_penultimate,
)


# ---------------------------------------------------------------------------
# Jacobian ∂f/∂x — per-batch via vectorized vmap/jacrev if available, else loop
# ---------------------------------------------------------------------------

def batched_jacobian(net, x):
    """Return (B, n, n) Jacobian of net(x) wrt x, one per batch element."""
    try:
        # torch.func (PyTorch ≥ 2.0) is way faster
        from torch.func import jacrev, vmap
        J = vmap(jacrev(lambda xi: net(xi.unsqueeze(0)).squeeze(0)))(x)
        return J
    except ImportError:
        # Fallback: per-dim autograd loop
        B, n = x.shape
        x_grad = x.clone().requires_grad_(True)
        fx = net(x_grad)             # (B, n)
        J = torch.zeros(B, n, n, device=x.device)
        for i in range(n):
            g = torch.autograd.grad(fx[:, i].sum(), x_grad,
                                    retain_graph=(i < n - 1))[0]
            J[:, i, :] = g
        return J


def single_jacobian(net, x_single):
    """Jacobian at a single point (1, n) → (n, n). Uses autograd."""
    n = x_single.shape[1]
    x_grad = x_single.clone().requires_grad_(True)
    fx = net(x_grad)                 # (1, n)
    J = torch.zeros(n, n, device=x_single.device)
    for i in range(n):
        g = torch.autograd.grad(fx[0, i], x_grad,
                                retain_graph=(i < n - 1))[0]
        J[i, :] = g.squeeze(0)
    return J


# ---------------------------------------------------------------------------
# Stage 2a — train (k₁, k₂, ε) through a differentiable QP
# ---------------------------------------------------------------------------

def train_hocbf_params(f_theta, V_phi, positions, goal, halfspaces,
                       num_var=4, n_iters=300, lr=0.01,
                       batch_size=256, w_slack=100.0,
                       device='cpu'):
    """Learn class-K gains (k₁, k₂ per halfspace) + ε (aux CLF rate).

    For batch training we assume θ = θ† (no drift yet), so the aux CLF term is
    trivially satisfied (diff=0 ⇒ both sides zero). Only HOCBF constraints
    carry gradient signal into k₁, k₂.
    """
    for p in f_theta.parameters(): p.requires_grad = False
    for p in V_phi.parameters():   p.requires_grad = False

    last_layer = list(f_theta.net.children())[-1]
    W_full = last_layer.weight.detach()        # (state_dim, hidden_dim)
    b_full = last_layer.bias.detach()
    state_dim, hidden_dim = W_full.shape
    num_var = min(num_var, hidden_dim)
    chosen = list(range(num_var))

    n_hs = len(halfspaces)
    if not isinstance(positions, torch.Tensor):
        positions = torch.tensor(positions, dtype=torch.float32, device=device)
    goal_t = torch.tensor(goal, dtype=torch.float32, device=device) \
        if not isinstance(goal, torch.Tensor) else goal.to(device)

    hs_normal = torch.tensor(np.stack([h['normal'] for h in halfspaces]),
                             dtype=torch.float32, device=device)
    hs_offset = torch.tensor([h['offset'] for h in halfspaces],
                             dtype=torch.float32, device=device)

    # Each class-K gain positive & bounded via sigmoid
    raw_k1 = nn.Parameter(torch.zeros(n_hs, device=device))
    raw_k2 = nn.Parameter(torch.zeros(n_hs, device=device))
    raw_eps = nn.Parameter(torch.zeros(1, device=device))
    optimizer = torch.optim.Adam([raw_k1, raw_k2, raw_eps], lr=lr)

    d = state_dim * num_var        # aux state dim (θ flattened)
    nz = d + 1                     # + δ slack
    n_ineq = n_hs + 1              # HOCBF per halfspace + δ ≥ 0

    print(f"\n  [Stage 2a HOCBF] num_var={num_var}, nz={nz}, n_ineq={n_ineq}, "
          f"batch={batch_size}, n_hs={n_hs}")

    for itr in range(n_iters):
        optimizer.zero_grad()

        # Class-K gains: scale to reasonable range
        k1 = 10.0 * torch.sigmoid(raw_k1) + 0.5   # (n_hs,)  range [0.5, 10.5]
        k2 = 10.0 * torch.sigmoid(raw_k2) + 0.5   # (n_hs,)
        eps_val = 5.0 * torch.sigmoid(raw_eps) + 0.1

        idx = torch.randint(0, len(positions), (batch_size,))
        x_batch = positions[idx]               # (B, state_dim)
        B = x_batch.shape[0]

        # Compute f(x), z(x), ∂f/∂x at batch points
        with torch.no_grad():
            z = extract_penultimate(f_theta, x_batch)   # (B, hidden_dim)
        z_chosen = z[:, chosen]                          # (B, num_var)

        Jf = batched_jacobian(f_theta.net, x_batch).detach()  # (B, n, n)
        with torch.no_grad():
            fx = f_theta.net(x_batch)                # (B, state_dim)

        # --- Q, p ---
        Q_diag = torch.ones(nz, device=device)
        Q_diag[-1] = w_slack
        Q = (2.0 * torch.diag(Q_diag)).unsqueeze(0).expand(B, nz, nz).contiguous()
        p_lin = torch.zeros(B, nz, device=device)

        # --- Build HOCBF constraints: g_u @ u ≤ h_qp  for each halfspace ---
        G_list, h_list = [], []

        # Pre-compute: aᵀf, aᵀ·Jf·f, aᵀx (vectorized across halfspaces)
        a_T_f = fx @ hs_normal.T                  # (B, n_hs)
        a_T_x = x_batch @ hs_normal.T             # (B, n_hs)
        h_vals = hs_offset.unsqueeze(0) - a_T_x   # (B, n_hs)
        # aᵀ·Jf gives (B, n_hs, state_dim); times f gives (B, n_hs)
        a_T_Jf = torch.einsum('hi,bij->bhj', hs_normal, Jf)
        lie2 = (a_T_Jf * fx.unsqueeze(1)).sum(dim=2)   # (B, n_hs)

        for oi in range(n_hs):
            a = hs_normal[oi]                     # (state_dim,) — one-hot ± 1
            # g_u coefficient: entries at [i_s * num_var + m] = a[i_s] * z_chosen[m]
            g_u = torch.zeros(B, d, device=device)
            # a has one nonzero (axis ax with sign s); only that block is nonzero
            for i_s in range(state_dim):
                a_i = a[i_s].item()
                if abs(a_i) > 1e-8:
                    g_u[:, i_s * num_var:(i_s + 1) * num_var] = a_i * z_chosen

            h_qp = (-lie2[:, oi]
                    - (k1[oi] + k2[oi]) * a_T_f[:, oi]
                    + k1[oi] * k2[oi] * h_vals[:, oi])

            G_row = torch.zeros(B, 1, nz, device=device)
            G_row[:, 0, :d] = g_u
            G_list.append(G_row)
            h_list.append(h_qp.unsqueeze(1))

        # δ ≥ 0
        G_delta = torch.zeros(B, 1, nz, device=device)
        G_delta[:, 0, -1] = -1.0
        G_list.append(G_delta)
        h_list.append(torch.zeros(B, 1, device=device))

        G = torch.cat(G_list, dim=1).contiguous()
        h = torch.cat(h_list, dim=1).contiguous()
        e = torch.empty(0, device=device)

        try:
            sol = QPFunction(verbose=-1, solver=QPSolvers.PDIPM_BATCHED)(
                Q, p_lin, G, h, e, e)
        except Exception as ex:
            print(f"  Iter {itr}: QP failed ({ex}), skipping")
            continue

        u_sol = sol[:, :d]
        delta_sol = sol[:, -1:]
        loss = (u_sol ** 2).mean() + w_slack * (delta_sol ** 2).mean()

        loss.backward()
        optimizer.step()

        if itr % 50 == 0:
            k1_now = (10.0 * torch.sigmoid(raw_k1) + 0.5).detach().cpu().numpy()
            k2_now = (10.0 * torch.sigmoid(raw_k2) + 0.5).detach().cpu().numpy()
            e_now = (5.0 * torch.sigmoid(raw_eps) + 0.1).detach().cpu().item()
            print(f"  Iter {itr:4d}: loss={loss.item():.6f}, "
                  f"k1={np.round(k1_now,2)}, k2={np.round(k2_now,2)}, eps={e_now:.3f}")

    k1_final = (10.0 * torch.sigmoid(raw_k1) + 0.5).detach().cpu().numpy()
    k2_final = (10.0 * torch.sigmoid(raw_k2) + 0.5).detach().cpu().numpy()
    eps_final = (5.0 * torch.sigmoid(raw_eps) + 0.1).detach().cpu().item()
    print(f"\n  Learned: k1={np.round(k1_final,3)}, k2={np.round(k2_final,3)}, "
          f"eps={eps_final:.3f}")
    return k1_final, k2_final, eps_final


# ---------------------------------------------------------------------------
# Stage 2b — per-step HOCBF QP (cvxpy) + rollout with θ aux-integration
# ---------------------------------------------------------------------------

def solve_hocbf_qp(x, z_chosen, fx, Jf, theta, theta_ref, halfspaces,
                   k1_list, k2_list, eps_val, w_slack, u_clip=5.0):
    """Solve HOCBF QP for one rollout step.

    Decision variables: u ∈ R^{state_dim·num_var}, δ ∈ R
    Objective: ||u||² + w_slack · δ²
    Constraints:
        For each halfspace j:  g_u_j · u ≤ h_qp_j   (HOCBF ψ₂ ≥ 0)
        For each θ component i: 2(θ_i-θ†_i)·u_i + ε·(θ_i-θ†_i)² ≤ δ   (aux CLF)
        δ ≥ 0

    Solver chain: CLARABEL (preferred) → OSQP (tight) → SCS.
    Results flagged `optimal_inaccurate` are treated as failures — they were
    the source of garbage u spikes that blew up the aux state on stress data.
    Returned u is hard-clipped to [-u_clip, u_clip] as a last-ditch guard.
    Returns (u_flat, delta, feasible, psi1_vals).
    """
    import cvxpy as cp
    state_dim, num_var = theta.shape
    d = state_dim * num_var

    u = cp.Variable(d)
    delta = cp.Variable()

    objective = cp.Minimize(cp.sum_squares(u) + w_slack * cp.square(delta))
    constraints = [delta >= 0]

    psi1_vals = []
    for i, hs in enumerate(halfspaces):
        a = hs['normal']; c = hs['offset']
        h_val = float(c - a @ x)
        a_T_f = float(a @ fx)
        a_T_Jf = a @ Jf                   # (state_dim,)
        lie2 = float(a_T_Jf @ fx)

        # g_u @ u = aᵀ · (∂f/∂θ) · u
        g_u = np.zeros(d)
        for i_s in range(state_dim):
            if abs(a[i_s]) > 1e-10:
                g_u[i_s * num_var:(i_s + 1) * num_var] = a[i_s] * z_chosen

        k1, k2 = k1_list[i], k2_list[i]
        h_qp = -lie2 - (k1 + k2) * a_T_f + k1 * k2 * h_val

        constraints.append(g_u @ u <= h_qp)

        psi1 = -a_T_f + k1 * h_val
        psi1_vals.append(psi1)

    # Aux CLF on each θ component (stabilize θ → θ†).
    # Use a SEPARATE slack (delta_aux) with its own big penalty so it cannot
    # leak capacity from the HOCBF slack and let θ drift forever.
    theta_flat = theta.flatten()
    theta_ref_flat = theta_ref.flatten()
    diff = theta_flat - theta_ref_flat
    delta_aux = cp.Variable(d, nonneg=True)
    for j in range(d):
        if abs(diff[j]) > 1e-10:
            # 2·diff[j]·u[j] + eps·diff[j]² ≤ δ_aux[j]
            constraints.append(
                2 * diff[j] * u[j] + eps_val * diff[j] ** 2 <= delta_aux[j])
    # Objective gains a large penalty on aux-CLF slacks
    objective = cp.Minimize(cp.sum_squares(u) + w_slack * cp.square(delta)
                            + (100.0 * w_slack) * cp.sum_squares(delta_aux))
    prob = cp.Problem(objective, constraints)

    # Solver chain: CLARABEL → OSQP (tight) → SCS. Each wrapped in try/except
    # so a missing / failing solver falls through rather than aborting.
    solved = False
    for solve_kwargs in (
            dict(solver=cp.CLARABEL, verbose=False),
            dict(solver=cp.OSQP, warm_start=True, verbose=False,
                 polish=True, eps_abs=1e-7, eps_rel=1e-7, max_iter=20000),
            dict(solver=cp.SCS, verbose=False, eps=1e-7, max_iters=20000),
    ):
        try:
            prob.solve(**solve_kwargs)
        except Exception:
            continue
        if prob.status == 'optimal' and u.value is not None:
            solved = True
            break
        # Explicitly reject `optimal_inaccurate` — that label is what was
        # producing 10²-magnitude u spikes and blowing up the aux state.

    if not solved:
        return np.zeros(d), 0.0, False, psi1_vals

    # Hard clip aux input so a single bad step cannot push θ outside the
    # training distribution in one Δt. Chosen conservatively (|u_clip|=5).
    u_clipped = np.clip(u.value, -u_clip, u_clip)
    return u_clipped, float(delta.value), True, psi1_vals


def rollout_hocbf(f_theta, V_phi, x0, goal, halfspaces,
                  k1_list, k2_list, eps_val, num_var=4,
                  dt=0.01, n_steps=1000, w_slack=100.0,
                  use_hocbf=True, device='cpu'):
    """Euler rollout with aux-dynamics θ̇=u.

    When use_hocbf=False: fixed last-layer weights (Baseline).
    When use_hocbf=True : per-step HOCBF QP, θ drifts to enforce safety.
    """
    last_layer = list(f_theta.net.children())[-1]
    W_ref_t = last_layer.weight.detach().clone()
    W_ref = W_ref_t.cpu().numpy().copy()
    state_dim, hidden_dim = W_ref.shape
    num_var = min(num_var, hidden_dim)
    chosen = list(range(num_var))
    d = state_dim * num_var

    theta_ref = W_ref[:, chosen].copy()         # (state_dim, num_var)
    theta = theta_ref.copy()
    goal_t = torch.tensor(goal, dtype=torch.float32, device=device)

    traj = [x0.copy()]
    V_hist, psi1_min_hist, theta_drift_hist, u_norm_hist = [], [], [], []
    feasible_count = 0
    x = x0.copy()

    for _ in range(n_steps):
        x_t = torch.tensor(x, dtype=torch.float32, device=device).unsqueeze(0)

        if use_hocbf:
            # Install current θ into last layer
            with torch.no_grad():
                last_layer.weight[:, chosen] = torch.tensor(
                    theta, dtype=torch.float32, device=device)

            # f(x), z(x), ∂f/∂x at current θ
            with torch.no_grad():
                fx_t = f_theta.net(x_t)             # (1, n)
                z_t = extract_penultimate(f_theta, x_t)
            fx = fx_t.squeeze(0).cpu().numpy()
            z_chosen = z_t.squeeze(0).cpu().numpy()[chosen]
            Jf = single_jacobian(f_theta.net, x_t).cpu().numpy()

            u_opt, delta, feasible, psi1 = solve_hocbf_qp(
                x, z_chosen, fx, Jf, theta, theta_ref,
                halfspaces, k1_list, k2_list, eps_val, w_slack)
            feasible_count += int(feasible)

            # Integrate aux dynamics:  θ̇ = u  →  θ_{t+1} = θ_t + dt · u
            u_reshaped = u_opt.reshape(state_dim, num_var)
            theta = theta + dt * u_reshaped

            # Use updated θ for ẋ at THIS step
            with torch.no_grad():
                last_layer.weight[:, chosen] = torch.tensor(
                    theta, dtype=torch.float32, device=device)
                x_dot = f_theta.net(x_t).squeeze(0).cpu().numpy()

            psi1_min_hist.append(float(np.min(psi1)))
            theta_drift_hist.append(float(np.linalg.norm(theta - theta_ref)))
            u_norm_hist.append(float(np.linalg.norm(u_opt)))
        else:
            # Baseline: always use W_ref
            with torch.no_grad():
                last_layer.weight.copy_(W_ref_t)
                x_dot = f_theta.net(x_t).squeeze(0).cpu().numpy()
            psi1_min_hist.append(0.0)
            theta_drift_hist.append(0.0)
            u_norm_hist.append(0.0)

        x = x + x_dot * dt
        traj.append(x.copy())
        with torch.no_grad():
            V_hist.append(V_phi(x_t, goal_t.unsqueeze(0)).item())

        if np.linalg.norm(x - goal) < 0.01:
            break

    # Restore original last layer
    with torch.no_grad():
        last_layer.weight.copy_(W_ref_t)

    n = len(V_hist)
    return {
        'trajectory': np.array(traj),
        'V_history': np.array(V_hist),
        'psi1_min_history': np.array(psi1_min_hist),
        'theta_drift_history': np.array(theta_drift_hist),
        'u_norm_history': np.array(u_norm_hist),
        'feasible_rate': feasible_count / max(n, 1) if use_hocbf else 1.0,
        'n_steps': n,
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_results_hocbf(results, halfspaces, norm_std, dt, p_max, theta_max,
                       output_dir, ckpt_prefix):
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    colors = {'Baseline': 'tab:blue', 'HOCBF': 'tab:green'}
    labels_phys = [r'$p$ (m)', r'$\theta$ (rad)', r'$\dot p$ (m/s)',
                   r'$\dot\theta$ (rad/s)']
    # Shared line style: fully opaque, thick enough to read in a 3x3 grid.
    # Baseline sits under HOCBF (lower zorder) so HOCBF dominates overlaps.
    styles = {
        'Baseline': dict(linestyle='-', linewidth=3.0, alpha=1.0, zorder=2),
        'HOCBF':    dict(linestyle='-', linewidth=3.0, alpha=1.0, zorder=3),
    }

    fig, axes = plt.subplots(3, 3, figsize=(20, 14))

    # Row 1-2: per-state time series with safety bounds
    for i in range(4):
        ax = axes[i // 2, i % 2]
        for lbl, res in results.items():
            traj = res['trajectory'] * norm_std
            t = np.arange(len(traj)) * dt
            ax.plot(t, traj[:, i], color=colors[lbl], label=lbl, **styles[lbl])
        # Safety bound overlay for p, θ only
        if i == 0:
            for y in (p_max, -p_max):
                ax.axhline(y, color='r', ls='--', lw=1.8, alpha=0.9)
            ax.axhspan(-p_max, p_max, color='tab:green', alpha=0.05)
        if i == 1:
            for y in (theta_max, -theta_max):
                ax.axhline(y, color='r', ls='--', lw=1.8, alpha=0.9)
            ax.axhspan(-theta_max, theta_max, color='tab:green', alpha=0.05)
        ax.axhline(0, color='k', lw=0.8, alpha=0.4)
        ax.set_xlabel('t (s)'); ax.set_ylabel(labels_phys[i])
        ax.grid(True, alpha=0.3)
        if i == 0: ax.legend(fontsize=11)

    # Lyapunov value
    ax = axes[0, 2]
    for lbl, res in results.items():
        t = np.arange(len(res['V_history'])) * dt
        ax.semilogy(t, res['V_history'] + 1e-10, color=colors[lbl],
                    label=lbl, **styles[lbl])
    ax.set_xlabel('t (s)'); ax.set_ylabel(r'$V_\phi(x)$ (log)')
    ax.set_title('Lyapunov value', fontweight='bold')
    ax.grid(True, alpha=0.3, which='both'); ax.legend(fontsize=11)

    # min ψ₁ (should stay ≥ 0 for HOCBF)
    ax = axes[1, 2]
    for lbl, res in results.items():
        t = np.arange(len(res['psi1_min_history'])) * dt
        ax.plot(t, res['psi1_min_history'], color=colors[lbl],
                label=lbl, **styles[lbl])
    ax.axhline(0, color='r', ls='--', lw=1.8, alpha=0.9, label=r'$\psi_1=0$')
    ax.set_xlabel('t (s)'); ax.set_ylabel(r'$\min_j \psi_1^j$')
    ax.set_title(r'HOCBF margin  $\psi_1 = \dot h + k_1 h$', fontweight='bold')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=11)

    # θ drift + u norm
    ax = axes[2, 0]
    for lbl, res in results.items():
        t = np.arange(len(res['theta_drift_history'])) * dt
        ax.plot(t, res['theta_drift_history'], color=colors[lbl],
                label=lbl, **styles[lbl])
    ax.set_xlabel('t (s)'); ax.set_ylabel(r'$\|\theta - \theta^\dagger\|$')
    ax.set_title(r'Aux state drift', fontweight='bold')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=11)

    ax = axes[2, 1]
    for lbl, res in results.items():
        if res['u_norm_history'].any():
            t = np.arange(len(res['u_norm_history'])) * dt
            ax.semilogy(t, res['u_norm_history'] + 1e-12,
                        color=colors[lbl],
                        label=f'{lbl} (feas={res["feasible_rate"]:.0%})',
                        **styles[lbl])
    ax.set_xlabel('t (s)'); ax.set_ylabel(r'$\|u\|$ (log)')
    ax.set_title(r'Aux input magnitude', fontweight='bold')
    ax.grid(True, alpha=0.3, which='both'); ax.legend(fontsize=11)

    # Phase plot (p, ṗ) with safety band
    ax = axes[2, 2]
    for lbl, res in results.items():
        traj = res['trajectory'] * norm_std
        ax.plot(traj[:, 0], traj[:, 2], color=colors[lbl],
                label=lbl, **styles[lbl])
        ax.plot(traj[0, 0], traj[0, 2], 'o', color=colors[lbl], ms=9,
                markeredgecolor='white', zorder=5)
    ax.axvline(p_max, color='r', ls='--', lw=1.8, alpha=0.9)
    ax.axvline(-p_max, color='r', ls='--', lw=1.8, alpha=0.9)
    ax.axvspan(-p_max, p_max, color='tab:green', alpha=0.05)
    ax.plot(0, 0, 'r*', ms=16, markeredgecolor='black', zorder=6)
    ax.set_xlabel('p (m)'); ax.set_ylabel(r'$\dot p$ (m/s)')
    ax.set_title('Cart phase portrait', fontweight='bold')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

    fig.suptitle(f'Stage 2 HOCBF (eq 18) — CartPole — {ckpt_prefix}',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    out = Path(output_dir) / f'{ckpt_prefix}_stage2_hocbf.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(npz_path=None, checkpoint_dir='./checkpoint', results_dir='./results',
        ckpt_prefix=None, hidden_dim=128, lyap_type='warped', stage1_alpha=0.01,
        num_var=4, n_iters=300, lr=0.01, train_batch=256,
        dt_override=None, n_steps=1000, w_slack=100.0,
        x0_phys=None, no_train=False, device='cpu'):

    print(f"\n{'='*70}\nStage 2 HOCBF (eq 18) — CartPole\n{'='*70}")

    d = load_cartpole_raw(npz_path)
    norm_std = d['positions'].std(axis=0) + 1e-8
    goal_norm = d['goal'] / norm_std
    p_max_norm     = d['p_max']     / norm_std[0]
    theta_max_norm = d['theta_max'] / norm_std[1]
    state_dim = d['state_dim']
    dt = float(dt_override) if dt_override is not None else d['dt']

    print(f"  p_max={d['p_max']} (norm {p_max_norm:.3f}), "
          f"θ_max={d['theta_max']} (norm {theta_max_norm:.3f}), dt={dt}")

    f_theta, V_phi, ckpt_prefix, _ = load_trained_models(
        ckpt_prefix, checkpoint_dir, device=device,
        hidden_dim=hidden_dim, lyap_type=lyap_type,
        state_dim=state_dim, alpha=stage1_alpha)
    print(f"  Loaded: {ckpt_prefix}")

    halfspaces = build_halfspaces(p_max_norm, theta_max_norm, state_dim=state_dim)

    # Stage 2a
    if no_train:
        # Fixed defaults (paper-style α values)
        k1_list = np.array([5.0] * len(halfspaces))
        k2_list = np.array([5.0] * len(halfspaces))
        eps_val = 1.0
        print("  --no-train: using default k1=k2=5, eps=1")
    else:
        pos_norm = torch.tensor(d['positions'] / norm_std,
                                dtype=torch.float32, device=device)
        k1_list, k2_list, eps_val = train_hocbf_params(
            f_theta, V_phi, pos_norm, goal_norm, halfspaces,
            num_var=num_var, n_iters=n_iters, lr=lr,
            batch_size=train_batch, w_slack=w_slack, device=device)
        np.savez(f'{results_dir}/{ckpt_prefix}_stage2_hocbf_params.npz',
                 k1=k1_list, k2=k2_list, eps=np.array([eps_val]))

    # Stage 2b — rollout
    if x0_phys is None:
        x0_phys = np.array([0.8 * d['p_max'], 0.5 * d['theta_max'], 0.0, 0.0])
    x0_norm = np.asarray(x0_phys, dtype=float) / norm_std
    print(f"\n  [Stage 2b] Rollout from x0_phys={np.asarray(x0_phys).round(3)}")

    common = dict(dt=dt, n_steps=n_steps, w_slack=w_slack, device=device,
                  num_var=num_var,
                  k1_list=k1_list.tolist(), k2_list=k2_list.tolist(),
                  eps_val=eps_val)

    print("  [1/2] Baseline (no QP)...")
    res_bl = rollout_hocbf(f_theta, V_phi, x0_norm, goal_norm, halfspaces,
                           use_hocbf=False, **common)
    print(f"       steps={res_bl['n_steps']}")

    print("  [2/2] HOCBF (eq 18) with learned (k1, k2)...")
    res_hc = rollout_hocbf(f_theta, V_phi, x0_norm, goal_norm, halfspaces,
                           use_hocbf=True, **common)
    print(f"       steps={res_hc['n_steps']}, feas={res_hc['feasible_rate']:.1%}")

    # --- Metrics ---
    print(f"\n  {'Method':<10} {'Steps':>6} {'Final |x|':>11} "
          f"{'Feas%':>7} {'min ψ₁':>10} {'p viol':>8} {'θ viol':>8} "
          f"{'max ‖θ drift‖':>15}")
    for lbl, res in [('Baseline', res_bl), ('HOCBF', res_hc)]:
        fx = np.linalg.norm(res['trajectory'][-1] * norm_std)
        traj_phys = res['trajectory'] * norm_std
        p_v = int(np.sum(np.abs(traj_phys[:, 0]) > d['p_max']))
        t_v = int(np.sum(np.abs(traj_phys[:, 1]) > d['theta_max']))
        psi_min = res['psi1_min_history'].min() if len(res['psi1_min_history']) else 0
        drift_max = res['theta_drift_history'].max() if len(res['theta_drift_history']) else 0
        print(f"  {lbl:<10} {res['n_steps']:>6} {fx:>11.4f} "
              f"{res['feasible_rate']:>6.1%} {psi_min:>10.4f} "
              f"{p_v:>8} {t_v:>8} {drift_max:>15.6f}")

    # Plots
    results = {'Baseline': res_bl, 'HOCBF': res_hc}
    plot_results_hocbf(results, halfspaces, norm_std, dt,
                       d['p_max'], d['theta_max'], results_dir, ckpt_prefix)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Stage 2 HOCBF (Xiao et al. eq 18) for CartPole')
    parser.add_argument('--npz-path', type=str, default=None)
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoint')
    parser.add_argument('--results-dir', type=str, default='./results')
    parser.add_argument('--ckpt-prefix', type=str, default=None)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--lyap-type', type=str, default='warped',
                        choices=list(LYAP_CLASSES.keys()))
    parser.add_argument('--stage1-alpha', type=float, default=0.01)

    parser.add_argument('--num-var', type=int, default=4)
    parser.add_argument('--n-iters', type=int, default=300)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--train-batch', type=int, default=256)

    parser.add_argument('--dt', type=float, default=None)
    parser.add_argument('--n-steps', type=int, default=1000)
    parser.add_argument('--w-slack', type=float, default=100.0)
    parser.add_argument('--x0', type=float, nargs=4, default=None,
                        metavar=('P', 'THETA', 'P_DOT', 'THETA_DOT'))
    parser.add_argument('--no-train', action='store_true',
                        help='Skip Stage 2a training; use defaults')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    run(npz_path=args.npz_path,
        checkpoint_dir=args.checkpoint_dir, results_dir=args.results_dir,
        ckpt_prefix=args.ckpt_prefix, hidden_dim=args.hidden_dim,
        lyap_type=args.lyap_type, stage1_alpha=args.stage1_alpha,
        num_var=args.num_var, n_iters=args.n_iters, lr=args.lr,
        train_batch=args.train_batch,
        dt_override=args.dt, n_steps=args.n_steps, w_slack=args.w_slack,
        x0_phys=args.x0, no_train=args.no_train, device=device)
