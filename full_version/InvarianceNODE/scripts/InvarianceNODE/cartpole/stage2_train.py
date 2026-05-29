"""
Stage 2 for CartPole: Learn CBF/CLF class-K parameters via differentiable QP.

Same two-stage pipeline as Xiao et al. §4.3 / lasa/stage2_train.py, but:
  - Safety "obstacles" are halfspaces  |p| ≤ p_max  and  |θ| ≤ θ_max,
    not circles. Each halfspace h(x) = c - aᵀx ≥ 0, grad_h = -a.
  - 4 CBF constraints (±p, ±θ) plus one CLF on V_phi(x, goal).

Pipeline:
  Stage 2a:  freeze (f_theta, V_phi) from Stage 1; learn α_cbf (one per halfspace)
             and c_V via differentiable QP (qpth).  Loss = ||W - W_ref||² + w_slack·δ².
  Stage 2b:  roll out with learned params using cvxpy QP at each step.

Usage:
    python stage2_train.py --ckpt-prefix cartpole_warped_h128_proj_a0.01_e3000_lr0.001
    python stage2_train.py --no-safety     # sanity check without CBF+CLF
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
from data import load_cartpole, load_cartpole_raw


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_trained_models(ckpt_prefix, checkpoint_dir, device='cpu',
                        hidden_dim=128, lyap_type='warped', state_dim=4,
                        alpha=0.01):
    """Load Stage 1 f_theta, V_phi, meta. Mirrors lasa/stage2_train.load_trained_models."""
    f_theta = NeuralODE(state_dim=state_dim, hidden_dim=hidden_dim).to(device)
    V_cls = LYAP_CLASSES[lyap_type]
    V_phi = V_cls(input_dim=state_dim,
                  hidden_dims=[hidden_dim, hidden_dim]).to(device)

    # Auto-detect prefix if not given
    if ckpt_prefix is None:
        import glob
        pattern = f'{checkpoint_dir}/cartpole_{lyap_type}_h{hidden_dim}_*_ode.pt'
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f'No checkpoint found matching {pattern}')
        ckpt_prefix = Path(matches[-1]).stem.replace('_ode', '')
        print(f"  Auto-detected checkpoint: {ckpt_prefix}")

    # Enable projection before loading so V_phi.* keys (if any) land correctly
    dummy_goal = torch.zeros(state_dim, device=device)
    f_theta.enable_projection(V_phi, dummy_goal, alpha=alpha)
    f_theta.load_state_dict(torch.load(
        f'{checkpoint_dir}/{ckpt_prefix}_ode.pt', map_location=device))
    V_phi.load_state_dict(torch.load(
        f'{checkpoint_dir}/{ckpt_prefix}_lyapunov.pt', map_location=device))
    f_theta.disable_projection()   # Stage 2 uses raw f_hat
    f_theta.eval(); V_phi.eval()

    meta = np.load(f'{checkpoint_dir}/{ckpt_prefix}_meta.npz', allow_pickle=True)
    return f_theta, V_phi, ckpt_prefix, meta


def build_halfspaces(p_max_norm, theta_max_norm, state_dim=4):
    """Four halfspace constraints on the normalized state:
        a^T x <= c  with h(x) = c - a^T x,  grad_h = -a.
    Order: +p, -p, +theta, -theta.
    """
    hs = []
    for axis, bound in [(0, p_max_norm), (1, theta_max_norm)]:
        for sign in (+1.0, -1.0):
            a = np.zeros(state_dim); a[axis] = sign
            hs.append({'normal': a, 'offset': float(bound),
                       'axis': axis, 'sign': sign})
    return hs


def extract_penultimate(f_theta, x):
    """z = output just before the final linear layer (for Stage 2 W modification)."""
    layers = list(f_theta.net.children())
    z = x
    for layer in layers[:-1]:
        z = layer(z)
    return z


# ---------------------------------------------------------------------------
# Stage 2a — Train class-K params through a differentiable QP
# ---------------------------------------------------------------------------

def train_class_k_params(f_theta, V_phi, positions, goal, halfspaces,
                         num_var=4, n_iters=300, lr=0.01,
                         batch_size=256, w_slack=100.0,
                         stage1_alpha=0.01, device='cpu'):
    """
    Learn (alpha_cbf[n_hs], c_V) so that the last-layer modification is minimal
    while CBF + CLF are satisfied on average. Each param is softplus/sigmoid-bounded.
    """
    for p in f_theta.parameters(): p.requires_grad = False
    for p in V_phi.parameters():   p.requires_grad = False

    last_layer = list(f_theta.net.children())[-1]
    W_full = last_layer.weight.detach()       # (state_dim, hidden_dim)
    b_full = last_layer.bias.detach()         # (state_dim,)
    state_dim, hidden_dim = W_full.shape
    num_var = min(num_var, hidden_dim)

    n_hs = len(halfspaces)
    if not isinstance(positions, torch.Tensor):
        positions = torch.tensor(positions, dtype=torch.float32, device=device)
    goal_t = torch.tensor(goal, dtype=torch.float32, device=device) \
        if not isinstance(goal, torch.Tensor) else goal.to(device)

    # Pre-stack halfspace tensors: normals (n_hs, state_dim), offsets (n_hs,)
    hs_normal = torch.tensor(np.stack([h['normal'] for h in halfspaces]),
                             dtype=torch.float32, device=device)
    hs_offset = torch.tensor([h['offset'] for h in halfspaces],
                             dtype=torch.float32, device=device)

    raw_alpha = nn.Parameter(torch.zeros(n_hs, device=device))
    raw_c_V   = nn.Parameter(torch.zeros(1,    device=device))
    optimizer = torch.optim.Adam([raw_alpha, raw_c_V], lr=lr)

    chosen = list(range(num_var))
    W_chosen_ref = W_full[:, chosen]              # (state_dim, num_var)
    w_ref = W_chosen_ref.reshape(-1)              # row-major: (state_dim * num_var,)
    W_rest = W_full.clone(); W_rest[:, chosen] = 0

    d = state_dim * num_var          # number of free W entries
    nz = d + 1                       # + delta slack
    n_ineq = n_hs + 2                # n_hs CBFs + CLF + δ≥0

    print(f"\n  [Stage 2a] num_var={num_var}, nz={nz}, n_ineq={n_ineq}, "
          f"batch={batch_size}, n_hs={n_hs}")

    for itr in range(n_iters):
        optimizer.zero_grad()

        alpha_cbf = 40.0 * torch.sigmoid(raw_alpha) + 1.0     # range [1, 41]
        c_V_val   = stage1_alpha * torch.sigmoid(raw_c_V)     # range (0, stage1_alpha)

        idx = torch.randint(0, len(positions), (batch_size,))
        x_batch = positions[idx]
        B = x_batch.shape[0]

        with torch.no_grad():
            z = extract_penultimate(f_theta, x_batch)         # (B, hidden_dim)
        z_chosen = z[:, chosen]                               # (B, num_var)
        rest = z @ W_rest.T + b_full                          # (B, state_dim)

        # --- Q, p for ||w - w_ref||^2 + w_slack * delta^2 ---
        Q_diag = torch.ones(nz, device=device)
        Q_diag[-1] = w_slack
        Q = (2.0 * torch.diag(Q_diag)).unsqueeze(0).expand(B, nz, nz).contiguous()
        x_ref = torch.zeros(nz, device=device)
        x_ref[:d] = w_ref
        p_lin = (-2.0 * Q_diag * x_ref).unsqueeze(0).expand(B, nz).contiguous()

        # --- Build G, h for each CBF (halfspace) + CLF + delta>=0 ---
        G_list, h_list = [], []

        # CBF per halfspace: grad_h · (W z + b) + α h ≥ 0
        # grad_h = -a. Expanding: -a^T (W@z + b) + α(c - a^T x) ≥ 0
        # Split chosen/rest: -[a^T W_chosen z_chosen + a^T rest] + α(c - a^T x) ≥ 0
        # coeff for w_flat[i*num_var + j] is (grad_h)_i * z_chosen[j] = -a_i * z_chosen[j]
        a_T_x = x_batch @ hs_normal.T                         # (B, n_hs)
        h_vals = hs_offset.unsqueeze(0) - a_T_x               # (B, n_hs)
        a_T_rest = rest @ hs_normal.T                         # (B, n_hs)

        for oi in range(n_hs):
            a = hs_normal[oi]                                 # (state_dim,)
            grad_h = -a                                       # (state_dim,)
            # coeff[b, i*num_var + j] = grad_h[i] * z_chosen[b, j]
            coeff = (grad_h.unsqueeze(0).unsqueeze(-1)        # (1, state_dim, 1)
                     * z_chosen.unsqueeze(1)).reshape(B, d)   # (B, state_dim*num_var)
            G_row = torch.zeros(B, 1, nz, device=device)
            G_row[:, 0, :d] = -coeff                          # flip for <= form
            # grad_h · rest = -a · rest  ⇒ = -a_T_rest[:, oi]
            h_row = alpha_cbf[oi] * h_vals[:, oi] + (-a_T_rest[:, oi])
            G_list.append(G_row); h_list.append(h_row.unsqueeze(1))

        # CLF: grad_V · (W z + b) + c_V · V ≤ δ
        x_grad = x_batch.detach().clone().requires_grad_(True)
        V = V_phi(x_grad, goal_t.unsqueeze(0).expand(B, -1))
        grad_V = torch.autograd.grad(V.sum(), x_grad)[0].detach()  # (B, state_dim)
        V_det = V.detach().squeeze(-1)                             # (B,)

        coeff_V = (grad_V.unsqueeze(-1)                      # (B, state_dim, 1)
                   * z_chosen.unsqueeze(1)).reshape(B, d)
        G_clf = torch.zeros(B, 1, nz, device=device)
        G_clf[:, 0, :d] = coeff_V
        G_clf[:, 0, -1] = -1.0                               # - delta
        h_clf = -(grad_V * rest).sum(dim=1) - c_V_val.squeeze() * V_det
        G_list.append(G_clf); h_list.append(h_clf.unsqueeze(1))

        # delta >= 0  ⇒  -delta <= 0
        G_delta = torch.zeros(B, 1, nz, device=device)
        G_delta[:, 0, -1] = -1.0
        h_delta = torch.zeros(B, 1, device=device)
        G_list.append(G_delta); h_list.append(h_delta)

        G = torch.cat(G_list, dim=1).contiguous()
        h = torch.cat(h_list, dim=1).contiguous()
        e = torch.empty(0, device=device)

        try:
            sol = QPFunction(verbose=-1, solver=QPSolvers.PDIPM_BATCHED)(
                Q, p_lin, G, h, e, e)
        except Exception as ex:
            print(f"  Iter {itr}: QP failed ({ex}), skipping")
            continue

        w_sol = sol[:, :d]; delta_sol = sol[:, -1:]
        loss_w = torch.mean((w_sol - w_ref.unsqueeze(0)) ** 2)
        loss_delta = torch.mean(delta_sol ** 2)
        loss = loss_w + w_slack * loss_delta

        loss.backward()
        optimizer.step()

        if itr % 50 == 0:
            a_now = (40.0 * torch.sigmoid(raw_alpha) + 1.0).detach().cpu().numpy()
            c_now = (stage1_alpha * torch.sigmoid(raw_c_V)).detach().cpu().item()
            print(f"  Iter {itr:4d}: loss={loss.item():.6f} "
                  f"(w={loss_w.item():.4f}, δ={loss_delta.item():.4f}), "
                  f"α_cbf={np.round(a_now, 2)}, c_V={c_now:.4f}")

    alpha_final = (40.0 * torch.sigmoid(raw_alpha) + 1.0).detach().cpu().numpy()
    c_V_final = (stage1_alpha * torch.sigmoid(raw_c_V)).detach().cpu().item()
    print(f"\n  Learned: α_cbf={np.round(alpha_final, 3)}, c_V={c_V_final:.4f}")
    return alpha_final, c_V_final


# ---------------------------------------------------------------------------
# Stage 2b — Rollout with cvxpy QP
# ---------------------------------------------------------------------------

def solve_qp_cvx(z, W_orig, b_orig, x, halfspaces,
                 grad_V=None, V_val=None,
                 alpha_cbf_list=None, c_V=1.0, w_slack=100.0,
                 use_cbf=True, use_clf=True):
    """Per-step QP: minimally modify (W, b) subject to CBF (halfspaces) + CLF."""
    import cvxpy as cp
    state_dim, hidden_dim = W_orig.shape
    W = cp.Variable((state_dim, hidden_dim))
    b = cp.Variable(state_dim)
    delta = cp.Variable()

    objective = cp.Minimize(
        cp.sum_squares(W - W_orig)
        + cp.sum_squares(b - b_orig)
        + w_slack * cp.square(delta))
    constraints = [delta >= 0]

    if use_cbf:
        for i, hs in enumerate(halfspaces):
            a = hs['normal']; c = hs['offset']
            h_val = float(c - a @ x)
            grad_h = -a
            alpha = alpha_cbf_list[i] if alpha_cbf_list is not None else 1.0
            constraints.append(grad_h @ (W @ z + b) + alpha * h_val >= 0)

    if use_clf and grad_V is not None:
        constraints.append(grad_V @ (W @ z + b) + c_V * V_val <= delta)

    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)
    except cp.SolverError:
        prob.solve(solver=cp.SCS, verbose=False)

    if prob.status in ('optimal', 'optimal_inaccurate'):
        return W.value, b.value, float(delta.value), True
    return W_orig.copy(), b_orig.copy(), 0.0, False


def rollout(f_theta, V_phi, x0_norm, goal_norm, halfspaces,
            alpha_cbf_list, c_V, dt=0.01, n_steps=500,
            w_slack=100.0, use_cbf=True, use_clf=True, device='cpu'):
    """Euler rollout. Returns trajectory + diagnostics."""
    last_layer = list(f_theta.net.children())[-1]
    W_orig = last_layer.weight.detach().cpu().numpy()
    b_orig = last_layer.bias.detach().cpu().numpy()
    goal_t = torch.tensor(goal_norm, dtype=torch.float32, device=device)

    traj = [x0_norm.copy()]
    V_hist, delta_hist, W_mod_hist = [], [], []
    feasible = 0
    x = x0_norm.copy()
    need_qp = use_cbf or use_clf

    for _ in range(n_steps):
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

            W_mod, b_mod, delta, feas = solve_qp_cvx(
                z_np, W_orig, b_orig, x, halfspaces,
                grad_V=grad_V_np if use_clf else None,
                V_val=V_val if use_clf else None,
                alpha_cbf_list=alpha_cbf_list, c_V=c_V, w_slack=w_slack,
                use_cbf=use_cbf, use_clf=use_clf)
            x_dot = W_mod @ z_np + b_mod
            feasible += int(feas)
            delta_hist.append(delta)
            W_mod_hist.append(np.linalg.norm(W_mod - W_orig))
        else:
            with torch.no_grad():
                x_dot = f_theta(None, x_t).squeeze(0).cpu().numpy()
                V_val = V_phi(x_t, goal_t.unsqueeze(0)).item()

        x = x + x_dot * dt
        traj.append(x.copy())
        V_hist.append(V_val)

        if np.linalg.norm(x - goal_norm) < 0.01:
            break

    n = len(V_hist)
    return {
        'trajectory': np.array(traj),
        'V_history': np.array(V_hist),
        'delta_history': np.array(delta_hist) if delta_hist else np.zeros(n),
        'W_mod_history': np.array(W_mod_hist) if W_mod_hist else np.zeros(n),
        'feasible_rate': feasible / max(n, 1) if need_qp else 1.0,
        'n_steps': n,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_results(results, halfspaces, norm_std, dt,
                 output_dir, ckpt_prefix):
    """Plot 4-state time series + Lyapunov + QP diagnostics. Un-normalize for plots."""
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    colors = {'Baseline': 'blue', 'CBF only': 'orange', 'CBF + CLF': 'green'}
    labels_phys = [r'$p$ (m)', r'$\theta$ (rad)', r'$\dot p$ (m/s)',
                   r'$\dot\theta$ (rad/s)']

    fig, axes = plt.subplots(2, 3, figsize=(20, 10))

    # Panels 0-3: per-state time series (un-normalized) with safety bounds
    for i in range(4):
        ax = axes[i // 2, i % 2]
        for lbl, res in results.items():
            traj_phys = res['trajectory'] * norm_std
            t = np.arange(len(traj_phys)) * dt
            ax.plot(t, traj_phys[:, i], color=colors[lbl], lw=1.8,
                    alpha=0.9, label=lbl)
        # Overlay safety bounds for p, theta
        for hs in halfspaces:
            if hs['axis'] == i:
                phys_bound = hs['offset'] * norm_std[i]
                ax.axhline(y=hs['sign'] * phys_bound, color='r', ls=':',
                           lw=1.2, alpha=0.6)
        ax.axhline(0, color='k', ls='-', lw=0.5, alpha=0.3)
        ax.set_xlabel('t (s)'); ax.set_ylabel(labels_phys[i])
        ax.grid(True, alpha=0.3)
        if i == 0: ax.legend(fontsize=9)

    # Panel 4: Lyapunov value
    ax = axes[0, 2]
    for lbl, res in results.items():
        ax.semilogy(np.arange(len(res['V_history'])) * dt,
                    res['V_history'] + 1e-10,
                    color=colors[lbl], lw=1.8, label=lbl)
    ax.set_xlabel('t (s)'); ax.set_ylabel(r'$V_\phi(x)$ (log)')
    ax.set_title('Lyapunov value', fontweight='bold')
    ax.grid(True, alpha=0.3, which='both'); ax.legend(fontsize=9)

    # Panel 5: QP modification magnitude
    ax = axes[1, 2]
    for lbl, res in results.items():
        if res['W_mod_history'].any():
            ax.semilogy(np.arange(len(res['W_mod_history'])) * dt,
                        res['W_mod_history'] + 1e-12,
                        color=colors[lbl], lw=1.8,
                        label=f'{lbl} (feas={res["feasible_rate"]:.0%})')
    ax.set_xlabel('t (s)'); ax.set_ylabel(r'$\|\Delta W\|$ (log)')
    ax.set_title('QP modification magnitude', fontweight='bold')
    ax.grid(True, alpha=0.3, which='both'); ax.legend(fontsize=9)

    fig.suptitle(f'Stage 2 (learned params) — CartPole — {ckpt_prefix}',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    out = Path(output_dir) / f'{ckpt_prefix}_stage2.png'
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
        x0_phys=None, no_safety=False, device='cpu'):

    print(f"\n{'='*70}\nStage 2 — CartPole\n{'='*70}")

    d = load_cartpole_raw(npz_path)
    norm_std = d['positions'].std(axis=0) + 1e-8
    goal_norm = d['goal'] / norm_std
    p_max_norm     = d['p_max']     / norm_std[0]
    theta_max_norm = d['theta_max'] / norm_std[1]
    state_dim = d['state_dim']
    dt = float(dt_override) if dt_override is not None else d['dt']

    print(f"  p_max={d['p_max']} (norm {p_max_norm:.3f}), "
          f"θ_max={d['theta_max']} (norm {theta_max_norm:.3f}), dt={dt}")

    f_theta, V_phi, ckpt_prefix, meta = load_trained_models(
        ckpt_prefix, checkpoint_dir, device=device,
        hidden_dim=hidden_dim, lyap_type=lyap_type,
        state_dim=state_dim, alpha=stage1_alpha)
    print(f"  Loaded: {ckpt_prefix}")

    halfspaces = build_halfspaces(p_max_norm, theta_max_norm, state_dim=state_dim)

    if no_safety:
        learned_alpha = np.array([1.0] * len(halfspaces))
        learned_c_V = stage1_alpha * 0.5
        print("  --no-safety: skipping Stage 2a, using defaults.")
    else:
        # Need torch tensors for Stage 2a
        pos_norm = torch.tensor(d['positions'] / norm_std,
                                dtype=torch.float32, device=device)
        learned_alpha, learned_c_V = train_class_k_params(
            f_theta, V_phi, pos_norm, goal_norm, halfspaces,
            num_var=num_var, n_iters=n_iters, lr=lr,
            batch_size=train_batch, w_slack=w_slack,
            stage1_alpha=stage1_alpha, device=device)
        np.savez(f'{results_dir}/{ckpt_prefix}_stage2_params.npz',
                 alpha_cbf=learned_alpha, c_V=np.array([learned_c_V]))

    # --- Rollout ---
    if x0_phys is None:
        # Default: start near the safety boundary for p to stress-test CBF
        x0_phys = np.array([0.8 * d['p_max'], 0.5 * d['theta_max'], 0.0, 0.0])
    else:
        x0_phys = np.asarray(x0_phys, dtype=float)
    x0_norm = x0_phys / norm_std
    print(f"\n  [Stage 2b] Rollout from x0_phys={x0_phys.round(3)}, "
          f"x0_norm={x0_norm.round(3)}")

    alpha_list = learned_alpha.tolist()
    common = dict(dt=dt, n_steps=n_steps, w_slack=w_slack, device=device,
                  alpha_cbf_list=alpha_list, c_V=learned_c_V)

    print("  [1/3] Baseline (no CBF/CLF)...")
    res_bl = rollout(f_theta, V_phi, x0_norm, goal_norm, halfspaces,
                     use_cbf=False, use_clf=False, **common)
    print(f"       steps={res_bl['n_steps']}")

    print("  [2/3] CBF only...")
    res_cbf = rollout(f_theta, V_phi, x0_norm, goal_norm, halfspaces,
                      use_cbf=True, use_clf=False, **common)
    print(f"       steps={res_cbf['n_steps']}, feas={res_cbf['feasible_rate']:.1%}")

    print("  [3/3] CBF + CLF...")
    res_full = rollout(f_theta, V_phi, x0_norm, goal_norm, halfspaces,
                       use_cbf=True, use_clf=True, **common)
    print(f"       steps={res_full['n_steps']}, feas={res_full['feasible_rate']:.1%}")

    # --- Metrics ---
    print(f"\n  {'Method':<15} {'Steps':>6} {'Final |x|':>12} "
          f"{'Feas%':>7} {'||ΔW|| avg':>12} {'p viol':>8} {'θ viol':>8}")
    for lbl, res in [('Baseline', res_bl), ('CBF only', res_cbf),
                     ('CBF + CLF', res_full)]:
        final_norm = np.linalg.norm(res['trajectory'][-1] * norm_std)
        am = res['W_mod_history'].mean() if res['W_mod_history'].any() else 0.0
        # Count safety violations in physical units
        traj_phys = res['trajectory'] * norm_std
        p_viol = int(np.sum(np.abs(traj_phys[:, 0]) > d['p_max']))
        th_viol = int(np.sum(np.abs(traj_phys[:, 1]) > d['theta_max']))
        print(f"  {lbl:<15} {res['n_steps']:>6} {final_norm:>12.4f} "
              f"{res['feasible_rate']:>6.1%} {am:>12.6f} "
              f"{p_viol:>8} {th_viol:>8}")

    # --- Plots ---
    results = {'Baseline': res_bl, 'CBF only': res_cbf, 'CBF + CLF': res_full}
    plot_results(results, halfspaces, norm_std, dt, results_dir, ckpt_prefix)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Stage 2: Train CBF-CLF params for CartPole via diff QP')
    parser.add_argument('--npz-path', type=str, default=None)
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoint')
    parser.add_argument('--results-dir', type=str, default='./results')
    parser.add_argument('--ckpt-prefix', type=str, default=None,
                        help='Stage 1 prefix (auto-detected if omitted)')
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--lyap-type', type=str, default='warped',
                        choices=list(LYAP_CLASSES.keys()))
    parser.add_argument('--stage1-alpha', type=float, default=0.01)

    parser.add_argument('--num-var', type=int, default=4)
    parser.add_argument('--n-iters', type=int, default=300)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--train-batch', type=int, default=256)

    parser.add_argument('--dt', type=float, default=None,
                        help='Override rollout timestep (default: training dt)')
    parser.add_argument('--n-steps', type=int, default=1000)
    parser.add_argument('--w-slack', type=float, default=100.0)
    parser.add_argument('--x0', type=float, nargs=4, default=None,
                        metavar=('P', 'THETA', 'P_DOT', 'THETA_DOT'),
                        help='Initial physical state (default: near p boundary)')
    parser.add_argument('--no-safety', action='store_true',
                        help='Skip Stage 2a training; use default class-K params')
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
        x0_phys=args.x0, no_safety=args.no_safety, device=device)
