"""
Combined Stage 1 + Stage 2 Alternating Trainer (Xiao et al. 2023, Section 4.3).

Alternates between:
  Stage A — train Neural ODE f_theta (+ ICNN Lyapunov V_phi) on demonstrations.
  Stage B — freeze the network and train the CBF/CLF class-K parameters
            (alpha_cbf, c_V) through a differentiable QP (qpth).

Setting --n-outer 1 recovers the sequential pipeline (train.py then stage2_train.py).
Setting --n-outer > 1 lets class-K params co-adapt to the network across rounds.

Usage:
  python train_combined.py --shape Angle --projection --alpha 0.01 \
      --n-outer 3 --epochs-per-outer 2000 --qp-iters-per-outer 200
"""

import argparse
import copy
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qpth.qp import QPFunction, QPSolvers

from model import NeuralODE, ICNN, PICNN, PosDefICNN, WarpedICNN
from data_loader.data import load_lasa_numpy, load_lasa_raw
from stage2_train import (
    get_normalization_params, place_obstacles, extract_penultimate,
    rollout, plot_results,
)


# ---------------------------------------------------------------------------
# OOD obstacle placement — for CBF vs CBF+CLF comparison
# ---------------------------------------------------------------------------

def place_obstacles_ood(shape_name, data_dir=None, fracs=(1/3, 2/3),
                        radius_frac=0.10, offset_frac=0.06):
    """Offset obstacles perpendicular to the demo tangent, outward from the
    demo bundle.

    demo grazes the obstacle on one side (offset < radius), so CBF deflects
    the trajectory to the OPPOSITE side — away from training data. There the
    network's flow is unreliable, so CBF-only may stall/drift while CBF+CLF
    pulls back to the goal via grad V.
    """
    demos_pos, _, _, _ = load_lasa_raw(shape_name, data_dir)
    mean, std = get_normalization_params(shape_name, data_dir)
    ref_traj = demos_pos[0]
    all_pos = np.vstack(demos_pos)
    centroid = all_pos.mean(axis=0)
    bbox_diag = np.linalg.norm(all_pos.max(axis=0) - all_pos.min(axis=0))
    radius_raw = radius_frac * bbox_diag
    offset_raw = offset_frac * bbox_diag

    obstacles = []
    for frac in fracs:
        idx = min(int(len(ref_traj) * frac), len(ref_traj) - 1)
        pt = ref_traj[idx]
        j_next = min(idx + 3, len(ref_traj) - 1)
        j_prev = max(idx - 3, 0)
        tangent = ref_traj[j_next] - ref_traj[j_prev]
        tangent = tangent / (np.linalg.norm(tangent) + 1e-8)
        perp = np.array([-tangent[1], tangent[0]])
        if np.dot(pt - centroid, perp) < 0:
            perp = -perp  # pick the side pointing away from demo bundle
        center_raw = pt + offset_raw * perp
        center_norm = (center_raw - mean) / std
        radius_norm = radius_raw / np.mean(std)
        obstacles.append({'center': center_norm, 'radius': radius_norm,
                          'center_raw': center_raw, 'radius_raw': radius_raw})
    return obstacles


# ---------------------------------------------------------------------------
# Stage A: Neural ODE training step
# ---------------------------------------------------------------------------

def _stage_A_step(f_theta, V_phi, optimizer_A, positions, velocities, goal,
                  n_epochs, *,
                  use_projection=True, alpha=0.01,
                  lambda_lyap=0.1, kappa=1.0, adaptive_lambda=True,
                  lambda_lyap_state=None,
                  smooth_v=0.0, lambda_proj=0.0, n_off_demo=256,
                  device='cpu', log_prefix='    [Stage A]',
                  save_dir=None, save_prefix=None,
                  best_state=None, save_check_every=100,
                  global_epoch_offset=0):
    """Train f_theta (+ V_phi) for n_epochs. Mirrors train.train_stage1's inner loop.

    Returns a dict with the final epoch's metrics. `lambda_lyap_state` (a
    mutable dict) carries the adaptive lambda across calls in penalty mode.
    """
    if lambda_lyap_state is None:
        lambda_lyap_state = {'value': lambda_lyap}
    history = {'L_task': [], 'L_lyap': [], 'violation_rate': [], 'lambda': []}

    do_best_save = save_dir is not None and save_prefix is not None
    if best_state is None:
        best_state = {'best_loss': float('inf'), 'best_epoch': -1}

    for epoch in range(n_epochs):
        global_epoch = global_epoch_offset + epoch
        optimizer_A.zero_grad()

        if use_projection:
            x = positions.detach().requires_grad_(True)
            x_dot_pred = f_theta(None, x)  # projection happens inside forward()
            L_task = ((x_dot_pred - velocities) ** 2).mean()

            L_smooth = torch.tensor(0.0, device=device)
            if smooth_v > 0:
                V_SCALE = 0.01
                succ_x = (positions + V_SCALE * velocities).detach().requires_grad_(True)
                V_now = V_phi(positions.detach().requires_grad_(True), goal)
                V_succ = V_phi(succ_x, goal)
                L_smooth = (V_succ - V_now.detach()).clamp(min=0).mean()

            L_proj_val = torch.tensor(0.0, device=device)
            if lambda_proj > 0:
                def _corr(pts):
                    pts = pts.detach().requires_grad_(True)
                    f_hat = f_theta.net(pts)
                    Vx = V_phi(pts, goal)
                    gV = torch.autograd.grad(Vx.sum(), pts, create_graph=True)[0]
                    gV_dot_f = (gV * f_hat).sum(dim=1, keepdim=True)
                    gV_norm_sq = (gV ** 2).sum(dim=1, keepdim=True)
                    correction = gV * F.relu(gV_dot_f + alpha * Vx) / (gV_norm_sq + 1e-8)
                    return (correction ** 2).sum(dim=-1).mean()

                margin = 0.3
                x_min = positions[:, 0].min() - margin
                x_max = positions[:, 0].max() + margin
                y_min = positions[:, 1].min() - margin
                y_max = positions[:, 1].max() + margin
                x_off = torch.rand(n_off_demo, 2, device=device)
                x_off[:, 0] = x_off[:, 0] * (x_max - x_min) + x_min
                x_off[:, 1] = x_off[:, 1] * (y_max - y_min) + y_min
                L_proj_val = _corr(positions) + _corr(x_off)

            loss = L_task + smooth_v * L_smooth + lambda_proj * L_proj_val
            loss.backward()
            optimizer_A.step()

            x_mon = positions.detach().requires_grad_(True)
            Vx_mon = V_phi(x_mon, goal)
            gV_mon = torch.autograd.grad(Vx_mon.sum(), x_mon, create_graph=False)[0]
            with torch.no_grad():
                fx_raw = f_theta.net(positions)
                raw_violation = (gV_mon * fx_raw).sum(dim=1) + alpha * Vx_mon.squeeze()
                after_proj = raw_violation - F.relu(raw_violation)
                vr = (after_proj > 1e-4).float().mean().item()

            history['L_task'].append(L_task.item())
            history['L_lyap'].append(L_smooth.item())
            history['violation_rate'].append(vr)
            history['lambda'].append(smooth_v)

            if epoch % 100 == 0:
                extra = f", L_smooth={L_smooth.item():.6f}" if smooth_v > 0 else ""
                if lambda_proj > 0:
                    extra += f", L_proj={L_proj_val.item():.6f}"
                print(f"{log_prefix} epoch {epoch:5d}: L_task={L_task.item():.6f}, "
                      f"viol={vr:.1%}{extra}")

        else:
            x_dot_pred = f_theta(None, positions)
            L_task = ((x_dot_pred - velocities) ** 2).mean()

            x_lyap = positions.detach().requires_grad_(True)
            V = V_phi(x_lyap, goal)
            grad_V = torch.autograd.grad(V.sum(), x_lyap, create_graph=True)[0]
            x_dot = f_theta(None, x_lyap)
            V_dot = (grad_V * x_dot).sum(dim=-1, keepdim=True)

            violations = V_dot + kappa * V
            L_lyap = F.relu(violations).mean()

            cur = lambda_lyap_state['value']
            if adaptive_lambda:
                violation_rate = (violations > 0).float().mean().item()
                warmup_done = epoch > n_epochs // 5
                if not warmup_done and violation_rate < 0.3:
                    cur *= 0.999
                elif warmup_done and violation_rate > 0.1:
                    cur *= 1.001
                cur = max(0.01, min(cur, 10.0))
                lambda_lyap_state['value'] = cur

            loss = L_task + cur * L_lyap
            loss.backward()
            optimizer_A.step()

            vr = (violations.detach() > 0).float().mean().item()
            history['L_task'].append(L_task.item())
            history['L_lyap'].append(L_lyap.item())
            history['violation_rate'].append(vr)
            history['lambda'].append(cur)

            if epoch % 100 == 0:
                print(f"{log_prefix} epoch {epoch:5d}: L_task={L_task.item():.6f}, "
                      f"L_lyap={L_lyap.item():.6f}, lambda={cur:.4f}, viol={vr:.1%}")

        # Best-model tracking: overwrite {prefix}_ode.pt / _lyapunov.pt on
        # improvement. Uses global_epoch so best state persists across outer
        # rounds.
        if do_best_save and epoch % save_check_every == 0:
            cur_loss = L_task.item()
            if cur_loss < best_state['best_loss']:
                best_state['best_loss'] = cur_loss
                best_state['best_epoch'] = global_epoch
                try:
                    torch.save(f_theta.state_dict(),
                               f'{save_dir}/{save_prefix}_ode.pt')
                    torch.save(V_phi.state_dict(),
                               f'{save_dir}/{save_prefix}_lyapunov.pt')
                except OSError as e:
                    print(f"{log_prefix} [best-ckpt] save failed: {e}")

    return history


# ---------------------------------------------------------------------------
# Stage B: differentiable-QP class-K training step
# ---------------------------------------------------------------------------

def _stage_B_step(f_theta, V_phi, raw_alpha, raw_c_V, optimizer_B,
                  positions, goal, obstacles, n_iters, *,
                  num_var=1, batch_size=256, w_slack=100.0,
                  stage1_alpha=0.01, device='cpu',
                  log_prefix='    [Stage B]'):
    """Train class-K params (alpha_cbf, c_V) via differentiable QP.

    Mirrors stage2_train.train_class_k_params's inner loop, but operates on
    externally-owned `raw_alpha` / `raw_c_V` Parameters so state persists
    across outer rounds.
    """
    # Freeze network
    for p in f_theta.parameters():
        p.requires_grad = False
    for p in V_phi.parameters():
        p.requires_grad = False

    last_layer = list(f_theta.net.children())[-1]
    W_full = last_layer.weight.detach()
    b_full = last_layer.bias.detach()
    hidden_dim = W_full.shape[1]
    num_var = min(num_var, hidden_dim)

    n_obs = len(obstacles)
    goal_t = goal if isinstance(goal, torch.Tensor) else torch.tensor(
        goal, dtype=torch.float32, device=device)

    obs_centers = [torch.tensor(o['center'], dtype=torch.float32, device=device)
                   for o in obstacles]
    obs_radii = [o['radius'] for o in obstacles]

    chosen = list(range(num_var))
    W_chosen_ref = W_full[:, chosen]
    w_ref = W_chosen_ref.T.reshape(-1)
    W_rest = W_full.clone()
    W_rest[:, chosen] = 0

    nz = 2 * num_var + 1
    n_ineq = n_obs + 2

    print(f"{log_prefix} num_var={num_var}, nz={nz}, n_ineq={n_ineq}, "
          f"batch={batch_size}, n_iters={n_iters}")

    for itr in range(n_iters):
        optimizer_B.zero_grad()

        alpha_cbf = 40.0 * torch.sigmoid(raw_alpha) + 1.0
        c_V_val = 1.0 * torch.sigmoid(raw_c_V)   # cap c_V in (0, 1)
        idx = torch.randint(0, len(positions), (batch_size,))
        x_batch = positions[idx]
        B = x_batch.shape[0]

        with torch.no_grad():
            z = extract_penultimate(f_theta, x_batch)

        z_chosen = z[:, chosen]
        rest = z @ W_rest.T + b_full

        Q_diag = torch.ones(nz, device=device)
        Q_diag[-1] = w_slack
        Q = (2.0 * torch.diag(Q_diag)).unsqueeze(0).expand(B, nz, nz).contiguous()

        x_ref = torch.zeros(nz, device=device)
        x_ref[:2*num_var] = w_ref
        p_vec = (-2.0 * Q_diag * x_ref).unsqueeze(0).expand(B, nz).contiguous()

        G_list, h_list = [], []

        for oi in range(n_obs):
            diff = x_batch - obs_centers[oi]
            h_val = (diff ** 2).sum(dim=1) - obs_radii[oi] ** 2
            grad_h = 2.0 * diff

            coeff = torch.zeros(B, 2 * num_var, device=device)
            for i in range(num_var):
                coeff[:, 2*i]     = grad_h[:, 0] * z_chosen[:, i]
                coeff[:, 2*i + 1] = grad_h[:, 1] * z_chosen[:, i]

            G_row = torch.zeros(B, 1, nz, device=device)
            G_row[:, 0, :2*num_var] = -coeff
            h_row = alpha_cbf[oi] * h_val + (grad_h * rest).sum(dim=1)
            G_list.append(G_row)
            h_list.append(h_row.unsqueeze(1))

        x_grad = x_batch.detach().clone().requires_grad_(True)
        V = V_phi(x_grad, goal_t.unsqueeze(0).expand(B, -1))
        grad_V = torch.autograd.grad(V.sum(), x_grad)[0].detach()
        V_det = V.detach().squeeze(-1)

        coeff_V = torch.zeros(B, 2 * num_var, device=device)
        for i in range(num_var):
            coeff_V[:, 2*i]     = grad_V[:, 0] * z_chosen[:, i]
            coeff_V[:, 2*i + 1] = grad_V[:, 1] * z_chosen[:, i]

        G_clf = torch.zeros(B, 1, nz, device=device)
        G_clf[:, 0, :2*num_var] = coeff_V
        G_clf[:, 0, -1] = -1.0
        h_clf = -(grad_V * rest).sum(dim=1) - c_V_val.squeeze() * V_det
        G_list.append(G_clf)
        h_list.append(h_clf.unsqueeze(1))

        G_delta = torch.zeros(B, 1, nz, device=device)
        G_delta[:, 0, -1] = -1.0
        h_delta = torch.zeros(B, 1, device=device)
        G_list.append(G_delta)
        h_list.append(h_delta)

        G = torch.cat(G_list, dim=1).contiguous()
        h = torch.cat(h_list, dim=1).contiguous()
        e = torch.empty(0, device=device)

        try:
            sol = QPFunction(verbose=-1, solver=QPSolvers.PDIPM_BATCHED)(
                Q, p_vec, G, h, e, e)
        except Exception as ex:
            print(f"{log_prefix} iter {itr}: QP failed ({ex}), skipping")
            continue

        # qpth returns None silently when PDIPM fails to converge on any
        # element of the batch; also guard against NaN/Inf from ill-conditioning.
        if sol is None or not torch.isfinite(sol).all():
            print(f"{log_prefix} iter {itr}: QP returned None/NaN, skipping")
            continue

        w_sol = sol[:, :2*num_var]
        delta_sol = sol[:, -1:]
        loss_w = torch.mean((w_sol - w_ref.unsqueeze(0)) ** 2)
        loss_delta = torch.mean(delta_sol ** 2)
        loss = loss_w + w_slack * loss_delta

        loss.backward()
        optimizer_B.step()

        if itr % 50 == 0:
            a = (40.0 * torch.sigmoid(raw_alpha) + 1.0).detach().cpu().numpy()
            c = (1.0 * torch.sigmoid(raw_c_V)).detach().cpu().item()
            print(f"{log_prefix} iter {itr:4d}: loss={loss.item():.6f} "
                  f"(w={loss_w.item():.4f}, δ={loss_delta.item():.4f}), "
                  f"alpha_cbf={np.round(a, 3)}, c_V={c:.4f}")

    final_alpha = (40.0 * torch.sigmoid(raw_alpha) + 1.0).detach().cpu().numpy()
    final_c_V = (1.0 * torch.sigmoid(raw_c_V)).detach().cpu().item()
    print(f"{log_prefix} learned: alpha_cbf={np.round(final_alpha, 4)}, "
          f"c_V={final_c_V:.4f}")
    return final_alpha, final_c_V


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def train_combined(shape_name='Angle', *,
                   data_dir=None,
                   checkpoint_dir='./checkpoint', results_dir='./results',
                   # Alternation
                   n_outer=3, epochs_per_outer=2000, qp_iters_per_outer=200,
                   # Stage-A (network) config
                   use_projection=True, alpha=0.01,
                   hidden_dim=128, lyap_type='warped',
                   lr_ode=1e-3, lambda_lyap=0.1, kappa=1.0, adaptive_lambda=True,
                   smooth_v=0.0, lambda_proj=0.0, n_off_demo=256,
                   # Stage-B (QP) config
                   lr_qp=0.01, num_var=1, train_batch=256, w_slack=100.0,
                   # Obstacles / rollout
                   obs_fracs=(1/3, 2/3), obs_radius=0.04, no_obstacles=False,
                   obs_mode='on-demo', obs_offset=0.06,
                   dt=0.005, n_steps=2000,
                   device='cpu'):
    """Run alternating Stage A / Stage B training and a final rollout."""

    print(f"\n{'='*70}")
    print(f"Combined Alternating Trainer — {shape_name}")
    print(f"{'='*70}")
    mode = "Projection" if use_projection else "Penalty"
    print(f"  Stage A mode: {mode} (lyap_type={lyap_type}, hidden_dim={hidden_dim})")
    print(f"  n_outer={n_outer}, epochs_per_outer={epochs_per_outer}, "
          f"qp_iters_per_outer={qp_iters_per_outer}")
    print(f"  Device: {device}")

    # --- Data ---
    demos_pos_raw, _, _, _ = load_lasa_raw(shape_name, data_dir)
    mean, std = get_normalization_params(shape_name, data_dir)
    pos_np, vel_np, goal_np = load_lasa_numpy(shape_name, data_dir)

    positions = torch.tensor(pos_np, dtype=torch.float32, device=device)
    velocities = torch.tensor(vel_np, dtype=torch.float32, device=device)
    goal = torch.tensor(goal_np, dtype=torch.float32, device=device)

    # --- Obstacles ---
    if no_obstacles:
        obstacles = []
        print("  No obstacles.")
    elif obs_mode == 'ood':
        obstacles = place_obstacles_ood(
            shape_name, data_dir, fracs=obs_fracs,
            radius_frac=obs_radius, offset_frac=obs_offset)
        print(f"  {len(obstacles)} obstacles placed (OOD-mode, "
              f"offset={obs_offset}, radius={obs_radius}).")
    else:
        obstacles = place_obstacles(shape_name, data_dir,
                                    fracs=obs_fracs, radius_frac=obs_radius)
        print(f"  {len(obstacles)} obstacles placed (on-demo).")

    # --- Models (created once, reused across outer rounds) ---
    f_theta = NeuralODE(hidden_dim=hidden_dim).to(device)
    V_classes = {'icnn': ICNN, 'posdef': PosDefICNN,
                 'picnn': PICNN, 'warped': WarpedICNN}
    V_phi = V_classes[lyap_type](
        input_dim=2, hidden_dims=[hidden_dim, hidden_dim]).to(device)

    # Stage-A optimizer covers both f_theta and V_phi (penalty); in projection
    # mode, V_phi is owned as a submodule by f_theta.enable_projection, so its
    # params appear in f_theta.parameters() once projection is enabled. Build
    # the optimizer over the union to keep the same set of learnables in both
    # modes without double-registration.
    ode_params = list(f_theta.parameters())
    v_params = [p for p in V_phi.parameters() if p is not None]
    # Dedup by id (projection aliases V_phi inside f_theta later, but before
    # enabling it the two param sets are disjoint).
    seen = {id(p) for p in ode_params}
    stage_A_params = ode_params + [p for p in v_params if id(p) not in seen]
    optimizer_A = torch.optim.Adam(stage_A_params, lr=lr_ode)

    # Class-K params: initialize so starting alpha_cbf / c_V are MILD.
    # raw_alpha=-2 -> alpha_cbf = 40·σ(-2)+1 ≈ 5.8   (soft CBF)
    # raw_c_V =-3 -> c_V      = 1.0·σ(-3)   ≈ 0.047 (weak CLF)
    # Starting from σ(0)=0.5 made the QP infeasible at iter 0 (alpha_cbf=21
    # + c_V=0.5 combined demand + w_slack=100 too low to absorb via δ).
    n_obs = max(len(obstacles), 1)
    raw_alpha = nn.Parameter(-2.0 * torch.ones(n_obs, device=device))
    raw_c_V = nn.Parameter(-3.0 * torch.ones(1, device=device))
    optimizer_B = torch.optim.Adam([raw_alpha, raw_c_V], lr=lr_qp)

    lambda_state = {'value': lambda_lyap}
    best_state = {'best_loss': float('inf'), 'best_epoch': -1}

    # Build the final prefix now so best-model saves use the same naming
    mode_str = f'proj_a{alpha}' if use_projection else f'pen_l{lambda_lyap}_k{kappa}'
    prefix = (f'{shape_name}_{lyap_type}_h{hidden_dim}_{mode_str}'
              f'_combined_no{n_outer}_epo{epochs_per_outer}_qpi{qp_iters_per_outer}')

    # Create dirs up-front (more reliable on Google Drive than lazy mkdir)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # --- Alternating loop ---
    histories = []
    for outer in range(n_outer):
        print(f"\n--- Outer round {outer+1}/{n_outer} ---")

        # Stage A: train network
        if use_projection:
            f_theta.enable_projection(V_phi, goal, alpha=alpha)
        for p in f_theta.parameters():
            p.requires_grad = True
        for p in V_phi.parameters():
            p.requires_grad = True

        hist = _stage_A_step(
            f_theta, V_phi, optimizer_A, positions, velocities, goal,
            n_epochs=epochs_per_outer,
            use_projection=use_projection, alpha=alpha,
            lambda_lyap=lambda_lyap, kappa=kappa,
            adaptive_lambda=adaptive_lambda, lambda_lyap_state=lambda_state,
            smooth_v=smooth_v, lambda_proj=lambda_proj, n_off_demo=n_off_demo,
            device=device,
            log_prefix=f'    [Round {outer+1} | Stage A]',
            save_dir=checkpoint_dir, save_prefix=prefix,
            best_state=best_state,
            global_epoch_offset=outer * epochs_per_outer)
        histories.append(hist)

        # Stage B: freeze network, train class-K params via differentiable QP
        if obstacles:
            if use_projection:
                f_theta.disable_projection()  # QP uses raw f_hat = W z + b
            _stage_B_step(
                f_theta, V_phi, raw_alpha, raw_c_V, optimizer_B,
                positions, goal, obstacles,
                n_iters=qp_iters_per_outer,
                num_var=num_var, batch_size=train_batch, w_slack=w_slack,
                stage1_alpha=alpha, device=device,
                log_prefix=f'    [Round {outer+1} | Stage B]')
        else:
            print("    [Stage B] Skipped (no obstacles).")

    # --- Final state: disable projection for rollout (matches stage2 eval path) ---
    if use_projection:
        f_theta.disable_projection()
    f_theta.eval()
    V_phi.eval()

    learned_alpha = (40.0 * torch.sigmoid(raw_alpha) + 1.0).detach().cpu().numpy()
    learned_c_V = (1.0 * torch.sigmoid(raw_c_V)).detach().cpu().item()
    if not obstacles:
        # No Stage B ran — fall back to simple defaults so rollout still works.
        learned_alpha = np.array([1.0])
        learned_c_V = 0.3

    # --- Reload best f_theta/V_phi (network pt files were written
    # incrementally during Stage A whenever L_task improved). Save only the
    # Stage-B class-K params here, since the network .pt files are already
    # on disk from the best-tracking writes. ---
    if use_projection:
        f_theta.enable_projection(V_phi, goal, alpha=alpha)
    if best_state['best_epoch'] >= 0:
        try:
            f_theta.load_state_dict(torch.load(
                f'{checkpoint_dir}/{prefix}_ode.pt', map_location=device))
            V_phi.load_state_dict(torch.load(
                f'{checkpoint_dir}/{prefix}_lyapunov.pt', map_location=device))
            print(f"\n  Loaded best network: L_task={best_state['best_loss']:.6f} "
                  f"@ global_epoch {best_state['best_epoch']}")
        except (OSError, FileNotFoundError) as e:
            print(f"\n  ⚠ Could not reload best network ({e}); "
                  f"using last-epoch weights for rollout")
    try:
        np.savez(f'{results_dir}/{prefix}_stage2_params.npz',
                 alpha_cbf=learned_alpha, c_V=np.array([learned_c_V]))
        print(f"  Stage-2 params saved: {results_dir}/{prefix}_stage2_params.npz")
    except OSError as e:
        print(f"  ⚠ Stage-2 params save failed ({e})")
    if use_projection:
        f_theta.disable_projection()

    # --- Final rollout (Baseline / CBF only / CBF+CLF) ---
    print("\n  Final rollout with learned params...")
    print(f"    alpha_cbf = {learned_alpha}")
    print(f"    c_V       = {learned_c_V:.4f}")

    x0_raw = demos_pos_raw[0][0]
    x0_norm = (x0_raw - mean) / std
    alpha_list = learned_alpha.tolist()

    print("  [1/3] Baseline...")
    res_baseline = rollout(
        f_theta, V_phi, x0_norm, goal_np, obstacles,
        alpha_cbf_list=alpha_list, c_V=learned_c_V,
        dt=dt, n_steps=n_steps, w_slack=w_slack,
        use_cbf=False, use_clf=False, device=device)
    print(f"        {res_baseline['n_steps']} steps")

    print("  [2/3] CBF only...")
    res_cbf = rollout(
        f_theta, V_phi, x0_norm, goal_np, obstacles,
        alpha_cbf_list=alpha_list, c_V=learned_c_V,
        dt=dt, n_steps=n_steps, w_slack=w_slack,
        use_cbf=True, use_clf=False, device=device)
    print(f"        {res_cbf['n_steps']} steps, feas={res_cbf['feasible_rate']:.1%}")

    print("  [3/3] CBF + CLF...")
    res_full = rollout(
        f_theta, V_phi, x0_norm, goal_np, obstacles,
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

    print("\n  Safety violations:")
    for label, res in [('Baseline', res_baseline),
                       ('CBF only', res_cbf),
                       ('CBF+CLF', res_full)]:
        violations = 0
        for pt in res['trajectory']:
            for obs in obstacles:
                if np.sum((pt - obs['center']) ** 2) < obs['radius'] ** 2:
                    violations += 1
                    break
        print(f"    {label:<15}: {violations} / {len(res['trajectory'])} points")

    # Plot
    results = {'Baseline': res_baseline, 'CBF only': res_cbf, 'CBF + CLF': res_full}
    plot_results(results, obstacles, goal_np, mean, std,
                 demos_pos_raw, shape_name, results_dir,
                 suffix=f'_{prefix}')

    # Per-round Stage A summary plot
    _plot_outer_summary(histories, shape_name, results_dir, prefix)

    return {
        'f_theta': f_theta, 'V_phi': V_phi,
        'alpha_cbf': learned_alpha, 'c_V': learned_c_V,
        'results': results, 'prefix': prefix,
    }


def _plot_outer_summary(histories, shape_name, results_dir, prefix):
    """One figure summarizing L_task and violation rate across outer rounds."""
    if not histories:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    offset = 0
    for i, h in enumerate(histories):
        xs = np.arange(offset, offset + len(h['L_task']))
        axes[0].semilogy(xs, h['L_task'], label=f'Round {i+1}')
        axes[1].plot(xs, np.array(h['violation_rate']) * 100, label=f'Round {i+1}')
        offset += len(h['L_task'])
        for ax in axes:
            ax.axvline(offset, color='k', ls=':', alpha=0.3)

    axes[0].set_xlabel('Epoch (concatenated)')
    axes[0].set_ylabel(r'$L_{\mathrm{task}}$ (log)')
    axes[0].set_title('Task loss across outer rounds', fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3, which='both')

    axes[1].set_xlabel('Epoch (concatenated)')
    axes[1].set_ylabel('Violation rate (%)')
    axes[1].set_title('Lyapunov violation rate', fontweight='bold')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(-2, 105)

    fig.suptitle(f'Stage A across outer rounds — "{shape_name}"',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    out = Path(results_dir) / f'{prefix}_outer_rounds.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Combined Stage 1 + Stage 2 alternating trainer (Xiao §4.3)')
    parser.add_argument('--shape', type=str, default='Angle')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoint')
    parser.add_argument('--results-dir', type=str, default='./results')

    # Alternation
    parser.add_argument('--n-outer', type=int, default=3)
    parser.add_argument('--epochs-per-outer', type=int, default=2000)
    parser.add_argument('--qp-iters-per-outer', type=int, default=200)

    # Stage-A: network
    parser.add_argument('--projection', action='store_true',
                        help='Use projection-based stability (default: penalty)')
    parser.add_argument('--alpha', type=float, default=0.01,
                        help='Lyapunov decay rate (projection mode) / stage1_alpha for Stage B')
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--lyap-type', type=str, default='warped',
                        choices=['icnn', 'posdef', 'picnn', 'warped'])
    parser.add_argument('--lr-ode', type=float, default=1e-3)
    parser.add_argument('--lambda-lyap', type=float, default=0.1)
    parser.add_argument('--kappa', type=float, default=1.0)
    parser.add_argument('--no-adaptive-lambda', action='store_true')
    parser.add_argument('--smooth-v', type=float, default=0.0)
    parser.add_argument('--lambda-proj', type=float, default=0.0)
    parser.add_argument('--n-off-demo', type=int, default=256)

    # Stage-B: QP
    parser.add_argument('--lr-qp', type=float, default=0.01)
    parser.add_argument('--num-var', type=int, default=1)
    parser.add_argument('--train-batch', type=int, default=1024)
    parser.add_argument('--w-slack', type=float, default=10000.0,
                        help='CLF slack penalty. Large (1e4+) lets δ absorb '
                             'CLF violations when hard W-modification infeasible.')

    # Obstacles / rollout
    parser.add_argument('--obs-radius', type=float, default=0.04)
    parser.add_argument('--n-obs', type=int, default=0,
                        help='Evenly spaced obstacles (overrides --obs-fracs if >0)')
    parser.add_argument('--obs-fracs', type=float, nargs='+', default=[1/3, 2/3])
    parser.add_argument('--no-obstacles', action='store_true')
    parser.add_argument('--obs-mode', type=str, default='on-demo',
                        choices=['on-demo', 'ood'],
                        help='on-demo: center on demo (default); '
                             'ood: offset perpendicular to demo, away from '
                             'demo bundle — CBF deflection goes OOD')
    parser.add_argument('--obs-offset', type=float, default=0.06,
                        help='Perp offset as fraction of bbox diag (ood mode)')
    parser.add_argument('--dt', type=float, default=0.005)
    parser.add_argument('--n-steps', type=int, default=2000)

    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    if args.n_obs > 0:
        obs_fracs = [(i + 1) / (args.n_obs + 1) for i in range(args.n_obs)]
        print(f"  Using {args.n_obs} obstacles at fracs={obs_fracs}")
    else:
        obs_fracs = args.obs_fracs

    train_combined(
        shape_name=args.shape,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        n_outer=args.n_outer,
        epochs_per_outer=args.epochs_per_outer,
        qp_iters_per_outer=args.qp_iters_per_outer,
        use_projection=args.projection,
        alpha=args.alpha,
        hidden_dim=args.hidden_dim,
        lyap_type=args.lyap_type,
        lr_ode=args.lr_ode,
        lambda_lyap=args.lambda_lyap,
        kappa=args.kappa,
        adaptive_lambda=not args.no_adaptive_lambda,
        smooth_v=args.smooth_v,
        lambda_proj=args.lambda_proj,
        n_off_demo=args.n_off_demo,
        lr_qp=args.lr_qp,
        num_var=args.num_var,
        train_batch=args.train_batch,
        w_slack=args.w_slack,
        obs_fracs=tuple(obs_fracs),
        obs_radius=args.obs_radius,
        no_obstacles=args.no_obstacles,
        obs_mode=args.obs_mode,
        obs_offset=args.obs_offset,
        dt=args.dt,
        n_steps=args.n_steps,
        device=device,
    )

    print(f"\n{'='*70}")
    print(f"Combined training complete.")
    print(f"{'='*70}")
