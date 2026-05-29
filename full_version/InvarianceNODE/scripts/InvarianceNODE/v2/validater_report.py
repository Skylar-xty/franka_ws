"""
Poster figure: rollouts overlaid on the projected vector field.

Single clean panel, raw-space coordinates, minimal annotation.
Uses the same checkpoint loader as validate.py.

Usage:
  python validate_poster.py --shape Snake --ckpt-prefix <prefix> --no-obstacles
  python validate_poster.py --shape Sshape --ckpt-prefix <prefix> \
      --obs-fracs 0.33 0.66 --obs-radius 0.08 --alpha-cbf 1.0
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from data_loader.data import load_lasa_raw, load_lasa_numpy
from stage2_train import place_obstacles, get_normalization_params

from validate import load_v2


# ---------------------------------------------------------------------------
# Imitation metrics (for non-obstacle comparison with LPV-DS / ds-opt)
# ---------------------------------------------------------------------------
def _dtw_distance(A, B, band=20, normalize=False):
    """
    DTW distance between two trajectories A (N,d) and B (M,d), in the *same*
    units as the input (here: raw LASA position units, mm-scale).

    Conventions, matched to ds-opt's MATLAB call
        dtw(x_sim, Xi_ref, 20)
    at ds-opt/demo_learn_lpvDS.m:249 :
      - local cost: Euclidean distance
      - returns the TOTAL accumulated cost along the optimal warping path
        (NOT divided by path length)
      - Sakoe-Chiba band: |i - j| <= band (default 20, matches ds-opt)
    Set normalize=True to also divide by path length (length-invariant).
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    N, M = A.shape[0], B.shape[0]
    C = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    D = np.full((N + 1, M + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, N + 1):
        # Sakoe-Chiba band: restrict j to within `band` of the i-diagonal.
        # The diagonal maps i in [1..N] -> j in [1..M] linearly.
        j_center = i * M / max(N, 1)
        j_lo = max(1, int(np.floor(j_center - band)))
        j_hi = min(M, int(np.ceil(j_center + band)))
        for j in range(j_lo, j_hi + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1],
                                            D[i - 1, j - 1])
    total = D[N, M]
    if not normalize:
        return total
    # path-length normalization (back-track)
    i, j, plen = N, M, 0
    while i > 0 and j > 0:
        plen += 1
        step = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    plen += i + j
    return total / max(plen, 1)


def _resample(traj, n):
    """Linearly resample a (T,d) trajectory to n points along its index."""
    T = traj.shape[0]
    if T == n:
        return traj.copy()
    s_old = np.linspace(0.0, 1.0, T)
    s_new = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(s_new, s_old, traj[:, k])
                     for k in range(traj.shape[1])], axis=1)


def compute_imitation_metrics(f_theta, demos_pos_raw, demos_vel_raw,
                              mean, std, rollout_trajs_norm,
                              device='cpu'):
    """
    Compute four metrics in RAW space (so the numbers are directly
    comparable to ds-opt / LPV-DS reports):

      1) DTWD: path-normalized Dynamic Time Warping distance, demos vs rollouts
      2) RMSE of velocity: sqrt(mean(‖f_θ(x_demo) − v_demo‖²))  (per-point)
      3) Mean velocity deviation: mean(1 − cos∠(f_θ(x_demo), v_demo))
      4) Trajectory imitation loss: mean ‖p_demo − p_rollout‖² after
         length-matched linear resampling (raw space)

    rollout_trajs_norm: list of (T, 2) numpy arrays in NORMALIZED space.
    Returns a dict of scalars + per-demo arrays.
    """
    # ---- (2,3) velocity metrics on demo data points ---------------------
    # Stack all demo (pos, vel) pairs in normalized space.
    pos_norm = np.vstack([(p - mean) / std for p in demos_pos_raw])
    vel_norm = np.vstack([v / std for v in demos_vel_raw])

    # NOTE: the projected forward (model_safe._forward_projected_safe) needs
    # x.requires_grad=True to take grad of V(x) internally — so we can't wrap
    # this in torch.no_grad(). Detach the output instead.
    x_t = torch.tensor(pos_norm, dtype=torch.float32,
                       device=device).requires_grad_(True)
    v_pred_norm = f_theta(None, x_t).detach().cpu().numpy()

    # Back to raw velocity (per-axis scale by std)
    v_pred_raw = v_pred_norm * std
    v_ref_raw = vel_norm * std

    diff = v_pred_raw - v_ref_raw
    sq = (diff ** 2).sum(axis=1)
    rmse_vel = float(np.sqrt(sq.mean()))

    norm_p = np.linalg.norm(v_pred_raw, axis=1) + 1e-12
    norm_r = np.linalg.norm(v_ref_raw, axis=1) + 1e-12
    cos = (v_pred_raw * v_ref_raw).sum(axis=1) / (norm_p * norm_r)
    cos = np.clip(cos, -1.0, 1.0)
    mean_vel_dev = float((1.0 - cos).mean())

    # ---- (1,4) trajectory-level metrics (raw space) ---------------------
    n = min(len(demos_pos_raw), len(rollout_trajs_norm))
    dtwd_list, dtwd_norm_list, imit_list = [], [], []
    for i in range(n):
        demo_raw = demos_pos_raw[i]
        roll_raw = rollout_trajs_norm[i] * std + mean
        # Total accumulated DTW with Sakoe-Chiba band=20 -> directly
        # comparable to ds-opt's dtw(x_sim, Xi_ref, 20).
        dtwd_list.append(_dtw_distance(demo_raw, roll_raw,
                                       band=20, normalize=False))
        # Length-normalized version — invariant to demo sub-sampling.
        dtwd_norm_list.append(_dtw_distance(demo_raw, roll_raw,
                                            band=20, normalize=True))
        L = max(demo_raw.shape[0], roll_raw.shape[0])
        d_rs = _resample(demo_raw, L)
        r_rs = _resample(roll_raw, L)
        imit_list.append(float(((d_rs - r_rs) ** 2).sum(axis=1).mean()))

    return {
        # DTWD as reported by ds-opt (total accumulated cost, band=20)
        'dtwd_mean': float(np.mean(dtwd_list)),
        'dtwd_std': float(np.std(dtwd_list)),
        'dtwd_per_demo': np.asarray(dtwd_list),
        # Path-length-normalized DTWD (mm/pair, robust to sub-sampling)
        'dtwd_norm_mean': float(np.mean(dtwd_norm_list)),
        'dtwd_norm_std': float(np.std(dtwd_norm_list)),
        'rmse_vel': rmse_vel,
        'mean_vel_dev': mean_vel_dev,
        'imit_loss_mean': float(np.mean(imit_list)),
        'imit_loss_std': float(np.std(imit_list)),
        'imit_loss_per_demo': np.asarray(imit_list),
        'n_demo_points': int(pos_norm.shape[0]),
        'n_trajectories': n,
    }


# ---------------------------------------------------------------------------
# Safety / CBF metrics (for obstacle scenarios)
# ---------------------------------------------------------------------------
def compute_safety_metrics(f_theta, rollout_trajs_norm, obstacles,
                           mean, std, device='cpu',
                           boundary_band_frac=0.2):
    """
    Per-rollout CBF / clearance metrics. Raw space is mm (LASA convention).

    obstacles: each dict has
        'center_raw'  (2,) raw mm coords of center
        'radius_raw'  scalar raw radius (circle in raw space)
        'center'      (2,) normalized center
        'radius'      (2,) per-axis normalized radius
    h(x) := sum_i ((x_norm_i - c_norm_i) / r_norm_i)^2 - 1
         in raw space this equals (||x_raw - c_raw|| / r_raw)^2 - 1.

    Returned dict:
      min_clearance_mm         : min over all rollout points & obstacles of
                                 (||x_raw - c_raw|| - r_raw). >0 means safe.
      h_min                    : min normalized h along rollouts.
      n_violation_points       : # rollout points with clearance < 0.
      mean_correction_mm_per_s : mean ||f_proj - f_net||_raw, all points.
      mean_correction_near_obs : same, restricted to points within
                                 boundary_band_frac * r of any boundary.
      boundary_arc_length_mm   : raw-space arc-length spent inside that band.
    """
    if not obstacles or not rollout_trajs_norm:
        return None

    centers_raw = np.stack([np.asarray(o['center_raw'], dtype=np.float64)
                            for o in obstacles])
    radii_raw = np.array([float(o['radius_raw']) for o in obstacles])
    centers_norm = np.stack([np.asarray(o['center'], dtype=np.float64)
                             for o in obstacles])
    radii_norm = np.stack([np.asarray(o['radius'], dtype=np.float64)
                           for o in obstacles])

    all_clear, all_h, all_corr, all_near = [], [], [], []
    arc_band = 0.0
    n_viol = 0

    for traj_norm in rollout_trajs_norm:
        traj_norm = np.asarray(traj_norm)
        if traj_norm.shape[0] < 2:
            continue
        traj_raw = traj_norm * std + mean

        # Clearance: (T, n_obs)
        d = np.linalg.norm(
            traj_raw[:, None, :] - centers_raw[None, :, :], axis=2)
        clear = d - radii_raw[None, :]
        min_clear_pt = clear.min(axis=1)
        n_viol += int((min_clear_pt < 0).sum())
        all_clear.append(min_clear_pt)

        # Normalized h: (T, n_obs)
        diff_n = traj_norm[:, None, :] - centers_norm[None, :, :]
        h_arr = ((diff_n / radii_norm[None, :, :]) ** 2).sum(axis=2) - 1.0
        all_h.append(h_arr.min(axis=1))

        # Correction magnitude: f_proj (projected, what was actually used)
        # vs f_net (raw network output, what we'd get with no projection).
        x_t = torch.tensor(traj_norm, dtype=torch.float32,
                           device=device).requires_grad_(True)
        f_proj_n = f_theta(None, x_t).detach().cpu().numpy()
        with torch.no_grad():
            f_net_n = f_theta.net(x_t).cpu().numpy()
        corr_raw = (f_proj_n - f_net_n) * std         # back to raw mm/s
        corr_mag = np.linalg.norm(corr_raw, axis=1)
        all_corr.append(corr_mag)

        # Near-boundary mask + arc-length inside the band
        band = boundary_band_frac * radii_raw[None, :]
        near_any = ((clear >= 0) & (clear <= band)).any(axis=1)
        all_near.append(near_any)
        seg_lens = np.linalg.norm(np.diff(traj_raw, axis=0), axis=1)
        mid_clear = 0.5 * (clear[:-1] + clear[1:])
        mid_band = ((mid_clear >= 0) & (mid_clear <= band)).any(axis=1)
        arc_band += float(seg_lens[mid_band].sum())

    all_clear = np.concatenate(all_clear)
    all_h = np.concatenate(all_h)
    all_corr = np.concatenate(all_corr)
    all_near = np.concatenate(all_near)

    return {
        'min_clearance_mm': float(all_clear.min()),
        'h_min': float(all_h.min()),
        'n_violation_points': n_viol,
        'mean_correction_mm_per_s': float(all_corr.mean()),
        'mean_correction_near_obs': (float(all_corr[all_near].mean())
                                     if all_near.any() else 0.0),
        'boundary_arc_length_mm': arc_band,
        'boundary_band_frac': boundary_band_frac,
        'n_near_points': int(all_near.sum()),
        'n_total_points': int(all_clear.shape[0]),
    }


def make_poster_figure(shape_name='Sshape', data_dir=None,
                       checkpoint_dir='./checkpoint',
                       output_dir='./results',
                       ckpt_prefix=None, hidden_dim=128, lyap_type='warped',
                       alpha=0.01, alpha_cbf=1.0, cbf_n_iter=2,
                       obstacles_kwargs=None, no_obstacles=False,
                       dt=0.005, n_steps=2000, n_rollouts=7,
                       n_grid=28, h_cap=float('inf'),
                       out_suffix='report', device='cpu',
                       compute_metrics=False, metrics_all_demos=True,
                       plot_lyapunov=False, n_lyap_grid=120):
    print(f"\n{'='*60}\nReport figure — {shape_name}\n{'='*60}")

    # ---- Load model ------------------------------------------------------
    f_theta, V_phi, ckpt_prefix = load_v2(
        shape_name, checkpoint_dir, ckpt_prefix=ckpt_prefix,
        hidden_dim=hidden_dim, lyap_type=lyap_type,
        alpha=alpha, device=device)
    print(f"  Loaded: {ckpt_prefix}")

    # ---- Data + normalization -------------------------------------------
    demos_pos_raw, _, _, goal_raw = load_lasa_raw(shape_name, data_dir)
    pos_norm, _, goal_norm = load_lasa_numpy(shape_name, data_dir)
    mean, std = get_normalization_params(shape_name, data_dir)
    goal_t = torch.tensor(goal_norm, dtype=torch.float32, device=device)

    # ---- Obstacles -------------------------------------------------------
    if no_obstacles:
        obstacles = []
    else:
        obstacles = place_obstacles(shape_name, data_dir,
                                    **(obstacles_kwargs or {}))
    print(f"  {len(obstacles)} obstacle(s).")

    # ---- Enable projection layer ----------------------------------------
    f_theta.enable_projection(V_phi, goal_t, alpha=alpha)
    if obstacles:
        c_t = torch.tensor(np.stack([o['center'] for o in obstacles]),
                           dtype=torch.float32, device=device)
        r_t = torch.tensor(np.stack([o['radius'] for o in obstacles]),
                           dtype=torch.float32, device=device)
        f_theta.enable_cbf_projection(c_t, r_t,
                                      alpha_cbf=alpha_cbf, n_iter=cbf_n_iter,
                                      h_cap=h_cap)

    # ---- Rollouts in normalized space, plotted in raw space -------------
    # For metrics we want one rollout per demo (so DTWD / imit-loss cover
    # the whole training set); for plotting we still only show n_rollouts.
    n_rolls = (len(demos_pos_raw) if (compute_metrics and metrics_all_demos)
               else min(n_rollouts, len(demos_pos_raw)))
    rollout_trajs = []
    for i in range(n_rolls):
        x0_norm = (demos_pos_raw[i][0] - mean) / std
        x = x0_norm.copy()
        traj = [x.copy()]
        for _ in range(n_steps):
            x_t = torch.tensor(x, dtype=torch.float32,
                               device=device).unsqueeze(0).requires_grad_(True)
            x_dot = f_theta(None, x_t).detach().squeeze(0).cpu().numpy()
            x = x + dt * x_dot
            traj.append(x.copy())
            if np.linalg.norm(x - goal_norm) < 0.05:
                break
        rollout_trajs.append(np.array(traj))

    # ---- Grid in RAW space, framed on demos + rollouts ------------------
    all_xy_raw = [p for p in demos_pos_raw]
    all_xy_raw += [t * std + mean for t in rollout_trajs]
    pts = np.concatenate(all_xy_raw, axis=0)
    pad_x = 0.12 * (pts[:, 0].max() - pts[:, 0].min() + 1e-6)
    pad_y = 0.12 * (pts[:, 1].max() - pts[:, 1].min() + 1e-6)
    x_min, x_max = pts[:, 0].min() - pad_x, pts[:, 0].max() + pad_x
    y_min, y_max = pts[:, 1].min() - pad_y, pts[:, 1].max() + pad_y

    # n_grid scaled per axis to keep streamline density similar in x and y
    aspect = (x_max - x_min) / (y_max - y_min + 1e-6)
    nx = max(int(round(n_grid * aspect)), n_grid)
    ny = n_grid
    gx = np.linspace(x_min, x_max, nx)
    gy = np.linspace(y_min, y_max, ny)
    GX, GY = np.meshgrid(gx, gy)
    grid_raw = np.stack([GX.ravel(), GY.ravel()], axis=1)
    grid_norm = (grid_raw - mean) / std
    grid_t = torch.tensor(grid_norm, dtype=torch.float32,
                          device=device).requires_grad_(True)
    f_norm = f_theta(None, grid_t).detach().cpu().numpy()
    f_raw = f_norm * std        # dx_raw/dt = dx_norm/dt * std (per-axis)
    U = f_raw[:, 0].reshape(ny, nx)
    V = f_raw[:, 1].reshape(ny, nx)
    speed = np.sqrt(U ** 2 + V ** 2)

    # ---- Plot (raw space, wide aspect) ---------------------------------
    # Figure size auto-matches data aspect so set_aspect('equal') doesn't
    # waste canvas with side padding.
    fig_h = 6.0
    fig_w = max(fig_h * aspect * 1.05, 6.5)   # ~5% extra for margins / legend
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Vector field underneath
    strm = ax.streamplot(gx, gy, U, V, color=speed,
                         cmap='coolwarm', linewidth=1.2, arrowsize=1.2)

    # Demos: light gray (raw space)
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], color='0.55', lw=1.4, alpha=0.65)

    # Rollouts (transform back to raw space) — limit plotted rollouts to
    # n_rollouts even if we computed more for metrics.
    n_plot = min(n_rollouts, len(rollout_trajs))
    cmap = plt.cm.tab10(np.linspace(0, 1, max(n_plot, 1)))
    for i, traj in enumerate(rollout_trajs[:n_plot]):
        traj_raw = traj * std + mean
        ax.plot(traj_raw[:, 0], traj_raw[:, 1],
                color=cmap[i], lw=2.6, alpha=0.95, zorder=4)
        ax.plot(traj_raw[0, 0], traj_raw[0, 1],
                'o', color=cmap[i], ms=9,
                mec='black', mew=1.0, zorder=5)

    # Obstacles (raw space)
    for obs in obstacles:
        circ = patches.Circle(obs['center_raw'], obs['radius_raw'],
                              fill=True, fc='red', ec='darkred',
                              lw=2, alpha=0.30, zorder=3)
        ax.add_patch(circ)

    # Goal (raw space)
    ax.plot(goal_raw[0], goal_raw[1], '*', color='gold', ms=24,
            mec='black', mew=1.5, zorder=6)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.set_title(f'Stable NODE ({shape_name})',
                 fontsize=20, fontweight='bold', pad=12)

    fig.tight_layout()

    # ---- Save -----------------------------------------------------------
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    obs_tag = ''
    if obstacles:
        r0 = float(obstacles[0]['radius_raw'])
        obs_tag = f'_obs{len(obstacles)}_r{r0:.2f}'
    user_tag = f'_{out_suffix.lstrip("_")}' if out_suffix else ''
    out = (Path(output_dir)
           / f'{ckpt_prefix}_n{n_steps}{obs_tag}{user_tag}.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Saved: {out}")

    # ---- Metrics (no-obstacle comparison vs LPV-DS / ds-opt) ------------
    if compute_metrics:
        # Need raw velocities too (load_lasa_raw returns them as demos_vel)
        _, demos_vel_raw, _, _ = load_lasa_raw(shape_name, data_dir)
        m = compute_imitation_metrics(
            f_theta, demos_pos_raw, demos_vel_raw,
            mean, std, rollout_trajs, device=device)

        report = (
            f"\n  ==== Imitation metrics ({shape_name}, raw LASA units) ====\n"
            f"  DTWD (ds-opt convention) : {m['dtwd_mean']:.4f} "
            f"+/- {m['dtwd_std']:.4f}  (over {m['n_trajectories']} demos, "
            f"total cost, band=20)\n"
            f"  DTWD (path-normalized)   : {m['dtwd_norm_mean']:.4f} "
            f"+/- {m['dtwd_norm_std']:.4f}  (mm per matched pair)\n"
            f"  RMSE of velocity         : {m['rmse_vel']:.4f}  "
            f"(over {m['n_demo_points']} demo points)\n"
            f"  Mean velocity deviation  : {m['mean_vel_dev']:.4f}  "
            f"(1 - cos(angle))\n"
            f"  Trajectory imitation MSE : {m['imit_loss_mean']:.4f} "
            f"+/- {m['imit_loss_std']:.4f}\n"
        )
        print(report)

        # ---- Safety / CBF metrics (only meaningful with obstacles) ------
        safety_report = ''
        if obstacles:
            s = compute_safety_metrics(f_theta, rollout_trajs, obstacles,
                                       mean, std, device=device)
            if s is not None:
                near_pct = (100.0 * s['n_near_points'] / max(s['n_total_points'], 1))
                safety_report = (
                    f"\n  ==== Safety / CBF metrics ====\n"
                    f"  min clearance            : {s['min_clearance_mm']:.4f} mm  "
                    f"(>0 safe; {s['n_violation_points']} of "
                    f"{s['n_total_points']} pts violated)\n"
                    f"  h_min (normalized)       : {s['h_min']:.4f}  "
                    f"(>0 safe)\n"
                    f"  mean correction          : "
                    f"{s['mean_correction_mm_per_s']:.4f} mm/s  "
                    f"(over all {s['n_total_points']} rollout pts)\n"
                    f"  mean correction near obs : "
                    f"{s['mean_correction_near_obs']:.4f} mm/s  "
                    f"(over {s['n_near_points']} pts = {near_pct:.1f}% within "
                    f"{s['boundary_band_frac']:.0%} r of boundary)\n"
                    f"  boundary-following arc   : "
                    f"{s['boundary_arc_length_mm']:.4f} mm  "
                    f"(arc-length spent inside the boundary band)\n"
                )
                print(safety_report)

        metrics_path = (Path(output_dir)
                        / f'{ckpt_prefix}_n{n_steps}{obs_tag}{user_tag}'
                          '_metrics.txt')
        with open(metrics_path, 'w') as fh:
            fh.write(report)
            if safety_report:
                fh.write(safety_report)
            fh.write(f"\n  per-demo DTWD     : "
                     f"{np.array2string(m['dtwd_per_demo'], precision=4)}\n")
            fh.write(f"  per-demo imit MSE : "
                     f"{np.array2string(m['imit_loss_per_demo'], precision=4)}\n")
        print(f"  Saved metrics: {metrics_path}")

    # ---- Lyapunov function figure (red=low, blue=high) ------------------
    if plot_lyapunov:
        # Frame: reuse the same raw-space window as the poster, but a bit
        # tighter to focus on the demonstration region.
        lx = np.linspace(x_min, x_max, n_lyap_grid)
        ly = np.linspace(y_min, y_max, n_lyap_grid)
        LX, LY = np.meshgrid(lx, ly)
        grid_raw_l = np.stack([LX.ravel(), LY.ravel()], axis=1)
        # V_phi was trained in normalized space -> evaluate on normalized grid
        grid_norm_l = (grid_raw_l - mean) / std
        with torch.no_grad():
            t_l = torch.tensor(grid_norm_l, dtype=torch.float32, device=device)
            g_b = goal_t.unsqueeze(0).expand(len(t_l), -1)
            V_grid = V_phi(t_l, g_b).squeeze(-1).cpu().numpy()
        V_grid = V_grid.reshape(n_lyap_grid, n_lyap_grid)

        fig_l, ax_l = plt.subplots(figsize=(fig_w, fig_h))
        # Filled contour: red=low V (near attractor), blue=high V (far away)
        # -> coolwarm_r matches the reference figure and stays in the same
        # color family as the poster's coolwarm streamplot.
        n_levels = 40
        v_max = float(np.nanpercentile(V_grid, 99))
        levels = np.linspace(0.0, v_max, n_levels)
        cf = ax_l.contourf(LX, LY, V_grid, levels=levels,
                           cmap='coolwarm_r', extend='max')
        # Thin black iso-V lines on top
        ax_l.contour(LX, LY, V_grid, levels=levels,
                     colors='black', linewidths=0.4, alpha=0.6)
        cb = fig_l.colorbar(cf, ax=ax_l, fraction=0.045, pad=0.02)
        cb.ax.tick_params(labelsize=12)

        # Demos in yellow (matches reference figure)
        for pos in demos_pos_raw:
            ax_l.plot(pos[:, 0], pos[:, 1],
                      color='yellow', lw=3.0, alpha=0.95, zorder=4)

        # Attractor as gold star (consistent with the poster figure)
        ax_l.plot(goal_raw[0], goal_raw[1], '*', color='gold', ms=22,
                  mec='black', mew=1.3, zorder=5)

        ax_l.set_xlim(x_min, x_max)
        ax_l.set_ylim(y_min, y_max)
        ax_l.set_aspect('equal')
        ax_l.set_xlabel(r'$x_1$', fontsize=18)
        ax_l.set_ylabel(r'$x_2$', fontsize=18)
        ax_l.tick_params(labelsize=12)
        for spine in ax_l.spines.values():
            spine.set_linewidth(1.2)
        ax_l.set_title(r'$V_\phi(x)$' + f'  ({shape_name})',
                       fontsize=20, fontweight='bold', pad=12)
        fig_l.tight_layout()

        out_l = (Path(output_dir)
                 / f'{ckpt_prefix}_n{n_steps}{obs_tag}{user_tag}'
                   '_lyapunov.png')
        fig_l.savefig(out_l, dpi=200, bbox_inches='tight')
        plt.close(fig_l)
        print(f"  Saved Lyapunov: {out_l}")

    return out


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Poster figure: rollouts overlaid on projected vector field')
    parser.add_argument('--shape', type=str, default='Sshape')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoint')
    parser.add_argument('--output-dir', type=str, default='./results')
    parser.add_argument('--ckpt-prefix', type=str, default=None)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--lyap-type', type=str, default='warped',
                        choices=['icnn', 'posdef', 'picnn', 'warped'])
    parser.add_argument('--alpha', type=float, default=0.01)
    parser.add_argument('--alpha-cbf', type=float, default=1.0)
    parser.add_argument('--cbf-n-iter', type=int, default=2)
    parser.add_argument('--h-cap', type=float, default=float('inf'))

    parser.add_argument('--obs-radius', type=float, default=0.08)
    parser.add_argument('--obs-fracs', type=float, nargs='+',
                        default=[1/3, 2/3])
    parser.add_argument('--obs-centers', type=float, nargs='+', default=None)
    parser.add_argument('--n-obs', type=int, default=0)
    parser.add_argument('--no-obstacles', action='store_true')

    parser.add_argument('--dt', type=float, default=0.005)
    parser.add_argument('--n-steps', type=int, default=2000)
    parser.add_argument('--n-rollouts', type=int, default=7)
    parser.add_argument('--n-grid', type=int, default=20,
                        help='Streamplot grid resolution (validate.py uses 20)')
    parser.add_argument('--out-suffix', type=str, default='report')

    # Imitation metrics (compare with LPV-DS / ds-opt on no-obstacle setup)
    parser.add_argument('--metrics', action='store_true',
                        help='Compute DTWD / RMSE-vel / vel-deviation / '
                             'trajectory imitation loss vs the demos')
    parser.add_argument('--metrics-rollouts', type=str, default='all',
                        choices=['all', 'plotted'],
                        help='"all": one rollout per demo for metrics; '
                             '"plotted": only the plotted ones')

    # Lyapunov function visualization (separate figure, coolwarm_r palette)
    parser.add_argument('--lyapunov', action='store_true',
                        help='Also save a Lyapunov-function contour figure '
                             '(red=low V, blue=high V) with demos overlaid')
    parser.add_argument('--n-lyap-grid', type=int, default=120,
                        help='Grid resolution for the Lyapunov contour plot')

    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    if args.obs_centers is not None:
        if len(args.obs_centers) % 2 != 0:
            raise ValueError("--obs-centers needs an even count of floats")
        centers = [(args.obs_centers[2*i], args.obs_centers[2*i+1])
                   for i in range(len(args.obs_centers) // 2)]
        obstacles_kwargs = dict(radius_frac=args.obs_radius,
                                centers_raw=centers)
    elif args.n_obs > 0:
        fracs = tuple((i + 1) / (args.n_obs + 1) for i in range(args.n_obs))
        obstacles_kwargs = dict(fracs=fracs, radius_frac=args.obs_radius)
    else:
        obstacles_kwargs = dict(fracs=tuple(args.obs_fracs),
                                radius_frac=args.obs_radius)

    make_poster_figure(
        shape_name=args.shape, data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        ckpt_prefix=args.ckpt_prefix, hidden_dim=args.hidden_dim,
        lyap_type=args.lyap_type,
        alpha=args.alpha, alpha_cbf=args.alpha_cbf,
        cbf_n_iter=args.cbf_n_iter,
        obstacles_kwargs=obstacles_kwargs,
        no_obstacles=args.no_obstacles,
        dt=args.dt, n_steps=args.n_steps, n_rollouts=args.n_rollouts,
        n_grid=args.n_grid, h_cap=args.h_cap,
        out_suffix=args.out_suffix, device=device,
        compute_metrics=args.metrics,
        metrics_all_demos=(args.metrics_rollouts == 'all'),
        plot_lyapunov=args.lyapunov,
        n_lyap_grid=args.n_lyap_grid)
