"""
Stage 1 validation — 6-panel diagnostic figure for a stage1.py checkpoint.

Panels:
  (0,0)  Rollouts vs demos in raw space
  (0,1)  Projected vector field f_θ(x)         — what the rollout actually sees
  (0,2)  Raw vector field  hat f(x)            — bypassing the projection
  (1,0)  Lyapunov contour V_φ(x) with rollouts overlayed
  (1,1)  V_φ along rollouts                    — should monotonically decrease
  (1,2)  Total correction magnitude heatmap   — ‖f_proj − f_raw‖ over the
         workspace; small everywhere means the projection is near-identity
         (i.e. f_hat already satisfies CLF on the data manifold).

Usage:
  # auto-detect checkpoint
  python validation_stage1.py --shape Sshape

  # explicit prefix
  python validation_stage1.py --shape Sshape \
      --ckpt-prefix Sshape_warped_h128_proj_a0.01_e20000_lr0.002_lp0.5
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import ICNN, PosDefICNN, PICNN, WarpedICNN, NeuralODE
from data_loader.data import load_lasa_raw, load_lasa_numpy
from stage2_train import get_normalization_params


# ---------------------------------------------------------------------------
def load_stage1(shape_name, checkpoint_dir, ckpt_prefix=None,
                hidden_dim=128, lyap_type="warped", alpha=0.01, device="cpu"):
    f_theta = NeuralODE(hidden_dim=hidden_dim).to(device)
    V_classes = {"icnn": ICNN, "posdef": PosDefICNN,
                 "picnn": PICNN, "warped": WarpedICNN}
    V_phi = V_classes[lyap_type](
        input_dim=2, hidden_dims=[hidden_dim, hidden_dim]).to(device)

    if ckpt_prefix is None:
        import glob
        pattern = (f"{checkpoint_dir}/{shape_name}_{lyap_type}_h{hidden_dim}"
                   f"_*_ode.pt")
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No checkpoint matched: {pattern}")
        ckpt_prefix = Path(matches[-1]).stem.replace("_ode", "")
        print(f"  Auto-detected checkpoint: {ckpt_prefix}")

    dummy_goal = torch.zeros(2, device=device)
    f_theta.enable_projection(V_phi, dummy_goal, alpha=alpha)
    f_theta.load_state_dict(
        torch.load(f"{checkpoint_dir}/{ckpt_prefix}_ode.pt",
                   map_location=device),
        strict=False)
    V_phi.load_state_dict(
        torch.load(f"{checkpoint_dir}/{ckpt_prefix}_lyapunov.pt",
                   map_location=device))
    f_theta.disable_projection()
    f_theta.eval()
    V_phi.eval()
    return f_theta, V_phi, ckpt_prefix


# ---------------------------------------------------------------------------
def validate(shape_name="Sshape", data_dir=None,
             checkpoint_dir="./checkpoint", output_dir="./results",
             ckpt_prefix=None, hidden_dim=128, lyap_type="warped",
             alpha=0.01,
             dt=0.005, n_steps=2000, n_rollouts=7,
             out_suffix="", device="cpu"):

    print(f"\n{'=' * 60}\nStage 1 validation — {shape_name}\n{'=' * 60}")

    f_theta, V_phi, ckpt_prefix = load_stage1(
        shape_name, checkpoint_dir, ckpt_prefix=ckpt_prefix,
        hidden_dim=hidden_dim, lyap_type=lyap_type,
        alpha=alpha, device=device)
    print(f"  Loaded: {ckpt_prefix}")

    # Data + normalization
    demos_pos_raw, _, _, goal_raw = load_lasa_raw(shape_name, data_dir)
    pos_norm, vel_norm, goal_norm = load_lasa_numpy(shape_name, data_dir)
    mean, std = get_normalization_params(shape_name, data_dir)
    goal_t = torch.tensor(goal_norm, dtype=torch.float32, device=device)

    # Enable CLF projection for inference
    f_theta.enable_projection(V_phi, goal_t, alpha=alpha)

    # ---- Rollouts (Euler under projected forward) ----
    rollout_trajs = []
    for i in range(min(n_rollouts, len(demos_pos_raw))):
        x0 = (demos_pos_raw[i][0] - mean) / std
        x = x0.copy()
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

    # ---- Grids for vector fields and contours ----
    margin = 0.5
    x_min = pos_norm[:, 0].min() - margin
    x_max = pos_norm[:, 0].max() + margin
    y_min = pos_norm[:, 1].min() - margin
    y_max = pos_norm[:, 1].max() + margin
    n_grid = 20
    gx = np.linspace(x_min, x_max, n_grid)
    gy = np.linspace(y_min, y_max, n_grid)
    GX, GY = np.meshgrid(gx, gy)
    grid_pts = np.stack([GX.ravel(), GY.ravel()], axis=1)
    grid_t = torch.tensor(grid_pts, dtype=torch.float32, device=device)

    # Projected field
    grid_t_g = grid_t.requires_grad_(True)
    f_proj = f_theta(None, grid_t_g).detach().cpu().numpy()
    U_p = f_proj[:, 0].reshape(n_grid, n_grid)
    V_p = f_proj[:, 1].reshape(n_grid, n_grid)

    # Raw f_hat (no projection)
    with torch.no_grad():
        f_raw = f_theta.net(grid_t).cpu().numpy()
    U_r = f_raw[:, 0].reshape(n_grid, n_grid)
    V_r = f_raw[:, 1].reshape(n_grid, n_grid)

    # Correction magnitude on a finer grid
    n_heat = 40
    hx = np.linspace(x_min, x_max, n_heat)
    hy = np.linspace(y_min, y_max, n_heat)
    HX, HY = np.meshgrid(hx, hy)
    heat_pts_t = torch.tensor(
        np.stack([HX.ravel(), HY.ravel()], axis=1),
        dtype=torch.float32, device=device).requires_grad_(True)
    f_proj_h = f_theta(None, heat_pts_t).detach().cpu().numpy()
    with torch.no_grad():
        f_raw_h = f_theta.net(heat_pts_t).cpu().numpy()
    corr_mag = np.linalg.norm(f_proj_h - f_raw_h, axis=1) \
        .reshape(n_heat, n_heat)

    # Lyapunov contour
    n_contour = 60
    cx = np.linspace(x_min, x_max, n_contour)
    cy = np.linspace(y_min, y_max, n_contour)
    CX, CY = np.meshgrid(cx, cy)
    with torch.no_grad():
        ct = torch.tensor(np.stack([CX.ravel(), CY.ravel()], axis=1),
                          dtype=torch.float32, device=device)
        V_grid = V_phi(ct, goal_t.unsqueeze(0).expand(len(ct), -1))
        V_grid = V_grid.squeeze(-1).cpu().numpy().reshape(n_contour, n_contour)

    # V along rollouts
    V_along = []
    for traj in rollout_trajs:
        with torch.no_grad():
            tt = torch.tensor(traj, dtype=torch.float32, device=device)
            V_along.append(
                V_phi(tt, goal_t.unsqueeze(0).expand(len(tt), -1))
                .squeeze(-1).cpu().numpy())

    # Task MSE on data
    pos_t = torch.tensor(pos_norm, dtype=torch.float32, device=device)
    vel_t = torch.tensor(vel_norm, dtype=torch.float32, device=device)
    pos_t_g = pos_t.detach().requires_grad_(True)
    vel_pred = f_theta(None, pos_t_g).detach()
    task_mse = ((vel_pred - vel_t) ** 2).mean().item()

    # Raw CLF violation diagnostics
    x_check = pos_t.detach().requires_grad_(True)
    V_check = V_phi(x_check, goal_t.unsqueeze(0).expand(len(x_check), -1))
    gV = torch.autograd.grad(V_check.sum(), x_check, create_graph=False)[0]
    with torch.no_grad():
        f_raw_data = f_theta.net(pos_t)
        raw_viol = (gV * f_raw_data).sum(dim=-1) + alpha * V_check.squeeze()
        raw_vr = (raw_viol > 1e-2).float().mean().item()
        raw_mag = raw_viol.clamp(min=0).mean().item()

    print(f"  Task MSE          : {task_mse:.6f}")
    print(f"  CLF raw viol rate : {raw_vr:.1%}  (mag={raw_mag:.4f})")

    # ---- 6-panel figure ----
    fig, axes = plt.subplots(2, 3, figsize=(24, 14))
    cmap_traj = plt.cm.Set1(np.linspace(0, 0.8, len(rollout_trajs)))

    # ----- (0,0) Trajectories in raw space -----
    ax = axes[0, 0]
    for pos in demos_pos_raw:
        ax.plot(pos[:, 0], pos[:, 1], "k-", alpha=0.2, lw=1)
    for i, traj in enumerate(rollout_trajs):
        traj_raw = traj * std + mean
        ax.plot(traj_raw[:, 0], traj_raw[:, 1], "-",
                color=cmap_traj[i], lw=2, label=f"IC {i}", alpha=0.85)
        ax.plot(traj_raw[0, 0], traj_raw[0, 1], "o",
                color=cmap_traj[i], ms=7)
    ax.plot(goal_raw[0], goal_raw[1], "r*", ms=20,
            markeredgecolor="black", markeredgewidth=1.5,
            label="Goal", zorder=5)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title(f"{shape_name}: Rollout vs Demo (raw)", fontweight="bold")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # ----- (0,1) Projected vector field -----
    ax = axes[0, 1]
    speed_p = np.sqrt(U_p ** 2 + V_p ** 2)
    ax.streamplot(gx, gy, U_p, V_p, color=speed_p,
                  cmap="coolwarm", linewidth=1.2, arrowsize=1.2)
    ax.scatter(pos_norm[:, 0], pos_norm[:, 1], c="k", s=1, alpha=0.1)
    ax.plot(goal_norm[0], goal_norm[1], "r*", ms=18,
            markeredgecolor="black", markeredgewidth=1.5)
    ax.set_title(r"Projected $f_\theta$ (CLF)", fontweight="bold")
    ax.set_xlabel(r"$x_1$ (norm)")
    ax.set_ylabel(r"$x_2$ (norm)")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)

    # ----- (0,2) Raw vector field -----
    ax = axes[0, 2]
    speed_r = np.sqrt(U_r ** 2 + V_r ** 2)
    ax.streamplot(gx, gy, U_r, V_r, color=speed_r,
                  cmap="coolwarm", linewidth=1.2, arrowsize=1.2)
    ax.scatter(pos_norm[:, 0], pos_norm[:, 1], c="k", s=1, alpha=0.1)
    ax.plot(goal_norm[0], goal_norm[1], "r*", ms=18,
            markeredgecolor="black", markeredgewidth=1.5)
    ax.set_title(r"Raw $\hat{f}(x)$ (no projection)", fontweight="bold")
    ax.set_xlabel(r"$x_1$ (norm)")
    ax.set_ylabel(r"$x_2$ (norm)")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)

    # ----- (1,0) Lyapunov contour -----
    ax = axes[1, 0]
    levels = np.linspace(0, np.percentile(V_grid, 95), 25)
    cf = ax.contourf(CX, CY, V_grid, levels=levels, cmap="YlOrRd",
                     alpha=0.85)
    ax.contour(CX, CY, V_grid, levels=levels,
               colors="black", linewidths=0.3, alpha=0.5)
    for traj in rollout_trajs:
        ax.plot(traj[:, 0], traj[:, 1], "b-", lw=1.5, alpha=0.6)
    ax.plot(goal_norm[0], goal_norm[1], "r*", ms=18,
            markeredgecolor="black", markeredgewidth=1.5)
    ax.set_title(f"{lyap_type} Lyapunov " + r"$V_\phi(x)$",
                 fontweight="bold")
    ax.set_xlabel(r"$x_1$ (norm)")
    ax.set_ylabel(r"$x_2$ (norm)")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)
    plt.colorbar(cf, ax=ax, label=r"$V_\phi(x)$")

    # ----- (1,1) V along rollouts -----
    ax = axes[1, 1]
    for i, V_hist in enumerate(V_along):
        t = np.arange(len(V_hist)) * dt
        ax.plot(t, V_hist, color=cmap_traj[i], lw=1.6,
                label=f"IC {i}", alpha=0.85)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$V_\phi(x(t))$")
    ax.set_title(r"$V_\phi$ along rollout (should decrease)",
                 fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ----- (1,2) Correction magnitude -----
    ax = axes[1, 2]
    cf2 = ax.pcolormesh(HX, HY, corr_mag, cmap="hot_r", shading="auto")
    ax.contour(HX, HY, corr_mag, levels=8,
               colors="black", linewidths=0.4, alpha=0.5)
    for traj in rollout_trajs:
        ax.plot(traj[:, 0], traj[:, 1], "c-", lw=1.0, alpha=0.6)
    ax.plot(goal_norm[0], goal_norm[1], "r*", ms=18,
            markeredgecolor="black", markeredgewidth=1.5)
    ax.set_title(r"Correction $\|f_{\text{proj}} - \hat f\|$ "
                 r"(should be small)", fontweight="bold")
    ax.set_xlabel(r"$x_1$ (norm)")
    ax.set_ylabel(r"$x_2$ (norm)")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)
    plt.colorbar(cf2, ax=ax, label=r"$\|\Delta f\|$")

    fig.suptitle(
        f'Stage 1 validation — "{shape_name}"  |  '
        f"Task MSE={task_mse:.6f}  |  "
        f"CLF raw viol={raw_vr:.1%} (mag={raw_mag:.4f})",
        fontsize=13, fontweight="bold")
    fig.tight_layout()

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    user_tag = f"_{out_suffix.lstrip('_')}" if out_suffix else ""
    out = (Path(output_dir)
           / f"{ckpt_prefix}_n{n_steps}{user_tag}_validation.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 1 validation (6-panel diagnostic figure)")
    parser.add_argument("--shape", type=str, default="Sshape")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoint")
    parser.add_argument("--output-dir", type=str, default="./results")
    parser.add_argument("--ckpt-prefix", type=str, default=None)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lyap-type", type=str, default="warped",
                        choices=["icnn", "posdef", "picnn", "warped"])
    parser.add_argument("--alpha", type=float, default=0.01)

    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--n-steps", type=int, default=2000)
    parser.add_argument("--n-rollouts", type=int, default=7)
    parser.add_argument("--out-suffix", type=str, default="")

    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    validate(shape_name=args.shape, data_dir=args.data_dir,
             checkpoint_dir=args.checkpoint_dir,
             output_dir=args.output_dir,
             ckpt_prefix=args.ckpt_prefix, hidden_dim=args.hidden_dim,
             lyap_type=args.lyap_type, alpha=args.alpha,
             dt=args.dt, n_steps=args.n_steps, n_rollouts=args.n_rollouts,
             out_suffix=args.out_suffix, device=device)


if __name__ == "__main__":
    main()
