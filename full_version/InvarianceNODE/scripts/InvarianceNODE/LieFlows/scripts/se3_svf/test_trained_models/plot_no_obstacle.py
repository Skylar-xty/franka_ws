"""Plot LieFlows SE(3) reproductions vs demonstrations -- no obstacle.

Mirrors the ``quaternion_ds/main.py`` plotting style:

  * figure 1 (`figure_1_traj.png`):
        SE(3) tangent components (x, y, z, omega_x, omega_y, omega_z) over time
        -- demonstrations in grey, DS reproduction in per-component colours.

  * figure 5 (`figure_5_ds.png`):
        3D end-effector position trajectory
        -- demonstrations in grey, DS reproductions in colour.

Loads a trained model from `runs_external/<task>/model.pth`, then rolls out the
DS from each demonstration's initial pose. No safety filter, no obstacle.

Run from anywhere:
    python scripts/se3_svf/test_trained_models/plot_no_obstacle.py --task pouring
"""

import argparse
import os
import sys

# Make `liesvf` importable and let us pull helpers from test_external_datasets.
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_HERE, "..", "..", ".."))
_SE3_DIR = os.path.normpath(os.path.join(_HERE, ".."))
for _p in (_REPO_ROOT, _SE3_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  registers '3d'

from test_external_datasets import (                       # noqa: E402
    GenericSE3Dataset, build_model, x_hat_to_H, rollout,
)
from liesvf.utils import load_torch_file                   # noqa: E402


_DEFAULT_DATA = {
    "pouring":      "se3-dataset/Dataset/clfd_data/pouring.npy",
    "pouring_m":    "se3-dataset/Dataset/clfd_data/pouring.npy",
    "bottle2shelf": "se3-dataset/Dataset/clfd_data/bottle2shelf.npy",
    "bottle2shelf_m": "se3-dataset/Dataset/clfd_data/bottle2shelf.npy",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", type=str, default="pouring",
                   help="folder name under runs_external/ holding model.pth")
    p.add_argument("--data", type=str, default=None,
                   help="explicit path to .npy dataset (overrides --task default)")
    p.add_argument("--max-trajs", type=int, default=5)
    p.add_argument("--pos-scale", type=float, default=0.01,
                   help="position scaling factor (CLFD ships in cm, set 0.01 for m)")
    p.add_argument("--n-rollout", type=int, default=None,
                   help="number of integration steps (default = demo length - 1)")
    p.add_argument("--demo-idx", type=int, default=0,
                   help="which demo's initial pose to start the reproduction from")
    p.add_argument("--integration", type=str, default="way1",
                   choices=("way1", "way2", "ref_latent"))
    p.add_argument("--alpha-latent", type=float, default=1.15)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs_dir = os.path.normpath(os.path.join(_SE3_DIR, "runs_external"))
    out_dir = os.path.join(runs_dir, args.task)
    ckpt = os.path.join(out_dir, "model.pth")

    if args.data is None:
        rel = _DEFAULT_DATA.get(args.task)
        if rel is None:
            raise SystemExit(
                f"unknown --task {args.task!r}; pass --data explicitly")
        invariance_root = os.path.normpath(os.path.join(_REPO_ROOT, ".."))
        data_path = os.path.join(invariance_root, rel)
    else:
        data_path = os.path.abspath(args.data)

    print(f"[plot_no_obstacle] task={args.task}")
    print(f"[plot_no_obstacle] data={data_path}")
    print(f"[plot_no_obstacle] ckpt={ckpt}")

    data = GenericSE3Dataset(
        data_path, fmt="auto", dt=0.01,
        max_trjs=args.max_trajs, pos_scale=args.pos_scale,
    )
    msvf = build_model(data.goal_H, args.device)
    msvf.load_state_dict(load_torch_file(ckpt)["params"])
    msvf.eval()

    # SE(3) tangent of each demo + the trajectory back in SE(3) for the 3D plot.
    H_demos = []
    for demo_x in data.main_trajs:
        T = demo_x.shape[0]
        H_demos.append(np.array([x_hat_to_H(demo_x[t], data.goal_H) for t in range(T)]))

    # One representative reproduction, starting from demo --demo-idx's IC.
    seed_demo = data.main_trajs[args.demo_idx]
    steps = args.n_rollout if args.n_rollout is not None else seed_demo.shape[0] - 1
    print(f"[plot_no_obstacle] rolling out from demo {args.demo_idx} for {steps} steps "
          f"({args.integration}) ...")
    roll_x, H_roll = rollout(
        msvf, seed_demo[0], steps, data.dt, data.goal_H,
        args.integration, args.alpha_latent, args.device,
    )
    print(f"[plot_no_obstacle] rollout shape = {roll_x.shape}")

    # ---------------- Figure 1: tangent components vs time ------------------
    comp_names = ["$x$", "$y$", "$z$",
                  r"$\omega_x$", r"$\omega_y$", r"$\omega_z$"]
    comp_colors = ["#FFB3B3", "#E55", "#7a1f1f",
                   "#B3D9B3", "#3a8f3a", "#1c4d1c"]
    fig, ax = plt.subplots(figsize=(12, 8))
    for i, demo_x in enumerate(data.main_trajs):
        for k in range(6):
            ax.plot(demo_x[:, k], color="0.55", lw=1.0, alpha=0.45,
                    label="Demonstrations" if (i == 0 and k == 0) else None)
    for k in range(6):
        ax.plot(roll_x[:, k], color=comp_colors[k], lw=2.5, alpha=1.0,
                label=f"Reproduction {comp_names[k]}")
    ax.set_xlabel("step")
    ax.set_ylabel(r"$\hat{x}$ component")
    ax.set_title(f"LieFlows SE(3) — {args.task}  "
                 f"(demo {args.demo_idx}, integration={args.integration})")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    fig1_path = os.path.join(out_dir, "figure_1_traj.png")
    fig.tight_layout()
    fig.savefig(fig1_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_no_obstacle] saved {fig1_path}")

    # ---------------- Figure 5: 3D end-effector position --------------------
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")
    for i, H_demo in enumerate(H_demos):
        ax.plot(H_demo[:, 0, 3], H_demo[:, 1, 3], H_demo[:, 2, 3],
                color="0.55", lw=1.3, alpha=0.7,
                label="Demonstration" if i == 0 else None)
    ax.plot(H_roll[:, 0, 3], H_roll[:, 1, 3], H_roll[:, 2, 3],
            color="C0", lw=2.5, alpha=1.0, label="Reproduction")
    g = data.goal_H[:3, 3]
    ax.scatter(*g, c="red", s=120, marker="*", edgecolor="k",
               label=r"Goal $H_o$", zorder=10)
    ic = H_roll[0, :3, 3]
    ax.scatter(*ic, c="black", s=60, marker="o", label="IC", zorder=10)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_title(f"SE(3) end-effector trajectory — {args.task}  "
                 f"({args.integration})")
    ax.legend(loc="best", fontsize=10)
    fig5_path = os.path.join(out_dir, "figure_5_ds.png")
    fig.tight_layout()
    fig.savefig(fig5_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_no_obstacle] saved {fig5_path}")


if __name__ == "__main__":
    main()
