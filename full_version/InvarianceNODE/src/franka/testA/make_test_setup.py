#!/usr/bin/env python3
"""Generate goal pose, obstacle, and a Path-A-compatible Stage-1 checkpoint.

Outputs (relative to this script):
    checkpoints/g_star.npz       g_star: (4, 4) target SE(3) pose
    checkpoints/p_obs.npz        p_obs:  (3,)   obstacle position
    checkpoints/franka_stage1.pt 'arch', 'v_arch', 'f', 'v' (state dicts)

The stage1 checkpoint is loadable by franka.online_filter.load_models when
that pipeline is repointed at testA's model.py / value_model.py (or copied
into a Path A run_sim.py).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from .model import ICNNLyapunov, SE3NeuralODE


def main():
    here = Path(__file__).resolve().parent
    out = here / "checkpoints"
    out.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # Goal: 30 cm above the table, 50 cm in front of the base, EE
    # pointing downward (rotation: Rx(pi))
    # ------------------------------------------------------------------
    g_star = np.eye(4)
    g_star[:3, 3] = [0.5, 0.0, 0.4]
    Rx_pi = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
    ], dtype=np.float64)
    g_star[:3, :3] = Rx_pi
    np.savez(out / "g_star.npz", g_star=g_star)
    print(f"wrote {out/'g_star.npz'}  (translation={g_star[:3, 3].tolist()})")

    # ------------------------------------------------------------------
    # Obstacle on the line between a typical start and the goal
    # ------------------------------------------------------------------
    p_obs = np.array([0.45, 0.0, 0.3], dtype=np.float64)
    np.savez(out / "p_obs.npz", p_obs=p_obs)
    print(f"wrote {out/'p_obs.npz'}  (p_obs={p_obs.tolist()})")

    # ------------------------------------------------------------------
    # Stage-1 dummy checkpoint with Path A architecture
    # ------------------------------------------------------------------
    f_arch = dict(hidden_dim=128, n_layers=3, k_pos=1.0, k_rot=1.0)
    v_arch = dict(hidden_dims=(128, 128), smooth_relu=True)
    f_theta = SE3NeuralODE(**f_arch)
    V_phi = ICNNLyapunov(**v_arch)
    ckpt = {
        "arch": f_arch,
        "v_arch": v_arch,
        "f": f_theta.state_dict(),
        "v": V_phi.state_dict(),
    }
    torch.save(ckpt, out / "franka_stage1.pt")
    print(f"wrote {out/'franka_stage1.pt'}")


if __name__ == "__main__":
    main()
