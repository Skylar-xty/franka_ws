"""Load Franka kinesthetic demos converted to .npz by scripts/rosbag_to_npz.py.

Each .npz holds a single demo with keys:
    g       (T, 4, 4)  end-effector pose in base frame
    xi      (T, 6)     body twist [v, omega]
    t       (T,)       monotonically increasing timestamps in seconds
    q       (T, 7)     joint angles (optional, for diagnostics)
"""

from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Demo:
    g: np.ndarray        # (T, 4, 4)
    xi: np.ndarray       # (T, 6)
    t: np.ndarray        # (T,)
    q: np.ndarray | None = None
    name: str = ""

    @property
    def T(self) -> int:
        return self.g.shape[0]

    def goal(self) -> np.ndarray:
        return self.g[-1].copy()

    def start(self) -> np.ndarray:
        return self.g[0].copy()


def load_demo(path: str | Path) -> Demo:
    """Load a single .npz file."""
    blob = np.load(path)
    return Demo(
        g=blob['g'],
        xi=blob['xi'],
        t=blob['t'],
        q=blob['q'] if 'q' in blob.files else None,
        name=Path(path).stem,
    )


def load_demos(pattern: str) -> list[Demo]:
    """Glob a pattern and load all matching demos."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matched: {pattern}")
    return [load_demo(p) for p in paths]


def consensus_goal(demos: list[Demo]) -> np.ndarray:
    """Average final pose across demos (translation; SLERP for rotation).

    For now: arithmetic mean of translation, SVD-based 'mean rotation' via
    the standard projection to SO(3). Placeholder for a more careful
    Karcher mean if needed.
    """
    Ps = np.stack([d.g[-1, :3, 3] for d in demos], axis=0)
    Rs = np.stack([d.g[-1, :3, :3] for d in demos], axis=0)
    p_bar = Ps.mean(axis=0)
    R_sum = Rs.sum(axis=0)
    U, _, Vt = np.linalg.svd(R_sum)
    R_bar = U @ Vt
    if np.linalg.det(R_bar) < 0:
        U[:, -1] *= -1
        R_bar = U @ Vt
    g_star = np.eye(4)
    g_star[:3, :3] = R_bar
    g_star[:3, 3] = p_bar
    return g_star


def stack_for_training(demos: list[Demo]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate (g, xi) across all demos into flat arrays.

    Returns:
        g_all  (sum_T, 4, 4)
        xi_all (sum_T, 6)
    """
    return (
        np.concatenate([d.g for d in demos], axis=0),
        np.concatenate([d.xi for d in demos], axis=0),
    )
