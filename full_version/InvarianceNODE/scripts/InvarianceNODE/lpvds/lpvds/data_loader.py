"""Demonstration-data loading.

Port of ``ds-opt/datasets/load_dataset_DS.m`` and ``processDataStructure.m``.

Array convention follows the MATLAB source: a trajectory / the concatenated
``Data`` matrix has shape ``(2M, N)`` -- rows ``0:M`` are positions, rows
``M:2M`` are velocities, and each column is one time sample.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import scipy.io as sio

# Dataset index -> file name, mirroring load_dataset_DS.m.
DATASET_NAMES: dict[int, str] = {
    1: "2D_messy-snake.mat",
    2: "2D_Lshape.mat",
    3: "2D_Ashape.mat",
    4: "2D_Sshape.mat",
    5: "2D_multi-behavior.mat",
    6: "3D_viapoint_3.mat",
    7: "3D_sink.mat",
    8: "3D_Cshape_bottom.mat",
    9: "3D_Cshape_top.mat",
    10: "3D-pick-box.mat",
    11: "iCubHuman_demos.mat",
}


@dataclass
class ProcessedData:
    """Processed demonstration set ready for LPV-DS learning.

    Attributes
    ----------
    Data : (2M, N) array
        Positions (rows ``0:M``) and velocities (rows ``M:2M``), endpoint-aligned
        so every trajectory ends at the global attractor ``att``.
    Data_sh : (2M, N) array
        Same as ``Data`` but with positions shifted so the attractor sits at the
        origin (used for the WSAQF Lyapunov optimization).
    att : (M, 1) array
        Global attractor (mean of trajectory endpoints).
    x0_all : (M, n_traj) array
        Initial position of each trajectory.
    dt : float
        Sampling time inferred from the first trajectory.
    data : list of (2M, N_l) arrays
        Per-trajectory data (origin-shifted, matching MATLAB's returned ``data``).
    traj_lengths : list of int
        Number of samples in each trajectory (for slicing ``Data`` per trajectory).
    """

    Data: np.ndarray
    Data_sh: np.ndarray
    att: np.ndarray
    x0_all: np.ndarray
    dt: float
    data: list[np.ndarray]
    traj_lengths: list[int]

    @property
    def M(self) -> int:
        """State-space dimension."""
        return self.Data.shape[0] // 2


def _unpack_cell(arr: np.ndarray) -> list[np.ndarray]:
    """Flatten a MATLAB cell array (object ndarray) into a list of 2D arrays."""
    return [np.asarray(c, dtype=float) for c in np.ravel(arr)]


def load_mat_trajectories(mat_path: str, sub_sample: int = 1) -> list[np.ndarray]:
    """Load the ``data`` cell array from a ``.mat`` file.

    Returns a list of ``(2M, N_l)`` trajectory arrays, column-subsampled by
    ``sub_sample``.
    """
    mat = sio.loadmat(mat_path)
    if "data" not in mat:
        raise KeyError(f"{mat_path!r} has no 'data' variable; keys={list(mat)}")
    trajectories = _unpack_cell(mat["data"])
    return [traj[:, ::sub_sample] for traj in trajectories]


def process_data_structure(data: list[np.ndarray]) -> ProcessedData:
    """Compute the attractor, align/shift trajectories and concatenate them.

    Faithful port of ``processDataStructure.m``.
    """
    n_traj = len(data)
    M = data[0].shape[0] // 2

    # Attractor = mean of trajectory endpoints.
    endpoints = np.hstack([traj[:M, -1:] for traj in data])  # (M, n_traj)
    att = endpoints.mean(axis=1, keepdims=True)               # (M, 1)
    shifts = endpoints - att                                  # (M, n_traj)

    data_list: list[np.ndarray] = []
    data_blocks: list[np.ndarray] = []
    data_sh_blocks: list[np.ndarray] = []
    x0_cols: list[np.ndarray] = []
    traj_lengths: list[int] = []

    for l, traj in enumerate(data):
        d = traj.astype(float).copy()
        # Align the endpoint of trajectory l onto the mean endpoint.
        d[:M, :] -= shifts[:, l : l + 1]
        # Zero / smooth the terminal velocities (MATLAB end, end-1, end-2).
        d[M:, -1] = 0.0
        d[M:, -2] = (d[M:, -1] + 0.0) / 2.0
        d[M:, -3] = (d[M:, -3] + d[M:, -2]) / 2.0

        data_blocks.append(d)
        x0_cols.append(d[:M, 0])
        traj_lengths.append(d.shape[1])

        # Origin-shifted copy (attractor at origin) for WSAQF / SEDS.
        d_sh = d.copy()
        d_sh[:M, :] -= att
        d_sh[M:, -1] = 0.0
        data_sh_blocks.append(d_sh)
        data_list.append(d_sh)

    Data = np.hstack(data_blocks)
    Data_sh = np.hstack(data_sh_blocks)
    x0_all = np.column_stack(x0_cols)

    # Sampling time from the first trajectory: dx / xdot over the first step.
    data_12 = data_list[0][:, :M]
    dt = abs((data_12[0, 0] - data_12[0, 1]) / data_12[M, 0])

    return ProcessedData(
        Data=Data,
        Data_sh=Data_sh,
        att=att,
        x0_all=x0_all,
        dt=float(dt),
        data=data_list,
        traj_lengths=traj_lengths,
    )


def load_dataset(
    pkg_dir: str,
    dataset: int,
    sub_sample: int = 1,
    nb_trajectories: int | None = None,
    seed: int = 0,
) -> ProcessedData:
    """Load and process one of the bundled CoRL-paper datasets.

    Parameters
    ----------
    pkg_dir : str
        Directory containing a ``datasets/`` subfolder of ``.mat`` files
        (typically the ``ds-opt`` repository root).
    dataset : int
        Dataset index, see :data:`DATASET_NAMES`.
    sub_sample : int
        Column subsampling step applied to every trajectory.
    nb_trajectories : int, optional
        Number of trajectories to randomly draw (3D datasets only).
    seed : int
        RNG seed for the random trajectory draw.
    """
    if dataset not in DATASET_NAMES:
        raise ValueError(f"Unknown dataset index {dataset}; valid: {sorted(DATASET_NAMES)}")
    mat_path = os.path.join(pkg_dir, "datasets", DATASET_NAMES[dataset])

    # Dataset 1 (messy-snake) is pre-processed and already at the origin.
    if dataset == 1:
        mat = sio.loadmat(mat_path)
        Data = np.asarray(mat["Data"], dtype=float)[:, ::sub_sample]
        x0_all = np.asarray(mat["x0_all"], dtype=float)
        M = Data.shape[0] // 2
        att = np.zeros((M, 1))
        data = [np.asarray(c, dtype=float) for c in np.ravel(mat["data"])]
        data_12 = data[0][:, :M]
        dt = abs((data_12[0, 0] - data_12[0, 1]) / data_12[M, 0])
        return ProcessedData(
            Data=Data,
            Data_sh=Data.copy(),
            att=att,
            x0_all=x0_all,
            dt=float(dt),
            data=data,
            traj_lengths=[Data.shape[1]],
        )

    trajectories = load_mat_trajectories(mat_path, sub_sample=sub_sample)

    # 3D / real datasets: randomly draw a subset of trajectories.
    if dataset > 5 and nb_trajectories is not None and nb_trajectories < len(trajectories):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(trajectories), size=nb_trajectories, replace=False)
        trajectories = [trajectories[i] for i in idx]

    return process_data_structure(trajectories)


def split_trajectories(Data: np.ndarray, traj_lengths: list[int]) -> list[np.ndarray]:
    """Re-split a concatenated ``(2M, N)`` matrix into per-trajectory blocks."""
    blocks: list[np.ndarray] = []
    start = 0
    for length in traj_lengths:
        blocks.append(Data[:, start : start + length])
        start += length
    return blocks


# Motion names of the LASA Handwriting Dataset (30 2D motions).
LASA_NAMES: list[str] = [
    "Angle", "BendedLine", "CShape", "DoubleBendedLine", "GShape", "heee",
    "JShape", "JShape_2", "Khamesh", "Leaf_1", "Leaf_2", "Line", "LShape",
    "NShape", "PShape", "RShape", "Saeghe", "Sharpc", "Sine", "Snake", "Spoon",
    "Sshape", "Trapezoid", "Worm", "WShape", "Zshape",
    "Multi_Models_1", "Multi_Models_2", "Multi_Models_3", "Multi_Models_4",
]


def _lasa_field(demo: np.ndarray, field: str) -> np.ndarray:
    """Extract a numeric field (e.g. ``pos``/``vel``) from a loaded LASA demo struct."""
    v = np.asarray(demo[field])
    while v.dtype == object:
        v = np.asarray(v.flat[0])
    return v.astype(float)


def load_lasa_dataset(
    lasa_dir: str,
    name: str,
    sub_sample: int = 5,
    nb_trajectories: int = 7,
    seed: int = 0,
) -> ProcessedData:
    """Load a motion from the LASA Handwriting Dataset.

    Faithful port of ``ds-opt/datasets/load_LASA_dataset_DS.m``. Each LASA ``.mat``
    holds a ``demos`` cell of structs (fields ``pos``, ``vel``, ...) and ``dt``.
    LASA motions already terminate at the origin, so the attractor is ``[0, 0]``
    and no endpoint alignment / velocity zeroing is applied.

    Parameters
    ----------
    lasa_dir : str
        Path to the dataset; either the folder holding the ``.mat`` files or one
        containing a ``DataSet/`` subfolder.
    name : str
        Motion name, see :data:`LASA_NAMES` (e.g. ``"Sshape"``).
    sub_sample : int
        Column subsampling step (LASA trajectories have ~1000 samples each).
    nb_trajectories : int
        Number of demonstrations to use (max 7; randomly drawn if fewer).
    seed : int
        RNG seed for the random trajectory draw.
    """
    candidates = [
        os.path.join(lasa_dir, f"{name}.mat"),
        os.path.join(lasa_dir, "DataSet", f"{name}.mat"),
    ]
    mat_path = next((c for c in candidates if os.path.isfile(c)), None)
    if mat_path is None:
        raise FileNotFoundError(
            f"LASA motion {name!r} not found under {lasa_dir!r}; "
            f"valid names: {LASA_NAMES}"
        )

    mat = sio.loadmat(mat_path)
    demos = np.ravel(mat["demos"])
    dt = float(np.asarray(mat["dt"]).flat[0])
    n_demos = len(demos)

    idx = np.arange(n_demos)
    if nb_trajectories is not None and nb_trajectories < n_demos:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n_demos, size=nb_trajectories, replace=False))

    data_blocks: list[np.ndarray] = []
    x0_cols: list[np.ndarray] = []
    traj_lengths: list[int] = []
    for k in idx:
        pos = _lasa_field(demos[k], "pos").reshape(2, -1)
        vel = _lasa_field(demos[k], "vel").reshape(2, -1)
        d = np.vstack([pos[:, ::sub_sample], vel[:, ::sub_sample]])
        data_blocks.append(d)
        # MATLAB starts reproductions at the 20th sample (1-based).
        x0_cols.append(d[:2, min(19, d.shape[1] - 1)])
        traj_lengths.append(d.shape[1])

    Data = np.hstack(data_blocks)
    return ProcessedData(
        Data=Data,
        Data_sh=Data.copy(),
        att=np.zeros((2, 1)),
        x0_all=np.column_stack(x0_cols),
        dt=dt,
        data=data_blocks,
        traj_lengths=traj_lengths,
    )
