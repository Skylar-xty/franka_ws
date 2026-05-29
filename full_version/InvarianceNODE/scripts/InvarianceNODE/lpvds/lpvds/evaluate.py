"""Reproduction-accuracy metrics.

Ports ``ds-opt/utils/errror-estimation/{rmse_error,edot_error}.m`` and the DTWD
block of ``demo_learn_lpvDS.m``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .util.linalg import banded_dtw

if TYPE_CHECKING:  # avoid an import cycle at runtime
    from .data_loader import ProcessedData
    from .lpv_ds import LpvDs


def rmse_error(ds: "LpvDs", Xi_ref: np.ndarray, Xi_dot_ref: np.ndarray) -> np.ndarray:
    """Per-sample velocity RMSE, port of ``rmse_error.m``.

    Returns an ``(N,)`` array; each entry is the RMS over state dimensions of the
    velocity-prediction error at that sample.
    """
    xi_dot = ds.predict(Xi_ref)
    err = xi_dot - Xi_dot_ref
    return np.sqrt(np.mean(err ** 2, axis=0))


def mean_rmse(ds: "LpvDs", Xi_ref: np.ndarray, Xi_dot_ref: np.ndarray) -> float:
    """Mean velocity RMSE over the training set."""
    return float(np.mean(rmse_error(ds, Xi_ref, Xi_dot_ref)))


def edot_error(ds: "LpvDs", Xi_ref: np.ndarray, Xi_dot_ref: np.ndarray) -> np.ndarray:
    """Per-sample directional (cosine) error, port of ``edot_error.m``.

    ``e = |1 - cos(angle(xi_dot_pred, xi_dot_ref))|``; samples with a zero
    velocity contribute 0.
    """
    xi_dot = ds.predict(Xi_ref)
    N = Xi_ref.shape[1]
    out = np.zeros(N)
    for i in range(N):
        a = xi_dot[:, i]
        b = Xi_dot_ref[:, i]
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        e = abs(1.0 - (a @ b) / denom) if denom > 0 else 0.0
        out[i] = 0.0 if np.isnan(e) else e
    return out


def mean_edot(ds: "LpvDs", Xi_ref: np.ndarray, Xi_dot_ref: np.ndarray) -> float:
    """Mean directional error over the training set."""
    return float(np.mean(edot_error(ds, Xi_ref, Xi_dot_ref)))


def dtwd(
    Xi_ref: np.ndarray,
    x_sim_list: list[np.ndarray],
    traj_lengths: list[int],
    window: int = 20,
) -> np.ndarray:
    """DTW distance between reproduced and reference trajectories.

    Parameters
    ----------
    Xi_ref : (M, N) array
        Concatenated reference positions.
    x_sim_list : list of (M, n_steps) arrays
        Simulated trajectories (one per demonstration).
    traj_lengths : list of int
        Sample count of each reference trajectory.
    window : int
        Sakoe-Chiba band width.

    Returns
    -------
    (n_traj,) array of DTW distances.
    """
    out = np.zeros(len(x_sim_list))
    start = 0
    for n, x_sim in enumerate(x_sim_list):
        length = traj_lengths[n]
        ref = Xi_ref[:, start : start + length]
        start += length
        out[n] = banded_dtw(x_sim.T, ref.T, window)
    return out


def evaluate_all(ds: "LpvDs", processed: "ProcessedData", verbose: bool = True) -> dict:
    """Compute RMSE, directional error and DTWD, returning a metrics dict."""
    M = processed.M
    Xi_ref = processed.Data[:M, :]
    Xi_dot_ref = processed.Data[M:, :]

    rmse = mean_rmse(ds, Xi_ref, Xi_dot_ref)
    edot = mean_edot(ds, Xi_ref, Xi_dot_ref)

    x_sim_list = ds.simulate_all(processed.x0_all)
    dtw_vals = dtwd(Xi_ref, x_sim_list, processed.traj_lengths)

    metrics = {
        "rmse": rmse,
        "edot": edot,
        "dtwd_mean": float(np.mean(dtw_vals)),
        "dtwd_std": float(np.std(dtw_vals)),
        "x_sim": x_sim_list,
    }

    if verbose:
        order = ds.ctr_type + 1
        print(f"LPV-DS (O{order}) prediction RMSE on training set: {rmse:.6f}")
        print(f"LPV-DS (O{order}) e_dot on training set:           {edot:.6f}")
        print(
            f"LPV-DS DTWD of reproduced trajectories: "
            f"{metrics['dtwd_mean']:.4f} +/- {metrics['dtwd_std']:.4f}"
        )
    return metrics
