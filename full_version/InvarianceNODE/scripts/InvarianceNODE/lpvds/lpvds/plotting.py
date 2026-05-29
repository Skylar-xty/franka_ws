"""Visualization helpers for LPV-DS models.

Loose ports of the ``visualize*`` / ``plot_*`` helpers of the ``ds-opt`` toolbox:
reference trajectories, GMM components, DS streamlines, simulated reproductions,
the Lyapunov function and the PC-GMM sampler statistics. 2D-focused; 3D datasets
fall back to line plots.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

if TYPE_CHECKING:
    from .gmm import GmmModel
    from .lpv_ds import LpvDs


def _data_limits(points: np.ndarray, margin: float = 0.15) -> tuple[float, ...]:
    """Axis limits ``(xmin, xmax, ymin, ymax)`` padded around 2D ``points``."""
    lo = points.min(axis=1)
    hi = points.max(axis=1)
    span = np.maximum(hi - lo, 1e-6)
    lo = lo - margin * span
    hi = hi + margin * span
    return float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])


def plot_reference_trajectories(
    Data: np.ndarray,
    att: np.ndarray,
    ax: Any = None,
    vel_samples: int = 10,
    vel_size: float = 0.5,
) -> Any:
    """Scatter reference positions, draw sub-sampled velocity arrows and the attractor."""
    M = Data.shape[0] // 2
    if M != 2:
        raise ValueError("plot_reference_trajectories supports 2D data only")
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    pos = Data[:M, :]
    vel = Data[M:, :]
    ax.scatter(pos[0], pos[1], s=8, c="#1f77b4", alpha=0.5, label="demonstrations")
    idx = np.arange(0, pos.shape[1], max(vel_samples, 1))
    ax.quiver(
        pos[0, idx], pos[1, idx], vel[0, idx], vel[1, idx],
        color="#555555", width=0.004, alpha=0.6,
        angles="xy", scale_units="xy", scale=1.0 / max(vel_size, 1e-6),
    )
    att = np.asarray(att).reshape(-1)
    ax.plot(att[0], att[1], "*", color="crimson", markersize=16, label="attractor")
    ax.set_aspect("equal", "box")
    ax.legend(loc="best", fontsize=8)
    return ax


def plot_gmm(ax: Any, gmm: "GmmModel", n_std: float = 2.0) -> Any:
    """Draw ``n_std``-sigma ellipses for each (2D) GMM component."""
    if gmm.M != 2:
        raise ValueError("plot_gmm supports 2D mixtures only")
    for k in range(gmm.K):
        mu = gmm.Mu[:, k]
        eigvals, eigvecs = np.linalg.eigh(gmm.Sigma[:, :, k])
        angle = np.degrees(np.arctan2(eigvecs[1, -1], eigvecs[0, -1]))
        width, height = 2.0 * n_std * np.sqrt(np.maximum(eigvals[::-1], 0.0))
        ax.add_patch(
            Ellipse(
                xy=mu, width=width, height=height, angle=angle,
                facecolor="orange", edgecolor="darkorange", alpha=0.25, lw=1.5,
            )
        )
        ax.plot(mu[0], mu[1], "+", color="darkorange", markersize=8)
    return ax


def plot_ds_streamlines(
    ds: "LpvDs",
    ax: Any = None,
    limits: tuple[float, ...] | None = None,
    n_grid: int = 60,
    density: float = 1.4,
    data: np.ndarray | None = None,
    figsize: tuple[float, float] = (9, 8),
    equal_aspect: bool = True,
) -> Any:
    """Stream-plot the learned 2D velocity field.

    Parameters
    ----------
    ds : LpvDs
    ax : matplotlib axis, optional
    limits : (xmin, xmax, ymin, ymax), optional
        Plot extent; defaults to the demonstration data (if ``data`` given) or
        the GMM means.
    n_grid : int
        Streamline grid resolution.
    density : float
        ``streamplot`` density.
    data : (2M, N) array, optional
        Demonstration data; when given, the reference positions are scattered
        underneath the streamlines and used to set the plot extent.
    figsize : (w, h)
        Figure size used when a new axis is created.
    equal_aspect : bool
        Force an equal x/y aspect ratio. Set False to let the plot fill a
        non-square figure (a flatter / wider look).
    """
    if ds.M != 2:
        raise ValueError("plot_ds_streamlines supports 2D systems only")
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    if limits is None:
        ref = np.asarray(data)[: ds.M, :] if data is not None else ds.gmm.Mu
        limits = _data_limits(ref)

    # Demonstration data underneath the field.
    if data is not None:
        pos = np.asarray(data)[: ds.M, :]
        ax.scatter(pos[0], pos[1], s=8, c="#1f77b4", alpha=0.35,
                   label="demonstrations", zorder=1)

    xs = np.linspace(limits[0], limits[1], n_grid)
    ys = np.linspace(limits[2], limits[3], n_grid)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.vstack([gx.ravel(), gy.ravel()])      # (2, n_grid^2)
    vel = ds.predict(grid)
    u = vel[0].reshape(gx.shape)
    v = vel[1].reshape(gx.shape)
    speed = np.sqrt(u ** 2 + v ** 2)
    ax.streamplot(gx, gy, u, v, density=density, color=speed, cmap="viridis",
                  linewidth=0.8, zorder=2)
    att = ds.att.reshape(-1)
    ax.plot(att[0], att[1], "*", color="crimson", markersize=18, zorder=6)
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3])
    if equal_aspect:
        ax.set_aspect("equal", "box")
    return ax


def plot_simulated_trajectories(
    ax: Any, x_sim_list: list[np.ndarray], x0_all: np.ndarray | None = None
) -> Any:
    """Overlay simulated reproductions on a 2D axis."""
    for n, x_sim in enumerate(x_sim_list):
        ax.plot(x_sim[0], x_sim[1], "-", color="crimson", lw=2, zorder=5,
                label="reproduction" if n == 0 else None)
    if x0_all is not None:
        ax.plot(x0_all[0], x0_all[1], "o", color="black", markersize=6,
                zorder=6, label="start")
    ax.legend(loc="best", fontsize=8)
    return ax


def plot_lyapunov(
    ds: "LpvDs",
    ax: Any = None,
    limits: tuple[float, ...] | None = None,
    n_grid: int = 80,
    mode: str = "derivative",
) -> Any:
    """Contour-plot the Lyapunov function ``V`` or its derivative ``Vdot`` (2D only).

    ``V(xi) = (xi - att)^T P (xi - att)``; ``Vdot = grad V . f(xi)`` with
    ``grad V = 2 P (xi - att)``.
    """
    if ds.M != 2:
        raise ValueError("plot_lyapunov supports 2D systems only")
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    if limits is None:
        limits = _data_limits(ds.gmm.Mu)
    xs = np.linspace(limits[0], limits[1], n_grid)
    ys = np.linspace(limits[2], limits[3], n_grid)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.vstack([gx.ravel(), gy.ravel()])
    att = ds.att.reshape(-1, 1)
    diff = grid - att
    P = ds.P
    V = np.sum((P @ diff) * diff, axis=0)
    if mode == "function":
        field = V.reshape(gx.shape)
        title = r"$V(\xi) = (\xi-\xi^*)^T P (\xi-\xi^*)$"
    else:
        grad_V = 2.0 * (P @ diff)
        f = ds.predict(grid)
        field = np.sum(grad_V * f, axis=0).reshape(gx.shape)
        title = r"$\dot{V}(\xi)$"
    cs = ax.contourf(gx, gy, field, levels=30, cmap="coolwarm")
    ax.contour(gx, gy, field, levels=10, colors="k", linewidths=0.4)
    plt.colorbar(cs, ax=ax, fraction=0.046, pad=0.04)
    ax.plot(att[0, 0], att[1, 0], "*", color="yellow", markersize=16)
    ax.set_title(title)
    ax.set_aspect("equal", "box")
    return ax


def plot_sampler_stats(psi_stats: dict, axes: Any = None) -> Any:
    """Plot PC-GMM dd-CRP sampler statistics (log-posterior and cluster count)."""
    if axes is None:
        _, axes = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
    iters = np.arange(1, len(psi_stats["post_logprobs"]) + 1)
    axes[0].plot(iters, psi_stats["post_logprobs"], "-o", ms=3)
    axes[0].set_ylabel("log posterior")
    axes[0].grid(True, alpha=0.3)
    axes[1].step(iters, psi_stats["total_clusters"], where="mid")
    axes[1].set_ylabel("estimated K")
    axes[1].set_xlabel("Gibbs iteration")
    axes[1].grid(True, alpha=0.3)
    return axes
