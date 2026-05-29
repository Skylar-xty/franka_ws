"""
LASA Handwriting Dataset Visualization

Generates two figures per shape:
  1. Comprehensive 4-subplot overview (trajectories, velocity field, statistics)
  2. Trajectories with sample obstacle circles (for Stage 2 CBF evaluation)

Usage:
  python visualize.py                        # default: Angle
  python visualize.py JShape
  python visualize.py --shape Angle --shape JShape --compare
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import argparse

from data import load_lasa_raw, get_available_shapes


# ---------------------------------------------------------------------------
# Figure 1: comprehensive 4-subplot visualization
# ---------------------------------------------------------------------------
def plot_comprehensive(shape_name, demos_pos, demos_vel, goal, output_dir):
    """
    Create a 2x2 figure:
      [1] All demo trajectories   [2] Points colored by speed
      [3] Interpolated streamplot  [4] Speed histogram
    """
    all_pos = np.vstack(demos_pos)
    all_vel = np.vstack(demos_vel)
    speed = np.linalg.norm(all_vel, axis=1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --- subplot 1: trajectories ---
    ax = axes[0, 0]
    colors = plt.cm.tab10(np.linspace(0, 1, len(demos_pos)))
    for i, pos in enumerate(demos_pos):
        ax.plot(pos[:, 0], pos[:, 1], '-', color=colors[i],
                alpha=0.7, linewidth=2, label=f'Demo {i+1}')
        ax.plot(pos[0, 0], pos[0, 1], 'o', color=colors[i], markersize=5)
    ax.plot(goal[0], goal[1], 'r*', markersize=20,
            markeredgecolor='black', markeredgewidth=1.5, label='Goal')
    ax.set_xlabel(r'$x_1$ (m)')
    ax.set_ylabel(r'$x_2$ (m)')
    ax.set_title(f'{shape_name}: Trajectories', fontweight='bold')
    ax.legend(fontsize=7, loc='best')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # --- subplot 2: scatter colored by speed ---
    ax = axes[0, 1]
    sc = ax.scatter(all_pos[:, 0], all_pos[:, 1],
                    c=speed, cmap='viridis', s=6, alpha=0.6)
    ax.plot(goal[0], goal[1], 'r*', markersize=20,
            markeredgecolor='black', markeredgewidth=1.5)
    ax.set_xlabel(r'$x_1$ (m)')
    ax.set_ylabel(r'$x_2$ (m)')
    ax.set_title(r'Speed $\|\dot{x}\|$', fontweight='bold')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax, label=r'$\|\dot{x}\|$ (m/s)')

    # --- subplot 3: k-NN interpolated vector field (streamplot) ---
    ax = axes[1, 0]
    margin = 0.15 * max(all_pos[:, 0].ptp(), all_pos[:, 1].ptp())
    x_lo, x_hi = all_pos[:, 0].min() - margin, all_pos[:, 0].max() + margin
    y_lo, y_hi = all_pos[:, 1].min() - margin, all_pos[:, 1].max() + margin
    n_grid = 15
    gx = np.linspace(x_lo, x_hi, n_grid)
    gy = np.linspace(y_lo, y_hi, n_grid)
    grid_x, grid_y = np.meshgrid(gx, gy)
    grid_vx = np.zeros_like(grid_x)
    grid_vy = np.zeros_like(grid_y)

    k = min(10, len(all_pos))
    for i in range(n_grid):
        for j in range(n_grid):
            pt = np.array([grid_x[i, j], grid_y[i, j]])
            dists = np.linalg.norm(all_pos - pt, axis=1)
            idx = np.argpartition(dists, k)[:k]
            weights = 1.0 / (dists[idx] + 1e-8)
            weights /= weights.sum()
            grid_vx[i, j] = (weights * all_vel[idx, 0]).sum()
            grid_vy[i, j] = (weights * all_vel[idx, 1]).sum()

    mag = np.sqrt(grid_vx**2 + grid_vy**2)
    stream = ax.streamplot(gx, gy, grid_vx, grid_vy,
                           color=mag, cmap='coolwarm',
                           linewidth=1.2, arrowsize=1.2)
    for pos in demos_pos:
        ax.plot(pos[:, 0], pos[:, 1], 'k-', alpha=0.15, linewidth=0.8)
    ax.plot(goal[0], goal[1], 'r*', markersize=20,
            markeredgecolor='black', markeredgewidth=1.5)
    ax.set_xlabel(r'$x_1$ (m)')
    ax.set_ylabel(r'$x_2$ (m)')
    ax.set_title('Interpolated Vector Field', fontweight='bold')
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.grid(True, alpha=0.3)
    plt.colorbar(stream.lines, ax=ax, label='Speed (m/s)')

    # --- subplot 4: speed histogram ---
    ax = axes[1, 1]
    ax.hist(speed, bins=40, alpha=0.7, color='steelblue', edgecolor='black')
    ax.axvline(speed.mean(), color='red', ls='--', lw=2,
               label=f'Mean: {speed.mean():.3f}')
    ax.axvline(np.percentile(speed, 95), color='orange', ls='--', lw=2,
               label=f'95th pct: {np.percentile(speed, 95):.3f}')
    ax.set_xlabel('Speed (m/s)')
    ax.set_ylabel('Count')
    ax.set_title('Speed Distribution', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle(f'LASA "{shape_name}"  ({len(demos_pos)} demos, '
                 f'{len(all_pos)} points)', fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()

    out = Path(output_dir) / f'{shape_name}_viz.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Figure 2: trajectories with sample obstacles
# ---------------------------------------------------------------------------
def plot_with_obstacles(shape_name, demos_pos, goal, output_dir,
                        obstacle_fracs=(1/3, 2/3), obstacle_radius=None):
    """
    Plot all trajectories with circular obstacles placed at given fractions
    along the *first* demonstration (consistent, reproducible placement).

    obstacle_radius defaults to 8% of the trajectory bounding-box diagonal.
    """
    ref_traj = demos_pos[0]  # Use first demo as reference for obstacle placement
    all_pos = np.vstack(demos_pos)

    # Compute default radius from bounding box
    if obstacle_radius is None:
        bbox_diag = np.linalg.norm(all_pos.max(axis=0) - all_pos.min(axis=0))
        obstacle_radius = 0.08 * bbox_diag

    fig, ax = plt.subplots(figsize=(9, 8))

    # Draw trajectories
    for i, pos in enumerate(demos_pos):
        ax.plot(pos[:, 0], pos[:, 1], 'b-', alpha=0.4, linewidth=2,
                label='Demonstrations' if i == 0 else '')

    # Draw goal
    ax.plot(goal[0], goal[1], 'r*', markersize=22,
            markeredgecolor='black', markeredgewidth=2, label='Goal', zorder=5)

    # Draw obstacles along the reference trajectory
    for frac in obstacle_fracs:
        idx = int(len(ref_traj) * frac)
        center = ref_traj[min(idx, len(ref_traj) - 1)]
        circle = patches.Circle(center, obstacle_radius, fill=True,
                                facecolor='red', edgecolor='darkred',
                                linewidth=2, alpha=0.25, zorder=3)
        ax.add_patch(circle)
        ax.plot(center[0], center[1], 'r+', markersize=12, markeredgewidth=2)

    ax.set_xlabel(r'$x_1$ (m)', fontsize=12)
    ax.set_ylabel(r'$x_2$ (m)', fontsize=12)
    ax.set_title(f'{shape_name}: Trajectories + Obstacles', fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    pad = 0.2 * np.linalg.norm(all_pos.max(axis=0) - all_pos.min(axis=0))
    ax.set_xlim(all_pos[:, 0].min() - pad, all_pos[:, 0].max() + pad)
    ax.set_ylim(all_pos[:, 1].min() - pad, all_pos[:, 1].max() + pad)

    fig.tight_layout()
    out = Path(output_dir) / f'{shape_name}_obstacles.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Figure 3 (optional): compare multiple shapes side-by-side
# ---------------------------------------------------------------------------
def plot_compare(shape_names, data_dir, output_dir):
    """Plot a grid of shapes for side-by-side comparison."""
    n = len(shape_names)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, name in enumerate(shape_names):
        ax = axes[i]
        try:
            demos_pos, _, _, goal = load_lasa_raw(name, data_dir)
        except FileNotFoundError:
            ax.set_title(f'{name} (not found)')
            continue
        colors = plt.cm.tab10(np.linspace(0, 1, len(demos_pos)))
        for j, pos in enumerate(demos_pos):
            ax.plot(pos[:, 0], pos[:, 1], '-', color=colors[j],
                    alpha=0.6, linewidth=1.5)
        ax.plot(goal[0], goal[1], 'r*', markersize=14,
                markeredgecolor='black', markeredgewidth=1)
        ax.set_title(name, fontweight='bold')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8)

    for i in range(n, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle('LASA Shape Comparison', fontsize=14, fontweight='bold')
    fig.tight_layout()
    out = Path(output_dir) / 'shapes_comparison.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def visualize(shape_name='Angle', data_dir=None, output_dir='./results'):
    """Load one shape and generate both figures."""
    Path(output_dir).mkdir(exist_ok=True)

    print(f"\nLoading {shape_name}...")
    demos_pos, demos_vel, _, goal = load_lasa_raw(shape_name, data_dir)

    n_pts = sum(len(p) for p in demos_pos)
    print(f"  {len(demos_pos)} demos, {n_pts} total points")
    print(f"  X range: [{demos_pos[0][:,0].min():.3f}, {demos_pos[0][:,0].max():.3f}]")
    print(f"  Y range: [{demos_pos[0][:,1].min():.3f}, {demos_pos[0][:,1].max():.3f}]")
    print(f"  Goal: ({goal[0]:.3f}, {goal[1]:.3f})")

    plot_comprehensive(shape_name, demos_pos, demos_vel, goal, output_dir)
    plot_with_obstacles(shape_name, demos_pos, goal, output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LASA Dataset Visualization')
    parser.add_argument('--shape', type=str, nargs='+', default=['Angle'],
                        help='Shape name(s) to visualize (default: Angle)')
    parser.add_argument('--data-dir', type=str, default=None,
                        help='Path to DataSet folder (auto-detected by default)')
    parser.add_argument('--output-dir', type=str, default='./results',
                        help='Output directory for figures')
    parser.add_argument('--compare', action='store_true',
                        help='Also generate a comparison grid of all listed shapes')
    parser.add_argument('--list', action='store_true',
                        help='List all available shapes and exit')
    args = parser.parse_args()

    print("=" * 60)
    print("LASA Handwriting Dataset Visualization")
    print("=" * 60)

    if args.list:
        shapes = get_available_shapes(args.data_dir)
        print(f"Available shapes ({len(shapes)}):")
        for s in shapes:
            print(f"  {s}")
        exit(0)

    for name in args.shape:
        visualize(name, args.data_dir, args.output_dir)

    if args.compare and len(args.shape) > 1:
        plot_compare(args.shape, args.data_dir, args.output_dir)

    print("\nDone.")
