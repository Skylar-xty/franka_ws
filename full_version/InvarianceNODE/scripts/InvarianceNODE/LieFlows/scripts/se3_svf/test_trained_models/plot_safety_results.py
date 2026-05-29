"""
Plot safety-filter results.

Reads the saved nominal/safety trajectories (.npz) and per-step metrics CSV
(written by se3_evaluation), then produces five plots:

  1. fig_paths_3d.png      — 3D path overlay (nominal gray, safety red, obstacle).
  2. fig_timeseries.png    — d_obs(t), V(t), |corr|(t) for one trial.
  3. fig_corr_vs_V.png     — |corr| vs V scatter across all safety trials.
  4. fig_min_dobs_hist.png — histogram of min(d_obs) per trial.
  5. fig_orientation.png   — orientation deviation from goal over time
                             (nominal vs safety).

Run from the repo root:
    python scripts/se3_svf/test_trained_models/plot_safety_results.py
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers '3d' projection)

import load_and_test as cfg  # imports SAFETY_RADIUS, SAFETY_TRIAL_FRAC etc.


HERE = os.path.dirname(os.path.abspath(__file__))
NOMINAL_NPZ = os.path.join(HERE, 'nominal_ee_paths_se3.npz')
SAFETY_NPZ  = os.path.join(HERE, 'safety_ee_paths_se3.npz')
NOMINAL_CSV = os.path.join(HERE, 'nominal_ee_paths_se3_metrics.csv')
SAFETY_CSV  = os.path.join(HERE, 'safety_ee_paths_se3_metrics.csv')


def load_csv(path):
    """Return dict trial_id -> dict of arrays (step, x, y, z, V, corr, d_obs, pos_dev, ori_dev)."""
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = int(row['trial'])
            d = out.setdefault(t, {k: [] for k in
                                   ('step', 'x', 'y', 'z', 'V', 'corr_norm',
                                    'd_obs', 'pos_dev_goal', 'ori_dev_goal_rad')})
            d['step'].append(int(row['step']))
            for k in ('x', 'y', 'z', 'V', 'corr_norm', 'd_obs',
                      'pos_dev_goal', 'ori_dev_goal_rad'):
                d[k].append(float(row[k]))
    for t in out:
        for k in out[t]:
            out[t][k] = np.asarray(out[t][k])
    return out


def derive_obstacle():
    """Reproduce the obstacle center the run used."""
    if cfg.SAFETY_CENTER is not None:
        return np.asarray(cfg.SAFETY_CENTER, dtype=np.float64), float(cfg.SAFETY_RADIUS)
    if os.path.exists(NOMINAL_NPZ):
        prev = np.load(NOMINAL_NPZ)
        keys = list(prev.files)
        if keys:
            trj = prev[keys[0]]
            idx = int(np.clip(cfg.SAFETY_TRIAL_FRAC, 0.0, 1.0) * (len(trj) - 1))
            return np.asarray(trj[idx], dtype=np.float64), float(cfg.SAFETY_RADIUS)
    return np.array([0.55, -0.05, 0.7]), float(cfg.SAFETY_RADIUS)


def plot_paths_3d(nominal_npz, safety_npz, c_world, r, out):
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection='3d')
    if os.path.exists(nominal_npz):
        nz = np.load(nominal_npz)
        for k in nz.files:
            p = nz[k]
            ax.plot(p[:, 0], p[:, 1], p[:, 2],
                    color='0.55', linewidth=1.0,
                    label='nominal' if k == nz.files[0] else None)
    if os.path.exists(safety_npz):
        sz = np.load(safety_npz)
        for k in sz.files:
            p = sz[k]
            ax.plot(p[:, 0], p[:, 1], p[:, 2],
                    color='red', linewidth=1.4,
                    label='safety' if k == sz.files[0] else None)
    # Obstacle sphere wireframe
    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 16)
    sx = c_world[0] + r * np.outer(np.cos(u), np.sin(v))
    sy = c_world[1] + r * np.outer(np.sin(u), np.sin(v))
    sz_ = c_world[2] + r * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(sx, sy, sz_, color='red', alpha=0.35, linewidth=0.5)
    ax.scatter([c_world[0]], [c_world[1]], [c_world[2]], c='red', s=20)
    ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]'); ax.set_zlabel('z [m]')
    ax.set_title('EE paths: nominal (gray) vs safety-filtered (red)')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print('wrote', out)


def plot_timeseries(safety_csv, out, trial=0):
    if not safety_csv:
        print('no safety CSV — skipping timeseries')
        return
    if trial not in safety_csv:
        trial = sorted(safety_csv.keys())[0]
    d = safety_csv[trial]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(d['step'], d['d_obs'], color='C0')
    axes[0].axhline(0, color='r', linestyle='--', alpha=0.5, label='collision boundary')
    axes[0].set_ylabel('d_obs [m]'); axes[0].legend(loc='upper right')
    axes[0].set_title('Trial {}: predictive activation timeline'.format(trial))

    axes[1].plot(d['step'], d['V'], color='C1')
    axes[1].axhline(0, color='r', linestyle='--', alpha=0.5)
    axes[1].set_ylabel('V (smooth-min)')

    axes[2].plot(d['step'], d['corr_norm'], color='C2')
    axes[2].set_ylabel('|correction|')
    axes[2].set_xlabel('control step')
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print('wrote', out)


def plot_corr_vs_V(safety_csv, out):
    if not safety_csv:
        print('no safety CSV — skipping corr-vs-V')
        return
    Vs = np.concatenate([d['V'] for d in safety_csv.values()])
    Cs = np.concatenate([d['corr_norm'] for d in safety_csv.values()])
    mask = np.isfinite(Vs) & np.isfinite(Cs)
    Vs, Cs = Vs[mask], Cs[mask]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(Vs, Cs, s=4, alpha=0.35, color='C3')
    ax.axvline(0, color='r', linestyle='--', alpha=0.5, label='V = 0')
    ax.set_xlabel('V (smooth-min reachability value)')
    ax.set_ylabel('|correction|')
    ax.set_title('CBF activation: |corr| vs V across all safety trials')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print('wrote', out)


def plot_min_dobs_hist(safety_csv, out):
    if not safety_csv:
        print('no safety CSV — skipping min-d_obs histogram')
        return
    mins = []
    for d in safety_csv.values():
        valid = d['d_obs'][np.isfinite(d['d_obs'])]
        if len(valid):
            mins.append(valid.min())
    if not mins:
        print('no finite d_obs values — skipping histogram')
        return
    mins = np.asarray(mins)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(mins, bins=max(5, len(mins) // 2), color='C0', edgecolor='k', alpha=0.85)
    ax.axvline(0, color='r', linestyle='--', label='collision boundary')
    ax.set_xlabel('min d_obs over trial [m]')
    ax.set_ylabel('# trials')
    ax.set_title('Closest-approach distribution across {} safety trials'.format(len(mins)))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print('wrote', out)


def plot_orientation(nominal_csv, safety_csv, out):
    if not nominal_csv and not safety_csv:
        print('no CSVs at all — skipping orientation plot')
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    plotted_any = False
    for t, d in (nominal_csv or {}).items():
        ax.plot(d['step'], np.rad2deg(d['ori_dev_goal_rad']),
                color='0.5', linewidth=1.0,
                label='nominal' if not plotted_any else None)
        plotted_any = True
    plotted_safety = False
    for t, d in (safety_csv or {}).items():
        ax.plot(d['step'], np.rad2deg(d['ori_dev_goal_rad']),
                color='red', linewidth=1.0,
                label='safety' if not plotted_safety else None)
        plotted_safety = True
    ax.set_xlabel('control step')
    ax.set_ylabel('orientation deviation from goal [deg]')
    ax.set_title('Orientation convergence: nominal (gray) vs safety (red)')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print('wrote', out)


def main():
    nominal_csv = load_csv(NOMINAL_CSV)
    safety_csv  = load_csv(SAFETY_CSV)
    c_world, r = derive_obstacle()

    plot_paths_3d(NOMINAL_NPZ, SAFETY_NPZ, c_world, r,
                  os.path.join(HERE, 'fig_paths_3d.png'))
    plot_timeseries(safety_csv,
                    os.path.join(HERE, 'fig_timeseries.png'))
    plot_corr_vs_V(safety_csv,
                   os.path.join(HERE, 'fig_corr_vs_V.png'))
    plot_min_dobs_hist(safety_csv,
                       os.path.join(HERE, 'fig_min_dobs_hist.png'))
    plot_orientation(nominal_csv, safety_csv,
                     os.path.join(HERE, 'fig_orientation.png'))


if __name__ == '__main__':
    main()
