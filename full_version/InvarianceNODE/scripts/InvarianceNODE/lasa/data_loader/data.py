"""
LASA Handwriting Dataset loading utilities.

Dataset structure (per .mat file):
  mat['demos']  ->  (1, N_demos) structured array
  demos[0][i]   ->  i-th demonstration with fields:
      'pos'  (2, T)   position trajectory
      'vel'  (2, T)   velocity trajectory
      't'    (1, T)   time stamps
      'dt'   scalar   time step

NO torch import at module level to avoid Windows paging-file errors.
Import torch lazily only in load_lasa().
"""

import scipy.io as sio
import numpy as np
from pathlib import Path

# Default path: relative to the lasa/ directory (where train.py lives)
_DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / 'LASAHandwritingDataset' / 'DataSet'


def get_available_shapes(data_dir=None):
    """Return sorted list of available LASA shape names."""
    data_dir = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
    return sorted(p.stem for p in data_dir.glob('*.mat'))


def load_lasa_raw(shape_name='Angle', data_dir=None):
    """
    Load raw (un-normalized) LASA demonstrations.

    Args:
        shape_name: LASA shape name (e.g. 'Angle', 'JShape')
        data_dir:   path to folder containing .mat files

    Returns:
        demos_pos:  list of (T_i, 2) position arrays, one per demonstration
        demos_vel:  list of (T_i, 2) velocity arrays
        demos_t:    list of (T_i,) time arrays
        goal:       (2,) last point of last demo (common target)
    """
    data_dir = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
    mat_path = data_dir / f'{shape_name}.mat'

    if not mat_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {mat_path}\n"
            f"Available shapes: {get_available_shapes(data_dir)}"
        )

    mat = sio.loadmat(str(mat_path))
    demos = mat['demos'][0]  # (N_demos,) structured array

    demos_pos, demos_vel, demos_t = [], [], []
    for demo in demos:
        pos = demo['pos'][0][0]  # (2, T)
        vel = demo['vel'][0][0]  # (2, T)
        t = demo['t'][0][0]      # (1, T)
        demos_pos.append(pos.T)  # -> (T, 2)
        demos_vel.append(vel.T)  # -> (T, 2)
        demos_t.append(t.flatten())  # -> (T,)

    goal = demos[-1]['pos'][0][0][:, -1]  # (2,) last point of last demo
    return demos_pos, demos_vel, demos_t, goal


def load_lasa_numpy(shape_name='Angle', data_dir=None):
    """
    Load LASA data as flattened, normalized numpy arrays (for training).

    Returns:
        positions:  (N, 2) normalized positions (all demos concatenated)
        velocities: (N, 2) normalized velocities
        goal:       (2,) normalized goal
    """
    demos_pos, demos_vel, _, goal = load_lasa_raw(shape_name, data_dir)

    positions = np.vstack(demos_pos)    # (N, 2)
    velocities = np.vstack(demos_vel)   # (N, 2)

    # Normalize: zero-mean, unit-std
    mean_pos = positions.mean(axis=0)
    std_pos = positions.std(axis=0) + 1e-8
    positions = (positions - mean_pos) / std_pos
    velocities = velocities / std_pos
    goal = (goal - mean_pos) / std_pos

    return positions, velocities, goal


def load_lasa(shape_name='Angle', data_dir=None, use_torch=True):
    """
    Load LASA data with optional torch tensor conversion.

    Args:
        shape_name: LASA shape name
        data_dir:   path to .mat folder (default: auto-detected)
        use_torch:  if True return torch.float32 tensors, else numpy

    Returns:
        positions (N,2), velocities (N,2), goal (2,)
    """
    positions, velocities, goal = load_lasa_numpy(shape_name, data_dir)

    if use_torch:
        import torch  # Lazy import
        return (
            torch.tensor(positions, dtype=torch.float32),
            torch.tensor(velocities, dtype=torch.float32),
            torch.tensor(goal, dtype=torch.float32),
        )
    return positions, velocities, goal


if __name__ == '__main__':
    # Quick self-test
    shapes = get_available_shapes()
    print(f"Available shapes ({len(shapes)}): {shapes}")

    demos_pos, demos_vel, demos_t, goal = load_lasa_raw('Angle')
    print(f"\nAngle (raw):")
    print(f"  {len(demos_pos)} demos, lengths: {[len(p) for p in demos_pos]}")
    print(f"  Goal: {goal}")

    pos, vel, g = load_lasa_numpy('Angle')
    print(f"\nAngle (normalized):")
    print(f"  positions {pos.shape}, velocities {vel.shape}, goal {g.shape}")
    print(f"  pos mean ~ {pos.mean(axis=0)}, std ~ {pos.std(axis=0)}")
