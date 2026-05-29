"""
CartPole data loader — mirror of lasa/data_loader/data.py for 4D cartpole state.

Expected .npz format (produced by cartpole_data.py):
    positions   (N, state_dim)     x(t) samples, state_dim=4 for InvertedPendulum
    velocities  (N, state_dim)     ẋ(t) samples from Mujoco (qvel, qacc)
    goal        (state_dim,)       reference state (upright at origin = zeros)
    K           (state_dim,)       LQR gain
    dt          scalar              Mujoco timestep used
    p_max, theta_max, u_max         stage-2 safety / saturation limits
    state_dim                       redundant with positions.shape[1]

Normalization convention:
    Divide by per-dim std (no mean-shift), so the goal stays at zero.
    Velocities scale by the same std — ẋ' = d/dt(x/std) = ẋ/std.
"""

import numpy as np
from pathlib import Path


_DEFAULT_NPZ = Path(__file__).resolve().parent / 'cartpole_data.npz'


def load_cartpole_raw(npz_path=None):
    """Load raw (un-normalized) cartpole data as a dict."""
    path = Path(npz_path) if npz_path else _DEFAULT_NPZ
    if not path.exists():
        raise FileNotFoundError(
            f"Cartpole data file not found: {path}\n"
            f"Run: python cartpole_data.py --plot")
    d = np.load(path, allow_pickle=True)
    out = {
        'positions': d['positions'],
        'velocities': d['velocities'],
        'goal': d['goal'].astype(float),
        'K': d['K'],
        'p_max': float(d['p_max']),
        'theta_max': float(d['theta_max']),
        'u_max': float(d['u_max']),
        'dt': float(d['dt']),
        'n_trajs': int(d['n_trajs']),
        'n_steps': int(d['n_steps']),
        'state_dim': int(d['positions'].shape[1]),
    }
    return out


def get_normalization(positions):
    """Per-dim std; returns (state_dim,) vector, clamped to avoid div-by-zero."""
    return positions.std(axis=0) + 1e-8


def load_cartpole_numpy(npz_path=None, normalize=True):
    """Load cartpole data as a dict, optionally normalized by per-dim std.

    Normalization keeps goal at zero (no mean-shift) — important because
    the Lyapunov function V(x,goal) assumes goal is the stable equilibrium.
    """
    d = load_cartpole_raw(npz_path)
    if normalize:
        std = get_normalization(d['positions'])
        d['positions'] = d['positions'] / std
        d['velocities'] = d['velocities'] / std
        d['goal'] = d['goal'] / std
        d['norm_std'] = std
    else:
        d['norm_std'] = np.ones(d['state_dim'])
    return d


def load_cartpole(npz_path=None, normalize=True, use_torch=True):
    """Load cartpole data, optionally as torch.float32 tensors."""
    d = load_cartpole_numpy(npz_path, normalize=normalize)
    if use_torch:
        import torch
        d['positions'] = torch.tensor(d['positions'], dtype=torch.float32)
        d['velocities'] = torch.tensor(d['velocities'], dtype=torch.float32)
        d['goal'] = torch.tensor(d['goal'], dtype=torch.float32)
    return d


if __name__ == '__main__':
    d = load_cartpole_numpy()
    print(f"state_dim  : {d['state_dim']}")
    print(f"positions  : {d['positions'].shape}")
    print(f"velocities : {d['velocities'].shape}")
    print(f"goal       : {d['goal']}")
    print(f"norm_std   : {d['norm_std']}")
    print(f"p_max, theta_max, u_max = "
          f"{d['p_max']}, {d['theta_max']}, {d['u_max']}")
    print(f"dt = {d['dt']}, n_trajs = {d['n_trajs']}, n_steps = {d['n_steps']}")
