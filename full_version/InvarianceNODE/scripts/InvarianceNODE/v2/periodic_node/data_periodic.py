"""
Synthetic periodic / non-attractor demonstrations: (x, xdot, phi).

All factories return numpy arrays:
    x:     (N, D)
    xdot:  (N, D)
    phi:   (N,) in [0, 2pi)
    omega_0: scalar (rad / time-unit), the phase rate
    label: short string for plotting

Convention: the *true* limit cycle is parametrized by phi at unit phase rate,
so omega_0 = 1 by default. xdot is the analytic tangent: xdot = omega_0 * gamma'(phi).
A separate Gaussian-noise positional perturbation can be added to x (the
demonstrations) without changing xdot — this models messy human demos and
forces the network to stabilise back onto the cycle.
"""
import numpy as np


# ---------------------------------------------------------------------------
def _periodic(phi_seq, gamma_fn, gamma_dot_fn, omega_0, x_noise=0.0,
              v_noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x = gamma_fn(phi_seq)
    xdot = omega_0 * gamma_dot_fn(phi_seq)
    if x_noise > 0:
        x = x + rng.normal(0.0, x_noise, size=x.shape)
    if v_noise > 0:
        xdot = xdot + rng.normal(0.0, v_noise, size=xdot.shape)
    return x.astype(np.float32), xdot.astype(np.float32), phi_seq.astype(np.float32)


def _phase_grid(n_per_cycle, n_cycles):
    n = n_per_cycle * n_cycles
    return np.linspace(0.0, 2 * np.pi * n_cycles, n, endpoint=False) % (2 * np.pi)


# ---------------------------------------------------------------------------
def make_circle(n_per_cycle=200, n_cycles=3, radius=1.0,
                x_noise=0.02, v_noise=0.0, seed=0, omega_0=1.0):
    phi = _phase_grid(n_per_cycle, n_cycles)
    g  = lambda p: radius * np.column_stack([np.cos(p), np.sin(p)])
    gd = lambda p: radius * np.column_stack([-np.sin(p), np.cos(p)])
    x, xdot, phi = _periodic(phi, g, gd, omega_0, x_noise, v_noise, seed)
    return x, xdot, phi, omega_0, f'circle r={radius}'


def make_lemniscate(n_per_cycle=200, n_cycles=3, a=1.0,
                    x_noise=0.02, v_noise=0.0, seed=0, omega_0=1.0):
    """Bernoulli lemniscate (figure-8): r^2 = a^2 cos(2t) projected to xy."""
    phi = _phase_grid(n_per_cycle, n_cycles)
    def g(p):
        denom = 1 + np.sin(p) ** 2
        return a * np.column_stack([np.cos(p) / denom,
                                    np.cos(p) * np.sin(p) / denom])
    def gd(p):
        # numerical derivative — Fourier fit will smooth anyway
        eps = 1e-4
        return (g(p + eps) - g(p - eps)) / (2 * eps)
    x, xdot, phi = _periodic(phi, g, gd, omega_0, x_noise, v_noise, seed)
    return x, xdot, phi, omega_0, f'lemniscate a={a}'


def make_figure8(n_per_cycle=200, n_cycles=3, a=1.0, b=0.5,
                 x_noise=0.02, v_noise=0.0, seed=0, omega_0=1.0):
    """Lissajous-style figure-8: x = a sin(p), y = b sin(2p)."""
    phi = _phase_grid(n_per_cycle, n_cycles)
    g  = lambda p: np.column_stack([a * np.sin(p), b * np.sin(2 * p)])
    gd = lambda p: np.column_stack([a * np.cos(p), 2 * b * np.cos(2 * p)])
    x, xdot, phi = _periodic(phi, g, gd, omega_0, x_noise, v_noise, seed)
    return x, xdot, phi, omega_0, f'figure8 a={a},b={b}'


def make_ellipse(n_per_cycle=200, n_cycles=3, a=1.0, b=0.5,
                 x_noise=0.02, v_noise=0.0, seed=0, omega_0=1.0):
    phi = _phase_grid(n_per_cycle, n_cycles)
    g  = lambda p: np.column_stack([a * np.cos(p), b * np.sin(p)])
    gd = lambda p: np.column_stack([-a * np.sin(p), b * np.cos(p)])
    x, xdot, phi = _periodic(phi, g, gd, omega_0, x_noise, v_noise, seed)
    return x, xdot, phi, omega_0, f'ellipse a={a},b={b}'


# ---------------------------------------------------------------------------
def periodicize_lasa(x_demo, v_demo, mode='reverse', n_cycles=3):
    """Wrap a non-periodic LASA-style demo (start -> attractor) into a periodic
    signal by appending the reverse, so one cycle goes start -> goal -> start.

    x_demo:  (T, D), v_demo: (T, D)
    Returns (x_per, v_per, phi, omega_0)
    """
    x_demo = np.asarray(x_demo, dtype=np.float32)
    v_demo = np.asarray(v_demo, dtype=np.float32)
    T = x_demo.shape[0]
    if mode == 'reverse':
        x_one = np.concatenate([x_demo, x_demo[::-1]], axis=0)        # (2T, D)
        v_one = np.concatenate([v_demo, -v_demo[::-1]], axis=0)        # reversed traverse
    else:
        raise ValueError(f"unknown mode {mode}")
    n_one = x_one.shape[0]
    x = np.tile(x_one, (n_cycles, 1))
    v = np.tile(v_one, (n_cycles, 1))
    phi = np.linspace(0.0, 2 * np.pi * n_cycles, n_one * n_cycles,
                      endpoint=False) % (2 * np.pi)
    omega_0 = 2 * np.pi / n_one     # so one full back-and-forth = one cycle
    # rescale velocities so they are consistent with omega_0
    # (the unit choice doesn't matter as long as v and omega_0 agree)
    return x.astype(np.float32), v.astype(np.float32), phi.astype(np.float32), omega_0


# ---------------------------------------------------------------------------
FACTORY = {
    'circle':     make_circle,
    'ellipse':    make_ellipse,
    'lemniscate': make_lemniscate,
    'figure8':    make_figure8,
}
