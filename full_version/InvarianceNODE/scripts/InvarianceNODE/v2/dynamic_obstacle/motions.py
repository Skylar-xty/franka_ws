"""Prescribed obstacle motions c(t), ċ(t) in normalized space.

Each factory returns (motion_fn, label) where
    motion_fn(t) -> (centers (no, D), velocities (no, D))
both as float32 numpy arrays.
"""
import numpy as np


def _as_init(c0):
    c0 = np.asarray(c0, dtype=np.float32)
    if c0.ndim == 1:
        c0 = c0[None, :]                 # (1, D)
    return c0


def static(c0):
    c0 = _as_init(c0)
    def fn(t):
        return c0.copy(), np.zeros_like(c0)
    return fn, 'static'


def linear(c0, vel=(0.05, 0.0)):
    """Constant-velocity drift: c(t) = c0 + v·t.  vel is per-axis OR per-obs."""
    c0 = _as_init(c0)
    v = np.asarray(vel, dtype=np.float32)
    if v.ndim == 1:
        v = np.broadcast_to(v, c0.shape).copy()
    def fn(t):
        return c0 + v * float(t), v.copy()
    return fn, f'linear v={tuple(np.round(v[0], 3))}'


def circular(c0, R=0.3, omega=1.5):
    """Each obstacle traces a circle of radius R, ang. freq. omega, around its
    own initial position; c(0) = c0."""
    c0 = _as_init(c0)
    no, D = c0.shape
    def fn(t):
        t = float(t)
        dx = R * (np.cos(omega * t) - 1.0)
        dy = R * np.sin(omega * t)
        d = np.zeros((no, D), dtype=np.float32)
        d[:, 0] = dx; d[:, 1] = dy
        v = np.zeros((no, D), dtype=np.float32)
        v[:, 0] = -R * omega * np.sin(omega * t)
        v[:, 1] =  R * omega * np.cos(omega * t)
        return c0 + d, v
    return fn, f'circular R={R}, ω={omega}'


def oscillate(c0, amp=0.3, omega=2.0, axis=0):
    """Sinusoidal oscillation along one axis: c(t) = c0 + A sin(ωt) e_axis."""
    c0 = _as_init(c0)
    no, D = c0.shape
    def fn(t):
        t = float(t)
        d = np.zeros((no, D), dtype=np.float32)
        d[:, axis] = amp * np.sin(omega * t)
        v = np.zeros((no, D), dtype=np.float32)
        v[:, axis] = amp * omega * np.cos(omega * t)
        return c0 + d, v
    return fn, f'oscillate A={amp}, ω={omega}, axis={axis}'


FACTORY = {
    'static':    static,
    'linear':    linear,
    'circular':  circular,
    'oscillate': oscillate,
}
