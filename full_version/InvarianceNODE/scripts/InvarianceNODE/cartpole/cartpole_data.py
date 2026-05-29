"""
Generate CartPole stabilization trajectories using Mujoco + LQR controller.

State:   x = [p, θ, ṗ, θ̇]        (4D: cart pos, pole angle, cart vel, pole ang vel)
Goal:    x* = [0, 0, 0, 0]         (upright at origin)
Control: u = -K·x                  (LQR feedback)

The Neural ODE in Stage 1 will learn the closed-loop dynamics:
    ẋ = f(x) := f_mujoco(x, u = -K·x)

Safety constraints (for Stage 2 CBF):
    |p| ≤ p_max       (track boundary)
    |θ| ≤ θ_max       (pole angle limit)

Mujoco model loaded from ./cartpole.xml.

Usage:
    python cartpole_data.py --n-trajs 50 --n-steps 200 --plot
"""

import numpy as np
import scipy.linalg
from pathlib import Path

try:
    import mujoco
    import gymnasium as gym
except ImportError as e:
    raise ImportError(
        "Requires: pip install 'gymnasium[mujoco]'"
    ) from e


ENV_ID = "InvertedPendulum-v5"


# ---------------------------------------------------------------------------
# LQR: numerically linearize Mujoco around upright, then solve Riccati
# (Hand-derived linearization has model mismatch with Mujoco's rod inertia,
# causing LQR to destabilize. Numerical linearization is exact.)
# ---------------------------------------------------------------------------
def linearize_mujoco(model, data, eps=1e-5):
    """Finite-difference linearization of Mujoco dynamics at x=0, u=0.

    Returns A (4,4), B (4,1) for ẋ = A·x + B·u.
    """
    nq, nv, nu = model.nq, model.nv, model.nu
    n = nq + nv

    def xdot(x, u):
        data.qpos[:] = x[:nq]
        data.qvel[:] = x[nq:]
        data.ctrl[:] = u
        mujoco.mj_forward(model, data)
        return np.concatenate([data.qvel.copy(), data.qacc.copy()])

    x0 = np.zeros(n)
    u0 = np.zeros(nu)

    A = np.zeros((n, n))
    for i in range(n):
        xp, xm = x0.copy(), x0.copy()
        xp[i] += eps
        xm[i] -= eps
        A[:, i] = (xdot(xp, u0) - xdot(xm, u0)) / (2 * eps)

    B = np.zeros((n, nu))
    for j in range(nu):
        up, um = u0.copy(), u0.copy()
        up[j] += eps
        um[j] -= eps
        B[:, j] = (xdot(x0, up) - xdot(x0, um)) / (2 * eps)

    return A, B


def compute_lqr_gain(model, data, Q=None, R=None, discrete=True):
    """LQR gain K from numerically-linearized Mujoco dynamics.

    Returns K of shape (4,) such that u = -K·(x - x_ref).

    Args:
        discrete: if True, use discrete-time LQR with (A_d, B_d) matching
                  the actual controller sample period dt. Usually gives
                  a tighter, more robust gain than continuous ARE when
                  you're sampling at a finite rate.
    """
    A, B = linearize_mujoco(model, data)

    if Q is None:
        # Balanced penalty: strong on both position and angle, moderate damping.
        # Previous [1, 30, 1, 5] made position drift slowly through coupling.
        Q = np.diag([10.0, 50.0, 5.0, 10.0])  # [p, θ, ṗ, θ̇]
    if R is None:
        R = np.array([[0.05]])

    if discrete:
        # Discretize A, B with zero-order hold at model timestep
        dt = model.opt.timestep
        n = A.shape[0]
        M = scipy.linalg.expm(np.block([
            [A, B],
            [np.zeros((B.shape[1], n + B.shape[1]))]
        ]) * dt)
        A_d = M[:n, :n]
        B_d = M[:n, n:]
        P = scipy.linalg.solve_discrete_are(A_d, B_d, Q, R)
        K = np.linalg.solve(R + B_d.T @ P @ B_d, B_d.T @ P @ A_d)
        return K.flatten(), A, B, A_d, B_d
    else:
        P = scipy.linalg.solve_continuous_are(A, B, Q, R)
        K = np.linalg.solve(R, B.T @ P)
        return K.flatten(), A, B, None, None


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def simulate_trajectory(model, data, K, x0, n_steps,
                        x_ref=None, u_max=3.0,
                        env=None, realtime=True):
    """Simulate one closed-loop trajectory under u = clip(-K·(x - x_ref), ±u_max).

    state_dot is the true closed-loop derivative from Mujoco (qvel, qacc),
    not a finite difference.

    Args:
        env:      optional Gymnasium env for rendering (render_mode="human")
        realtime: if env is rendering, sleep to match wall-clock to sim time
    """
    import time
    nq, nv = model.nq, model.nv
    n = nq + nv
    if x_ref is None:
        x_ref = np.zeros(n)

    data.qpos[:] = x0[:nq]
    data.qvel[:] = x0[nq:]
    mujoco.mj_forward(model, data)
    if env is not None:
        env.render()

    states = np.zeros((n_steps, 4))
    state_dots = np.zeros((n_steps, 4))

    dt = model.opt.timestep
    for t in range(n_steps):
        step_start = time.time()
        x = np.concatenate([data.qpos, data.qvel])

        # Reference-tracking LQR with input saturation
        u = float(-K @ (x - x_ref))
        u = np.clip(u, -u_max, u_max)
        data.ctrl[0] = u

        # Compute qacc at current (qpos, qvel, ctrl)
        mujoco.mj_forward(model, data)

        states[t] = x
        state_dots[t] = np.concatenate([data.qvel, data.qacc])

        mujoco.mj_step(model, data)

        if env is not None:
            env.render()
            if realtime:
                elapsed = time.time() - step_start
                if elapsed < dt:
                    time.sleep(dt - elapsed)

    return states, state_dots


def generate_data(n_trajs=50, n_steps=200, dt=None,
                  p_range=0.5, theta_range=0.15,
                  v_range=0.3, w_range=0.3,
                  p_max=1.0, theta_max=0.2,
                  u_max=3.0, x_ref=None,
                  save_path='./cartpole_data.npz', seed=42,
                  show_viewer=False, realtime=True,
                  conv_tol=0.05, max_resample=5):
    """Collect LQR-stabilization trajectories from random initial conditions.

    Args:
        u_max:       input saturation bound (|u| ≤ u_max)
        x_ref:       reference state, default zeros (upright at origin)
        show_viewer: open Mujoco passive viewer to render each step
    """
    np.random.seed(seed)

    # Load Gymnasium's InvertedPendulum env (provides nicer rendering + standard model)
    render_mode = "human" if show_viewer else None
    env = gym.make(ENV_ID, render_mode=render_mode)
    model = env.unwrapped.model
    data = env.unwrapped.data
    if dt is not None:
        model.opt.timestep = dt
    env.reset()

    nq, nv = model.nq, model.nv
    state_dim = nq + nv
    if x_ref is None:
        x_ref = np.zeros(state_dim)

    K, A, B, A_d, B_d = compute_lqr_gain(model, data)
    print(f"Linearized A =\n{A.round(3)}")
    print(f"Linearized B = {B.flatten().round(3)}")
    print(f"LQR gain K   = {K.round(4)}")
    # Discrete-time stability check (|eig(A_d - B_d K)| < 1), since K was
    # computed from the discrete ARE. Also print CT eigenvalues for context.
    if A_d is not None:
        eig_cl_d = np.linalg.eigvals(A_d - B_d @ K.reshape(1, -1))
        spec_rad = np.max(np.abs(eig_cl_d))
        print(f"DT closed-loop eigenvalues: {eig_cl_d.round(3)} "
              f"(|·|_max={spec_rad:.4f})")
        assert spec_rad < 1.0, f"LQR failed to stabilize (DT spec. radius={spec_rad:.4f})!"
    else:
        eig_cl = np.linalg.eigvals(A - B @ K.reshape(1, -1))
        print(f"CT closed-loop eigenvalues: {eig_cl.round(3)}")
        assert np.all(eig_cl.real < 0), "LQR failed to stabilize!"

    kept_states, kept_state_dots = [], []
    attempted, rejected = 0, 0
    if show_viewer:
        print("  [Gymnasium human viewer active — close window to stop early]")
    print(f"  Collecting up to {n_trajs} converging trajs "
          f"(conv_tol={conv_tol}, max resample factor={max_resample}x)...")

    max_attempts = n_trajs * max_resample
    try:
        while len(kept_states) < n_trajs and attempted < max_attempts:
            attempted += 1
            x0 = np.array([
                np.random.uniform(-p_range, p_range),
                np.random.uniform(-theta_range, theta_range),
                np.random.uniform(-v_range, v_range),
                np.random.uniform(-w_range, w_range),
            ])

            states, state_dots = simulate_trajectory(
                model, data, K, x0, n_steps,
                x_ref=x_ref, u_max=u_max,
                env=env if show_viewer else None, realtime=realtime)

            final_norm = float(np.linalg.norm(states[-1]))
            has_nan = not (np.all(np.isfinite(states))
                           and np.all(np.isfinite(state_dots)))

            keep = (not has_nan) and (final_norm < conv_tol)
            if keep:
                kept_states.append(states)
                kept_state_dots.append(state_dots)
            else:
                rejected += 1

            idx = len(kept_states) - 1 if keep else -1
            log_every = max(1, n_trajs // 10)
            if (keep and (idx % log_every == 0 or len(kept_states) == n_trajs)) \
                    or rejected <= 3:
                tag = "OK " if keep else "DROP"
                print(f"  [{tag}] try#{attempted:4d} (kept={len(kept_states)}/"
                      f"{n_trajs}, rej={rejected}): x0={x0.round(3)}, "
                      f"|x_final|={final_norm:.4f}"
                      + ("  [NaN]" if has_nan else ""), flush=True)
    finally:
        env.close()

    if len(kept_states) < n_trajs:
        print(f"  ⚠ Only collected {len(kept_states)}/{n_trajs} converging "
              f"trajectories after {attempted} attempts. "
              f"Loosen conv_tol or widen u_max.")
    print(f"\n  Kept {len(kept_states)} trajs, rejected {rejected} "
          f"({rejected/max(attempted,1):.1%} rejection rate).")

    if len(kept_states) == 0:
        raise RuntimeError("No converging trajectories collected; adjust CLI.")

    n_trajs = len(kept_states)                  # actual count after filtering
    all_states = np.stack(kept_states, axis=0)
    all_state_dots = np.stack(kept_state_dots, axis=0)

    state_dim = nq + nv
    positions = all_states.reshape(-1, state_dim)
    velocities = all_state_dots.reshape(-1, state_dim)
    goal = np.asarray(x_ref, dtype=float)

    # Save the actual simulation timestep that was used, not the CLI arg
    # (which is None when the user doesn't override).
    actual_dt = float(model.opt.timestep)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        save_path,
        positions=positions,
        velocities=velocities,
        goal=goal,
        K=K,
        p_max=p_max,
        theta_max=theta_max,
        n_trajs=n_trajs,
        n_steps=n_steps,
        dt=actual_dt,
        x_ref=goal,
        u_max=u_max,
    )
    print(f"\n✓ Saved {positions.shape[0]} samples (state_dim={positions.shape[1]}) "
          f"to {save_path}")

    return positions, velocities, goal


# ---------------------------------------------------------------------------
# Sanity plot
# ---------------------------------------------------------------------------
def plot_trajectories(positions, n_trajs, n_steps, save_path,
                      dt=0.01, p_max=None, theta_max=None, max_show=60):
    """Nice 3×2 overview: four state time series + two phase portraits.

    - Colored by trajectory index (viridis) so individual trajectories are
      identifiable.
    - Time axis in seconds (uses dt).
    - Shaded red bands for |p| ≤ p_max and |θ| ≤ θ_max safety bounds.
    - Mean trajectory overlaid in bold black.
    - Phase portraits: (p, ṗ) and (θ, θ̇), with start markers.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import cm

    # Determine how many trajectories the dataset actually contains (the filter
    # step may have dropped some, so n_trajs is an upper bound).
    n_total = positions.shape[0] // n_steps
    n_show = min(n_trajs, n_total, max_show)
    colors = cm.viridis(np.linspace(0.08, 0.92, n_show))

    # Reshape to (n_total, n_steps, 4) for convenient indexing.
    traj_all = positions[:n_total * n_steps].reshape(n_total, n_steps, 4)
    traj_mean = traj_all.mean(axis=0)

    labels = [r'$p$  (cart position, m)',
              r'$\theta$  (pole angle, rad)',
              r'$\dot p$  (cart velocity, m/s)',
              r'$\dot\theta$  (pole angular velocity, rad/s)']
    bounds = [p_max, theta_max, None, None]

    t = np.arange(n_steps) * dt
    fig, axes = plt.subplots(3, 2, figsize=(14, 13),
                             gridspec_kw={'height_ratios': [1, 1, 1.2]})

    # --- Top two rows: per-state time series --------------------------------
    for dim, (ax, label, bound) in enumerate(zip(axes[:2].flat, labels, bounds)):
        # Safety bound as a soft red band (only for p and theta)
        if bound is not None:
            ax.axhspan(-bound, bound, color='tab:green', alpha=0.05,
                       zorder=0, label=f'safe set |·|≤{bound:g}')
            for y in (bound, -bound):
                ax.axhline(y, color='tab:red', ls='--', lw=1.0, alpha=0.6,
                           zorder=1)

        # Individual trajectories (thin, colored by index)
        for i in range(n_show):
            ax.plot(t, traj_all[i, :, dim], color=colors[i],
                    alpha=0.55, linewidth=0.9, zorder=2)

        # Mean trajectory (bold black)
        ax.plot(t, traj_mean[:, dim], color='k', lw=2.2, alpha=0.9,
                zorder=4, label='mean')

        # Goal line
        ax.axhline(0, color='r', ls=':', lw=1.1, alpha=0.8, zorder=3,
                   label='goal')

        ax.set_xlabel('time (s)')
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25, linestyle=':')
        ax.margins(x=0)
        ax.legend(fontsize=8, loc='best', framealpha=0.85)

    # --- Bottom row: phase portraits ---------------------------------------
    phase_specs = [
        (0, 2, r'$p$  (m)', r'$\dot p$  (m/s)', 'Cart phase plane', p_max, None),
        (1, 3, r'$\theta$  (rad)', r'$\dot\theta$  (rad/s)',
         'Pole phase plane', theta_max, None),
    ]
    for ax, (dx, dy, xl, yl, title, bx, by) in zip(axes[2], phase_specs):
        # Safety band on the position axis
        if bx is not None:
            ax.axvspan(-bx, bx, color='tab:green', alpha=0.06, zorder=0)
            for x in (bx, -bx):
                ax.axvline(x, color='tab:red', ls='--', lw=1.0, alpha=0.5,
                           zorder=1)

        for i in range(n_show):
            ax.plot(traj_all[i, :, dx], traj_all[i, :, dy],
                    color=colors[i], alpha=0.5, linewidth=0.9, zorder=2)
            # Mark the starting point
            ax.plot(traj_all[i, 0, dx], traj_all[i, 0, dy],
                    marker='o', color=colors[i], ms=3.5,
                    markeredgecolor='white', markeredgewidth=0.4, zorder=3)

        # Goal marker
        ax.plot(0, 0, marker='*', color='red', ms=16,
                markeredgecolor='black', markeredgewidth=1.0,
                zorder=5, label='goal')

        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.25, linestyle=':')
        ax.legend(fontsize=8, loc='best', framealpha=0.85)

    # --- Colorbar for trajectory index --------------------------------------
    sm = cm.ScalarMappable(
        cmap='viridis', norm=plt.Normalize(vmin=0, vmax=max(n_show - 1, 1)))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.55,
                        pad=0.02, aspect=35)
    cbar.set_label('trajectory index', fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle(f'CartPole LQR Stabilization — {n_show} of {n_total} trajectories',
                 fontsize=14, fontweight='bold', y=0.995)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {save_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Generate CartPole LQR-stabilization data')
    parser.add_argument('--n-trajs', type=int, default=50)
    parser.add_argument('--n-steps', type=int, default=500)
    parser.add_argument('--dt', type=float, default=None,
                        help='Override Mujoco timestep (default: env setting)')
    parser.add_argument('--p-range', type=float, default=0.5)
    parser.add_argument('--theta-range', type=float, default=0.15)
    parser.add_argument('--v-range', type=float, default=0.3)
    parser.add_argument('--w-range', type=float, default=0.3)
    parser.add_argument('--p-max', type=float, default=1.0,
                        help='Safety boundary for |p| (Stage 2 CBF)')
    parser.add_argument('--theta-max', type=float, default=0.2,
                        help='Safety boundary for |θ| (Stage 2 CBF)')
    parser.add_argument('--u-max', type=float, default=3.0,
                        help='Input saturation (InvertedPendulum-v5 range is ±3)')
    parser.add_argument('--x-ref', type=float, nargs=4, default=None,
                        metavar=('P', 'THETA', 'P_DOT', 'THETA_DOT'),
                        help='Reference state to track (default: zeros)')
    parser.add_argument('--save-path', type=str, default='./cartpole_data.npz')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--conv-tol', type=float, default=0.05,
                        help='Reject trajectories whose final |x| >= conv_tol')
    parser.add_argument('--max-resample', type=int, default=5,
                        help='Max resample multiplier (up to n_trajs * this '
                             'attempts before giving up)')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--viewer', action='store_true',
                        help='Open Mujoco passive viewer to visualize rollouts')
    parser.add_argument('--no-realtime', action='store_true',
                        help='With --viewer, run as fast as possible (no sleep)')
    args = parser.parse_args()

    positions, velocities, goal = generate_data(
        n_trajs=args.n_trajs, n_steps=args.n_steps, dt=args.dt,
        p_range=args.p_range, theta_range=args.theta_range,
        v_range=args.v_range, w_range=args.w_range,
        p_max=args.p_max, theta_max=args.theta_max,
        u_max=args.u_max,
        x_ref=np.array(args.x_ref) if args.x_ref is not None else None,
        save_path=args.save_path, seed=args.seed,
        show_viewer=args.viewer, realtime=not args.no_realtime,
        conv_tol=args.conv_tol, max_resample=args.max_resample,
    )

    if args.plot:
        plot_path = args.save_path.replace('.npz', '_trajectories.png')
        # Read back the actual dt that was used (args.dt may be None).
        saved = np.load(args.save_path)
        plot_trajectories(
            positions, args.n_trajs, args.n_steps, plot_path,
            dt=float(saved['dt']),
            p_max=args.p_max, theta_max=args.theta_max,
        )
