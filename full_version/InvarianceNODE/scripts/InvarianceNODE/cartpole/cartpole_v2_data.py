"""
Generate CartPole-v2 (double pendulum) stabilization trajectories using Mujoco + LQR.

State:   x = [p, θ1, θ2, ṗ, θ̇1, θ̇2]    (6D: cart pos, 2 angles, cart vel, 2 ang vels)
         - p:  cart position
         - θ1: angle of first pole (link to cart)
         - θ2: angle of second pole (relative to first)
Goal:    x* = [0, 0, 0, 0, 0, 0]           (both poles upright at origin)
Control: u = clip(-K·(x - x_ref), ±u_max)  (LQR + input saturation)

Env: Gymnasium InvertedDoublePendulum-v5
     action range ±1, much harder to stabilize than single pendulum.

Usage:
    python cartpole_v2_data.py --n-trajs 50 --n-steps 500 --plot
    python cartpole_v2_data.py --n-trajs 5 --viewer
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


ENV_ID = "InvertedDoublePendulum-v5"


# ---------------------------------------------------------------------------
# LQR: numerically linearize Mujoco around upright, then solve Riccati
# ---------------------------------------------------------------------------
def linearize_mujoco(model, data, eps=1e-5):
    """Finite-difference linearization of Mujoco dynamics at x=0, u=0.

    Returns A (n,n), B (n,nu) for ẋ = A·x + B·u where n = nq + nv.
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

    Returns (K, A, B) where u = -K·(x - x_ref).
    K shape: (nu, n) where n = nq + nv (6 for double pendulum).
    """
    A, B = linearize_mujoco(model, data)
    n = A.shape[0]

    if Q is None:
        # For double pendulum: penalize angles heavily (both unstable), then
        # angular velocities, then cart position/velocity.
        # State order: [p, θ1, θ2, ṗ, θ̇1, θ̇2]
        Q = np.diag([5.0, 100.0, 100.0, 5.0, 20.0, 20.0])
    if R is None:
        R = np.array([[0.01]])  # allow stronger control (system is harder)

    if discrete:
        dt = model.opt.timestep
        M = scipy.linalg.expm(np.block([
            [A, B],
            [np.zeros((B.shape[1], n + B.shape[1]))]
        ]) * dt)
        A_d = M[:n, :n]
        B_d = M[:n, n:]
        P = scipy.linalg.solve_discrete_are(A_d, B_d, Q, R)
        K = np.linalg.solve(R + B_d.T @ P @ B_d, B_d.T @ P @ A_d)
    else:
        P = scipy.linalg.solve_continuous_are(A, B, Q, R)
        K = np.linalg.solve(R, B.T @ P)
    return K.flatten(), A, B


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def simulate_trajectory(model, data, K, x0, n_steps,
                        x_ref=None, u_max=1.0,
                        env=None, realtime=True):
    """Simulate one closed-loop trajectory under u = clip(-K·(x - x_ref), ±u_max).

    state_dot = [qvel, qacc] from Mujoco (true instantaneous derivative).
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

    states = np.zeros((n_steps, n))
    state_dots = np.zeros((n_steps, n))

    dt = model.opt.timestep
    for t in range(n_steps):
        step_start = time.time()
        x = np.concatenate([data.qpos, data.qvel])

        u = float(-K @ (x - x_ref))
        u = np.clip(u, -u_max, u_max)
        data.ctrl[0] = u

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


def generate_data(n_trajs=50, n_steps=500, dt=None,
                  p_range=0.3, theta1_range=0.08, theta2_range=0.08,
                  v_range=0.2, w1_range=0.2, w2_range=0.2,
                  p_max=1.0, theta_max=0.2,
                  u_max=1.0, x_ref=None,
                  save_path='./cartpole_v2_data.npz', seed=42,
                  show_viewer=False, realtime=True):
    """Collect LQR-stabilization trajectories for InvertedDoublePendulum.

    Args:
        u_max: input saturation. InvertedDoublePendulum-v5 has action range ±1.
        theta1_range, theta2_range: keep small — double pendulum is very
            sensitive to initial conditions; large θ may exit linear region.
    """
    np.random.seed(seed)

    render_mode = "human" if show_viewer else None
    env = gym.make(ENV_ID, render_mode=render_mode)
    model = env.unwrapped.model
    data = env.unwrapped.data
    if dt is not None:
        model.opt.timestep = dt
    env.reset()

    n = model.nq + model.nv  # state dim (6 for double pendulum)
    print(f"Env: {ENV_ID}, nq={model.nq}, nv={model.nv}, state_dim={n}")

    if x_ref is None:
        x_ref = np.zeros(n)

    K, A, B = compute_lqr_gain(model, data)
    print(f"Linearized A =\n{A.round(3)}")
    print(f"Linearized B = {B.flatten().round(3)}")
    print(f"LQR gain K   = {K.round(3)}")
    eig_cl = np.linalg.eigvals(A - B @ K.reshape(1, -1))
    print(f"Closed-loop eigenvalues: {eig_cl.round(3)}")
    assert np.all(eig_cl.real < 0), "LQR failed to stabilize!"

    all_states = np.zeros((n_trajs, n_steps, n))
    all_state_dots = np.zeros((n_trajs, n_steps, n))
    converged = 0
    if show_viewer:
        print("  [Gymnasium human viewer active]")

    try:
        for i in range(n_trajs):
            x0 = np.array([
                np.random.uniform(-p_range, p_range),        # p
                np.random.uniform(-theta1_range, theta1_range),  # θ1
                np.random.uniform(-theta2_range, theta2_range),  # θ2
                np.random.uniform(-v_range, v_range),        # ṗ
                np.random.uniform(-w1_range, w1_range),      # θ̇1
                np.random.uniform(-w2_range, w2_range),      # θ̇2
            ])

            states, state_dots = simulate_trajectory(
                model, data, K, x0, n_steps,
                x_ref=x_ref, u_max=u_max,
                env=env if show_viewer else None, realtime=realtime)
            all_states[i] = states
            all_state_dots[i] = state_dots

            final_norm = np.linalg.norm(states[-1])
            if final_norm < 0.05:
                converged += 1

            log_every = max(1, n_trajs // 10)
            if i % log_every == 0 or i == n_trajs - 1:
                print(f"  Traj {i:3d}: x0={x0.round(3)}, "
                      f"|x_final|={final_norm:.4f}", flush=True)
    finally:
        env.close()

    print(f"\n  Converged (|x|<0.05): {converged}/{len(all_states)}")

    positions = all_states.reshape(-1, n)
    velocities = all_state_dots.reshape(-1, n)
    goal = np.array(x_ref)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        save_path,
        positions=positions,
        velocities=velocities,
        goal=goal,
        K=K,
        p_max=p_max,
        theta_max=theta_max,
        u_max=u_max,
        n_trajs=n_trajs,
        n_steps=n_steps,
        dt=model.opt.timestep,
        env_id=ENV_ID,
    )
    print(f"\n✓ Saved {positions.shape[0]} samples (state_dim={n}) to {save_path}")

    return positions, velocities, goal


# ---------------------------------------------------------------------------
# Sanity plot (6 panels for 6D state)
# ---------------------------------------------------------------------------
def plot_trajectories(positions, n_trajs, n_steps, save_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    labels = [r'$p$ (cart pos, m)',
              r'$\theta_1$ (pole 1 angle, rad)',
              r'$\theta_2$ (pole 2 angle, rad)',
              r'$\dot p$ (cart vel, m/s)',
              r'$\dot\theta_1$ (rad/s)',
              r'$\dot\theta_2$ (rad/s)']

    t = np.arange(n_steps)
    for ax, label, dim in zip(axes.flat, labels, range(6)):
        for i in range(min(n_trajs, 30)):
            traj = positions[i * n_steps:(i + 1) * n_steps, dim]
            ax.plot(t, traj, alpha=0.4, linewidth=0.8)
        ax.axhline(0, color='r', linestyle='--', alpha=0.6, label='goal')
        ax.set_xlabel('Step')
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle('InvertedDoublePendulum LQR Stabilization Trajectories',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {save_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Generate InvertedDoublePendulum LQR-stabilization data')
    parser.add_argument('--n-trajs', type=int, default=50)
    parser.add_argument('--n-steps', type=int, default=500)
    parser.add_argument('--dt', type=float, default=None,
                        help='Override Mujoco timestep (default: env setting)')
    parser.add_argument('--p-range', type=float, default=0.3)
    parser.add_argument('--theta1-range', type=float, default=0.08,
                        help='Init range for first pole angle (rad)')
    parser.add_argument('--theta2-range', type=float, default=0.08,
                        help='Init range for second pole angle (rad)')
    parser.add_argument('--v-range', type=float, default=0.2)
    parser.add_argument('--w1-range', type=float, default=0.2)
    parser.add_argument('--w2-range', type=float, default=0.2)
    parser.add_argument('--p-max', type=float, default=1.0,
                        help='Safety boundary for |p| (Stage 2 CBF)')
    parser.add_argument('--theta-max', type=float, default=0.2,
                        help='Safety boundary for |θ| (Stage 2 CBF)')
    parser.add_argument('--u-max', type=float, default=1.0,
                        help='Input saturation (InvertedDoublePendulum-v5 range is ±1)')
    parser.add_argument('--x-ref', type=float, nargs=6, default=None,
                        metavar=('P', 'TH1', 'TH2', 'P_D', 'TH1_D', 'TH2_D'),
                        help='Reference state to track (default: zeros)')
    parser.add_argument('--save-path', type=str, default='./cartpole_v2_data.npz')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--no-realtime', action='store_true')
    args = parser.parse_args()

    positions, velocities, goal = generate_data(
        n_trajs=args.n_trajs, n_steps=args.n_steps, dt=args.dt,
        p_range=args.p_range,
        theta1_range=args.theta1_range, theta2_range=args.theta2_range,
        v_range=args.v_range,
        w1_range=args.w1_range, w2_range=args.w2_range,
        p_max=args.p_max, theta_max=args.theta_max,
        u_max=args.u_max,
        x_ref=np.array(args.x_ref) if args.x_ref is not None else None,
        save_path=args.save_path, seed=args.seed,
        show_viewer=args.viewer, realtime=not args.no_realtime,
    )

    if args.plot:
        plot_path = args.save_path.replace('.npz', '_trajectories.png')
        plot_trajectories(positions, args.n_trajs, args.n_steps, plot_path)
