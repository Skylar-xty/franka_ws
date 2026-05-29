"""
Generate Fetch-Reach trajectories for Neural-ODE + CBF training.

Environment (`gymnasium-robotics`, FetchReach-v3):
  - 7-DOF Fetch arm with 4-D end-effector position control.
  - Action ∈ R^4,  |a_i| ≤ 1.   a[0:3] = Δxyz of the gripper, a[3] = gripper.
  - For Reach the gripper channel is ignored.
  - dt ≈ 0.04 s, goal is re-sampled uniformly in a 30×30×30 cm cube at reset.

Key design choice — **goal shifting**:
  The desired goal g(episode) changes every reset, so we can't have a single
  equilibrium in raw coordinates. We record the state in a goal-centred frame:
        x = [grip_pos - g,   grip_velp]   ∈  R^6
  so the equilibrium is always x* = 0. This is exactly the convention used in
  LASA (center goal at origin) and keeps the existing train.py / stage2_*.py
  compatible (they assume goal = 0 after normalisation).

State components (6-D):
  x[0:3]  =  gripper position relative to goal   (m)
  x[3:6]  =  gripper translational velocity      (m/s)

Safety bounds: per-dim [low, high] extracted from the collected data, exactly
as the paper does for Walker2d / HalfCheetah (Sec F.3).

Controllers (`--mode`):
  reach  — (default) P-controller a = clip(Kp·(g - grip_pos), ±1).
           Produces clean, monotone "reach" trajectories: the signature task.
  random — random actions; state coverage test.
  zero   — no action (arm stays ≈ still).

Usage:
    python fetch_data.py --n-trajs 200 --n-steps 50 --plot
    python fetch_data.py --n-trajs 5   --viewer    # watch the animation
"""

import numpy as np
from pathlib import Path

try:
    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401  (side-effect: registers envs)
except ImportError as e:
    raise ImportError(
        "Requires: pip install gymnasium-robotics 'gymnasium[mujoco]'"
    ) from e


ENV_ID = "FetchReach-v4"


# ---------------------------------------------------------------------------
# Observation → 6-D state helper
# ---------------------------------------------------------------------------
def obs_to_state(obs):
    """Extract (grip_pos - goal, grip_velp) ∈ R^6 from a Fetch obs dict.

    obs['observation'] = [grip_pos(3), gripper_state(2), grip_velp(3), gripper_vel(2)]
    obs['desired_goal'] = goal(3)
    """
    full = obs['observation']
    grip_pos  = full[0:3]
    grip_velp = full[5:8]
    goal      = obs['desired_goal']
    return np.concatenate([grip_pos - goal, grip_velp])   # (6,)


# ---------------------------------------------------------------------------
# Controllers (operate on raw obs so they have access to both pos and goal)
# ---------------------------------------------------------------------------
def make_reach_controller(kp=5.0, u_max=1.0):
    """a[0:3] = clip(kp·(goal - grip_pos), ±u_max); a[3] = 0 (gripper unused)."""
    def controller(obs, step):
        grip_pos = obs['observation'][0:3]
        goal = obs['desired_goal']
        u = np.clip(kp * (goal - grip_pos), -u_max, u_max)
        return np.concatenate([u, [0.0]])
    return controller


def make_random_controller(u_max=1.0, alpha=0.8, seed=0):
    """Ornstein-Uhlenbeck-smoothed random action (avoids HF thrashing)."""
    rng = np.random.default_rng(seed)
    u_prev = [np.zeros(4)]
    def controller(obs, step):
        eps = rng.uniform(-u_max, u_max, size=4)
        u = alpha * u_prev[0] + (1 - alpha) * eps
        u_prev[0] = u
        return u
    return controller


def make_zero_controller():
    zero = np.zeros(4)
    def controller(obs, step):
        return zero
    return controller


CONTROLLERS = {
    'reach':  lambda u_max, seed: make_reach_controller(kp=5.0, u_max=u_max),
    'random': lambda u_max, seed: make_random_controller(u_max=u_max, seed=seed),
    'zero':   lambda u_max, seed: make_zero_controller(),
}


# ---------------------------------------------------------------------------
# Trajectory rollout
# ---------------------------------------------------------------------------
def simulate_trajectory(env, controller, n_steps, realtime=False):
    """Roll out one episode; compute ẋ via centred finite differences.

    Returns states(n_steps, 6), state_dots(n_steps, 6), goal(3,).
    """
    import time
    obs, _ = env.reset()
    goal = obs['desired_goal'].copy()
    dt = env.unwrapped.model.opt.timestep * env.unwrapped.frame_skip \
        if hasattr(env.unwrapped, 'frame_skip') else env.unwrapped.model.opt.timestep

    # Collect (n_steps+1) states so we can take finite differences
    xs = np.zeros((n_steps + 1, 6))
    xs[0] = obs_to_state(obs)

    for t in range(n_steps):
        step_start = time.time()
        a = controller(obs, t)
        obs, _, term, trunc, _ = env.step(a)
        xs[t + 1] = obs_to_state(obs)

        if realtime:
            elapsed = time.time() - step_start
            if elapsed < dt:
                time.sleep(dt - elapsed)
        if term or trunc:
            # reset mid-trajectory: this is an early termination; pad remainder
            for tt in range(t + 1, n_steps):
                xs[tt + 1] = xs[t + 1]
            break

    # State at step t is xs[t]; x_dot via central diff (interior), fwd/bwd at ends
    states = xs[:n_steps]                        # (n_steps, 6)
    state_dots = np.zeros_like(states)
    state_dots[1:-1] = (xs[2:] - xs[:-2])[:-1] / (2 * dt)
    state_dots[0]    = (xs[1] - xs[0]) / dt
    state_dots[-1]   = (xs[-1] - xs[-2]) / dt
    return states, state_dots, goal, dt


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def generate_data(n_trajs=200, n_steps=50, u_max=1.0,
                  mode='reach', seed=42,
                  save_path='./fetch_data.npz',
                  show_viewer=False, realtime=True,
                  bound_margin=0.10, filter_nonconverged=True,
                  conv_tol=0.05):
    render_mode = "human" if show_viewer else None
    env = gym.make(ENV_ID, render_mode=render_mode)
    try:
        dt = env.unwrapped.model.opt.timestep * env.unwrapped.frame_skip
    except AttributeError:
        dt = 0.04   # Fetch default

    print(f"Env: {ENV_ID}  dt={dt:.4f}  state_dim=6  "
          f"action_dim=4  mode={mode}")

    all_states     = np.zeros((n_trajs, n_steps, 6))
    all_state_dots = np.zeros((n_trajs, n_steps, 6))
    all_goals      = np.zeros((n_trajs, 3))
    converged = 0

    np.random.seed(seed)
    try:
        for i in range(n_trajs):
            ctrl = CONTROLLERS[mode](u_max, seed + 1000 + i)
            env.reset(seed=seed + i + 1)
            obs, _ = env.reset()  # one more reset so controller sees obs
            # Re-create controller after reset so PD target = current goal
            ctrl = CONTROLLERS[mode](u_max, seed + 1000 + i)

            states, state_dots, goal, _ = simulate_trajectory(
                env, ctrl, n_steps, realtime=realtime and show_viewer)
            all_states[i]     = states
            all_state_dots[i] = state_dots
            all_goals[i]      = goal

            final_norm = np.linalg.norm(states[-1, 0:3])  # ||grip_pos - goal||
            if final_norm < conv_tol:
                converged += 1
            log_every = max(1, n_trajs // 10)
            if i % log_every == 0 or i == n_trajs - 1:
                print(f"  Traj {i:3d}: goal={goal.round(3)}, "
                      f"||x_final[pos]||={final_norm:.4f}", flush=True)
    finally:
        env.close()

    conv_rate = converged / max(n_trajs, 1)
    print(f"\n  Converged (||pos_err||<{conv_tol}): "
          f"{converged}/{n_trajs}  ({conv_rate:.1%})")

    # Filter diverging trajs (only if using reach mode where convergence makes sense)
    if filter_nonconverged and mode == 'reach':
        final_norms = np.linalg.norm(all_states[:, -1, 0:3], axis=1)
        keep = final_norms < conv_tol
        all_states = all_states[keep]
        all_state_dots = all_state_dots[keep]
        all_goals = all_goals[keep]
        print(f"  Kept {keep.sum()}/{len(keep)} trajectories after filter.")
    n_trajs_kept = all_states.shape[0]

    positions  = all_states.reshape(-1, 6)
    velocities = all_state_dots.reshape(-1, 6)

    # Goal (in SHIFTED state) is zero by construction
    goal_state = np.zeros(6)

    # Per-dim bounds from data (paper-style); pad by `bound_margin · range`
    low  = positions.min(axis=0)
    high = positions.max(axis=0)
    span = high - low
    low  = low  - bound_margin * span
    high = high + bound_margin * span

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        save_path,
        positions=positions,
        velocities=velocities,
        goal=goal_state,
        low=low,
        high=high,
        state_dim=6,
        u_max=u_max,
        n_trajs=n_trajs_kept,
        n_steps=n_steps,
        dt=dt,
        env_id=ENV_ID,
        mode=mode,
        # Pusher/cartpole compatibility — keep a p_max-ish entry per axis
        p_max=float(max(np.abs(low[0:3]).max(), np.abs(high[0:3]).max())),
        theta_max=float(max(np.abs(low[3:6]).max(), np.abs(high[3:6]).max())),
        goals_raw=all_goals,   # the per-trajectory physical goal coords
    )
    print(f"\n✓ Saved {positions.shape[0]} samples (state_dim=6) to {save_path}")
    print(f"  low  = {low.round(3)}")
    print(f"  high = {high.round(3)}")
    return positions, velocities, goal_state, low, high


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def plot_trajectories(positions, n_trajs, n_steps, save_path,
                      dt=0.04, low=None, high=None, max_show=60):
    """6-D state viz:
        Row 1: (x - gx), (y - gy), (z - gz)  position errors → 0
        Row 2: vx, vy, vz velocities
        Row 3: 3-D gripper path, (x,y) top-down, (x,z) side.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    n_total = positions.shape[0] // n_steps
    n_show = min(n_trajs, n_total, max_show)
    colors = cm.viridis(np.linspace(0.08, 0.92, n_show))
    traj_all = positions[:n_total * n_steps].reshape(n_total, n_steps, 6)

    t = np.arange(n_steps) * dt
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.3])

    pos_labels = [r'$x - g_x$ (m)', r'$y - g_y$ (m)', r'$z - g_z$ (m)']
    vel_labels = [r'$\dot x$ (m/s)', r'$\dot y$ (m/s)', r'$\dot z$ (m/s)']

    for dim in range(3):
        ax = fig.add_subplot(gs[0, dim])
        if low is not None:
            ax.axhspan(low[dim], high[dim], color='tab:green', alpha=0.06)
            ax.axhline(low[dim], color='tab:red', ls='--', lw=0.9, alpha=0.6)
            ax.axhline(high[dim], color='tab:red', ls='--', lw=0.9, alpha=0.6)
        for i in range(n_show):
            ax.plot(t, traj_all[i, :, dim], color=colors[i],
                    alpha=0.55, linewidth=0.9)
        ax.plot(t, traj_all[:n_show, :, dim].mean(axis=0),
                color='k', lw=2, alpha=0.9, label='mean')
        ax.axhline(0, color='r', ls=':', lw=1.1, alpha=0.7, label='goal')
        ax.set_xlabel('t (s)'); ax.set_ylabel(pos_labels[dim])
        ax.grid(True, alpha=0.25, linestyle=':')
        ax.legend(fontsize=8)

    for dim in range(3):
        ax = fig.add_subplot(gs[1, dim])
        d = 3 + dim
        if low is not None:
            ax.axhspan(low[d], high[d], color='tab:green', alpha=0.06)
        for i in range(n_show):
            ax.plot(t, traj_all[i, :, d], color=colors[i],
                    alpha=0.55, linewidth=0.9)
        ax.plot(t, traj_all[:n_show, :, d].mean(axis=0),
                color='k', lw=2, alpha=0.9)
        ax.axhline(0, color='r', ls=':', lw=1.1, alpha=0.7)
        ax.set_xlabel('t (s)'); ax.set_ylabel(vel_labels[dim])
        ax.grid(True, alpha=0.25, linestyle=':')

    # 3-D trajectory
    ax = fig.add_subplot(gs[2, 0], projection='3d')
    for i in range(n_show):
        ax.plot(traj_all[i, :, 0], traj_all[i, :, 1], traj_all[i, :, 2],
                color=colors[i], lw=0.9, alpha=0.6)
        ax.scatter([traj_all[i, 0, 0]], [traj_all[i, 0, 1]], [traj_all[i, 0, 2]],
                   color=colors[i], s=20, edgecolors='white', linewidth=0.4)
    ax.scatter([0], [0], [0], marker='*', s=200, color='red',
               edgecolors='black', linewidth=1, label='goal')
    ax.set_xlabel('x-g_x'); ax.set_ylabel('y-g_y'); ax.set_zlabel('z-g_z')
    ax.set_title('3-D gripper path (shifted frame)', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)

    # XY top-down
    ax = fig.add_subplot(gs[2, 1])
    for i in range(n_show):
        ax.plot(traj_all[i, :, 0], traj_all[i, :, 1],
                color=colors[i], alpha=0.55, lw=0.9)
        ax.plot(traj_all[i, 0, 0], traj_all[i, 0, 1],
                marker='o', color=colors[i], ms=3.5,
                markeredgecolor='white', mew=0.4)
    ax.plot(0, 0, 'r*', ms=14, markeredgecolor='black', markeredgewidth=1.2)
    ax.set_xlabel('x - g_x'); ax.set_ylabel('y - g_y')
    ax.set_title('Top-down (x, y)', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.25, linestyle=':'); ax.set_aspect('equal')

    # XZ side
    ax = fig.add_subplot(gs[2, 2])
    for i in range(n_show):
        ax.plot(traj_all[i, :, 0], traj_all[i, :, 2],
                color=colors[i], alpha=0.55, lw=0.9)
        ax.plot(traj_all[i, 0, 0], traj_all[i, 0, 2],
                marker='o', color=colors[i], ms=3.5,
                markeredgecolor='white', mew=0.4)
    ax.plot(0, 0, 'r*', ms=14, markeredgecolor='black', markeredgewidth=1.2)
    ax.set_xlabel('x - g_x'); ax.set_ylabel('z - g_z')
    ax.set_title('Side (x, z)', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.25, linestyle=':'); ax.set_aspect('equal')

    sm = cm.ScalarMappable(
        cmap='viridis', norm=plt.Normalize(vmin=0, vmax=max(n_show - 1, 1)))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=fig.axes[:6], shrink=0.55, pad=0.02, aspect=40)
    cbar.set_label('trajectory index', fontsize=9)

    fig.suptitle(f'FetchReach — {n_show} of {n_total} trajectories  '
                 f'(state = [grip_pos - goal, grip_velp])',
                 fontsize=13, fontweight='bold', y=0.995)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {save_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='Generate FetchReach-v3 trajectories for Neural ODE training')
    parser.add_argument('--n-trajs', type=int, default=200)
    parser.add_argument('--n-steps', type=int, default=50,
                        help='Steps per episode (FetchReach default is 50)')
    parser.add_argument('--u-max', type=float, default=1.0,
                        help='Action saturation (FetchReach range ±1)')
    parser.add_argument('--mode', type=str, default='reach',
                        choices=list(CONTROLLERS.keys()))
    parser.add_argument('--bound-margin', type=float, default=0.10,
                        help='Pad low/high by this fraction of per-dim range')
    parser.add_argument('--no-filter', action='store_true',
                        help='Keep non-converged trajectories in the saved data')
    parser.add_argument('--conv-tol', type=float, default=0.05,
                        help='Convergence threshold on ||grip_pos - goal||')
    parser.add_argument('--save-path', type=str, default='./fetch_data.npz')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--viewer', action='store_true',
                        help='Open Mujoco human viewer during rollouts')
    parser.add_argument('--no-realtime', action='store_true')
    args = parser.parse_args()

    positions, velocities, goal, low, high = generate_data(
        n_trajs=args.n_trajs, n_steps=args.n_steps, u_max=args.u_max,
        mode=args.mode, seed=args.seed,
        save_path=args.save_path,
        show_viewer=args.viewer, realtime=not args.no_realtime,
        bound_margin=args.bound_margin,
        filter_nonconverged=not args.no_filter, conv_tol=args.conv_tol,
    )

    if args.plot:
        plot_path = args.save_path.replace('.npz', '_trajectories.png')
        saved = np.load(args.save_path)
        plot_trajectories(
            positions, args.n_trajs, args.n_steps, plot_path,
            dt=float(saved['dt']), low=low, high=high,
        )
