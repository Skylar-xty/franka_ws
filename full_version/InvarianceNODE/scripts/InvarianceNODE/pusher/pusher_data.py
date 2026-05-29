"""
Generate MuJoCo Pusher trajectories for Neural-ODE + CBF training.

Pusher setup (Gymnasium 'Pusher-v5'):
  - 7-DOF arm + free-sliding object (puck) + fixed goal position
  - Internal state  x = [qpos, qvel] ∈ R^(nq+nv)   (typically 23-dim combined
    with the goal, but qpos/qvel themselves are ~22-dim — nq=nv=11)
  - Action  u ∈ R^7  with |u_i| ≤ 2
  - dt ≈ 0.05 s (frame_skip=5 × timestep=0.01)

There's no natural single "equilibrium" because the goal/puck randomize each
reset. For learning dynamics we collect *state coverage*, not task success.

Controllers supported (`--mode`):
  pd        — (default) PD to a random target config per trajectory.  Smooth
              exploration of the joint-space neighbourhood.
  random    — band-limited random torques (Ornstein-Uhlenbeck-ish).  Broader
              state coverage but noisier.
  zero      — u=0, passive dynamics under gravity.  Nice for sanity checks.

Safety bounds:
  Per-dim `low[i], high[i]` extracted from the collected data (with margin).
  Matches the paper's Walker2d / HalfCheetah treatment (Sec F.3 & Table 3).

Usage:
    python pusher_data.py --n-trajs 200 --n-steps 200 --mode pd --plot
    python pusher_data.py --mode random --save-path pusher_random.npz --plot
"""

import numpy as np
from pathlib import Path

try:
    import mujoco
    import gymnasium as gym
except ImportError as e:
    raise ImportError(
        "Requires: pip install 'gymnasium[mujoco]'"
    ) from e


ENV_ID = "Pusher-v5"


# ---------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------
def make_pd_controller(q_home, nu, Kp=20.0, Kv=2.0, target_sigma=0.3,
                       reset_every=None, seed=0):
    """Joint-space PD to a time-varying target.

    Each trajectory samples q_target = q_home + N(0, target_sigma²·I[nu]).
    If `reset_every` is set, the target is resampled periodically inside a
    single trajectory, producing a richer state trace.

    Returns a function `controller(data, step) -> u ∈ R^nu`.
    """
    rng = np.random.default_rng(seed)
    target = [None]

    def controller(data, step):
        if target[0] is None or (reset_every and step % reset_every == 0):
            # Only perturb the first `nu` coords of q_home (arm joints).
            perturb = rng.normal(0.0, target_sigma, size=nu)
            target[0] = q_home[:nu] + perturb
        q = data.qpos[:nu]
        qd = data.qvel[:nu]
        u = -Kp * (q - target[0]) - Kv * qd
        return u
    return controller


def make_random_controller(nu, u_max=2.0, alpha=0.9, seed=0):
    """Ornstein-Uhlenbeck-ish: u_{t+1} = α·u_t + (1-α)·ε,  ε ~ U(-u_max, u_max).

    Low-pass filtered noise avoids high-frequency thrashing that mjStep
    integrates poorly.
    """
    rng = np.random.default_rng(seed)
    u_prev = [np.zeros(nu)]

    def controller(data, step):
        eps = rng.uniform(-u_max, u_max, size=nu)
        u = alpha * u_prev[0] + (1 - alpha) * eps
        u_prev[0] = u
        return u
    return controller


def make_zero_controller(nu):
    zero = np.zeros(nu)
    def controller(data, step):
        return zero
    return controller


CONTROLLERS = {'pd': make_pd_controller,
               'random': make_random_controller,
               'zero': make_zero_controller}


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def simulate_trajectory(model, data, controller, n_steps, u_max=2.0,
                        env=None, realtime=True):
    """Roll out one trajectory, recording x=[qpos,qvel] and ẋ=[qvel,qacc]."""
    import time
    nq, nv = model.nq, model.nv
    n = nq + nv

    states = np.zeros((n_steps, n))
    state_dots = np.zeros((n_steps, n))
    dt = model.opt.timestep

    for t in range(n_steps):
        step_start = time.time()

        x = np.concatenate([data.qpos.copy(), data.qvel.copy()])
        u = controller(data, t)
        u = np.clip(u, -u_max, u_max)
        data.ctrl[:] = u

        mujoco.mj_forward(model, data)
        states[t] = x
        state_dots[t] = np.concatenate([data.qvel.copy(), data.qacc.copy()])

        mujoco.mj_step(model, data)

        if env is not None:
            env.render()
            if realtime:
                elapsed = time.time() - step_start
                if elapsed < dt:
                    time.sleep(dt - elapsed)

    return states, state_dots


def generate_data(n_trajs=200, n_steps=200, dt=None, u_max=2.0,
                  mode='pd', pd_kp=20.0, pd_kv=2.0, pd_sigma=0.3,
                  pd_reset_every=None,
                  random_alpha=0.9,
                  save_path='./pusher_data.npz', seed=42,
                  show_viewer=False, realtime=True,
                  bound_margin=0.05):
    """Main data-collection loop.

    Args:
        mode:          'pd' | 'random' | 'zero'
        bound_margin:  fraction of per-dim range to pad low/high safety bounds
    """
    np.random.seed(seed)

    render_mode = "human" if show_viewer else None
    env = gym.make(ENV_ID, render_mode=render_mode)
    model = env.unwrapped.model
    data = env.unwrapped.data
    if dt is not None:
        model.opt.timestep = dt

    nq, nv, nu = model.nq, model.nv, model.nu
    state_dim = nq + nv
    print(f"Env: {ENV_ID}  nq={nq}  nv={nv}  nu={nu}  state_dim={state_dim}  "
          f"dt={model.opt.timestep}")

    # Reset once to pull up a nominal qpos (arm home)
    env.reset(seed=seed)
    q_home = data.qpos.copy()

    # Build controller
    if mode == 'pd':
        controller = make_pd_controller(
            q_home, nu=nu, Kp=pd_kp, Kv=pd_kv,
            target_sigma=pd_sigma, reset_every=pd_reset_every, seed=seed)
    elif mode == 'random':
        controller = make_random_controller(nu=nu, u_max=u_max,
                                            alpha=random_alpha, seed=seed)
    elif mode == 'zero':
        controller = make_zero_controller(nu=nu)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose from {list(CONTROLLERS)}")
    print(f"Controller mode: {mode}")

    all_states = np.zeros((n_trajs, n_steps, state_dim))
    all_state_dots = np.zeros((n_trajs, n_steps, state_dim))

    try:
        for i in range(n_trajs):
            # Reset env — this randomizes arm init + puck + goal positions
            env.reset(seed=seed + i + 1)
            # For 'pd' mode we want to re-sample the PD target too
            if mode == 'pd':
                # Hack: force controller to re-sample on next call
                controller = make_pd_controller(
                    data.qpos.copy(), nu=nu, Kp=pd_kp, Kv=pd_kv,
                    target_sigma=pd_sigma, reset_every=pd_reset_every,
                    seed=seed + 1000 + i)

            states, state_dots = simulate_trajectory(
                model, data, controller, n_steps, u_max=u_max,
                env=env if show_viewer else None, realtime=realtime)
            all_states[i] = states
            all_state_dots[i] = state_dots

            log_every = max(1, n_trajs // 10)
            if i % log_every == 0 or i == n_trajs - 1:
                q_range = all_states[i].max(axis=0) - all_states[i].min(axis=0)
                print(f"  Traj {i:3d}: |q_range|∞={q_range.max():.3f}, "
                      f"|ẋ|∞={np.abs(state_dots).max():.2f}", flush=True)
    finally:
        env.close()

    positions = all_states.reshape(-1, state_dim)
    velocities = all_state_dots.reshape(-1, state_dim)

    # Goal := mean of qpos (no natural single goal for Pusher) — kept so
    # the existing training code that expects a `goal` entry still works.
    goal = positions.mean(axis=0)

    # Per-dim safety bounds: data min/max padded by `bound_margin · range`
    low  = positions.min(axis=0)
    high = positions.max(axis=0)
    span = high - low
    low  = low  - bound_margin * span
    high = high + bound_margin * span

    actual_dt = float(model.opt.timestep)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        save_path,
        positions=positions,
        velocities=velocities,
        goal=goal,
        q_home=q_home,
        low=low,
        high=high,
        state_dim=state_dim,
        nq=nq, nv=nv, nu=nu,
        u_max=u_max,
        n_trajs=n_trajs,
        n_steps=n_steps,
        dt=actual_dt,
        env_id=ENV_ID,
        mode=mode,
    )
    print(f"\n✓ Saved {positions.shape[0]} samples (state_dim={state_dim}) "
          f"to {save_path}")
    print(f"  low  range: [{low.min():.3f}, {low.max():.3f}]")
    print(f"  high range: [{high.min():.3f}, {high.max():.3f}]")

    return positions, velocities, goal, low, high


# ---------------------------------------------------------------------------
# Sanity plot — shows arm joints (first `nu`), arm velocities, a phase plot
# ---------------------------------------------------------------------------
def plot_trajectories(positions, n_trajs, n_steps, save_path,
                      dt=0.05, nq=None, nu=7, low=None, high=None,
                      max_show=40):
    """Plot the `nu`-dim arm joint positions / velocities + phase portrait."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import cm

    n_total = positions.shape[0] // n_steps
    n_show = min(n_trajs, n_total, max_show)
    colors = cm.viridis(np.linspace(0.08, 0.92, n_show))
    traj_all = positions[:n_total * n_steps].reshape(n_total, n_steps, -1)

    state_dim = traj_all.shape[2]
    nq = nq if nq is not None else state_dim // 2
    # Show first min(nu, 7) joints as position / velocity
    n_joints = min(nu, 7)
    fig, axes = plt.subplots(3, n_joints, figsize=(3 * n_joints, 9))
    if n_joints == 1:
        axes = axes.reshape(-1, 1)

    t = np.arange(n_steps) * dt

    # Row 0: joint positions
    for j in range(n_joints):
        ax = axes[0, j]
        dim = j
        if low is not None and high is not None:
            ax.axhspan(low[dim], high[dim], color='tab:green', alpha=0.06)
            ax.axhline(low[dim], color='tab:red', ls='--', lw=0.8, alpha=0.6)
            ax.axhline(high[dim], color='tab:red', ls='--', lw=0.8, alpha=0.6)
        for i in range(n_show):
            ax.plot(t, traj_all[i, :, dim], color=colors[i],
                    alpha=0.55, linewidth=0.8)
        ax.plot(t, traj_all[:n_show, :, dim].mean(axis=0),
                color='k', lw=1.8, alpha=0.9)
        ax.set_title(f'q[{j}]', fontsize=9, fontweight='bold')
        ax.grid(True, alpha=0.25, linestyle=':')
        if j == 0: ax.set_ylabel('joint angle (rad)')

    # Row 1: joint velocities
    for j in range(n_joints):
        ax = axes[1, j]
        dim = nq + j
        if dim < state_dim:
            if low is not None and high is not None:
                ax.axhspan(low[dim], high[dim], color='tab:green', alpha=0.06)
                ax.axhline(low[dim], color='tab:red', ls='--', lw=0.8, alpha=0.6)
                ax.axhline(high[dim], color='tab:red', ls='--', lw=0.8, alpha=0.6)
            for i in range(n_show):
                ax.plot(t, traj_all[i, :, dim], color=colors[i],
                        alpha=0.55, linewidth=0.8)
            ax.plot(t, traj_all[:n_show, :, dim].mean(axis=0),
                    color='k', lw=1.8, alpha=0.9)
        ax.set_title(f'qdot[{j}]', fontsize=9, fontweight='bold')
        ax.grid(True, alpha=0.25, linestyle=':')
        if j == 0: ax.set_ylabel('joint vel (rad/s)')

    # Row 2: phase portraits (q_j, qdot_j)
    for j in range(n_joints):
        ax = axes[2, j]
        if nq + j < state_dim:
            for i in range(n_show):
                ax.plot(traj_all[i, :, j], traj_all[i, :, nq + j],
                        color=colors[i], alpha=0.5, linewidth=0.7)
                ax.plot(traj_all[i, 0, j], traj_all[i, 0, nq + j],
                        marker='o', color=colors[i], ms=3,
                        markeredgecolor='white', mew=0.4)
        ax.set_xlabel(f'q[{j}]')
        if j == 0: ax.set_ylabel('qdot')
        ax.set_title(f'phase (q[{j}], qdot[{j}])', fontsize=9)
        ax.grid(True, alpha=0.25, linestyle=':')

    fig.suptitle(f'Pusher — {n_show} of {n_total} trajectories  '
                 f'(first {n_joints} arm joints)',
                 fontsize=13, fontweight='bold', y=0.995)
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
        description='Generate Pusher-v5 trajectories for Neural ODE training')
    parser.add_argument('--n-trajs', type=int, default=200)
    parser.add_argument('--n-steps', type=int, default=200)
    parser.add_argument('--dt', type=float, default=None,
                        help='Override Mujoco timestep (default: env setting)')
    parser.add_argument('--u-max', type=float, default=2.0,
                        help='Torque saturation (Pusher-v5 action range ±2)')
    parser.add_argument('--mode', type=str, default='pd',
                        choices=list(CONTROLLERS.keys()))

    # PD specific
    parser.add_argument('--pd-kp', type=float, default=20.0)
    parser.add_argument('--pd-kv', type=float, default=2.0)
    parser.add_argument('--pd-sigma', type=float, default=0.3,
                        help='Std of random PD-target offset (rad)')
    parser.add_argument('--pd-reset-every', type=int, default=None,
                        help='Re-sample PD target every N steps within a traj')

    # Random-mode specific
    parser.add_argument('--random-alpha', type=float, default=0.9,
                        help='OU smoothness: u_{t+1}=α·u_t+(1-α)·noise')

    # Safety bound padding
    parser.add_argument('--bound-margin', type=float, default=0.05,
                        help='Pad low/high by this fraction of per-dim range')

    parser.add_argument('--save-path', type=str, default='./pusher_data.npz')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--no-realtime', action='store_true')
    args = parser.parse_args()

    positions, velocities, goal, low, high = generate_data(
        n_trajs=args.n_trajs, n_steps=args.n_steps, dt=args.dt,
        u_max=args.u_max, mode=args.mode,
        pd_kp=args.pd_kp, pd_kv=args.pd_kv, pd_sigma=args.pd_sigma,
        pd_reset_every=args.pd_reset_every,
        random_alpha=args.random_alpha,
        save_path=args.save_path, seed=args.seed,
        show_viewer=args.viewer, realtime=not args.no_realtime,
        bound_margin=args.bound_margin,
    )

    if args.plot:
        plot_path = args.save_path.replace('.npz', '_trajectories.png')
        saved = np.load(args.save_path)
        plot_trajectories(
            positions, args.n_trajs, args.n_steps, plot_path,
            dt=float(saved['dt']),
            nq=int(saved['nq']), nu=int(saved['nu']),
            low=low, high=high,
        )
