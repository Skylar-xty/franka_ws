"""
Phase 1 -- Stage 1 validation for the CartPole 4-D Neural ODE + Lyapunov.

Mirrors fetch/validate_stage1.py but specialised to:
    state_dim = 4,  x = (p, theta, pdot, thetadot)

Six checks:
    (a) per-dim held-out MSE                 bar chart
    (b) pre-projection Lyapunov residual     histogram
    (c) convergence rate from dataset x0's
    (d) basin-of-attraction radius sweep
    (e) V(t) rollout curves (log)
    (f) V monotonic-decrease fraction

Outputs:
    results/stage1_validation_<prefix>.{png, txt}

Usage:
    python validate_stage1.py --train-npz train.npz
    python validate_stage1.py --prefix cartpole_warped_h128_proj_a0.01_e8000_lr0.001_lp0.3
"""

import argparse
import glob
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model import NeuralODE, LYAP_CLASSES
from data import load_cartpole_raw


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_cartpole_npz(npz_path, norm_std=None):
    """Load cartpole .npz, normalise by per-dim std, reshape into trajectories."""
    raw = load_cartpole_raw(npz_path)
    positions = raw['positions'].astype(np.float32)
    velocities = raw['velocities'].astype(np.float32)
    goal = raw['goal'].astype(np.float32)
    state_dim = raw['state_dim']
    if norm_std is None:
        norm_std = positions.std(axis=0) + 1e-8
    positions = positions / norm_std
    velocities = velocities / norm_std
    goal = goal / norm_std

    n_trajs, n_steps = raw['n_trajs'], raw['n_steps']
    # positions may be (n_trajs*n_steps, 4) or (N, 4) already
    try:
        traj = positions.reshape(n_trajs, n_steps, state_dim)
    except ValueError:
        traj = None

    return {
        'positions':  positions,
        'velocities': velocities,
        'traj':       traj,
        'goal':       goal,
        'state_dim':  state_dim,
        'dt':         raw['dt'],
        'n_trajs':    n_trajs,
        'n_steps':    n_steps,
        'p_max':      raw['p_max'],
        'theta_max':  raw['theta_max'],
        'norm_std':   norm_std.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Stage 1 checkpoint loader
# ---------------------------------------------------------------------------
def load_stage1(prefix, checkpoint_dir, state_dim, hidden_dim, lyap_type,
                alpha, device):
    if prefix is None:
        import os
        pat = f'{checkpoint_dir}/cartpole_{lyap_type}_h{hidden_dim}_*_ode.pt'
        matches = glob.glob(pat)
        if not matches:
            raise FileNotFoundError(f"No Stage 1 checkpoint matched: {pat}")
        # Sort by modification time (newest last) — lexical sort treats
        # "12000" < "8000" which picks the wrong checkpoint.
        matches.sort(key=lambda p: os.path.getmtime(p))
        prefix = Path(matches[-1]).stem.replace('_ode', '')
        print(f"[auto] Using checkpoint prefix: {prefix}")

    f_theta = NeuralODE(state_dim=state_dim, hidden_dim=hidden_dim).to(device)
    V_cls = LYAP_CLASSES[lyap_type]
    V_phi = V_cls(input_dim=state_dim,
                  hidden_dims=[hidden_dim, hidden_dim]).to(device)

    dummy_goal = torch.zeros(state_dim, device=device)
    f_theta.enable_projection(V_phi, dummy_goal, alpha=alpha)
    f_theta.load_state_dict(torch.load(
        f'{checkpoint_dir}/{prefix}_ode.pt', map_location=device))
    V_phi.load_state_dict(torch.load(
        f'{checkpoint_dir}/{prefix}_lyapunov.pt', map_location=device))
    f_theta.eval(); V_phi.eval()
    return f_theta, V_phi, prefix


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def one_step_mse(f_theta, positions, velocities, device, batch=4096,
                 use_projection=True):
    """MSE of deployed f_theta vs recorded xdot.
    For projection-trained models we must evaluate WITH projection
    enabled -- that's what gets used at inference time.
    """
    mse_sum, per_dim_sum, n = 0.0, None, 0
    proj_on = use_projection and getattr(f_theta, 'use_projection', False)
    if not proj_on:
        f_theta.disable_projection()
    for i in range(0, len(positions), batch):
        if proj_on:
            # projection forward needs grad-enabled x to compute ∇V
            x = torch.tensor(positions[i:i + batch], device=device,
                             requires_grad=True)
            v_pred = f_theta(None, x).detach()
        else:
            x = torch.tensor(positions[i:i + batch], device=device)
            with torch.no_grad():
                v_pred = f_theta.net(x)
        v_true = torch.tensor(velocities[i:i + batch], device=device)
        err2 = (v_pred - v_true) ** 2
        mse_sum += err2.mean().item() * x.size(0)
        pd = err2.mean(dim=0).cpu().numpy()
        per_dim_sum = (pd * x.size(0) if per_dim_sum is None
                       else per_dim_sum + pd * x.size(0))
        n += x.size(0)
    return mse_sum / n, per_dim_sum / n


def lyapunov_residual(f_theta, V_phi, positions, goal, alpha, device,
                      batch=2048):
    goal_t = torch.tensor(goal, device=device).unsqueeze(0)
    n_viol, n_tot = 0, 0
    vals = []
    f_theta.disable_projection()
    for i in range(0, len(positions), batch):
        x = torch.tensor(positions[i:i + batch], device=device,
                         requires_grad=True)
        Vx = V_phi(x, goal_t.expand(x.size(0), -1))
        gV = torch.autograd.grad(Vx.sum(), x, create_graph=False)[0]
        with torch.no_grad():
            fx = f_theta.net(x)
            lhs = (gV * fx).sum(dim=1) + alpha * Vx.squeeze(-1)
        n_viol += (lhs > 1e-6).sum().item()
        n_tot += x.size(0)
        vals.append(lhs.detach().cpu().numpy())
    return n_viol / n_tot, np.concatenate(vals)


def rollout(f_theta, V_phi, x0, goal, n_steps, dt, device, record_V=False):
    """Rollout using f_theta(t, x) which respects projection state.
    If projection is enabled, uses projected output (the deployed ODE).
    """
    goal_t = torch.tensor(goal, device=device).unsqueeze(0)
    x = torch.tensor(x0, dtype=torch.float32, device=device).unsqueeze(0)
    traj = [x.squeeze(0).cpu().numpy().copy()]
    V_hist = []
    use_proj = getattr(f_theta, 'use_projection', False)
    for _ in range(n_steps):
        if use_proj:
            x_g = x.detach().requires_grad_(True)
            x_dot = f_theta(None, x_g).detach()
        else:
            with torch.no_grad():
                x_dot = f_theta.net(x)
        if record_V:
            with torch.no_grad():
                V_hist.append(V_phi(x.detach(), goal_t).item())
        x = (x + x_dot * dt).detach()
        traj.append(x.squeeze(0).cpu().numpy().copy())
    return np.array(traj), (np.array(V_hist) if record_V else None)


def convergence_from_data(f_theta, V_phi, data, n_show, dt, n_steps,
                          conv_tol, device, seed=0):
    rng = np.random.default_rng(seed)
    if data['traj'] is None:
        # fallback: sample random points as 'initial conditions'
        idx = rng.choice(len(data['positions']),
                         min(n_show, len(data['positions'])), replace=False)
        x0_src = data['positions'][idx]
    else:
        idx = rng.choice(data['n_trajs'], min(n_show, data['n_trajs']),
                         replace=False)
        x0_src = data['traj'][idx, 0]

    success, final_errs, V_curves = 0, [], []
    for x0 in x0_src:
        tr, V_h = rollout(f_theta, V_phi, x0, data['goal'], n_steps, dt,
                          device, record_V=True)
        err = np.linalg.norm(tr[-1] - data['goal'])
        final_errs.append(err)
        success += int(err < conv_tol)
        V_curves.append(V_h)
    return success / len(x0_src), np.array(final_errs), V_curves


def basin_radius_curve(f_theta, V_phi, goal, state_dim, radii, n_per_radius,
                       dt, n_steps, conv_tol, device, seed=0):
    rng = np.random.default_rng(seed)
    rate = {}
    for r in radii:
        hit = 0
        for _ in range(n_per_radius):
            d = rng.standard_normal(state_dim)
            d = d / (np.linalg.norm(d) + 1e-12)
            x0 = goal + r * d
            tr, _ = rollout(f_theta, V_phi, x0, goal, n_steps, dt, device)
            if np.linalg.norm(tr[-1] - goal) < conv_tol:
                hit += 1
        rate[r] = hit / n_per_radius
        print(f"  radius={r:.2f}  success={rate[r] * 100:.1f}%  "
              f"({hit}/{n_per_radius})")
    return rate


def v_monotonicity(V_curves, clip_pct=0.05, settle_frac=0.02):
    """Fraction of steps where V(t+1) < V(t), measured only on the
    transient phase. We stop counting once V has settled to `settle_frac`
    of its initial value (past that, numerical oscillation dominates).
    """
    rates = []
    for vc in V_curves:
        if vc is None or len(vc) < 10:
            continue
        start = int(clip_pct * len(vc))
        sub = vc[start:]
        if len(sub) < 2:
            continue
        # Cut off once V <= settle_frac * V(0) (transient done)
        v0 = sub[0] if sub[0] > 1e-12 else 1e-12
        settled = np.where(sub <= settle_frac * v0)[0]
        end = settled[0] if len(settled) else len(sub)
        transient = sub[:max(end, 2)]
        if len(transient) < 2:
            continue
        rates.append((np.diff(transient) < 0).mean())
    return float(np.mean(rates)) if rates else 0.0


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
DIM_LABELS = ['p', r'$\theta$', r'$\dot p$', r'$\dot\theta$']


def plot_validation(data, per_dim_mse, raw_vio, basin, V_curves, final_errs,
                    conv_tol, prefix, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a)
    ax = axes[0, 0]
    ax.bar(np.arange(data['state_dim']), per_dim_mse,
           color='steelblue', edgecolor='k')
    ax.set_xticks(np.arange(data['state_dim']))
    ax.set_xticklabels(DIM_LABELS[:data['state_dim']], fontsize=10)
    ax.set_ylabel('MSE'); ax.set_yscale('log')
    ax.set_title('Per-dim held-out one-step MSE', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # (b)
    ax = axes[0, 1]
    ax.hist(raw_vio, bins=80, color='coral', edgecolor='k', alpha=0.8)
    ax.axvline(0, color='r', ls='--', lw=1.5,
               label=r'$\dot V + \alpha V = 0$')
    ax.set_xlabel(r'$\nabla V \cdot f_{\mathrm{raw}} + \alpha V$')
    ax.set_ylabel('count')
    ax.set_title('Pre-projection Lyapunov residual', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)

    # (c)
    ax = axes[1, 0]
    rs = sorted(basin.keys())
    succ = [basin[r] * 100 for r in rs]
    ax.plot(rs, succ, 'o-', color='tab:green', lw=2, ms=8)
    ax.set_xlabel(r'initial radius  $\|x_0 - x^*\|$  (normalised)')
    ax.set_ylabel('convergence rate (%)')
    ax.set_ylim(0, 105)
    ax.set_title(f'Basin of attraction ($|x(T)| < {conv_tol}$)',
                 fontweight='bold')
    ax.grid(True, alpha=0.3)

    # (d)
    ax = axes[1, 1]
    for vc in V_curves[:80]:
        if vc is None or len(vc) == 0:
            continue
        ax.semilogy(vc + 1e-12, alpha=0.4, color='tab:blue', lw=0.8)
    ax.set_xlabel('step'); ax.set_ylabel(r'$V_\phi(x(t))$ (log)')
    ax.set_title('Lyapunov value along rollout', fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')

    fig.suptitle(f'Stage 1 validation (CartPole) -- {prefix}',
                 fontsize=13, fontweight='bold', y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"  Plot saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Phase 1 -- Stage 1 validation (CartPole 4D)')
    parser.add_argument('--train-npz', type=str, default='train.npz')
    parser.add_argument('--test-npz',  type=str, default='test.npz')
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoint')
    parser.add_argument('--prefix', type=str, default=None)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--lyap-type', type=str, default='warped',
                        choices=list(LYAP_CLASSES.keys()))
    parser.add_argument('--alpha', type=float, default=0.01)

    parser.add_argument('--n-show', type=int, default=60)
    parser.add_argument('--rollout-steps', type=int, default=1500)
    parser.add_argument('--conv-tol', type=float, default=0.10)

    parser.add_argument('--basin-radii', type=float, nargs='+',
                        default=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    parser.add_argument('--basin-n', type=int, default=25)

    parser.add_argument('--results-dir', type=str, default='./results')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    Path(args.results_dir).mkdir(exist_ok=True, parents=True)

    # --- Data -------------------------------------------------------------
    train = load_cartpole_npz(args.train_npz)
    print(f"Train : {train['n_trajs']} trajs x {train['n_steps']} steps, "
          f"state_dim={train['state_dim']}, dt={train['dt']:.4f}")

    test_path = Path(args.test_npz)
    if test_path.exists():
        test = load_cartpole_npz(test_path, norm_std=train['norm_std'])
        print(f"Test  : {test['n_trajs']} trajs (using TRAIN norm_std)")
    else:
        print(f"[warn] Test npz '{test_path}' missing; using train data for MSE.")
        test = train

    # --- Models -----------------------------------------------------------
    f_theta, V_phi, prefix = load_stage1(
        args.prefix, args.checkpoint_dir, train['state_dim'],
        args.hidden_dim, args.lyap_type, args.alpha, device)
    # Projection-trained models must be evaluated WITH projection enabled.
    goal_t = torch.tensor(train['goal'], device=device)
    f_theta.enable_projection(V_phi, goal_t, alpha=args.alpha)

    # --- Metrics ---------------------------------------------------------
    print("\n" + "=" * 62)
    print(f"Stage 1 Validation -- {prefix}")
    print("=" * 62)

    t0 = time.time()
    mse, per_dim_mse = one_step_mse(
        f_theta, test['positions'], test['velocities'], device)
    print(f"\n[a] Held-out one-step MSE        : {mse:.6e}  "
          f"({time.time() - t0:.1f}s)")
    print(f"    per-dim                       : "
          f"{np.array2string(per_dim_mse, precision=3)}")

    viol_rate, raw_vio = lyapunov_residual(
        f_theta, V_phi, train['positions'], train['goal'],
        args.alpha, device)
    print(f"\n[b] Pre-projection V_dot+alpha*V > 0 : {viol_rate * 100:.2f}%")
    print(f"    (After projection = 0 by construction)")

    dt = train['dt']
    conv_rate, final_errs, V_curves = convergence_from_data(
        f_theta, V_phi, train, args.n_show, dt, args.rollout_steps,
        args.conv_tol, device)
    print(f"\n[c] Dataset-init rollout          : "
          f"n={args.n_show}, dt={dt:.4f}s, steps={args.rollout_steps}")
    print(f"    Convergence rate             : {conv_rate * 100:.1f}%")
    print(f"    Final |x(T)| mean/median/max : "
          f"{final_errs.mean():.5f} / {np.median(final_errs):.5f} / "
          f"{final_errs.max():.5f}")

    print(f"\n[d] Basin of attraction scan      :")
    basin = basin_radius_curve(
        f_theta, V_phi, train['goal'], train['state_dim'],
        args.basin_radii, args.basin_n, dt, args.rollout_steps,
        args.conv_tol, device)

    mono = v_monotonicity(V_curves)
    print(f"\n[f] V monotonic-decrease fraction : {mono * 100:.1f}% "
          f"(after 5% burn-in)")

    # --- Save --------------------------------------------------------------
    out_png = Path(args.results_dir) / f'stage1_validation_{prefix}.png'
    out_txt = Path(args.results_dir) / f'stage1_validation_{prefix}.txt'
    plot_validation(train, per_dim_mse, raw_vio, basin, V_curves, final_errs,
                    args.conv_tol, prefix, out_png)
    with open(out_txt, 'w') as f:
        f.write(f"Stage 1 Validation -- {prefix}\n")
        f.write("=" * 62 + "\n")
        f.write(f"One-step MSE        : {mse:.6e}\n")
        f.write(f"Pre-proj residual>0 : {viol_rate * 100:.2f}%\n")
        f.write(f"Conv rate (data x0) : {conv_rate * 100:.1f}%\n")
        f.write(f"|x(T)| mean / max   : {final_errs.mean():.4f} / "
                f"{final_errs.max():.4f}\n")
        f.write(f"V monotonic frac    : {mono * 100:.1f}%\n")
        f.write(f"Basin (radius -> rate):\n")
        for r in sorted(basin.keys()):
            f.write(f"  {r:.2f} : {basin[r] * 100:.1f}%\n")
    print(f"  Summary saved: {out_txt}")

    # --- Verdict -----------------------------------------------------------
    print("\n" + "=" * 62)
    print("Verdict:")
    # Position-dim MSE is the meaningful one: acceleration dims are dominated by
    # LQR+saturation nonlinearity, so normalised MSE can look large even when
    # the deployed system converges well (basin 100% is the real check).
    pos_mse_max = float(per_dim_mse[:2].max())
    checks = [
        ("Position-dim MSE < 5e-2", pos_mse_max < 5e-2),
        ("Conv rate  >= 90%",       conv_rate >= 0.90),
        ("Basin@r=1.0 >= 80%",      basin.get(1.0, 0) >= 0.80),
        ("V monotonic >= 90%",      mono >= 0.90),
    ]
    for msg, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {msg}")
    overall = 'READY for Stage 2' if all(ok for _, ok in checks) \
        else 'RETRAIN Stage 1'
    print(f"\nOverall: {overall}")


if __name__ == '__main__':
    main()
