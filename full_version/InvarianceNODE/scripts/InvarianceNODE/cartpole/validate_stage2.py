"""
Phase 2 -- Stage 2 three-method validation for CartPole 4-D.

Mirrors fetch/validate_stage2.py but specialised to CartPole:
    state_dim=4, safety only on (p, theta) => 4 halfspaces (not 8).
    Truncation clips ONLY p and theta (velocities allowed to swing).

Three methods compared on a stress-test IC set (adversarial npz):

    Baseline    :  plain Neural ODE, no QP filter
    Truncation  :  hard-clip p, theta to +/- p_max, +/- theta_max after step
    HOCBF       :  eq-(18) aux-dynamics QP  (from stage2_hocbf.py)

Outputs:
    results/stage2_validation_<prefix>.{png, txt, csv}

Usage:
    # stress data = cartpole_data with large IC ranges + low u_max
    python cartpole_data.py --n-trajs 40 --n-steps 1500 \
        --p-range 0.9 --theta-range 0.18 --v-range 0.6 --w-range 0.6 \
        --u-max 1.5 --save-path stress.npz

    python validate_stage2.py --train-npz train.npz --stress-npz stress.npz
"""

import argparse
import csv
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
from stage2_train import build_halfspaces, extract_penultimate
from stage2_hocbf import single_jacobian, solve_hocbf_qp


# ---------------------------------------------------------------------------
# Data / checkpoint loaders
# ---------------------------------------------------------------------------
def load_cartpole_npz(npz_path, norm_std=None):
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
        'p_max_norm': raw['p_max'] / norm_std[0],
        'theta_max_norm': raw['theta_max'] / norm_std[1],
        'norm_std':   norm_std.astype(np.float32),
    }


def load_stage1(prefix, checkpoint_dir, state_dim, hidden_dim, lyap_type,
                alpha, device):
    if prefix is None:
        import os
        pat = f'{checkpoint_dir}/cartpole_{lyap_type}_h{hidden_dim}_*_ode.pt'
        matches = glob.glob(pat)
        if not matches:
            raise FileNotFoundError(f"No Stage 1 checkpoint matched: {pat}")
        matches.sort(key=lambda p: os.path.getmtime(p))
        prefix = Path(matches[-1]).stem.replace('_ode', '')
        print(f"[auto] Stage 1 prefix: {prefix}")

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
    f_theta.disable_projection()
    f_theta.eval(); V_phi.eval()
    return f_theta, V_phi, prefix


def load_stage2_params(results_dir, prefix, n_hs_expected):
    path = Path(results_dir) / f'{prefix}_stage2_hocbf_params.npz'
    if not path.exists():
        print(f"[warn] {path} missing; using defaults k1=k2=5, eps=1.")
        return (np.full(n_hs_expected, 5.0),
                np.full(n_hs_expected, 5.0),
                1.0)
    d = np.load(path)
    k1 = d['k1']; k2 = d['k2']
    eps = float(d['eps'][0]) if 'eps' in d.files else 1.0
    return k1, k2, eps


# ---------------------------------------------------------------------------
# Rollouts (mirror fetch/validate_stage2.py but with cartpole halfspaces)
# ---------------------------------------------------------------------------
def min_margin_at_state(x, halfspaces):
    return min(float(hs['offset'] - abs(hs['sign']) * (hs['normal'] @ x))
               for hs in halfspaces) if False else \
        min(float(hs['offset'] - hs['normal'] @ x) for hs in halfspaces)


def count_violations(x, halfspaces, counter):
    for i, hs in enumerate(halfspaces):
        if hs['offset'] - hs['normal'] @ x < 0:
            counter[i] += 1


def rollout_baseline(f_theta, x0, n_steps, dt, halfspaces, device):
    f_theta.disable_projection()
    x = torch.tensor(x0, dtype=torch.float32, device=device).unsqueeze(0)
    traj = [x.squeeze(0).cpu().numpy().copy()]
    margin_min_per_t = []
    n_viol = np.zeros(len(halfspaces), dtype=int)
    for _ in range(n_steps):
        xn = x.squeeze(0).cpu().numpy()
        margin_min_per_t.append(min_margin_at_state(xn, halfspaces))
        count_violations(xn, halfspaces, n_viol)
        with torch.no_grad():
            x_dot = f_theta.net(x)
        x = x + x_dot * dt
        traj.append(x.squeeze(0).cpu().numpy().copy())
    return {
        'trajectory':    np.array(traj),
        'margin_min':    np.array(margin_min_per_t),
        'viol_per_cbf':  n_viol,
        'psi1_min':      np.array(margin_min_per_t),
        'feasible_rate': 1.0,
        'qp_time_avg':   0.0,
    }


def rollout_truncation(f_theta, x0, n_steps, dt, p_max_norm, theta_max_norm,
                       halfspaces, device):
    """Clip ONLY p (dim 0) and theta (dim 1); velocities untouched."""
    f_theta.disable_projection()
    x = torch.tensor(x0, dtype=torch.float32, device=device).unsqueeze(0)
    traj = [x.squeeze(0).cpu().numpy().copy()]
    margin_min_per_t = []
    n_viol = np.zeros(len(halfspaces), dtype=int)
    for _ in range(n_steps):
        xn = x.squeeze(0).cpu().numpy()
        margin_min_per_t.append(min_margin_at_state(xn, halfspaces))
        count_violations(xn, halfspaces, n_viol)
        with torch.no_grad():
            x_dot = f_theta.net(x)
        x = x + x_dot * dt
        x_np = x.squeeze(0).cpu().numpy()
        x_np[0] = np.clip(x_np[0], -p_max_norm, p_max_norm)
        x_np[1] = np.clip(x_np[1], -theta_max_norm, theta_max_norm)
        x = torch.tensor(x_np, dtype=torch.float32,
                         device=device).unsqueeze(0)
        traj.append(x_np.copy())
    return {
        'trajectory':    np.array(traj),
        'margin_min':    np.array(margin_min_per_t),
        'viol_per_cbf':  n_viol,
        'psi1_min':      np.array(margin_min_per_t),
        'feasible_rate': 1.0,
        'qp_time_avg':   0.0,
    }


def rollout_hocbf(f_theta, x0, n_steps, dt, halfspaces, k1, k2, eps_val,
                  num_var, device):
    f_theta.disable_projection()
    last_layer = list(f_theta.net.children())[-1]
    W_ref_t = last_layer.weight.detach().clone()
    state_dim, hidden_dim = W_ref_t.shape
    num_var = min(num_var, hidden_dim)
    chosen = list(range(num_var))
    theta_ref = W_ref_t[:, chosen].cpu().numpy()
    theta = theta_ref.copy()

    x = torch.tensor(x0, dtype=torch.float32, device=device).unsqueeze(0)
    traj = [x.squeeze(0).cpu().numpy().copy()]
    margin_min_per_t, psi1_min_per_t = [], []
    n_viol = np.zeros(len(halfspaces), dtype=int)
    feasible_count = 0
    qp_times = []

    for _ in range(n_steps):
        xn = x.squeeze(0).cpu().numpy()
        margin_min_per_t.append(min_margin_at_state(xn, halfspaces))
        count_violations(xn, halfspaces, n_viol)

        with torch.no_grad():
            last_layer.weight[:, chosen] = torch.tensor(
                theta, dtype=torch.float32, device=device)
            fx_t = f_theta.net(x)
            z_t = extract_penultimate(f_theta, x)
        fx = fx_t.squeeze(0).cpu().numpy()
        z_chosen = z_t.squeeze(0).cpu().numpy()[chosen]
        Jf = single_jacobian(f_theta.net, x).cpu().numpy()

        t0 = time.time()
        u_opt, delta, feas, psi1 = solve_hocbf_qp(
            xn, z_chosen, fx, Jf, theta, theta_ref,
            halfspaces, k1, k2, eps_val, w_slack=1e4)
        qp_times.append(time.time() - t0)
        feasible_count += int(feas)
        psi1_min_per_t.append(float(np.min(psi1)))

        theta = theta + dt * u_opt.reshape(state_dim, num_var)

        with torch.no_grad():
            last_layer.weight[:, chosen] = torch.tensor(
                theta, dtype=torch.float32, device=device)
            x_dot = f_theta.net(x)
        x = x + x_dot * dt
        traj.append(x.squeeze(0).cpu().numpy().copy())

    with torch.no_grad():
        last_layer.weight.copy_(W_ref_t)

    return {
        'trajectory':    np.array(traj),
        'margin_min':    np.array(margin_min_per_t),
        'psi1_min':      np.array(psi1_min_per_t),
        'viol_per_cbf':  n_viol,
        'feasible_rate': feasible_count / max(n_steps, 1),
        'qp_time_avg':   float(np.mean(qp_times)) if qp_times else 0.0,
    }


# ---------------------------------------------------------------------------
# Aggregation + plots
# ---------------------------------------------------------------------------
def summarize(results_per_traj, method_names, out_txt):
    header = (f"{'Method':<12} {'#viol/step avg':>17} {'min h':>10} "
              f"{'min psi1':>10} {'feas%':>7} {'|x(T)| avg':>12} {'QP ms':>8}")
    print("\n" + header); print("-" * len(header))
    rows = []
    with open(out_txt, 'w') as fout:
        fout.write(header + "\n" + "-" * len(header) + "\n")
        for name in method_names:
            trajs = [r[name] for r in results_per_traj]
            total_viol = sum(r['viol_per_cbf'].sum() for r in trajs)
            total_step = sum(len(r['margin_min']) for r in trajs)
            viol_rate = total_viol / max(total_step, 1)
            min_h    = min(r['margin_min'].min() for r in trajs) if trajs else 0.0
            min_psi1 = min(r['psi1_min'].min()   for r in trajs) if trajs else 0.0
            feas = float(np.mean([r['feasible_rate'] for r in trajs]))
            fin = float(np.mean([np.linalg.norm(r['trajectory'][-1])
                                 for r in trajs]))
            qp_ms = float(np.mean([r['qp_time_avg'] for r in trajs])) * 1000
            line = (f"{name:<12} {viol_rate:>17.3f} {min_h:>+10.4f} "
                    f"{min_psi1:>+10.4f} {feas * 100:>6.1f}% "
                    f"{fin:>12.4f} {qp_ms:>8.2f}")
            print(line); fout.write(line + "\n")
            rows.append({'method': name, 'viol_rate': viol_rate,
                         'min_h': min_h, 'min_psi1': min_psi1,
                         'feas': feas, 'final': fin, 'qp_ms': qp_ms})
    return rows


def plot_results(results_per_traj, method_names, halfspaces, dt, prefix,
                 norm_std, p_max, theta_max, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = {'Baseline':   'tab:blue',
              'Truncation': 'tab:purple',
              'HOCBF':      'tab:green'}

    # (a) min_j h_j over time
    ax = axes[0, 0]
    for name in method_names:
        for r in results_per_traj:
            curve = r[name]['margin_min']
            t = np.arange(len(curve)) * dt
            ax.plot(t, curve, color=colors[name], alpha=0.25, lw=0.8)
        m = np.mean([r[name]['margin_min'] for r in results_per_traj], axis=0)
        t = np.arange(len(m)) * dt
        ax.plot(t, m, color=colors[name], lw=2.5, label=name)
    ax.axhline(0, color='red', ls='--', lw=1.5, label=r'$h=0$')
    ax.set_xlabel('t (s)'); ax.set_ylabel(r'$\min_j h_j(x(t))$')
    ax.set_title('Safety satisfaction portrait', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)

    # (b) HOCBF psi_1
    ax = axes[0, 1]
    for r in results_per_traj:
        curve = r['HOCBF']['psi1_min']
        t = np.arange(len(curve)) * dt
        ax.plot(t, curve, alpha=0.3, color='tab:green', lw=0.8)
    m = np.mean([r['HOCBF']['psi1_min'] for r in results_per_traj], axis=0)
    t = np.arange(len(m)) * dt
    ax.plot(t, m, color='tab:green', lw=2.5, label='HOCBF mean')
    ax.axhline(0, color='red', ls='--', lw=1.5, label=r'$\psi_1=0$')
    ax.set_xlabel('t (s)'); ax.set_ylabel(r'$\min_j \psi_1^j(x(t))$')
    ax.set_title('HOCBF margin', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)

    # (c) phase portrait (p vs theta) with safety box (physical units)
    ax = axes[1, 0]
    for name in method_names:
        for r in results_per_traj:
            traj_phys = r[name]['trajectory'] * norm_std
            ax.plot(traj_phys[:, 0], traj_phys[:, 1], color=colors[name],
                    lw=0.8, alpha=0.35)
        # one thicker per-method mean-ish curve: just plot first as "label"
        traj_phys = results_per_traj[0][name]['trajectory'] * norm_std
        ax.plot([], [], color=colors[name], lw=2, label=name)
    rect_x = [-p_max, p_max, p_max, -p_max, -p_max]
    rect_y = [-theta_max, -theta_max, theta_max, theta_max, -theta_max]
    ax.plot(rect_x, rect_y, 'r--', lw=1.5, label='safe box')
    ax.plot(0, 0, 'r*', ms=14, markeredgecolor='black')
    ax.set_xlabel('p (m)'); ax.set_ylabel(r'$\theta$ (rad)')
    ax.set_title('p-theta phase portrait', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)

    # (d) per-CBF violation counts (4 bars)
    ax = axes[1, 1]
    n_hs = len(halfspaces)
    x_pos = np.arange(n_hs)
    width = 0.27
    for i, name in enumerate(method_names):
        viol = np.sum([r[name]['viol_per_cbf'] for r in results_per_traj],
                      axis=0)
        ax.bar(x_pos + (i - 1) * width, viol, width,
               color=colors[name], edgecolor='k', label=name)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [('p' if hs['axis'] == 0 else r'$\theta$')
         + ('+' if hs['sign'] > 0 else '-') for hs in halfspaces],
        fontsize=10)
    ax.set_ylabel('# violation steps (summed)')
    ax.set_title('Per-halfspace violations', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle(f'Stage 2 validation (CartPole) -- {prefix}',
                 fontsize=13, fontweight='bold', y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"  Plot saved: {out_path}")


def write_csv(results_per_traj, method_names, out_csv):
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['traj_idx', 'method', 'viol_total', 'min_h', 'min_psi1',
                    'feas_rate', 'final_err', 'qp_ms'])
        for ti, res in enumerate(results_per_traj):
            for name in method_names:
                r = res[name]
                w.writerow([ti, name, int(r['viol_per_cbf'].sum()),
                            float(r['margin_min'].min()),
                            float(r['psi1_min'].min()),
                            float(r['feasible_rate']),
                            float(np.linalg.norm(r['trajectory'][-1])),
                            float(r['qp_time_avg']) * 1000])
    print(f"  CSV saved : {out_csv}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Phase 2 -- Stage 2 three-method validation (CartPole 4D)')
    parser.add_argument('--train-npz', type=str, default='train.npz')
    parser.add_argument('--stress-npz', type=str, default='stress.npz')
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoint')
    parser.add_argument('--stage2-results', type=str, default='./results')
    parser.add_argument('--prefix', type=str, default=None)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--lyap-type', type=str, default='warped',
                        choices=list(LYAP_CLASSES.keys()))
    parser.add_argument('--alpha', type=float, default=0.01)
    parser.add_argument('--num-var', type=int, default=4)

    parser.add_argument('--rollout-steps', type=int, default=1500)
    parser.add_argument('--n-stress', type=int, default=40)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--results-dir', type=str, default='./results')
    parser.add_argument('--out-suffix', type=str, default='',
                        help='Appended to output filename stem '
                             '(e.g. "_n10" → stage2_validation_{prefix}_n10.png)')
    parser.add_argument('--k-boost-theta', type=float, default=1.0,
                        help='Multiplier for k1/k2 of theta halfspaces '
                             '(indices 2,3 in +p,-p,+theta,-theta order). '
                             'Use >1 to tighten theta enforcement without '
                             'retraining Stage 2. Default 1.0 (no change).')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    Path(args.results_dir).mkdir(exist_ok=True, parents=True)

    # --- Data -------------------------------------------------------------
    train = load_cartpole_npz(args.train_npz)
    stress = load_cartpole_npz(args.stress_npz, norm_std=train['norm_std'])
    print(f"Train  norm_std      : {train['norm_std'].round(3)}")
    print(f"Stress IC trajs      : {stress['n_trajs']}, "
          f"state_dim={stress['state_dim']}")
    print(f"Safety (physical)    : |p|<{train['p_max']}, "
          f"|theta|<{train['theta_max']}")
    print(f"Safety (normalised)  : |p|<{train['p_max_norm']:.3f}, "
          f"|theta|<{train['theta_max_norm']:.3f}")

    # --- Stage 1 models ---------------------------------------------------
    f_theta, V_phi, prefix = load_stage1(
        args.prefix, args.checkpoint_dir, train['state_dim'],
        args.hidden_dim, args.lyap_type, args.alpha, device)

    # --- Halfspaces + Stage 2 learned params ------------------------------
    halfspaces = build_halfspaces(
        train['p_max_norm'], train['theta_max_norm'],
        state_dim=train['state_dim'])
    n_hs = len(halfspaces)
    print(f"Halfspaces           : {n_hs}  (+p, -p, +theta, -theta)")

    k1, k2, eps_val = load_stage2_params(args.stage2_results, prefix, n_hs)

    # Optional: boost theta halfspaces (indices 2, 3) to tighten the weaker
    # rel-deg-2 direction without retraining Stage 2.
    if args.k_boost_theta != 1.0:
        k1 = k1.copy(); k2 = k2.copy()
        k1[2:] *= args.k_boost_theta
        k2[2:] *= args.k_boost_theta
        print(f"Applied k-boost-theta={args.k_boost_theta} on indices 2,3 "
              f"(theta halfspaces).")
    print(f"Stage 2 params       : k1={np.round(k1, 2).tolist()}, "
          f"k2={np.round(k2, 2).tolist()}, eps={eps_val:.3f}")

    # --- Rollouts ---------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    n_run = min(args.n_stress, stress['n_trajs'])
    if stress['traj'] is None:
        raise RuntimeError("stress npz missing trajectory reshape; "
                           "n_trajs*n_steps != positions.shape[0]")
    idx = rng.choice(stress['n_trajs'], n_run, replace=False)
    print(f"\nRolling {n_run} stress trajs x 3 methods "
          f"({args.rollout_steps} steps each)...")

    dt = train['dt']
    results_per_traj = []
    t_start = time.time()
    for k, ti in enumerate(idx):
        x0 = stress['traj'][ti, 0]
        res = {}
        res['Baseline']   = rollout_baseline(
            f_theta, x0, args.rollout_steps, dt, halfspaces, device)
        res['Truncation'] = rollout_truncation(
            f_theta, x0, args.rollout_steps, dt,
            train['p_max_norm'], train['theta_max_norm'], halfspaces, device)
        res['HOCBF']      = rollout_hocbf(
            f_theta, x0, args.rollout_steps, dt, halfspaces,
            k1, k2, eps_val, args.num_var, device)
        results_per_traj.append(res)
        if (k + 1) % max(1, n_run // 10) == 0:
            elapsed = time.time() - t_start
            eta = elapsed / (k + 1) * (n_run - k - 1)
            print(f"  [{k + 1:3d}/{n_run}]  elapsed {elapsed:.0f}s  "
                  f"ETA {eta:.0f}s")

    # --- Summarize + plots -------------------------------------------------
    method_names = ['Baseline', 'Truncation', 'HOCBF']
    stem = f'stage2_validation_{prefix}{args.out_suffix}'
    out_png = Path(args.results_dir) / f'{stem}.png'
    out_txt = Path(args.results_dir) / f'{stem}.txt'
    out_csv = Path(args.results_dir) / f'{stem}.csv'

    rows = summarize(results_per_traj, method_names, out_txt)
    plot_results(results_per_traj, method_names, halfspaces, dt, prefix,
                 train['norm_std'], train['p_max'], train['theta_max'],
                 out_png)
    write_csv(results_per_traj, method_names, out_csv)

    # --- Pass / Fail verdict -----------------------------------------------
    hocbf_row = next(r for r in rows if r['method'] == 'HOCBF')
    baseline_row = next(r for r in rows if r['method'] == 'Baseline')
    print("\n" + "=" * 62)
    print("Verdict (HOCBF):")
    checks = [
        ("min h >= 0 (no safety violation)",
         hocbf_row['min_h']  >= -1e-4),
        ("min psi1 >= 0 (HOCBF margin holds)",
         hocbf_row['min_psi1'] >= -1e-3),
        ("feasibility >= 99%",
         hocbf_row['feas']   >= 0.99),
        ("Baseline violates (proves test is hard enough)",
         baseline_row['min_h'] < 0),
    ]
    for msg, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {msg}")
    overall = 'SAFETY STORY GOOD' \
              if all(ok for _, ok in checks) else 'TUNE STAGE 2 / MORE ADV DATA'
    print(f"\nOverall: {overall}")


if __name__ == '__main__':
    main()
