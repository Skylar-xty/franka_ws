"""
Learn a stable SE(3) vector field from CLFD demonstration trajectories.

Dataset: InvarianceNODE/se3-dataset/Dataset/clfd_data/*.npy
  Each file is (N=9 demos, T=1000, 7) with rows [x, y, z, qw, qx, qy, qz].
  Positions are in centimetres -> we rescale to metres (pos_scale=0.01).
  All demos share the same goal pose, so a single global attractor is learned.

This is a *minimal* training entry point: it loads one CLFD task, fits the
LieFlows SE(3) model (diffeomorphic flow + stable latent dynamics), saves the
checkpoint, and renders a quick rollout-vs-demo sanity plot. For obstacle/CBF
experiments and the full evaluation suite, use `test_external_datasets.py`.

Usage (from the LieFlows repo root):
  python scripts/se3_svf/learn_clfd_dynamics.py --task pouring
  python scripts/se3_svf/learn_clfd_dynamics.py --task openbox --epochs 12000 --model neural_splines
  python scripts/se3_svf/learn_clfd_dynamics.py --data /abs/path/to/foo.npy --save runs_clfd/foo
"""

import os
# Must be set BEFORE numpy/torch import their OpenMP runtimes. On this machine
# the robo env links both libomp.dll (torch) and libiomp5md.dll (numpy/MKL),
# which otherwise aborts with "OMP: Error #15: ... already initialized".
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import sys
import time

# Make `liesvf` and the sibling helper module importable without `pip install -e .`
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
for _p in (_REPO_ROOT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import numpy as np
import torch
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')          # save figures, no GUI needed
import matplotlib.pyplot as plt
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    class SummaryWriter:           # no-op fallback if tensorboard isn't installed
        def __init__(self, *a, **k): pass
        def __getattr__(self, name):
            return lambda *a, **k: None

# Reuse the data-loading / rollout helpers already written for arbitrary
# external SE(3) datasets — but build/train locally so we can expose the
# optimization knobs (flow capacity, lr, grad-clip, downsampling).
from test_external_datasets import GenericSE3Dataset, rollout, x_hat_to_H
from liesvf import loading_models, riemannian_manifolds, dynamic_systems
from liesvf.network_models.tangent_inn import SE3_models
from liesvf.trainers import goto_train, fix_center, regression_trainer
from liesvf.dataset.generic_dataset import VDataset
from liesvf.utils import to_torch
from liesvf.riemannian_manifolds.liegroups.numpy import SO3


def build_model(goal_H, device, model_kind='dynamic_flows', flow_steps=5):
    """Assemble the ManifoldSVF (diffeomorphism + stable latent dynamics).

    flow_steps controls the neural-ODE Euler integration depth of the
    SE3DynamicFlows bijection: more steps -> a more expressive diffeomorphism,
    able to bend the straight latent contraction into curvier demo paths.
    """
    manifold = riemannian_manifolds.SE3Map()
    dynamics = dynamic_systems.ScaledLinearDynamics(dim=6)
    if model_kind == 'neural_splines':
        bijection = SE3_models.SE3NeuralFlows()
    else:
        bijection = SE3_models.SE3DynamicFlows(steps=flow_steps)
    H_o = to_torch(goal_H, device)
    wrapper = loading_models.MainManifoldModel(
        device=device, bijective_map=bijection, dynamics=dynamics,
        manifold=manifold, H_origin=H_o)
    return wrapper.get_msvf()


def train(msvf, data, epochs, lr, batch_size, device, save_dir,
          weight_decay=1e-5, clip_grad=1.0, vel_weight=0.0):
    """Fit the velocity field. clip_grad relaxes the trainer's aggressive
    default (0.1), which otherwise throttles progress at lr=1e-4.

    vel_weight>0 up-weights high-speed samples in the velocity loss
    (per-sample weight = 1 + vel_weight*||target_v||) so the rare fast frames
    (e.g. the pouring burst) are not averaged away into a flat, over-smooth
    speed profile. 0 = plain SmoothL1 (original behaviour)."""
    os.makedirs(save_dir, exist_ok=True)
    optim_ = optim.Adamax(msvf.parameters(), lr=lr, weight_decay=weight_decay)

    def loss_fn(model, x, y):
        if vel_weight > 0.0:
            dx_pred = model(x)
            per = torch.nn.functional.smooth_l1_loss(
                dx_pred, y, reduction='none').mean(dim=-1)        # (B,)
            w = 1.0 + vel_weight * y.norm(dim=-1)                 # (B,)
            traj_loss = (w * per).sum() / w.sum()
        else:
            traj_loss = goto_train(model, x, y)
        return traj_loss + fix_center(msvf, dim=6, device=device)

    logger = SummaryWriter(log_dir=os.path.join(save_dir, 'tb'))
    ckpt_path = os.path.join(save_dir, 'model.pth')
    msvf, loss = regression_trainer(
        model=msvf, loss_fn=loss_fn, optimizer=optim_, dataset=data.dataset,
        n_epochs=epochs, batch_size=batch_size, device=device,
        clip_gradient=True, clip_value_grad=clip_grad,
        vis_fn=None, vis_freq=10**9, logger=logger, model_save_file=ckpt_path)
    logger.close()
    print(f'[train] final loss={float(loss):.6f}  ckpt -> {ckpt_path}')
    return ckpt_path


def downsample_dataset(data, stride):
    """Subsample every `stride`-th point of each tangent trajectory and rebuild
    the velocity dataset. Reduces the relative Savitzky-Golay smoothing window
    (which is 167/1000 ≈ 17% of a full CLFD demo and over-flattens the target
    velocity field) and speeds up training a lot."""
    if stride <= 1:
        return data
    data.main_trajs = [trj[::stride] for trj in data.main_trajs]
    data.dt = data.dt * stride          # keep velocities ~unchanged (dx/dt)
    data.dataset = VDataset(trajs=data.main_trajs, dt=data.dt)
    print(f'[data] downsampled by stride={stride}: '
          f'T={[t.shape[0] for t in data.main_trajs[:5]]}..., dt={data.dt:.4f}')
    return data


# Default location of the CLFD .npy files, relative to the LieFlows repo root.
_CLFD_DIR = os.path.normpath(
    os.path.join(_REPO_ROOT, '..', 'se3-dataset', 'Dataset', 'clfd_data'))
_CLFD_TASKS = ['bottle2shelf', 'pouring', 'openbox', 'platestandingtolying']


def resolve_data_path(args):
    """Return the .npy path from either --data or --task."""
    if args.data:
        return args.data
    if args.task:
        path = os.path.join(_CLFD_DIR, args.task + '.npy')
        if not os.path.isfile(path):
            raise SystemExit(f'CLFD file not found: {path}\n'
                             f'Pass --data with an explicit path instead.')
        return path
    raise SystemExit('Specify either --task {' + ','.join(_CLFD_TASKS) + '} or --data <path>')


_DIM_NAMES = ['v_x', 'v_y', 'v_z', 'w_x', 'w_y', 'w_z']  # SE(3) log = [translation | rotation]


def sanity_plot(msvf, data, device, save_dir, integration='way1'):
    """Roll out the learned field from every demo's start and compare to the demo.

    Layout: a 3D end-effector plot (left) + a 2x3 grid of every SE(3) tangent
    coordinate vs time (gray=demo, blue=rollout). Per-dim time series is the
    honest way to judge imitation: a single x_hat[0]-vs-x_hat[1] scatter is
    misleading because some DOFs (e.g. v_y here) have ~60x smaller amplitude
    than the dominant motion and look like "no fit" when they are just noise.
    Also prints chart_rmse normalized per dimension by that dim's demo range."""
    fig = plt.figure(figsize=(16, 7))
    ax3d = fig.add_axes([0.03, 0.12, 0.28, 0.76], projection='3d')

    # Right side: 2 rows x 3 cols of per-dim time-series axes, built manually so
    # the 3D plot can keep its own width on the left.
    axts = []
    for k in range(6):
        r, c = divmod(k, 3)
        axts.append(fig.add_axes([0.40 + c * 0.20, 0.56 - r * 0.44, 0.16, 0.34]))

    rows = []
    per_dim_sq = np.zeros(6); per_dim_n = 0
    demo_ranges = None
    for i, demo_x in enumerate(data.main_trajs):
        T = demo_x.shape[0]
        roll_x, H_roll = rollout(msvf, demo_x[0], T - 1, data.dt,
                                 data.goal_H, integration, 1.15, device)
        H_demo = np.array([x_hat_to_H(demo_x[t], data.goal_H) for t in range(T)])

        L = min(T, roll_x.shape[0])
        diff = demo_x[:L] - roll_x[:L]
        chart_rmse = float(np.sqrt((diff ** 2).mean()))
        per_dim_sq += (diff ** 2).sum(0); per_dim_n += L
        if demo_ranges is None:
            demo_ranges = np.zeros(6)
        demo_ranges = np.maximum(demo_ranges, demo_x.max(0) - demo_x.min(0))
        final_t = float(np.linalg.norm(H_roll[-1, :3, 3] - data.goal_H[:3, 3]))
        R_err = H_roll[-1, :3, :3].T @ data.goal_H[:3, :3]
        final_R = float(np.linalg.norm(SO3.from_matrix(R_err, normalize=True).log()))
        rows.append((i, chart_rmse, final_t, final_R))

        ax3d.plot(H_demo[:, 0, 3], H_demo[:, 1, 3], H_demo[:, 2, 3],
                  color='gray', lw=1.0, alpha=0.5, label='demo' if i == 0 else None)
        ax3d.plot(H_roll[:, 0, 3], H_roll[:, 1, 3], H_roll[:, 2, 3],
                  color='C0', lw=1.3, alpha=0.9, label='rollout' if i == 0 else None)
        for k in range(6):
            axts[k].plot(demo_x[:, k], color='gray', alpha=0.5, lw=1.0)
            axts[k].plot(roll_x[:, k], color='C0', alpha=0.85, lw=1.2)

    ax3d.scatter(*data.goal_H[:3, 3], c='red', s=70, marker='*', label='goal')
    ax3d.set_title('EE position\n(gray=demo, blue=rollout)', fontsize=10)
    ax3d.legend(loc='best', fontsize=8)
    for k in range(6):
        rng = demo_ranges[k]
        axts[k].set_title(f'{_DIM_NAMES[k]}  (range={rng:.3f})', fontsize=9)
        axts[k].tick_params(labelsize=7)
    fig.suptitle('SE(3) tangent coordinates vs timestep  (gray=demo, blue=learned rollout)',
                 fontsize=11)
    fig_path = os.path.join(save_dir, 'learn_sanity.png')
    plt.savefig(fig_path, dpi=130); plt.close(fig)

    # Per-dimension normalized RMSE: error relative to each DOF's own amplitude.
    per_dim_rmse = np.sqrt(per_dim_sq / max(per_dim_n, 1))
    norm_rmse = per_dim_rmse / np.maximum(demo_ranges, 1e-9)

    print('\n[sanity] per-demo rollout vs goal:')
    print('  demo   chart_rmse   final_t_err(m)   final_R_err(rad)')
    for i, cr, ft, fr in rows:
        print(f'  {i:<4}   {cr:>9.4f}   {ft:>13.4f}   {fr:>14.4f}')
    cr = np.array([r[1] for r in rows]); ft = np.array([r[2] for r in rows])
    fr = np.array([r[3] for r in rows])
    print(f'  mean   {cr.mean():>9.4f}   {ft.mean():>13.4f}   {fr.mean():>14.4f}')
    print('\n[sanity] per-dimension imitation error (rollout vs demo):')
    print('  dim     range     rmse    rmse/range')
    for k in range(6):
        print(f'  {_DIM_NAMES[k]:<5} {demo_ranges[k]:>8.4f} {per_dim_rmse[k]:>8.4f} '
              f'{norm_rmse[k]:>10.1%}')
    print(f'[sanity] figure -> {fig_path}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument('--task', choices=_CLFD_TASKS,
                     help='which CLFD demonstration set to learn')
    src.add_argument('--data', default=None, help='explicit .npy path (overrides --task)')

    p.add_argument('--model', default='dynamic_flows',
                   choices=['dynamic_flows', 'neural_splines'],
                   help='bijection backbone (default: dynamic_flows = neural ODE flow)')
    p.add_argument('--flow-steps', type=int, default=10,
                   help='neural-ODE Euler steps in the diffeomorphism; higher = '
                        'more expressive / curvier paths (default 10, repo default 5)')
    p.add_argument('--epochs', type=int, default=8000)
    p.add_argument('--lr', type=float, default=5e-4,
                   help='Adamax lr (raised from repo default 1e-4 to escape the '
                        'aggressive grad-clip throttle)')
    p.add_argument('--clip-grad', type=float, default=1.0,
                   help='grad-norm clip (repo default 0.1 is very tight and stalls '
                        'training; 1.0 lets the field actually fit the demos)')
    p.add_argument('--vel-weight', type=float, default=0.0,
                   help='up-weight high-speed samples in the velocity loss: '
                        'weight = 1 + vel_weight*||target_v||. 0=off. Try 2-5 to '
                        'sharpen the pouring-burst speed profile.')
    p.add_argument('--downsample', type=int, default=5,
                   help='keep every Nth trajectory point before building velocity '
                        'targets (1=off). Cuts over-smoothing + speeds training.')
    p.add_argument('--batch-size', type=int, default=1000)
    p.add_argument('--dt', type=float, default=0.01)
    p.add_argument('--pos-scale', type=float, default=0.01,
                   help='multiply translations by this (CLFD ships in cm -> 0.01 gives m)')
    p.add_argument('--max-trjs', type=int, default=None,
                   help='use only the first N demos (default: all)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--save', default=None,
                   help='output dir (default: runs_clfd/<task>)')
    p.add_argument('--no-eval', action='store_true',
                   help='skip the post-training sanity rollout plot')
    p.add_argument('--eval-only', action='store_true',
                   help='skip training; load <save>/model.pth and only re-render '
                        'the sanity plot + per-dim error table')
    args = p.parse_args()

    data_path = resolve_data_path(args)
    stem = args.task or os.path.splitext(os.path.basename(data_path))[0]
    save_dir = args.save or os.path.join(_THIS_DIR, 'runs_clfd', stem)
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device(args.device)
    print(f'[run] task={stem}  data={data_path}')
    print(f'[run] save_dir={save_dir}  device={device}  (torch {torch.__version__})')

    # ----- Data -----
    t0 = time.time()
    data = GenericSE3Dataset(data_path, fmt='xyz_quat', dt=args.dt,
                             max_trjs=args.max_trjs, pos_scale=args.pos_scale)
    data = downsample_dataset(data, args.downsample)
    print(f'[data] goal_H translation (m) = {data.goal_H[:3, 3]}')
    print(f'[data] prep took {time.time() - t0:.1f}s')

    # ----- Model -----
    msvf = build_model(data.goal_H, device, model_kind=args.model,
                       flow_steps=args.flow_steps)
    print(f'[model] backbone = {args.model}  flow_steps = {args.flow_steps}')

    # ----- Train (or load for eval-only) -----
    if args.eval_only:
        ckpt = os.path.join(save_dir, 'model.pth')
        print(f'[eval-only] loading {ckpt}')
        blob = torch.load(ckpt, map_location=device)
        msvf.load_state_dict(blob['params'] if 'params' in blob else blob)
    else:
        t0 = time.time()
        ckpt = train(msvf, data, args.epochs, args.lr, args.batch_size, device,
                     save_dir, clip_grad=args.clip_grad, vel_weight=args.vel_weight)
        print(f'[train] done in {time.time() - t0:.1f}s  ->  {ckpt}')

    # ----- Sanity rollout -----
    if not args.no_eval:
        sanity_plot(msvf, data, device, save_dir)


if __name__ == '__main__':
    main()
