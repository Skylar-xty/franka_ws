"""Stage-2 training: supervised V_theta on rollout-min targets.

Pipeline (port from ../lasa/stage2_value.py):
  1. Load Stage-1 (frozen).
  2. Estimate empirical alpha, kappa from rollouts.
  3. Compute Lyapunov-shadow threshold c* = V_phi(x_critical).
  4. Sample initial poses g_0; for each:
       - in Region A: V_target = h(g_0)              [closed form]
       - in Region B: V_target = min_tau h(phi_tau(g_0))   [rollout]
  5. Train V_theta via MSE with best-val checkpointing.
  6. Save with metadata: alpha, kappa, c*, obstacle pose.

Usage:
    python -m franka.train_stage2 \
        --stage1 checkpoints/franka_stage1.pt \
        --obstacle-pose checkpoints/p_obs.npz \
        --obstacle-radius 0.04 \
        --out checkpoints/franka_v_theta.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .model import SE3NeuralODE, ICNNLyapunov
from .value_model import VTheta, safety_h, critical_point


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage1', required=True)
    ap.add_argument('--obstacle-pose', required=True,
                    help='.npz containing p_obs (3,)')
    ap.add_argument('--obstacle-radius', type=float, default=0.04)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-samples', type=int, default=10000)
    ap.add_argument('--n-epochs', type=int, default=200)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--alpha-empirical', type=float, default=None,
                    help='override (else estimate from rollouts)')
    ap.add_argument('--kappa', type=float, default=None,
                    help='override (else estimate from V_phi samples)')
    ap.add_argument('--eps-conv', type=float, default=0.02)
    ap.add_argument('--dt', type=float, default=0.005)
    ap.add_argument('--device', default='cpu')
    return ap.parse_args()


def estimate_alpha(f_theta, V_phi, g_star, demos, **kw):
    """Median slope of log V_phi along Stage-1 rollouts."""
    raise NotImplementedError(
        "TODO: port estimate_alpha_empirical from lasa/stage2_value.py."
    )


def estimate_kappa(V_phi, g_star, sample_box, n=4000, **kw):
    """Empirical sandwich constants -> kappa = sqrt(c2/c1)."""
    raise NotImplementedError(
        "TODO: port estimate_kappa from lasa/stage2_value.py."
    )


def generate_training_data(f_theta, V_phi, g_star, p_obs, r, c_star,
                            alpha, kappa, eps_conv, n_samples, dt,
                            sample_box, **kw):
    """Returns (G, V_target, in_A) tensors. STUB."""
    raise NotImplementedError(
        "TODO: port generate_training_data from lasa/stage2_value.py, "
        "rolling out f_theta on SE(3) (Lie integrator) for Region B targets."
    )


def train_supervised(V_theta, X_train, V_train, X_val, V_val, **kw):
    """Plain MSE + cosine LR + best-val checkpointing. STUB."""
    raise NotImplementedError(
        "TODO: port train_supervised from lasa/stage2_value.py."
    )


def train(args):
    # ---- Load Stage-1 ----
    ckpt1 = torch.load(args.stage1, map_location=args.device)
    f_theta = SE3NeuralODE(**ckpt1.get('arch', {})).to(args.device)
    V_phi = ICNNLyapunov(**ckpt1.get('v_arch', {})).to(args.device)
    f_theta.load_state_dict(ckpt1['f'])
    V_phi.load_state_dict(ckpt1['v'])
    g_star = torch.from_numpy(ckpt1['g_star']).float().to(args.device)
    f_theta.set_goal(g_star)
    for p in f_theta.parameters(): p.requires_grad = False
    for p in V_phi.parameters(): p.requires_grad = False
    f_theta.eval(); V_phi.eval()

    # ---- Obstacle ----
    p_obs = torch.from_numpy(np.load(args.obstacle_pose)['p_obs']).float()
    r = args.obstacle_radius

    # ---- Region threshold ----
    p_star = g_star[:3, 3]
    p_crit = critical_point(p_star, p_obs, r)
    # c_star = V_phi at the SE(3) point with translation p_crit and the
    # rotational part inherited from g_star (or some default). The choice
    # is part of the SE(3) extension — document it in the paper.
    raise NotImplementedError(
        "TODO: define how Region A/B threshold c* lifts from R^3 to SE(3). "
        "Recommended: pick g_crit with translation p_crit and rotation R = R*; "
        "then c* = V_phi(g_crit, g_star)."
    )

    # ---- alpha, kappa ----
    alpha = args.alpha_empirical or estimate_alpha(...)
    kappa = args.kappa or estimate_kappa(...)

    # ---- Data ----
    G, Vt, in_A = generate_training_data(...)
    perm = torch.randperm(G.shape[0])
    n_val = int(args.val_frac * G.shape[0])
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # ---- V_theta ----
    V_theta = VTheta().to(args.device)
    history = train_supervised(V_theta, G[tr_idx], Vt[tr_idx],
                                G[val_idx], Vt[val_idx],
                                n_epochs=args.n_epochs, batch=args.batch,
                                lr=args.lr)

    # ---- Save ----
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'arch': {},
        'v': V_theta.state_dict(),
        'p_obs': p_obs.cpu().numpy(),
        'obstacle_radius': r,
        'alpha_empirical': alpha,
        'kappa': kappa,
        'c_star': c_star,
        'history': history,
    }, args.out)
    print(f"Saved Stage-2 -> {args.out}")


def main():
    train(parse_args())


if __name__ == '__main__':
    main()
