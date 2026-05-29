"""Stage-1 training: SE(3) Neural ODE + ICNN Lyapunov on Franka demos.

This is a wrapper. The actual training loop is stubbed — port from
../lasa/train.py and adapt:
  - State input: g in SE(3) (use log map for ICNN input).
  - Integration: replace x + v*dt with g @ exp(hat(xi) * dt).
  - Imitation loss: L_imit = E[ ||xi_pred - xi_demo||^2 ].
  - Lyapunov projection: as in lasa/, but on body twist.

Usage:
    python -m franka.train_stage1 \
        --demos demos/reach_*.npz \
        --out checkpoints/franka_stage1.pt \
        --hidden-dim 128 --n-epochs 20000 --alpha 0.01
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .data_loader import load_demos, consensus_goal, stack_for_training
from .model import SE3NeuralODE, ICNNLyapunov


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--demos', required=True,
                    help='glob pattern, e.g. "demos/reach_*.npz"')
    ap.add_argument('--out', required=True, help='output checkpoint path')
    ap.add_argument('--hidden-dim', type=int, default=128)
    ap.add_argument('--n-epochs', type=int, default=20000)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--alpha', type=float, default=0.01,
                    help='Lyapunov decay rate enforced by projection')
    ap.add_argument('--lambda-proj', type=float, default=0.5)
    ap.add_argument('--device', default='cpu')
    return ap.parse_args()


def train(args):
    demos = load_demos(args.demos)
    print(f"Loaded {len(demos)} demos, total samples: "
          f"{sum(d.T for d in demos)}")
    g_star = consensus_goal(demos)
    g_all, xi_all = stack_for_training(demos)

    g_star_t = torch.from_numpy(g_star).float().to(args.device)
    g_t = torch.from_numpy(g_all).float().to(args.device)
    xi_t = torch.from_numpy(xi_all).float().to(args.device)

    # ---- Build models (will raise NotImplementedError until model.py is filled in) ----
    f_theta = SE3NeuralODE(hidden_dim=args.hidden_dim).to(args.device)
    V_phi = ICNNLyapunov(hidden_dims=(args.hidden_dim, args.hidden_dim)).to(args.device)
    f_theta.enable_projection(V_phi, g_star_t, alpha=args.alpha)

    opt = torch.optim.Adam(
        list(f_theta.parameters()) + list(V_phi.parameters()),
        lr=args.lr,
    )

    # =====================================================================
    # TRAINING LOOP — STUB
    # =====================================================================
    # Port from lasa/train.py. Sketch:
    #
    # for epoch in range(args.n_epochs):
    #     idx = torch.randperm(g_t.shape[0])[:BATCH]
    #     g_b, xi_b = g_t[idx], xi_t[idx]
    #     xi_pred = f_theta(None, g_b)
    #     L_imit = ((xi_pred - xi_b)**2).sum(-1).mean()
    #     # Optional Lyapunov regularizer if not using projection-only mode
    #     V = V_phi(g_b, g_star_t.unsqueeze(0).expand_as_b(g_b))
    #     L_lyap = lyap_violation_penalty(...)
    #     loss = L_imit + args.lambda_proj * L_lyap
    #     opt.zero_grad(); loss.backward(); opt.step()
    #
    # Save best-val checkpoint by held-out demo.
    # =====================================================================

    raise NotImplementedError(
        "TODO: implement Stage-1 training loop. Port from lasa/train.py and "
        "adapt to SE(3) state + body-twist outputs. See se3_step in model.py "
        "for the integration step."
    )

    # ---- Save (when training is implemented) ----
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'arch': dict(hidden_dim=args.hidden_dim),
        'v_arch': dict(hidden_dims=(args.hidden_dim, args.hidden_dim)),
        'f': f_theta.state_dict(),
        'v': V_phi.state_dict(),
        'g_star': g_star,
        'alpha': args.alpha,
    }, args.out)
    print(f"Saved Stage-1 -> {args.out}")


def main():
    train(parse_args())


if __name__ == '__main__':
    main()
