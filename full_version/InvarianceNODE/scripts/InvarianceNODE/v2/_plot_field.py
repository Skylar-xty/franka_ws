"""Plot the projected vector field from a saved v2 checkpoint.

Standalone — does not require training to have reached the end-of-run plot
step. Reuses train_inline.plot_safety_field_inline.

Usage:
  cd lasa/v2 && conda run -n invode python _plot_field.py \
      --ckpt-prefix Angle_warped_h128_proj_a0.01_e10000_lr0.001_lp0.5_cbf1.0_no1_lph0.1_hcap1.0_mask_wu2000_inline \
      --shape Angle --obs-fracs 0.5 --obs-radius 0.06 --h-cap 1.0
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

from model import WarpedICNN
from data_loader.data import load_lasa, load_lasa_raw
from stage2_train import place_obstacles, get_normalization_params
from model_safe import SafeNeuralODE
from train_inline import plot_safety_field_inline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shape', default='Angle')
    ap.add_argument('--ckpt-prefix', required=True)
    ap.add_argument('--ckpt-dir', default='./checkpoint')
    ap.add_argument('--out-dir', default='./results')
    ap.add_argument('--obs-fracs', type=float, nargs='+', default=[0.5])
    ap.add_argument('--obs-radius', type=float, default=0.06)
    ap.add_argument('--alpha', type=float, default=0.01)
    ap.add_argument('--alpha-cbf', type=float, default=1.0)
    ap.add_argument('--cbf-n-iter', type=int, default=2)
    ap.add_argument('--h-cap', type=float, default=float('inf'))
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    _, _, goal = load_lasa(args.shape, None, use_torch=True)
    goal = goal.to(device)
    obstacles = place_obstacles(args.shape, None, fracs=tuple(args.obs_fracs),
                                radius_frac=args.obs_radius)
    demos_raw, _, _, _ = load_lasa_raw(args.shape, None)
    mean, std = get_normalization_params(args.shape, None)

    f = SafeNeuralODE(hidden_dim=128).to(device)
    V = WarpedICNN(input_dim=2, hidden_dims=[128, 128]).to(device)
    f.enable_projection(V, goal, alpha=args.alpha)
    f.load_state_dict(
        torch.load(f'{args.ckpt_dir}/{args.ckpt_prefix}_ode.pt',
                   map_location=device), strict=False)
    V.load_state_dict(
        torch.load(f'{args.ckpt_dir}/{args.ckpt_prefix}_lyapunov.pt',
                   map_location=device))
    f.eval(); V.eval()

    plot_safety_field_inline(
        f, V, goal.cpu().numpy(), obstacles, mean, std, demos_raw,
        args.shape, args.out_dir, args.ckpt_prefix,
        alpha_cbf=args.alpha_cbf, alpha=args.alpha,
        cbf_n_iter=args.cbf_n_iter, h_cap=args.h_cap)


if __name__ == '__main__':
    main()
