import os
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from iflow import model
from iflow.dataset import lasa_dataset


def main_layer(dim):
    return model.CouplingLayer(dim)


def create_flow_seq(dim, depth):
    chain = []
    for _ in range(depth):
        chain.append(main_layer(dim))
        chain.append(model.RandomPermutation(dim))
        chain.append(model.LULinear(dim))
    chain.append(main_layer(dim))
    return model.SequentialFlow(chain)


def build_iflow(cfg, device):
    # Match the dynamics type recorded at training time (older checkpoints
    # without the field default to 'tanh').
    dynamics_type = cfg.get('dynamics', 'tanh')
    if dynamics_type == 'linear':
        dynamics = model.LinearStochasticDynamics(cfg['dim'], dt=cfg['dt'], T_to_stable=cfg['T_to_stable'])
    elif dynamics_type == 'tanh':
        dynamics = model.TanhStochasticDynamics(cfg['dim'], dt=cfg['dt'], T_to_stable=cfg['T_to_stable'])
    else:
        raise ValueError(f"Unknown dynamics type in checkpoint config: {dynamics_type!r}")
    flow = create_flow_seq(cfg['dim'], cfg['depth'])
    iflow = model.ContinuousDynamicFlow(dynamics=dynamics, model=flow, dim=cfg['dim']).to(device)
    return iflow


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default=None,
                        help='path to .pt checkpoint (defaults to examples/checkpoints/<filename>/final.pt)')
    parser.add_argument('--filename', type=str, default='Sshape')
    parser.add_argument('--T', type=int, default=1000, help='rollout length in steps')
    parser.add_argument('--out', type=str, default=None, help='output PNG path')
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    examples_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = args.ckpt or os.path.join(examples_dir, 'checkpoints', args.filename, 'final.pt')
    out_path = args.out or os.path.join(examples_dir, 'rollouts', args.filename, 'rollout.png')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print(f'Loading checkpoint: {ckpt_path}')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt['config']
    mean = ckpt['data_norm']['mean']
    std = ckpt['data_norm']['std']

    iflow = build_iflow(cfg, device)
    iflow.load_state_dict(ckpt['state_dict'])
    iflow.eval()

    data = lasa_dataset.LASA(filename=cfg['filename'], device=device)

    plt.figure(figsize=(10, 10))
    with torch.no_grad():
        for i, demo in enumerate(data.train_data):
            y0 = torch.from_numpy(demo[:1, :]).float().to(device)
            trj = iflow.generate_trj(y0, T=args.T).detach().cpu().numpy()
            trj_real = trj * std + mean
            demo_real = demo * std + mean
            plt.plot(demo_real[:, 0], demo_real[:, 1], 'b', alpha=0.4,
                     label='demo' if i == 0 else None)
            plt.plot(trj_real[:, 0], trj_real[:, 1], 'g',
                     label='rollout' if i == 0 else None)
            plt.scatter(trj_real[0, 0], trj_real[0, 1], c='g', s=30)
    plt.legend()
    plt.title(f'{cfg["filename"]} — epoch {ckpt["epoch"]}')
    plt.gca().set_aspect('equal', adjustable='datalim')
    plt.savefig(out_path)
    print(f'Saved {out_path}')
