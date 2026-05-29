"""
Main entry point for LASA Handwriting Dataset experiments

Stage 1: Train Neural ODE + ICNN Lyapunov function jointly
Stage 2: Use trained models with CBF+CLF inference
"""

import torch
import argparse
from pathlib import Path
from train import train_shape
from eval import eval_stage2


def main():
    parser = argparse.ArgumentParser(
        description='LASA Handwriting Dataset: Neural ODE + Lyapunov + CBF'
    )
    parser.add_argument('--shape', type=str, default='Angle',
                        help='LASA shape name (default: Angle)')
    parser.add_argument('--data-dir', type=str,
                        default='../../LASAHandwritingDataset/DataSet',
                        help='Path to LASA dataset')
    parser.add_argument('--stage', type=int, choices=[1, 2], default=1,
                        help='Training stage: 1 (Joint training), 2 (CBF+CLF inference)')
    parser.add_argument('--epochs', type=int, default=2000,
                        help='Number of training epochs (Stage 1)')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--lambda-lyap', type=float, default=0.1,
                        help='Lyapunov loss weight')
    parser.add_argument('--kappa', type=float, default=1.0,
                        help='Relaxation parameter in Lyapunov constraint')
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoint',
                        help='Directory to save/load model checkpoints')
    parser.add_argument('--results-dir', type=str, default='./results',
                        help='Directory to save results and visualizations')

    args = parser.parse_args()

    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    # Create output directories
    Path(args.checkpoint_dir).mkdir(exist_ok=True)
    Path(args.results_dir).mkdir(exist_ok=True)

    if args.stage == 1:
        print("=" * 70)
        print("STAGE 1: Joint Training (Neural ODE + ICNN Lyapunov)")
        print("=" * 70)

        train_shape(
            shape_name=args.shape,
            data_dir=args.data_dir,
            n_epochs=args.epochs,
            lr=args.lr,
            lambda_lyap=args.lambda_lyap,
            kappa=args.kappa,
            device=device,
            save_dir=args.checkpoint_dir
        )

        print("\n✓ Stage 1 complete")

    elif args.stage == 2:
        print("=" * 70)
        print("STAGE 2: CBF+CLF Inference")
        print("=" * 70)

        eval_stage2(
            shape_name=args.shape,
            data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
            results_dir=args.results_dir,
            device=device,
        )


if __name__ == '__main__':
    main()
