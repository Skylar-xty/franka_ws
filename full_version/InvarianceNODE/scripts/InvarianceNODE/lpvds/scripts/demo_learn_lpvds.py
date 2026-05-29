"""Demo: learn an LPV-DS from a CoRL-paper dataset.

Python port of ``ds-opt/demo_learn_lpvDS.m``. Loads a demonstration set, fits a
GMM, optimizes the stability-constrained LPV-DS, prints reproduction metrics and
saves figures.

Example
-------
    python scripts/demo_learn_lpvds.py --dataset 3 --ctr-type 2 --est-type 0
"""

from __future__ import annotations

import argparse
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SCRIPT_DIR, ".."))

import matplotlib

import lpvds
from lpvds import plotting


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Learn an LPV-DS from a demonstration set.")
    p.add_argument("--dataset", type=int, default=3,
                   help="Dataset index 1-11 (default 3 = 2D A-shape).")
    p.add_argument("--lasa", type=str, default=None,
                   help="LASA motion name (e.g. Sshape); overrides --dataset.")
    p.add_argument("--sub-sample", type=int, default=None,
                   help="Column subsampling step (default 1 for ds-opt sets, 5 for LASA).")
    p.add_argument("--ctr-type", type=int, default=2, choices=(0, 2),
                   help="Stability constraint: 0 = convex QLF, 2 = P-QLF.")
    p.add_argument("--est-type", type=int, default=0, choices=(0, 1),
                   help="GMM estimator: 0 = PC-GMM, 1 = GMM-EM + BIC.")
    p.add_argument("--sampler-iter", type=int, default=50,
                   help="PC-GMM Gibbs-sampler iterations (est-type 0).")
    p.add_argument("--max-k", type=int, default=10,
                   help="Maximum number of Gaussians (est-type 1).")
    p.add_argument("--nb-trajectories", type=int, default=4,
                   help="Trajectories to draw for 3D datasets.")
    p.add_argument("--seed", type=int, default=0, help="RNG seed.")
    p.add_argument("--ds-opt-dir", type=str,
                   default=os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "..", "ds-opt")),
                   help="Path to the ds-opt repo (holds datasets/).")
    p.add_argument("--lasa-dir", type=str,
                   default=os.path.normpath(os.path.join(
                       _SCRIPT_DIR, "..", "..", "lasa", "LASAHandwritingDataset")),
                   help="Path to the LASA Handwriting Dataset.")
    p.add_argument("--out-dir", type=str,
                   default=os.path.join(_SCRIPT_DIR, "..", "results"),
                   help="Directory for saved figures.")
    p.add_argument("--show", action="store_true", help="Display figures interactively.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out_dir, exist_ok=True)

    if args.lasa is not None:
        sub = args.sub_sample if args.sub_sample is not None else 5
        print(f"Loading LASA motion {args.lasa!r} from {args.lasa_dir} ...")
        processed = lpvds.load_lasa_dataset(
            args.lasa_dir, args.lasa,
            sub_sample=sub, nb_trajectories=args.nb_trajectories, seed=args.seed,
        )
        tag = f"lasa_{args.lasa}_ctr{args.ctr_type}_est{args.est_type}"
    else:
        sub = args.sub_sample if args.sub_sample is not None else 1
        print(f"Loading dataset {args.dataset} from {args.ds_opt_dir} ...")
        processed = lpvds.load_dataset(
            args.ds_opt_dir, args.dataset,
            sub_sample=sub, nb_trajectories=args.nb_trajectories, seed=args.seed,
        )
        tag = f"ds{args.dataset}_ctr{args.ctr_type}_est{args.est_type}"
    M = processed.M
    print(f"  Data {processed.Data.shape}, attractor {processed.att.ravel()}, dt {processed.dt:.5f}")

    print(f"Fitting LPV-DS (ctr_type={args.ctr_type}, est_type={args.est_type}) ...")
    ds = lpvds.fit_lpvds(
        processed,
        ctr_type=args.ctr_type,
        est_type=args.est_type,
        max_K=args.max_k,
        samplerIter=args.sampler_iter,
        seed=args.seed,
    )
    print(f"  GMM components K = {ds.gmm.K}")

    metrics = lpvds.evaluate_all(ds, processed)

    if M == 2:
        # Reference trajectories + fitted GMM.
        fig, ax = plt.subplots(figsize=(6, 6))
        plotting.plot_reference_trajectories(processed.Data, processed.att, ax=ax)
        plotting.plot_gmm(ax, ds.gmm)
        ax.set_title("Demonstrations and fitted GMM")
        fig.savefig(os.path.join(args.out_dir, f"{tag}_gmm.png"), dpi=130, bbox_inches="tight")

        # Streamlines + demonstration data + simulated reproductions.
        fig, ax = plt.subplots(figsize=(12, 10))
        plotting.plot_ds_streamlines(ds, ax=ax, data=processed.Data, equal_aspect=False)
        plotting.plot_simulated_trajectories(ax, metrics["x_sim"], processed.x0_all)
        ax.set_title(f"LPV-DS streamlines (RMSE={metrics['rmse']:.3f})")
        fig.savefig(os.path.join(args.out_dir, f"{tag}_streamlines.png"), dpi=140, bbox_inches="tight")

        # Lyapunov-function derivative.
        fig, ax = plt.subplots(figsize=(6, 6))
        plotting.plot_lyapunov(ds, ax=ax, mode="derivative")
        fig.savefig(os.path.join(args.out_dir, f"{tag}_lyapunov.png"), dpi=130, bbox_inches="tight")
    else:
        # 3D: plot demonstrations and simulated reproductions.
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection="3d")
        pos = processed.Data[:M, :]
        ax.scatter(pos[0], pos[1], pos[2], s=4, alpha=0.3, label="demonstrations")
        for n, x_sim in enumerate(metrics["x_sim"]):
            ax.plot(x_sim[0], x_sim[1], x_sim[2], "crimson", lw=2,
                    label="reproduction" if n == 0 else None)
        att = processed.att.ravel()
        ax.scatter([att[0]], [att[1]], [att[2]], c="k", marker="*", s=150)
        ax.legend()
        ax.set_title(f"LPV-DS 3D reproductions (RMSE={metrics['rmse']:.3f})")
        fig.savefig(os.path.join(args.out_dir, f"{tag}_3d.png"), dpi=130, bbox_inches="tight")

    # PC-GMM sampler statistics, if available.
    stats = getattr(ds.gmm, "sampler_stats", None)
    if stats is not None:
        fig, axes = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
        plotting.plot_sampler_stats(stats, axes=axes)
        axes[0].set_title("PC-GMM dd-CRP sampler statistics")
        fig.savefig(os.path.join(args.out_dir, f"{tag}_sampler.png"), dpi=130, bbox_inches="tight")

    print(f"Figures saved to {os.path.normpath(args.out_dir)}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
