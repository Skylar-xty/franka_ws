# lpvds — LPV-DS in Python

A faithful Python port of the **LPV-DS** dynamical-system learning toolbox
(Figueroa & Billard, *"A Physically-Consistent Bayesian Non-Parametric Mixture
Model for Dynamical System Learning"*, CoRL 2018).

It reimplements the MATLAB `ds-opt` learner together with the `phys-gmm`
physically-consistent GMM (PC-GMM), so the whole pipeline — data → GMM →
stability-constrained DS optimization → evaluation → visualization — runs in
Python.

The learned model is a linear-parameter-varying dynamical system

```
xi_dot = sum_k  h_k(xi) * (A_k xi + b_k)
```

where `h_k(xi)` are GMM posterior probabilities and each `(A_k, b_k)` is a local
linear DS constrained to be globally asymptotically stable at the attractor.

## Installation

Requires Python 3.10+ and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

Key dependencies: `numpy`, `scipy`, `scikit-learn`, `cvxpy` (with the bundled
CLARABEL / SCS solvers — no MOSEK needed), `matplotlib`.

## Quick start

```python
import lpvds

# ds_opt_dir holds the bundled datasets/ folder (the ds-opt repo).
processed = lpvds.load_dataset(ds_opt_dir, dataset=3)        # 2D A-shape
ds = lpvds.fit_lpvds(processed, ctr_type=2, est_type=0)      # PC-GMM + P-QLF
metrics = lpvds.evaluate_all(ds, processed)                  # RMSE / e_dot / DTWD

xi_dot = ds.predict(processed.Data[:processed.M])            # velocity field
traj = ds.simulate(processed.x0_all[:, 0])                   # roll out a trajectory
```

To learn from the **LASA Handwriting Dataset** (30 named 2D motions) use
`load_lasa_dataset` instead — `lasa_dir` is the folder holding the `.mat` files
(or one with a `DataSet/` subfolder):

```python
processed = lpvds.load_lasa_dataset(lasa_dir, "Sshape", sub_sample=5, nb_trajectories=7)
ds = lpvds.fit_lpvds(processed, ctr_type=2, est_type=0)
```

`lpvds.LASA_NAMES` lists the available motions.

## Demo

`scripts/demo_learn_lpvds.py` loads a dataset, fits the LPV-DS, prints
reproduction metrics and saves figures (streamlines, GMM, Lyapunov function,
sampler statistics) to `results/`.

```bash
# ds-opt 2D A-shape, PC-GMM + P-QLF (the paper's default pipeline)
python scripts/demo_learn_lpvds.py --dataset 3 --ctr-type 2 --est-type 0

# fast GMM-EM estimator instead of PC-GMM
python scripts/demo_learn_lpvds.py --dataset 3 --ctr-type 2 --est-type 1

# ds-opt 3D dataset (draw 4 trajectories)
python scripts/demo_learn_lpvds.py --dataset 7 --ctr-type 2 --est-type 1 --nb-trajectories 4

# LASA Handwriting motion (use all 7 demonstrations)
python scripts/demo_learn_lpvds.py --lasa Sshape --ctr-type 2 --est-type 0 --nb-trajectories 7

# LASA, fast estimator, display figures interactively
python scripts/demo_learn_lpvds.py --lasa CShape --ctr-type 2 --est-type 1 --nb-trajectories 7 --show
```

On Windows the verified interpreter is the `robo` conda env:

```bash
C:/Users/skyla/miniconda3/envs/robo/python.exe scripts/demo_learn_lpvds.py --lasa Sshape --nb-trajectories 7
```

### Command-line options

| Flag | Default | Meaning |
|------|---------|---------|
| `--dataset N` | `3` | ds-opt dataset index 1-11 (`1-5` = 2D, `6-10` = 3D). |
| `--lasa NAME` | — | LASA motion name (e.g. `Sshape`); overrides `--dataset`. |
| `--ctr-type {0,2}` | `2` | Stability constraint: `0` = convex QLF, `2` = P-QLF. |
| `--est-type {0,1}` | `0` | GMM estimator: `0` = PC-GMM, `1` = GMM-EM + BIC. |
| `--sampler-iter N` | `50` | PC-GMM Gibbs-sampler iterations (`--est-type 0`). |
| `--max-k N` | `10` | Maximum number of Gaussians (`--est-type 1`). |
| `--nb-trajectories N` | `4` | Trajectories to use (LASA max 7; 3D datasets draw a subset). |
| `--sub-sample N` | `1` ds-opt / `5` LASA | Column subsampling step. |
| `--seed N` | `0` | RNG seed. |
| `--show` | off | Display figures interactively (otherwise only saved). |

## Options

* **GMM estimator** (`est_type`)
  * `0` — **PC-GMM**: SPCM / distance-dependent CRP collapsed Gibbs sampler
    (the paper's default; stochastic, slower).
  * `1` — **GMM-EM + BIC**: standard EM with BIC model selection (fast).
* **Stability constraint** (`ctr_type`)
  * `0` — convex QLF: `A_k^T + A_k < 0` (SOCP).
  * `2` — P-QLF with a learned Lyapunov matrix `P`: `A_k^T P + P A_k < 0`.
  * `1` (unknown `P`) is a non-convex bilinear matrix inequality and is **not**
    implemented — use `0` or `2`.

## Package layout

```
lpvds/
  data_loader.py   # .mat loading + processDataStructure
  fit_gmm.py       # GMM dispatch (PC-GMM / EM+BIC)
  gmm.py           # GMM density, posteriors, clustering, covariance dilation
  pc_gmm/          # physically-consistent GMM
    similarity.py  # position-velocity similarity matrix
    niw.py         # Normal-Inverse-Wishart conjugate-prior math
    ddcrp.py       # dd-CRP collapsed Gibbs sampler
  lyapunov.py      # WSAQF Lyapunov-matrix learning
  optimize.py      # cvxpy SOCP/SDP for A_k, b_k
  lpv_ds.py        # forward evaluation, simulation, fit_lpvds pipeline
  evaluate.py      # RMSE / e_dot / DTWD metrics
  plotting.py      # streamlines, GMM ellipses, Lyapunov, sampler stats
scripts/demo_learn_lpvds.py
tests/test_pipeline.py
```

## Tests

```
pytest tests/
```

The tests load the bundled CoRL datasets from the sibling `ds-opt` repository
and are skipped if it cannot be found.

## Notes on the port

* Array layout follows the MATLAB source: state vectors are columns, `Data` is
  `(2M, N)` with positions in rows `0:M` and velocities in `M:2M`.
* The convex programs (`ctr_type` 0 and 2) are solved with cvxpy + CLARABEL
  (SCS fallback), replacing the original YALMIP + SeDuMi.
* PC-GMM is a Gibbs sampler: results are seeded but not bit-identical to MATLAB;
  the clustering is judged by downstream reproduction accuracy.
