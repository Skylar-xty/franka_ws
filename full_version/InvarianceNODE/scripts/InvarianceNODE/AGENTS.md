# AGENTS.md — InvarianceNODE

Research codebase for "On the Forward Invariance of Neural ODEs" (Xiao et al., ICML 2023).  
**Goal:** causal manipulation of neural ODEs (via parameters or inputs) to enforce safety/stability.

---

## Repo Layout

| Directory | What it is |
|-----------|------------|
| `lasa/` | **Primary active experiment** — LASA handwriting + Neural ODE + ICNN Lyapunov + CBF/CLF QP. Most mature code. |
| `cartpole/` | CartPole with HOCBF (eq. 18). 2-stage pipeline mirroring `lasa/`. |
| `spiral/` | Minimal spiral regression demo from the paper. |
| `convexity/` | Minimal convexity portrait demo. |
| `e2e_driving/` | End-to-end lidar-based driving demo. |
| `Mujoco/` | walker2d / cheetah demos. |
| `pusher/`, `fetch/` | Robot manipulation demos. |
| `stable_dynamics/` | Git submodule (locuslab/stable_dynamics) — dependency for projection-layer code. |
| `LyapunovLearning/` | Git submodule (ivandariojr/LyapunovLearning). |
| `CoNSAL/` | Git submodule (HaohanZou/CoNSAL). |

**No package structure.** Each experiment directory is standalone with its own `model.py`, `train.py`, `eval.py`, etc.  
**No CI, no test runner, no `setup.py`.** Validation is via manual scripts and visual inspection.

---

## Setup

```bash
conda create -n invODE python=3.8
conda activate invODE
pip install torch==1.10.1+cu113 torchvision==0.11.2+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
pip install pytorch-lightning==1.5.8 opencv-python==4.5.2.54 matplotlib==3.5.1 ffio==0.1.0 descartes==1.1.0 pyrender==0.1.45 pandas==1.3.5 shapely==1.7.1 scikit-video==1.1.11 scipy==1.6.3 h5py==3.1.0
pip install qpth cvxpy cvxopt
pip install torchdiffeq
```

**Submodule init (required):**
```bash
git submodule update --init --recursive
```

---

## Universal 2-Stage Pipeline

Most experiments follow the same pattern:

1. **Stage 1** — `train.py`  
   Jointly train Neural ODE + ICNN Lyapunov. Two modes:
   - *Penalty mode* (default): `L_task + λ·L_Lyap`
   - *Projection mode* (`--projection`): only `L_task`; stability guaranteed by analytic projection layer
2. **Phase 1 Validation** — `validate_stage1.py`  
   Sanity checks: one-step MSE, basin plots, V monotonicity.
3. **Stage 2** — `stage2_train.py` / `stage2_hocbf.py`  
   Learn CBF/CLF or HOCBF parameters via QP; run safe rollouts.
4. **Phase 2 Validation** — `validate_stage2.py`  
   Compare Baseline / Truncation / CBF(or HOCBF).

**Run from the experiment directory** — scripts rely on relative paths (`./checkpoint/`, `./results/`, `./data/`).

---

## `lasa/` — Main Experiment

### One-shot pipeline
```bash
cd lasa
bash run_experiment.sh Sshape   # or any LASA shape name
```

### Manual steps
```bash
# 1. Download data (once)
git clone https://github.com/khansari/LASA_Handwriting_Dataset.git

# 2. Stage 1 train
python train.py --shape Sshape --projection --alpha 0.01 --n-epochs 20000 --hidden-dim 128 --lyap-type warped --lambda-proj 0.5

# 3. Phase 1 validation
python validate_stage1.py --shape Sshape --projection --alpha 0.01 --hidden-dim 128 --lyap-type warped --ckpt-prefix <PREFIX> --n-steps 3000

# 4. Stage 2 CBF+CLF
python stage2_train.py --shape Sshape --ckpt-prefix <PREFIX> --hidden-dim 128 --lyap-type warped --stage1-alpha 0.01 --obs-radius 0.05 --obs-fracs 0.30 0.70 --num-var 16 --n-iters 500 --n-steps 2000 --results-dir ./results_expA_Sshape

# 5. Stage 2 value function (optional)
python stage2_value.py --shape Sshape --ckpt-prefix <PREFIX> ...
```

**Checkpoint naming convention** (must match between `train.py` and downstream scripts):
```
{SHAPE}_{LYAP}_h{HIDDEN}_proj_a{ALPHA}_e{EPOCHS}_lr{LR}_lp{LAMBDA_PROJ}
# e.g. Sshape_warped_h128_proj_a0.01_e20000_lr0.002_lp0.5
```

**Key files:**
- `model.py` — `NeuralODE`, `ICNN`, `PosDefICNN`, `PICNN`, `WarpedICNN`
- `data_loader/data.py` — `load_lasa()` returns `(positions, velocities, goal)`
- `run_experiment.sh` — end-to-end; skips Stage 1 if checkpoint exists

---

## `cartpole/` — HOCBF Pipeline

```bash
cd cartpole
bash run_cartpole.sh            # full pipeline
bash run_cartpole.sh --skip-data --skip-train   # reuse existing artifacts
```

**Manual steps** (see `running_command.txt` for quick reference):
```bash
# 0. Data collection
python cartpole_data.py --n-trajs 400 --n-steps 500 --save-path train.npz

# 1. Stage 1
python train.py --npz-path train.npz --projection --lyap-type warped --alpha 0.01 --hidden-dim 128 --n-epochs 20000 --lambda-proj 0.3 --smooth-v 0.02

# 2. Phase 1 validation
python validate_stage1.py --train-npz train.npz --test-npz test.npz --prefix <PREFIX>

# 3. Stage 2 HOCBF
python stage2_hocbf.py --npz-path train.npz --ckpt-prefix <PREFIX> --num-var 8 --n-iters 300

# 4. Phase 2 validation
python validate_stage2.py --train-npz train.npz --stress-npz stress.npz --prefix <PREFIX>
```

**Prefix format:**
```
cartpole_{LYAP}_h{HIDDEN}_proj_a{ALPHA}_e{EPOCHS}_lr{LR}_sv{SMOOTH_V}_lp{LAMBDA_PROJ}
```

---

## Common Conventions & Gotchas

### Matplotlib backend
Scripts use `matplotlib.use('Agg')` aggressively for headless compatibility.  
If you need interactive plots, comment it out locally — **do not commit** the change.

### Device handling
Most scripts default to `'cpu'` even when CUDA is available.  
If you want GPU, check `train.py` for a `--device` or `--gpu` flag (not all demos have one).

### No formal tests
- No `pytest`, `unittest`, or CI.
- "Tests" are the `validate_stage*.py` scripts and visual inspection of `.png` outputs.
- `lasa/test_visualization.py` is just a quick data-loading sanity check, not a unit test.

### Git workflow
- `.gitignore` ignores `*.pt`, `*.pth`, `*.npz`, `logs/`, `results/*` — **never commit checkpoints or generated plots.**
- `lasa/LASAHandwritingDataset/` is **not** committed; clone it manually.

### Style
- No linter/formatter config in repo.
- Keep docstrings in English (existing convention in `lasa/`).

---

## Key Dependencies & Versions

| Package | Version | Note |
|---------|---------|------|
| Python | 3.8 – 3.9 | |
| PyTorch | 1.10 – 1.11 | CUDA 11.3 builds used in original setup |
| torchdiffeq | latest | ODE solver (`odeint`, `odeint_adjoint`) |
| qpth / cvxopt / cvxpy | latest | QP solvers for Stage 2 CBF/CLF |
| pytorch-lightning | 1.5.8 – 1.6.2 | Used in some submodules |

---

## When Adding a New Experiment

1. Create a new top-level directory (e.g., `mydemo/`).
2. Copy the 4-file skeleton from `lasa/` or `cartpole/`:
   - `model.py` — `NeuralODE` + Lyapunov classes
   - `train.py` — Stage 1 with `--projection` support
   - `validate_stage1.py` — sanity plots
   - `stage2_*.py` + `validate_stage2.py` — CBF/CLF inference
3. Keep paths relative; run from inside the directory.
4. Do not try to refactor into a shared package — the repo intentionally keeps experiments isolated.
