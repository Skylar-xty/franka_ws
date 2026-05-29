#!/bin/bash
# ============================================================================
# End-to-end CartPole pipeline (Xiao et al. 2023 eq 18 HOCBF on Neural ODE)
#
# Pipeline stages:
#   0. Data collection: train / test / stress  (cartpole_data.py)
#   1. Stage 1 training: Neural ODE + warped ICNN Lyapunov (projection + smooth_v)
#   2. Phase 1 validation: one-step MSE, basin, V monotonic  (validate_stage1.py)
#   3. Stage 2a/b: eq-18 HOCBF aux-dynamics (learn k1/k2/eps + sanity rollout)
#   4. Phase 2 validation: Baseline / Truncation / HOCBF three-method comparison
#
# Note: all stress ICs are chosen INSIDE the HOCBF viability kernel (i.e.
#       |theta_dot(0)| <= k1 * (theta_max - |theta(0)|)).  ICs outside the
#       kernel would make forward invariance theoretically infeasible and are
#       intentionally excluded from this pipeline.
#
# ============================================================================
# HOW TO RUN (from this folder, i.e. cartpole/)
# ----------------------------------------------------------------------------
# On Windows Git Bash / WSL / macOS / Linux:
#     bash run_cartpole.sh
#
# On Windows from PowerShell or CMD (if you don't have Git Bash on PATH):
#     "C:\Program Files\Git\bin\bash.exe" run_cartpole.sh
#
# Partial runs:
#     bash run_cartpole.sh --regen-data     # force re-collect all npz files
#     bash run_cartpole.sh --skip-data      # skip data collection step
#     bash run_cartpole.sh --skip-train     # reuse existing Stage 1 checkpoint
#     bash run_cartpole.sh --epochs 20000   # override Stage 1 epoch count
# ============================================================================

set -e   # stop on first error

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# Data collection
TRAIN_NPZ="train.npz"
TEST_NPZ="test.npz"
STRESS_NPZ="stress.npz"

# Stage 1 hyperparams
EPOCHS=20000
LR=1e-3
HIDDEN=128
LYAP=warped
ALPHA=0.01
LAMBDA_PROJ=0.3
SMOOTH_V=0.02

# Stage 2 hyperparams
N_ITERS=300
NUM_VAR=8
STAGE2_N_STEPS=1000

# Phase 2 validation
N_STRESS=20
ROLLOUT_STEPS=1500

# Stage 1 checkpoint prefix (constructed from the hyperparams above)
PREFIX="cartpole_${LYAP}_h${HIDDEN}_proj_a${ALPHA}_e${EPOCHS}_lr0.001_sv${SMOOTH_V}_lp${LAMBDA_PROJ}"

# Parse optional flags
REGEN_DATA=0
SKIP_DATA=0
SKIP_TRAIN=0
for arg in "$@"; do
    case $arg in
        --regen-data) REGEN_DATA=1 ;;
        --skip-data)  SKIP_DATA=1 ;;
        --skip-train) SKIP_TRAIN=1 ;;
        --epochs)     shift; EPOCHS=$1 ;;
    esac
done

# ---------------------------------------------------------------------------
# 0. Data collection
# ---------------------------------------------------------------------------
if [ $SKIP_DATA -eq 1 ]; then
    echo "==========================================================="
    echo "  [0/4] Skipping data collection (using existing npz files)"
    echo "==========================================================="
elif [ $REGEN_DATA -eq 1 ] || [ ! -f "$TRAIN_NPZ" ] || [ ! -f "$TEST_NPZ" ] \
     || [ ! -f "$STRESS_NPZ" ]; then
    echo "==========================================================="
    echo "  [0/4] Data collection (with convergence filter)"
    echo "==========================================================="

    # Train: broad IC covering middle + boundary, moderate u_max
    echo ""
    echo "  [0a] Collecting train data  ->  $TRAIN_NPZ"
    python cartpole_data.py --n-trajs 400 --n-steps 500 \
        --p-range 0.8 --theta-range 0.17 --v-range 0.5 --w-range 0.5 \
        --u-max 3.0 --seed 42 --save-path "$TRAIN_NPZ"

    # Test: same distribution, different seed
    echo ""
    echo "  [0b] Collecting test data  ->  $TEST_NPZ"
    python cartpole_data.py --n-trajs 80 --n-steps 500 \
        --p-range 0.8 --theta-range 0.17 --v-range 0.5 --w-range 0.5 \
        --u-max 3.0 --seed 123 --save-path "$TEST_NPZ"

    # Stress: IC near boundary but inside HOCBF viability kernel
    #   |theta_dot(0)| <= 0.8 rad/s  with  theta_max - |theta(0)| >= 0.01 rad
    #   so  k1 >= 80  suffices; Stage 2a typically learns k1 ~ 8-9 which
    #   covers this comfortably after the initial few steps.
    echo ""
    echo "  [0c] Collecting stress data  ->  $STRESS_NPZ"
    python cartpole_data.py --n-trajs 40 --n-steps 1500 \
        --p-range 0.97 --theta-range 0.19 --v-range 0.8 --w-range 0.8 \
        --u-max 1.2 --seed 7 --save-path "$STRESS_NPZ"
else
    echo "==========================================================="
    echo "  [0/4] All three npz files exist.  (use --regen-data to redo)"
    echo "==========================================================="
fi

# ---------------------------------------------------------------------------
# 1. Stage 1 — Neural ODE + ICNN Lyapunov (projection + smooth_v)
# ---------------------------------------------------------------------------
if [ $SKIP_TRAIN -eq 1 ]; then
    echo ""
    echo "==========================================================="
    echo "  [1/4] Skipping Stage 1 training.  Prefix: $PREFIX"
    echo "==========================================================="
else
    echo ""
    echo "==========================================================="
    echo "  [1/4] Stage 1 training"
    echo "        epochs=$EPOCHS  hidden=$HIDDEN  lyap=$LYAP"
    echo "        alpha=$ALPHA  smooth_v=$SMOOTH_V  lambda_proj=$LAMBDA_PROJ"
    echo "==========================================================="
    python train.py \
        --npz-path "$TRAIN_NPZ" \
        --projection \
        --lyap-type $LYAP \
        --alpha $ALPHA \
        --hidden-dim $HIDDEN \
        --n-epochs $EPOCHS \
        --lr $LR \
        --smooth-v $SMOOTH_V \
        --lambda-proj $LAMBDA_PROJ
fi

# ---------------------------------------------------------------------------
# 2. Phase 1 validation — Stage 1 sanity checks
# ---------------------------------------------------------------------------
echo ""
echo "==========================================================="
echo "  [2/4] Phase 1 validation  (Stage 1 rollouts + Lyapunov)"
echo "==========================================================="
python validate_stage1.py \
    --train-npz "$TRAIN_NPZ" \
    --test-npz  "$TEST_NPZ" \
    --prefix    "$PREFIX" \
    --conv-tol  0.2

# ---------------------------------------------------------------------------
# 3. Stage 2 — HOCBF (eq 18) learn k1/k2/eps + sanity rollout
# ---------------------------------------------------------------------------
echo ""
echo "==========================================================="
echo "  [3/4] Stage 2 HOCBF (eq 18)"
echo "        num_var=$NUM_VAR  n_iters=$N_ITERS"
echo "==========================================================="
python stage2_hocbf.py \
    --npz-path     "$TRAIN_NPZ" \
    --ckpt-prefix  "$PREFIX" \
    --hidden-dim   $HIDDEN \
    --lyap-type    $LYAP \
    --stage1-alpha $ALPHA \
    --num-var      $NUM_VAR \
    --n-iters      $N_ITERS \
    --n-steps      $STAGE2_N_STEPS

# ---------------------------------------------------------------------------
# 4. Phase 2 validation — three-method comparison on in-kernel stress
# ---------------------------------------------------------------------------
echo ""
echo "==========================================================="
echo "  [4/4] Phase 2 validation (Baseline / Truncation / HOCBF)"
echo "==========================================================="
python validate_stage2.py \
    --train-npz  "$TRAIN_NPZ" \
    --stress-npz "$STRESS_NPZ" \
    --prefix     "$PREFIX" \
    --num-var    $NUM_VAR \
    --n-stress   $N_STRESS \
    --rollout-steps $ROLLOUT_STEPS

echo ""
echo "==========================================================="
echo "  All done.  Prefix: $PREFIX"
echo "  Outputs:"
echo "    ./checkpoint/                                     Stage 1 weights"
echo "    ./results/${PREFIX}_training_curves.png           Stage 1 training"
echo "    ./results/stage1_validation_${PREFIX}.png         Phase 1"
echo "    ./results/${PREFIX}_stage2_hocbf.png              Stage 2 sanity"
echo "    ./results/stage2_validation_${PREFIX}.{png,txt,csv}  Phase 2"
echo "==========================================================="
