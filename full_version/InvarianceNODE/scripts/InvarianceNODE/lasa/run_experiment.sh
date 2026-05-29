#!/bin/bash
# Run Stage 1 + Validation + Stage 2 for a given LASA shape.
# Skips Stage 1 training if the checkpoint already exists (re-runs safely).
#
# Usage:
#   bash run_experiment.sh Sshape
#   bash run_experiment.sh Sshape 0.01 20000 128 warped 0.5 0.0
#   bash run_experiment.sh BendedLine 0.01 20000 128 warped 0.5 0.0 0.05 512 0.002 "0.30 0.70" 16
#
# Args:
#   $1  shape name       (default: Sshape)
#   $2  alpha            (default: 0.01)
#   $3  n_epochs         (default: 20000)
#   $4  hidden_dim       (default: 128)
#   $5  lyap_type        (default: warped)
#   $6  lambda_proj      (default: 0.5)
#   $7  smooth_v         (default: 0.0)
#   $8  obs_radius       (default: 0.05)
#   $9  n_off_demo       (default: 512)
#   $10 lr               (default: 0.002)
#   $11 obs_fracs        (default: "0.30 0.70")   — space-separated, quote it
#   $12 num_var          (default: 16)             — Stage 2 QP last-layer columns
#   $13 n_iters          (default: 500)            — Stage 2a training iters

set -e

SHAPE="${1:-Sshape}"
ALPHA="${2:-0.01}"
EPOCHS="${3:-20000}"
HDIM="${4:-128}"
LYAP="${5:-warped}"
LAMBDA_PROJ="${6:-0.5}"
SMOOTH_V="${7:-0.0}"
OBS_RADIUS="${8:-0.05}"
N_OFF_DEMO="${9:-512}"
LR="${10:-0.002}"
OBS_FRACS="${11:-0.30 0.70}"
NUM_VAR="${12:-16}"
N_ITERS="${13:-500}"
DATA_DIR="./LASAHandwritingDataset/DataSet"

# Build checkpoint prefix matching train.py's naming convention
CKPT_PREFIX="${SHAPE}_${LYAP}_h${HDIM}_proj_a${ALPHA}_e${EPOCHS}_lr${LR}"
case "$SMOOTH_V" in
    0|0.0|0.00) ;;
    *) CKPT_PREFIX="${CKPT_PREFIX}_sv${SMOOTH_V}" ;;
esac
case "$LAMBDA_PROJ" in
    0|0.0|0.00) ;;
    *) CKPT_PREFIX="${CKPT_PREFIX}_lp${LAMBDA_PROJ}" ;;
esac

STAGE2_RESULTS="./results_expA_${SHAPE}"

echo "============================================================"
echo "  Experiment: $SHAPE"
echo "  alpha=$ALPHA, epochs=$EPOCHS, hidden_dim=$HDIM, lr=$LR"
echo "  lyap=$LYAP, lambda_proj=$LAMBDA_PROJ, smooth_v=$SMOOTH_V"
echo "  n_off_demo=$N_OFF_DEMO"
echo "  obs_radius=$OBS_RADIUS, obs_fracs=($OBS_FRACS)"
echo "  num_var=$NUM_VAR, stage2_iters=$N_ITERS"
echo "  ckpt_prefix=$CKPT_PREFIX"
echo "  stage2_results=$STAGE2_RESULTS"
echo "============================================================"

# --- Stage 1: Train (skip if checkpoint already exists) ---
CKPT_ODE="./checkpoint/${CKPT_PREFIX}_ode.pt"
CKPT_LYAP="./checkpoint/${CKPT_PREFIX}_lyapunov.pt"
if [[ -f "$CKPT_ODE" && -f "$CKPT_LYAP" ]]; then
    echo ""
    echo "[Stage 1] Skipped — checkpoint already exists at:"
    echo "           $CKPT_ODE"
    echo "           (delete to force retrain)"
else
    echo ""
    echo "[Stage 1] Training..."
    python train.py \
        --shape "$SHAPE" \
        --data-dir "$DATA_DIR" \
        --projection \
        --alpha "$ALPHA" \
        --n-epochs "$EPOCHS" \
        --lr "$LR" \
        --hidden-dim "$HDIM" \
        --lyap-type "$LYAP" \
        --lambda-proj "$LAMBDA_PROJ" \
        --smooth-v "$SMOOTH_V" \
        --n-off-demo "$N_OFF_DEMO"
fi

# --- Stage 1: Validate ---
echo ""
echo "[Stage 1] Validating..."
python validate_stage1.py \
    --shape "$SHAPE" \
    --data-dir "$DATA_DIR" \
    --projection \
    --alpha "$ALPHA" \
    --hidden-dim "$HDIM" \
    --lyap-type "$LYAP" \
    --ckpt-prefix "$CKPT_PREFIX" \
    --n-steps 3000

# --- Stage 2: Train class-K params + inference + diagnostic plots ---
echo ""
echo "[Stage 2] Training class-K params and running CBF / CBF+CLF rollouts..."
python stage2_train.py \
    --shape "$SHAPE" \
    --data-dir "$DATA_DIR" \
    --ckpt-prefix "$CKPT_PREFIX" \
    --hidden-dim "$HDIM" \
    --lyap-type "$LYAP" \
    --stage1-alpha "$ALPHA" \
    --obs-radius "$OBS_RADIUS" \
    --obs-fracs $OBS_FRACS \
    --num-var "$NUM_VAR" \
    --n-iters "$N_ITERS" \
    --n-steps 2000 \
    --dt 0.005 \
    --results-dir "$STAGE2_RESULTS"

echo ""
echo "============================================================"
echo "  Done: $SHAPE"
echo "  Stage 1 results  : ./results/"
echo "  Stage 2 results  : $STAGE2_RESULTS/"
echo "    ├─ ${SHAPE}_stage2_learned_${CKPT_PREFIX}.png"
echo "    ├─ ${SHAPE}_cbf_geom_diag_${CKPT_PREFIX}.png       (CBF-only diagnostic)"
echo "    ├─ ${SHAPE}_cbf_geom_diag_${CKPT_PREFIX}_withCLF.png"
echo "    └─ ${CKPT_PREFIX}_stage2_params.npz              (learned α_cbf, c_V)"
echo "============================================================"
