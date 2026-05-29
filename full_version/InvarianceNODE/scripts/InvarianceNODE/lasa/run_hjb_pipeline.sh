#!/bin/bash
# Full Stage-1 + Stage-2 (HJB method, supervised) pipeline.
#
# Stage 1: Train Neural ODE + ICNN Lyapunov  (skipped if checkpoint exists)
# Stage 1: Validate (rollouts vs demos, V contour, violation rate)
# Stage 2: HJB method  — α/κ estimate → training data via rollouts
#                       → supervised MSE training → inference comparison
#
# Usage:
#   bash run_hjb_pipeline.sh                                 # all defaults
#   bash run_hjb_pipeline.sh Sshape 20 20 5                  # shape + obstacle (raw coords)
#   bash run_hjb_pipeline.sh Sshape 20 20 5 0.01 20000 128 warped 0.5 10000 200
#
# Positional args:
#   $1   shape          (default: Sshape)
#   $2   obs_center_x   (raw, default: 20.0)
#   $3   obs_center_y   (raw, default: 20.0)
#   $4   obs_radius     (raw, default: 5.0)
#   $5   alpha          (Stage-1, default: 0.01)
#   $6   epochs         (Stage-1, default: 20000)
#   $7   hidden_dim     (default: 128)
#   $8   lyap_type      (default: warped)
#   $9   lambda_proj    (Stage-1, default: 0.5)
#   $10  n_samples      (Stage-2, default: 10000)
#   $11  n_epochs       (Stage-2, default: 200)
#   $12  alpha_emp      (Stage-2, default: empty — auto-estimate from rollouts)
#   $13  gamma_cbf      (Stage-2, default: 1.0  — CBF restoring rate)
#   $14  cbf_buffer     (Stage-2, default: 0.1  — gate threshold V<buffer)

set -e

SHAPE="${1:-Sshape}"
OBS_X="${2:-20.0}"
OBS_Y="${3:-20.0}"
OBS_R="${4:-5.0}"
ALPHA="${5:-0.01}"
S1_EPOCHS="${6:-20000}"
HDIM="${7:-128}"
LYAP="${8:-warped}"
LAMBDA_PROJ="${9:-0.5}"
N_SAMPLES="${10:-10000}"
S2_EPOCHS="${11:-200}"
ALPHA_EMP="${12:-}"
GAMMA_CBF="${13:-1.0}"
CBF_BUFFER="${14:-0.1}"

LR=0.002
DATA_DIR="./LASAHandwritingDataset/DataSet"
S1_RESULTS="./results"
S2_RESULTS="./results_value"

# Build checkpoint prefix matching train.py's naming convention
CKPT_PREFIX="${SHAPE}_${LYAP}_h${HDIM}_proj_a${ALPHA}_e${S1_EPOCHS}_lr${LR}"
case "$LAMBDA_PROJ" in
    0|0.0|0.00) ;;
    *) CKPT_PREFIX="${CKPT_PREFIX}_lp${LAMBDA_PROJ}" ;;
esac

CKPT_ODE="./checkpoint/${CKPT_PREFIX}_ode.pt"
CKPT_LYAP="./checkpoint/${CKPT_PREFIX}_lyapunov.pt"

echo "============================================================"
echo "  Full HJB pipeline"
echo "  shape=$SHAPE  hidden_dim=$HDIM  lyap=$LYAP"
echo "  Stage-1: alpha=$ALPHA  epochs=$S1_EPOCHS  lambda_proj=$LAMBDA_PROJ"
echo "  Obstacle (raw): center=($OBS_X, $OBS_Y)  radius=$OBS_R"
echo "  Stage-2: n_samples=$N_SAMPLES  n_epochs=$S2_EPOCHS"
echo "  Filter:  gamma_cbf=$GAMMA_CBF  cbf_buffer=$CBF_BUFFER"
[ -n "$ALPHA_EMP" ] && echo "  α (override): $ALPHA_EMP"
echo "  Stage-1 ckpt prefix: $CKPT_PREFIX"
echo "============================================================"

# ---------------------------------------------------------------------------
# 0. Sanity check: dataset exists
# ---------------------------------------------------------------------------
if [[ ! -d "$DATA_DIR" ]]; then
    echo ""
    echo "[!] LASA dataset not found at $DATA_DIR"
    echo "    Run: git clone https://github.com/khansari/LASA_Handwriting_Dataset.git"
    exit 1
fi

# ---------------------------------------------------------------------------
# 1. Stage 1 — train (skip if checkpoint exists)
# ---------------------------------------------------------------------------
if [[ -f "$CKPT_ODE" && -f "$CKPT_LYAP" ]]; then
    echo ""
    echo "[Stage 1] Training SKIPPED — checkpoint exists:"
    echo "          $CKPT_ODE"
    echo "          (delete to force retrain)"
else
    echo ""
    echo "[Stage 1] Training Neural ODE + ICNN Lyapunov..."
    python train.py \
        --shape "$SHAPE" \
        --data-dir "$DATA_DIR" \
        --projection \
        --alpha "$ALPHA" \
        --n-epochs "$S1_EPOCHS" \
        --lr "$LR" \
        --hidden-dim "$HDIM" \
        --lyap-type "$LYAP" \
        --lambda-proj "$LAMBDA_PROJ" \
        --n-off-demo 512
fi

# ---------------------------------------------------------------------------
# 2. Stage 1 — validate
# ---------------------------------------------------------------------------
echo ""
echo "[Stage 1] Validating (rollouts, V contour, violation rate)..."
python validate_stage1.py \
    --shape "$SHAPE" \
    --data-dir "$DATA_DIR" \
    --projection \
    --alpha "$ALPHA" \
    --hidden-dim "$HDIM" \
    --lyap-type "$LYAP" \
    --ckpt-prefix "$CKPT_PREFIX" \
    --n-steps 3000

# ---------------------------------------------------------------------------
# 3. Stage 2 (HJB method) — α/κ estimate, data gen, supervised training, inference
# ---------------------------------------------------------------------------
echo ""
echo "[Stage 2 / HJB] Training V_θ (supervised, Lyapunov-shadow decomposition)..."

ALPHA_EMP_ARG=""
if [[ -n "$ALPHA_EMP" ]]; then
    ALPHA_EMP_ARG="--alpha-empirical $ALPHA_EMP"
fi

python stage2_value.py \
    --shape "$SHAPE" \
    --data-dir "$DATA_DIR" \
    --hidden-dim "$HDIM" \
    --lyap-type "$LYAP" \
    --stage1-alpha "$ALPHA" \
    --ckpt-prefix "$CKPT_PREFIX" \
    --obs-center "$OBS_X" "$OBS_Y" \
    --obs-radius "$OBS_R" \
    --n-samples "$N_SAMPLES" \
    --n-epochs "$S2_EPOCHS" \
    --batch 512 \
    --lr 1e-3 \
    --val-frac 0.2 \
    --eps-conv 0.05 \
    --dt 0.005 \
    --n-steps 2000 \
    --gamma-cbf "$GAMMA_CBF" \
    --cbf-buffer "$CBF_BUFFER" \
    --results-dir "$S2_RESULTS" \
    $ALPHA_EMP_ARG

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "  Done: $SHAPE"
echo "  Stage-1 results : $S1_RESULTS/${CKPT_PREFIX}_*"
echo "  Stage-2 results : $S2_RESULTS/${CKPT_PREFIX}_stage2_value.png"
echo "                    $S2_RESULTS/${CKPT_PREFIX}_value_net.pt"
echo "                    $S2_RESULTS/${CKPT_PREFIX}_traindata_*.pt  (cache)"
echo "============================================================"
