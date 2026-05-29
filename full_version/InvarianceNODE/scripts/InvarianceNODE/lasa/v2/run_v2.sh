#!/bin/bash
# ============================================================================
# Stage 1 v2 pipeline — train-time CBF projection (no Stage 2 QP needed).
#
# Stages:
#   [1/2]  train.py    — Stage 1 with CLF + CBF projection layers
#   [2/2]  rollout.py  — Inference comparing Baseline / CLF only / CLF+CBF
#
# ----------------------------------------------------------------------------
# HOW TO RUN  (Windows Git Bash, from lasa/v2/)
# ----------------------------------------------------------------------------
#   bash run_v2.sh                          # all defaults (BendedLine)
#   bash run_v2.sh Angle                    # different shape
#   bash run_v2.sh BendedLine --skip-train  # reuse existing checkpoint, only rollout
#   bash run_v2.sh Sshape --epochs 5000     # override epoch count
#   bash run_v2.sh BendedLine --no-obstacles  # CLF-only sanity (= original train.py)
#
# From PowerShell / CMD (no Git Bash on PATH):
#   "C:\Program Files\Git\bin\bash.exe" run_v2.sh BendedLine
# ============================================================================

set -e

# ---------------------------------------------------------------------------
# Defaults (override via env or CLI flags below)
# ---------------------------------------------------------------------------
SHAPE="${1:-BendedLine}"           # first positional arg = shape
shift || true                       # consume it so $@ holds only flags

# Stage 1 hyperparams
EPOCHS=20000
LR=0.002
HDIM=128
LYAP=warped
ALPHA=0.01
LAMBDA_PROJ=0.5
LAMBDA_CBF_PROJ=0.1
SMOOTH_V=0.02
N_OFF_DEMO=512

# CBF
ALPHA_CBF=1.0
CBF_N_ITER=2
CBF_MODE=hard           # 'hard' or 'soft' (soft = no forward projection at train time)

# Obstacles
OBS_RADIUS=0.08
OBS_FRACS="0.33 0.66"
NO_OBSTACLES=0

# Rollout
DT=0.005
N_STEPS=2000
N_ICS=5

# Pipeline flags
SKIP_TRAIN=0

# Data lives one level up
DATA_DIR="../LASAHandwritingDataset/DataSet"

# ---------------------------------------------------------------------------
# Parse remaining flags
# ---------------------------------------------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        --epochs)          EPOCHS=$2;          shift 2 ;;
        --lr)              LR=$2;              shift 2 ;;
        --alpha)           ALPHA=$2;           shift 2 ;;
        --alpha-cbf)       ALPHA_CBF=$2;       shift 2 ;;
        --cbf-n-iter)      CBF_N_ITER=$2;      shift 2 ;;
        --cbf-mode)        CBF_MODE=$2;        shift 2 ;;
        --lambda-proj)     LAMBDA_PROJ=$2;     shift 2 ;;
        --lambda-cbf-proj) LAMBDA_CBF_PROJ=$2; shift 2 ;;
        --smooth-v)        SMOOTH_V=$2;        shift 2 ;;
        --obs-radius)      OBS_RADIUS=$2;      shift 2 ;;
        --obs-fracs)       OBS_FRACS=$2;       shift 2 ;;
        --no-obstacles)    NO_OBSTACLES=1;     shift   ;;
        --dt)              DT=$2;              shift 2 ;;
        --n-steps)         N_STEPS=$2;         shift 2 ;;
        --n-ics)           N_ICS=$2;           shift 2 ;;
        --skip-train)      SKIP_TRAIN=1;       shift   ;;
        *) echo "Unknown flag: $1"; exit 1 ;;
    esac
done

# ---------------------------------------------------------------------------
# Build matching checkpoint prefix (must match train.py's naming)
# ---------------------------------------------------------------------------
CKPT_PREFIX="${SHAPE}_${LYAP}_h${HDIM}_proj_a${ALPHA}_e${EPOCHS}_lr${LR}"
case "$SMOOTH_V" in
    0|0.0|0.00) ;;
    *) CKPT_PREFIX="${CKPT_PREFIX}_sv${SMOOTH_V}" ;;
esac
case "$LAMBDA_PROJ" in
    0|0.0|0.00) ;;
    *) CKPT_PREFIX="${CKPT_PREFIX}_lp${LAMBDA_PROJ}" ;;
esac
if [ $NO_OBSTACLES -eq 0 ]; then
    # Count obstacles from the space-separated frac list
    N_OBS=$(echo $OBS_FRACS | wc -w)
    CKPT_PREFIX="${CKPT_PREFIX}_cbf${ALPHA_CBF}_no${N_OBS}"
    if [ "$CBF_MODE" = "soft" ]; then
        CKPT_PREFIX="${CKPT_PREFIX}_soft"
    fi
    case "$LAMBDA_CBF_PROJ" in
        0|0.0|0.00) ;;
        *) CKPT_PREFIX="${CKPT_PREFIX}_lph${LAMBDA_CBF_PROJ}" ;;
    esac
fi

echo "==========================================================="
echo "  Stage 1 v2 pipeline"
echo "  Shape           : $SHAPE"
echo "  Epochs / LR     : $EPOCHS / $LR"
echo "  Lyapunov / hdim : $LYAP / $HDIM"
echo "  alpha (CLF)     : $ALPHA"
if [ $NO_OBSTACLES -eq 1 ]; then
    echo "  Obstacles       : (disabled — CLF only)"
else
    echo "  Obstacles       : fracs='$OBS_FRACS', radius=$OBS_RADIUS"
    echo "  alpha_cbf       : $ALPHA_CBF, n_iter=$CBF_N_ITER"
fi
echo "  CKPT prefix     : $CKPT_PREFIX"
echo "==========================================================="

# ---------------------------------------------------------------------------
# 1. Train Stage 1 v2
# ---------------------------------------------------------------------------
TRAIN_FLAGS=""
if [ $NO_OBSTACLES -eq 1 ]; then
    TRAIN_FLAGS="$TRAIN_FLAGS --no-obstacles"
fi

if [ $SKIP_TRAIN -eq 1 ] && [ -f "./checkpoint/${CKPT_PREFIX}_ode.pt" ]; then
    echo ""
    echo "  [1/2] --skip-train + checkpoint exists; skipping training."
else
    if [ $SKIP_TRAIN -eq 1 ]; then
        echo "  [1/2] --skip-train set but ./checkpoint/${CKPT_PREFIX}_ode.pt"
        echo "        not found; training from scratch."
    fi
    echo ""
    echo "  [1/2] Training Stage 1 v2..."
    python train.py \
        --shape "$SHAPE" \
        --data-dir "$DATA_DIR" \
        --n-epochs $EPOCHS \
        --lr $LR \
        --hidden-dim $HDIM \
        --lyap-type $LYAP \
        --alpha $ALPHA \
        --alpha-cbf $ALPHA_CBF \
        --cbf-n-iter $CBF_N_ITER \
        --cbf-mode $CBF_MODE \
        --lambda-proj $LAMBDA_PROJ \
        --lambda-cbf-proj $LAMBDA_CBF_PROJ \
        --smooth-v $SMOOTH_V \
        --n-off-demo $N_OFF_DEMO \
        --obs-radius $OBS_RADIUS \
        --obs-fracs $OBS_FRACS \
        $TRAIN_FLAGS
fi

# ---------------------------------------------------------------------------
# 2. Rollout (no Stage 2 QP) — three-mode comparison
# ---------------------------------------------------------------------------
ROLLOUT_FLAGS=""
if [ $NO_OBSTACLES -eq 1 ]; then
    ROLLOUT_FLAGS="$ROLLOUT_FLAGS --no-obstacles"
fi

echo ""
echo "  [2/2] Rolling out (Baseline / CLF only / CLF+CBF)..."
python rollout.py \
    --shape "$SHAPE" \
    --data-dir "$DATA_DIR" \
    --ckpt-prefix "$CKPT_PREFIX" \
    --hidden-dim $HDIM \
    --lyap-type $LYAP \
    --alpha $ALPHA \
    --alpha-cbf $ALPHA_CBF \
    --cbf-n-iter $CBF_N_ITER \
    --obs-radius $OBS_RADIUS \
    --obs-fracs $OBS_FRACS \
    --dt $DT \
    --n-steps $N_STEPS \
    --n-ics $N_ICS \
    $ROLLOUT_FLAGS

echo ""
echo "==========================================================="
echo "  v2 pipeline done.  Outputs:"
echo "    ./checkpoint/${CKPT_PREFIX}_ode.pt        (Stage 1 v2 weights)"
echo "    ./checkpoint/${CKPT_PREFIX}_lyapunov.pt"
echo "    ./results/${CKPT_PREFIX}_training_curves.png"
if [ $NO_OBSTACLES -eq 0 ]; then
    echo "    ./results/${CKPT_PREFIX}_safety_field.png"
    echo "    ./results/${CKPT_PREFIX}_v2_rollout.png"
fi
echo "==========================================================="
