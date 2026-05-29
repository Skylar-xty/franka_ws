#!/bin/bash
# Run the combined alternating Stage 1 + Stage 2 trainer (Xiao et al. §4.3).
#
# Usage:
#   bash run_combined.sh                      # all defaults (Sshape, OOD)
#   bash run_combined.sh Nshape
#   bash run_combined.sh Angle 3 2000 200     # shape, n_outer, epochs_per_outer, qp_iters_per_outer
#
# Positional args (all optional):
#   $1  shape               (default: Sshape)
#   $2  n_outer             (default: 2)
#   $3  epochs_per_outer    (default: 3000)
#   $4  qp_iters_per_outer  (default: 200)
#   $5  alpha               (default: 0.01)
#   $6  hidden_dim          (default: 128)
#   $7  lyap_type           (default: warped)
#   $8  num_var             (default: 4)
#   $9  obs_mode            (default: ood)         — "on-demo" | "ood"
#   $10 obs_radius          (default: 0.10)
#   $11 obs_offset          (default: 0.06)
#   $12 train_batch         (default: 512)
#   $13 n_steps             (default: 3000)
#   $14 dt                  (default: 0.005)
#   $15 lr_ode              (default: 0.002)
#   $16 lambda_proj         (default: 0.5)
#   $17 smooth_v            (default: 0.0)

set -e

SHAPE="${1:-Sshape}"
N_OUTER="${2:-2}"
EPO="${3:-3000}"
QPI="${4:-200}"
ALPHA="${5:-0.01}"
HDIM="${6:-128}"
LYAP="${7:-warped}"
NUM_VAR="${8:-4}"
OBS_MODE="${9:-ood}"
OBS_RADIUS="${10:-0.10}"
OBS_OFFSET="${11:-0.06}"
TRAIN_BATCH="${12:-512}"
N_STEPS="${13:-3000}"
DT="${14:-0.005}"
LR_ODE="${15:-0.002}"
LAMBDA_PROJ="${16:-0.5}"
SMOOTH_V="${17:-0.0}"

echo "============================================================"
echo "  Combined alternating trainer"
echo "  shape=$SHAPE  n_outer=$N_OUTER  epo=$EPO  qpi=$QPI"
echo "  alpha=$ALPHA  hdim=$HDIM  lyap=$LYAP  num_var=$NUM_VAR"
echo "  obs=$OBS_MODE  r=$OBS_RADIUS  off=$OBS_OFFSET"
echo "  train_batch=$TRAIN_BATCH  n_steps=$N_STEPS  dt=$DT"
echo "  lr_ode=$LR_ODE  lambda_proj=$LAMBDA_PROJ  smooth_v=$SMOOTH_V"
echo "============================================================"

python train_combined.py \
    --shape "$SHAPE" \
    --projection \
    --alpha "$ALPHA" \
    --lyap-type "$LYAP" \
    --hidden-dim "$HDIM" \
    --lr-ode "$LR_ODE" \
    --lambda-proj "$LAMBDA_PROJ" \
    --smooth-v "$SMOOTH_V" \
    --n-outer "$N_OUTER" \
    --epochs-per-outer "$EPO" \
    --qp-iters-per-outer "$QPI" \
    --num-var "$NUM_VAR" \
    --train-batch "$TRAIN_BATCH" \
    --obs-mode "$OBS_MODE" \
    --obs-radius "$OBS_RADIUS" \
    --obs-offset "$OBS_OFFSET" \
    --dt "$DT" \
    --n-steps "$N_STEPS"

echo ""
echo "============================================================"
echo "  Done: $SHAPE"
echo "  Results in ./results/"
echo "============================================================"
