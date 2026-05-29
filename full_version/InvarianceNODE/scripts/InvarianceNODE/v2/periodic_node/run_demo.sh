#!/usr/bin/env bash
# Demo runs for phase-conditioned NeuralODE.
#
# Three sanity-check experiments:
#   1) circle, no obstacles       → should learn a clean limit cycle
#   2) figure-8, no obstacles     → tests non-convex limit cycle
#   3) circle + 1 obstacle on rim → CLF + CBF must coexist
#
# After training, validation rollouts start from outside the cycle and check
# whether the system phase-locks onto gamma_theta(phi).

set -e
cd "$(dirname "$0")"

mkdir -p checkpoint results

echo ">> [1/3] circle, no obstacles"
python train_periodic.py --shape circle --radius 1.0 --n-per-cycle 200 --n-cycles 3 \
    --x-noise 0.03 --K 6 --hidden-dim 128 --omega 1.0 \
    --n-epochs 6000 --lr 1e-3 \
    --alpha 0.05 --lambda-proj 0.5 --lambda-gamma 1.0 \
    --no-obstacles
CKPT_CIRCLE=$(ls -t checkpoint/circle_*.pt | head -1)
python validate_periodic.py --ckpt "$CKPT_CIRCLE" --T 25.0 --dt 0.05 --n-starts 8

echo ">> [2/3] figure-8, no obstacles"
python train_periodic.py --shape figure8 --a 1.0 --b 0.6 --n-per-cycle 250 --n-cycles 3 \
    --x-noise 0.02 --K 10 --hidden-dim 128 --omega 1.0 \
    --n-epochs 8000 --lr 1e-3 \
    --alpha 0.05 --lambda-proj 0.5 --lambda-gamma 1.0 \
    --no-obstacles
CKPT_F8=$(ls -t checkpoint/figure8_*.pt | head -1)
python validate_periodic.py --ckpt "$CKPT_F8" --T 30.0 --dt 0.05 --n-starts 8

echo ">> [3/3] circle + obstacle on the rim"
python train_periodic.py --shape circle --radius 1.0 --n-per-cycle 200 --n-cycles 3 \
    --x-noise 0.03 --K 6 --hidden-dim 128 --omega 1.0 \
    --n-epochs 8000 --lr 1e-3 \
    --alpha 0.05 --lambda-proj 0.5 --lambda-gamma 1.0 \
    --alpha-cbf 1.0 --cbf-n-iter 2 --h-cap 1.0 \
    --lambda-cbf-proj 0.1 \
    --obs-centers 1.0 0.0 --obs-radii 0.25
CKPT_OBS=$(ls -t checkpoint/circle_*acbf*.pt 2>/dev/null | head -1)
python validate_periodic.py --ckpt "$CKPT_OBS" --T 25.0 --dt 0.05 --n-starts 8

echo "All done. See ./results/ for training curves, fields, and rollouts."
