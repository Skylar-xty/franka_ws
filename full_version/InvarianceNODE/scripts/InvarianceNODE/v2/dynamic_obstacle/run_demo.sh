#!/usr/bin/env bash
# Demo runs for the moving-obstacle inference test. Replace CKPT with the
# prefix of the checkpoint you want to load (no _ode.pt / _lyapunov.pt).
#
# Pre-requisite: a Stage-1-v2 inline checkpoint in ../checkpoint/, e.g.
#   Sshape_warped_h128_proj_a0.01_e20000_lr0.001_lp0.5_cbf1.0_no1_lph0.1_hcap1.0_mask_wu2000_inline

set -e
cd "$(dirname "$0")"

CKPT="${CKPT:-Sshape_warped_h128_proj_a0.01_e20000_lr0.001_lp0.5_cbf1.0_no1_lph0.1_hcap1.0_mask_wu2000_inline}"
SHAPE="${SHAPE:-Sshape}"
OBS_FRACS="${OBS_FRACS:-0.5}"
OBS_RADIUS="${OBS_RADIUS:-0.08}"
HCAP="${HCAP:-1.0}"

echo ">> [1/3] static (sanity — should match validate.py rollout)"
python test_dynamic.py --shape "$SHAPE" --ckpt-prefix "$CKPT" \
    --obs-fracs $OBS_FRACS --obs-radius "$OBS_RADIUS" \
    --motion static --T 8.0 --dt 0.02 --h-cap "$HCAP"

echo ">> [2/3] linear drift  v=(0.05, 0.0)"
python test_dynamic.py --shape "$SHAPE" --ckpt-prefix "$CKPT" \
    --obs-fracs $OBS_FRACS --obs-radius "$OBS_RADIUS" \
    --motion linear --motion-vel 0.05 0.0 --T 8.0 --dt 0.02 --h-cap "$HCAP"

echo ">> [3/3] circular  R=0.25, omega=1.5"
python test_dynamic.py --shape "$SHAPE" --ckpt-prefix "$CKPT" \
    --obs-fracs $OBS_FRACS --obs-radius "$OBS_RADIUS" \
    --motion circular --motion-radius 0.25 --omega 1.5 \
    --T 8.0 --dt 0.02 --h-cap "$HCAP"

echo ">> [bonus] oscillate  axis=0, A=0.25, omega=2.0"
python test_dynamic.py --shape "$SHAPE" --ckpt-prefix "$CKPT" \
    --obs-fracs $OBS_FRACS --obs-radius "$OBS_RADIUS" \
    --motion oscillate --motion-amp 0.25 --motion-axis 0 --omega 2.0 \
    --T 8.0 --dt 0.02 --h-cap "$HCAP"

echo "All done. See ./results/ for snapshots, overlays, h-curves, JSON reports."
