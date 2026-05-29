# Checkpoints & Rollout

## Training (`train_lasa.py`)

- Saves `examples/checkpoints/<filename>/latest.pt` every validation step (every 10 epochs).
- Saves `epoch{N}.pt` every 100 epochs.
- Saves `final.pt` at the end.
- Each `.pt` contains `state_dict`, the model config (dim / depth / dt / T_to_stable / filename), and the dataset's `mean` / `std` for unnormalization.

## Rollout (`examples/rollout_lasa.py`)

```bash
# default: load examples/checkpoints/Sshape/final.pt,
# write examples/rollouts/Sshape/rollout.png
python examples/rollout_lasa.py

# explicit checkpoint, longer rollout, custom output
python examples/rollout_lasa.py \
    --ckpt examples/checkpoints/Sshape/epoch0500.pt \
    --T 2000 \
    --out /tmp/test.png

# different LASA shape
python examples/rollout_lasa.py --filename Sine
```

It rebuilds the same architecture from the saved config, loads the weights, generates trajectories starting from each demo's initial point, and unnormalizes back to original coordinates before plotting demos (blue) vs rollouts (green).
