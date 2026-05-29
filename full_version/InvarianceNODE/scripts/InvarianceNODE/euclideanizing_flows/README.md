SDSEF: Stable Dynamical System Learning Using Euclideanizing Flows
===================================================
SDSEF is a dynamical system or policy learning approach with global asymptotic stability guarantees.
For details, checkout our [publication](https://arxiv.org/pdf/2005.13143.pdf) in L4DC 2020.

This library is an implementation of SDSEF in pytorch.

SDSEF is being developed by [Asif Rana](mailto:asif1253@gmail.com) and [Anqi Li](mailto:anqil4@cs.washington.edu).

Prerequisites
------
- python >= 2.7
- PyTorch >= 1.5.0
- numpy
- matplotlib
- scipy


Running
------

All commands are run from this directory (`.../InvarianceNODE/euclideanizing_flows`).
The local `euclideanizing_flows/` package is importable automatically when run
from here; if you hit a `ModuleNotFoundError`, run `pip install -e .`.

### 1. Train (produces `models/<shape>.pt`)

```bash
# train a LASA shape (default --data-name is Leaf_2)
python main.py --data-name SShape
```

- Key hyperparameters are set inside `main.py`: `epochs=5000`, `no_cuda=True`
  (CPU only), `rffn` coupling layers, `num_blocks=10`, with early stopping
  (`stopping_thresh=250`).
- Outputs:
  - model    → `models/<shape>.pt`
  - vector field / contour plots → `plots/<shape>_vector_field.pdf`,
    `plots/<shape>_contour_plot.pdf`

### 2. Online HJB latent safety filter (Application 3 figures)

Loads a trained checkpoint, deforms a task-space obstacle into latent space,
builds a closed-form value function `V`, and runs a CBF-QP safety filter in the
latent space, mapping the result back to task space via ψ⁻¹.

```bash
# default: SShape, obstacle r=0.05 at the midpoint of demo 0
python online_hjb_latent.py

# choose shape / obstacle radius / obstacle location along the demo
python online_hjb_latent.py --data-name JShape --obs-r 0.08 --obs-loc 0.4
```

Arguments:

| flag | default | meaning |
|------|---------|---------|
| `--data-name` | `SShape` | LASA shape; needs a trained `models/<name>.pt` |
| `--obs-r`     | `0.05`   | task-space obstacle radius |
| `--obs-loc`   | `0.5`    | obstacle position as a fraction `[0,1]` along demo 0 (0=start, 1=goal) |

Outputs (written to `results_online_hjb_latent/`):
  - `<shape>_value_field.png` — value function `V` and `∇V` over latent space
  - `<shape>_latent.png`      — latent + task-space obstacle-avoidance rollouts

> The shape passed to `online_hjb_latent.py` must already be trained, e.g.
> `python main.py --data-name JShape` before `python online_hjb_latent.py --data-name JShape`.


Citing
-----

If you use SDSEF in an academic context, please cite the following publication:

```
[1]
@article{rana2020euclideanizing,
  title={Euclideanizing Flows: Diffeomorphic Reduction for Learning Stable Dynamical Systems},
  author={Rana, Muhammad Asif and Li, Anqi and Fox, Dieter and Boots, Byron and Ramos, Fabio and Ratliff, Nathan},
  journal={2nd Conference on Learning from Dynamics and Control (L4DC)},
  year={2020}
}
```

Questions & Bug reporting
-----

Please use Github issue tracker to report bugs. For other questions, please contact [Asif Rana](mailto:asif1253@gmail.com) or [Anqi Li](mailto:anqil4@cs.washington.edu).

License
-----

SDSEF is released under the MIT license, reproduced in the file LICENSE in this directory.
