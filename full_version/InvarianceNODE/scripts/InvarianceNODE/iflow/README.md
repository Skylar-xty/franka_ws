# Pytorch Implementation of Stable Dynamic Flows (ImitationFlows)
This library provides the models and the learning algorithms for learning deep stochastic stable dynamics by Invertible Flows.
The model is composed by a latent stochastic stable dynamic system and an invertible flow. See [1](https://arxiv.org/abs/2010.13129)

The models and the learning algorithms are implemented in PyTorch.

## Installation
Inside the repository,

```
pip install -r requirements.txt
```

```
pip install -e .
```

## Examples
Examples are placed in the [`examples`](./examples) directory.

<img width="250" align="middle" src="https://github.com/TheCamusean/iflow/blob/main/.assets/rshape.gif">

You can run examples in

#### Toy Dataset
Limit Cycle with  IROS dataset [1] (results are saved in examples/experiments)

```
python examples/train_iros.py 
```

Goto Motions with LASA dataset [2]
```
python examples/train_lasa.py 
```

#### Real Robot Dataset
Goto Motions with pouring dataset
```
python examples/train_pouring.py 
```
Limit Cycle Motions with drumming dataset
```
python examples/train_pouring.py 
```


## Running

All commands are run from the repository root (`.../InvarianceNODE/iflow`).

### 0. Environment setup (once)

A virtual environment is recommended. On Google Drive, place the venv on a local
disk to avoid sync slowdowns.

```bash
# create and activate a virtual environment
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

# install dependencies and the package (editable)
pip install -r requirements.txt
pip install -e .
```

The default `torch` from `requirements.txt` (CPU build) is enough to run
everything; scripts fall back to CPU automatically when no GPU is available.
For GPU support, install the matching CUDA wheel from pytorch.org.

### 1. Train (produces checkpoints)

```bash
python examples/train_lasa.py
```

- Edit `filename` in `examples/train_lasa.py` to pick the LASA shape
  (e.g. `JShape`, `Sshape`, `Sine`).
- Saves `examples/checkpoints/<shape>/latest.pt` every 10 epochs, `epoch{N}.pt`
  every 100 epochs, and `final.pt` at the end.
- Visualizations are written to `examples/plots/<shape>/`.
- On CPU, reduce `nr_epochs` for a quick test run.

### 2. Rollout / visualize

```bash
# default: load examples/checkpoints/<shape>/final.pt,
# write examples/rollouts/<shape>/rollout.png
python examples/rollout_lasa.py --filename JShape

# explicit checkpoint, longer rollout, custom output
python examples/rollout_lasa.py \
    --ckpt examples/checkpoints/JShape/epoch0500.pt \
    --T 2000 \
    --out /tmp/test.png
```

Demonstrations are plotted in blue, generated rollouts in green.

### 3. Safety scripts (polyhedral / radial reachability)

These load a trained checkpoint from step 1, so train the corresponding shape first.

```bash
# Polyhedral reach-tube stochastic safety filter
python online_polyhedral.py --shape Sshape --obs-r 0.05

# Limit-cycle / radial transient
python online_radial_transient.py
```


## Basics

Stable Dynamic Flows, named ImitationFlows in [1], represents a family of neural network architectures, 
which combines a latent stable dynamic system and an invertible neural network(Normalizing Flows).

You can find the set of stable dynamic system models in  [`dynamics`](./iflow/model/dynamics).

For the invertible networks, we have used RealNVP layer [3], Neural Spline Flows [4] and 
Neural ODE [5]. You can find our models in [`flows`](./iflow/model/flows).


### References
[1] Julen Urain, Michele Ginesi, Davide Tateo, Jan Peters. "ImitationFlows: Learning Deep Stable Stochastic 
Dynamic Systems by Normalizing Flows" *IEEE/RSJ International Conference on
Intelligent Robots and Systems.* 2020.[https://arxiv.org/abs/2010.13129](https://arxiv.org/abs/2010.13129)

[2] Khansari-Zadeh, S. Mohammad, and Aude Billard. "Learning stable nonlinear dynamical 
systems with gaussian mixture models." *IEEE Transactions on Robotics* 2011.

[3] Dinh, Laurent, Jascha Sohl-Dickstein, and Samy Bengio. 
"Density estimation using real nvp." *International Conference on Learning Representations* 2016.

[4] Durkan, C., Bekasov, A., Murray, I., & Papamakarios, G. 
"Neural spline flows." *Advances in Neural Information Processing Systems* 2019.

[5] Chen, R. T., Rubanova, Y., Bettencourt, J., & Duvenaud, D. K. 
"Neural ordinary differential equations". *In Advances in neural information processing systems* 2018.

---

If you found this library useful in your research, please consider citing
```
@article{urain2020imitationflows,
  title={ImitationFlows: Learning Deep Stable Stochastic Dynamic Systems by Normalizing Flows},
  author={Urain, Julen and Ginesi, Michele and Tateo, Davide and Peters, Jan},
  journal={IEEE/RSJ International Conference on Intelligent Robots and Systems},
  year={2020}
}
```

_Our Flows library has been highly influenced by the amazing repositories_
 
 https://github.com/bayesiains/nsf
 https://github.com/rtqichen/torchdiffeq
