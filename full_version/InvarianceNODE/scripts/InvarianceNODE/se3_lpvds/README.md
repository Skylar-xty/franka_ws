# SE(3) Linear Parameter Varying Dynamical Systems for Globally Asymptotically Stable End-Effector Control



| [Paper](https://arxiv.org/abs/2403.16366) | [Video](https://youtu.be/vdYUHrybR0U) |



This is the codebase for SE(3) Linear Parameter Varying Dynamical Systems, or SE(3) LPV-DS. To use this code, please follow the instruction below to pull the required dependencies including the [LPV-DS](https://github.com/SunannnSun/lpvds) and [quaternion-DS](https://github.com/sunan-sun/quaternion_ds.git), which are the modules for position and orientaion planning/control respectively. See examples below for the time evolutions of running SE(3) LPV-DS on controling robot arms to perform real-world tasks.

<p align="center">
  <img src="imgs/image.png"  height="450" style="vertical-align:middle;">
</p>


## Usage

### 1. Create a Virtual Environment

It is recommended to use a virtual environment with Python >= 3.9. You can create one using [conda](https://docs.conda.io/en/latest/):

```bash
conda create -n venv python=3.9
conda activate venv
```

### 2. Install Dependencies

Install the required Python packages and dependencies:

```bash
pip install -r requirements.txt
vcs import . < dependency.yaml
```

### 3. Run the Code

Edit `main.py` to select your dataset and run:

```bash
python main.py
```



## HJ-Reachability Safety Filter

The package `src/safety` adds the Hamilton-Jacobi-Bellman (HJB) safety
certificate of *"HJB-derived safety certificate and safe control of Dynamical
Systems"* (Xia & Vats, MEAM 623) on top of the learned position DS. The DS
proposes a nominal end-effector velocity `v = f(p)`; the filter minimally edits
it so the closed-loop motion provably stays inside a safe set, while staying as
close as possible to the learned motion.

**Forward-reachability value function.** Instead of an instantaneous control
barrier, the certificate looks *ahead along the DS flow*: from a state `p` it
rolls the (nominal) dynamics forward and records the worst (closest) signed
distance to the unsafe set over the entire future trajectory,

```
V(p) = min_{tau in [0, T_fin]} h( phi_tau(p) )            (Eq. 2 in the paper)
```

(implemented as a differentiable soft-min over a numerical rollout, since the
LPV-DS has no closed-form flow). Because the LPV-DS is globally asymptotically
stable, every rollout reaches the attractor in finite `T_fin`, so `V` is
well-defined. `V(p) >= 0` certifies that the *whole future trajectory* stays
safe — not just the current point.

**Certified convergence-time horizon `T_fin` (paper slide 3).** The look-ahead
time need not be guessed. The LPV-DS is certified by the quadratic Lyapunov
function `V_lyap(e) = e^T P e` (`e = p - p*`) learned during DS optimisation,
with each linear piece satisfying `A_k^T P + P A_k <= -eps I`. Since the mixing
weights are a partition of unity, this gives a *global* exponential rate

```
V_lyap_dot <= -alpha V_lyap ,   alpha = min_k lambda_min(-(A_k^T P + P A_k)) / lambda_max(P)
```

and hence the paper's bound (with `c1 = lambda_min(P)`, `c2 = lambda_max(P)`)

```
T_fin(p) = (2/alpha) * log( sqrt(c2/c1) * ||p - p*|| / eta ) .
```

Unlike the neural-ODE case, every constant is read straight off the trained
model — nothing is estimated. `compute_T_fin(pos_ds, p, eta)` returns it, and
passing `pos_ds=...` to `ReachabilityValueFunction` caps each rollout at this
per-start-point `T_fin` automatically (see Usage below).

**Min-norm CBF-QP.** The filter enforces the HJB invariance condition
`V_dot >= -gamma V` via

```
min ||v - v_nom||^2   s.t.   <grad V, v> >= -gamma V ,   ||v|| <= v_max (optional)
```

solved in closed form for one active constraint, otherwise by `cvxpy`
(`mosek`) with a dependency-free Hildreth-dual fallback. `grad V` is obtained by
finite-differencing the rollout, which captures the flow sensitivity
`d phi_tau / d p`.

### Usage

```python
from src.safety import (SphereObstacle, box_interior,
                        ReachabilityValueFunction, HJBSafetyFilter,
                        make_pos_flow)

# 1) signed-distance primitives h_j  (obstacles, workspace box)
obstacles = [SphereObstacle(center=[0.4, 0.0, 0.3], radius=0.1, margin=0.02)]
walls     = box_interior(lower=[-1, -1, 0.0], upper=[1, 1, 1.2])

# 2) HJ reachability value function V(p) rolled out along the learned DS.
#    Pass pos_ds to use the certified T_fin horizon (slide 3); the attractor is
#    then taken from the DS and `horizon` is only an absolute safety cap.
flow = make_pos_flow(se3_obj.pos_ds, dt)
V = ReachabilityValueFunction(obstacles + walls, flow, rollout_dt=dt,
                              pos_ds=se3_obj.pos_ds, horizon=10.0, beta=50.0)

# 3) min-norm HJB filter  ->  every se3_obj._step / sim is now filtered
se3_obj.attach_safety_filter(HJBSafetyFilter(V, gamma=5.0, v_max=None))
```

`gamma` trades off how closely the EE may approach the unsafe set (larger = less
conservative); `beta` is the soft-min sharpness (scale to your workspace). When
`pos_ds` is given the look-ahead is the certified `T_fin(p)` and `horizon` acts
only as an absolute cap (a warning fires if `T_fin` ever exceeds it, i.e. the
whole-future guarantee is truncated — raise `horizon` to restore it). Omit
`pos_ds` to use `horizon` directly as a fixed look-ahead window (the choice in
`main_safety.py`, which deliberately stays on-manifold). Set
`safety_filter=None` (default) to recover the original DS. The attractor must be
inside the safe set, otherwise the spec is infeasible — set `v_max` to keep
commands bounded.

### Demos / tests

```bash
python main_safety.py            # self-contained toy demo (no extra deps)
python main_safety.py --se3      # full SE(3) LPV-DS with an obstacle
python src/safety/test_hjb_filter.py   # reachability + forward-invariance checks
```

## Reference

If you find this code useful for you project, please consider citing it.

```
@INPROCEEDINGS{10801844,
  author={Sun, Sunan and Figueroa, Nadia},
  booktitle={2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)}, 
  title={SE(3) Linear Parameter Varying Dynamical Systems for Globally Asymptotically Stable End-Effector Control}, 
  year={2024}
}
```

## Contact

Contact: [Sunan Sun](https://sunan-sun.github.io/) (sunan@seas.upenn.edu)
