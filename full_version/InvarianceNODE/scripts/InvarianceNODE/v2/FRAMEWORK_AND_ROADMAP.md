# v2 Framework: Summary and Research Roadmap

> Internal working document. Tracks (i) what the v2 codebase actually does today,
> (ii) candidate innovation directions for a publishable extension, and
> (iii) how each direction positions against the closest related work
> (Xiao 2023, Nawaz 2024).

---

## 0. TL;DR

**Today**: `lasa/v2/` is a single-stage imitation-learning pipeline for Neural ODEs that
enforces stability (CLF) and safety (CBF) **by construction** via *analytic
half-space projection* — no QP at training or inference. Two extensions exist:
moving obstacles ([dynamic_obstacle/](dynamic_obstacle/)) and phase-conditioned
periodic motion ([periodic_node/](periodic_node/)).

**Tomorrow**: three orthogonal directions to push novelty without colliding
with Nawaz 2024 / Xiao 2023:

- **B1** Phase-conditioned NODE for periodic / non-attractor motions (implemented, needs experiments)
- **C1** Inverse CBF — learn the barrier `h_θ` from demonstrations alone
- **HJB series** Replace ellipsoidal CBF with Hamilton-Jacobi reachability

---

## 1. Existing Framework

### 1.1 Problem setup

Given LASA-style demonstrations `{(x_i, ẋ_i)}_{i=1..N}` with attractor `x*` and
optional obstacles `O = {(c_j, r_j)}`, jointly learn

```
f_θ : ℝᴰ → ℝᴰ          (vector field)
V_φ : ℝᴰ → ℝ_{≥0}      (Lyapunov function — WarpedICNN)
```

such that the closed-loop `ẋ = f_θ(x)` satisfies:

- **CLF**:  `∇V_φ · f_θ + α V_φ ≤ 0`     (stability to `x*`)
- **CBF**:  `∇h_j · f_θ + α_h h_j ≥ 0` for all `j`   (safety in `{h ≥ 0}`)

where `h_j(x) = Σᵢ ((x_i - c_{j,i}) / r_{j,i})² - 1` is an ellipsoidal barrier.

### 1.2 Analytic projection (the core technical contribution)

Both constraints are **linear in `f`**, so the feasible set per constraint is a
half-space. The projection of `f̂` onto each half-space has closed form:

```
CLF:  f ← f̂ - ∇V · ReLU(∇V · f̂ + α V) / ‖∇V‖²
CBF:  f ← f  + ∇h · ReLU(-(∇h · f + α_h h)) / ‖∇h‖²       (per obstacle)
```

`SafeNeuralODE` ([model_safe.py](model_safe.py)) composes them sequentially as
`n_iter × (π_CLF; π_CBF)`. **No QP is solved at any point** — this is the
differentiating property vs Xiao 2023, Nawaz 2024, Ames 2017, Opt-ODENet.

Optional **bounded barrier** `h̃ = min(h, h_cap)` localizes CBF action to a
neighborhood of each obstacle (zero correction outside `{h ≤ h_cap}`).

### 1.3 Joint single-stage training

Loss in [train_inline.py](train_inline.py):

```
L = L_task + smooth_v · L_smooth + λ_V · L^V_proj + λ_H · L^h_proj  + λ_vc · L_vel_copy
```

| Term | Meaning |
|---|---|
| `L_task` | `‖f_proj(x_i) - ẋ_demo‖²` — regression against unmodified demo velocities |
| `L_smooth` | `ReLU(V(x+ε ẋ_demo) - V(x))` — Lyapunov decreasing on demo tangent |
| `L^V_proj` | Squared CLF correction magnitude (soft-pressure on raw `f̂`) |
| `L^h_proj` | Squared CBF correction magnitude (soft-pressure on raw `f̂`) |
| `L_vel_copy` | k-NN velocity-copy from demos to off-demo tube samples |

**Penalty-shaping knobs** (calibrated empirically): `cbf_penalty_box_scale`,
`penalty_mask_active`, `penalty_warmup_epochs`, `cbf_penalty_h_min`,
`h_cap`, `off_demo_tube_radius`, `lambda_vel_copy`.

Each one has a documented purpose; together they form an empirical playbook
that turns the projection from "diverges" to "beats vanilla MLP".

### 1.3.1 Algorithmic specification (pseudocode)

Four short algorithms capture the entire v2 method. They formalize §1.2 and §1.3.

#### Algorithm 1 — Analytic CLF projection

```
function PROJECT_CLF(x, f̂, V_φ, x*, α):
    V    ← V_φ(x; x*)                         # Lyapunov value (≥ 0, =0 at x*)
    ∇V   ← ∂V_φ(x; x*) / ∂x        (autograd)
    slack ← ∇V · f̂ + α · V                    # ≤ 0 iff feasible
    viol  ← ReLU(slack)
    return f̂ − ∇V · viol / max(‖∇V‖², ε)      # one half-space projection
```

After this step, `∇V · f + α V ≤ 0` holds by construction. No QP solve.

#### Algorithm 2 — Analytic CBF projection (bounded barrier `h̃`)

```
function PROJECT_CBF(x, f, {(c_j, r_j)}_{j=1..M}, α_h, h_cap):
    Δ ← 0
    for j = 1, …, M:
        h_j   ← Σ_i ((x_i − c_{j,i}) / r_{j,i})² − 1        # ellipsoidal h
        if h_j > h_cap:                                     # outside cap
            continue                                        #   → ∇h̃_j = 0, skip
        ∇h_j  ← 2 (x − c_j) / r_j²
        h̃_j  ← min(h_j, h_cap)
        slack ← ∇h_j · f + α_h · h̃_j                       # ≥ 0 iff feasible
        viol  ← ReLU( −slack )
        Δ     ← Δ + ∇h_j · viol / max(‖∇h_j‖², ε)
    return f + Δ                                            # corrections summed
```

After this step, `∇h_j · f + α_h h_j ≥ 0` holds for every active `j` simultaneously
when `n_iter` (Algorithm 3) is sufficient — see §4.1 POCS analysis for when one pass suffices.

#### Algorithm 3 — `SafeNeuralODE` forward pass

```
function FORWARD(x; θ, φ, x*, obstacles, α, α_h, h_cap, n_iter):
    f̂ ← f_θ(x)                       # raw network
    f ← f̂
    for k = 1, …, n_iter:                                    # POCS-style iteration
        f ← PROJECT_CLF(x, f, V_φ, x*, α)
        f ← PROJECT_CBF(x, f, obstacles, α_h, h_cap)
    return f
```

`n_iter = 2` is empirically sufficient on every LASA shape we have tried.
Inference cost: `n_iter` projection rounds × O(M) per round.

#### Algorithm 4 — Joint single-stage training

```
function TRAIN(demos {(x_i, ẋ_i)}_{i=1..N}, obstacles, hyperparameters):
    initialize θ (f_θ), φ (V_φ)
    for epoch = 1, …, N_epochs:
        # ---- (a) Task loss on the PROJECTED output ----
        f_proj_i ← FORWARD(x_i; θ, φ, x*, obstacles, α, α_h, h_cap, n_iter)
        L_task   ← (1/N) Σ_i ‖f_proj_i − ẋ_i‖²

        # ---- (b) Off-demo samples for soft penalties ----
        x_off    ← Uniform(demo_box)                        # optionally tube-restricted
        x_obs    ← Uniform(box around each obstacle)        # for L_pH

        # ---- (c) Soft penalties: shape RAW f̂ to be projection-friendly ----
        L_pV     ← (1/|S|) Σ_{x ∈ S} ‖f̂(x) − PROJECT_CLF(x, f̂(x), V_φ, x*, α)‖²
                   over S = demo ∪ x_off
        L_pH     ← analogous with PROJECT_CBF over demo ∪ x_obs (drop h ≪ 0 pts)

        # ---- (d) Optional Lyapunov smoothness on demo tangent ----
        L_smooth ← (1/N) Σ_i ReLU( V_φ(x_i + ε ẋ_i; x*) − V_φ(x_i; x*) )

        # ---- (e) Optional kNN velocity-copy for off-demo direction signal ----
        v_nn(x)  ← demo velocity at the nearest demo point to x
        w(x)     ← exp(−‖x − x_nn‖² / σ_vc²)
        L_vc     ← (Σ_{x ∈ x_off} w(x) ‖f_θ(x) − v_nn(x)‖²) / Σ_{x ∈ x_off} w(x)

        # ---- (f) Combined loss ----
        L_total  ← L_task
                 + smooth_v · L_smooth
                 + λ_V(t) · L_pV                          # warmup-ramped
                 + λ_H(t) · L_pH                          # warmup-ramped
                 + λ_vc  · L_vc

        update (θ, φ) ← (θ, φ) − η · ∇_(θ,φ) L_total       # Adam

    return θ, φ
```

The single-stage joint loss simultaneously trains `f_θ` to (i) imitate
demos through the projection, (ii) be CLF/CBF-feasible on the raw network so
the projection acts as near-identity, and (iii) maintain Lyapunov decrease
along demo tangents. The hyperparameters `(λ_V, λ_H, σ_vc, ε, …)` and the
sample-shaping knobs (mask-active, warmup, h_min cutoff, tube radius) are the
"penalty playbook" calibrated empirically — see [train_inline.py](train_inline.py).

#### Phase-conditioned variant (B1, see §3.1)

Lifts state to `(x, ϕ) ∈ ℝᴰ × S¹` with phase rate `ϕ̇ = ω₀`. The CLF
slack acquires one extra term:
```
slack_CLF ← ∇_x V · f̂ + ω₀ · ∂V/∂ϕ + α · V       # ∂V/∂ϕ via autograd
```
Everything else unchanged: PROJECT_CBF, training loop, POCS iteration. See
[periodic_node/model_periodic.py](periodic_node/model_periodic.py).

---

### 1.4 Existing extensions

#### `dynamic_obstacle/` — moving obstacles

For time-varying obstacle center `c(t)` with velocity `ċ(t)`:
```
h(x, t) = ‖(x - c(t)) / r‖² - 1,  ∂h/∂t = -∇h · ċ(t)
```
CBF condition becomes `∇h · (f - ċ) + α h ≥ 0`. Same closed-form projection,
slack shifted by `-∇h · ċ`. Inference-only (loads pretrained checkpoint).

Files: [dynamic_obstacle/dynamic_cbf.py](dynamic_obstacle/dynamic_cbf.py),
[dynamic_obstacle/test_dynamic.py](dynamic_obstacle/test_dynamic.py).

#### `periodic_node/` — phase-conditioned periodic motion (B1, see §3.1)

Lifts state to `(x, ϕ) ∈ ℝᴰ × S¹`. Learnable Fourier limit cycle
`γ_θ : S¹ → ℝᴰ`. Phase-locked Lyapunov `V(x, ϕ) = W(x - γ_θ(ϕ))`.
Closed-form CLF projection still applies with phase term in the slack.

Files: [periodic_node/model_periodic.py](periodic_node/model_periodic.py),
[periodic_node/train_periodic.py](periodic_node/train_periodic.py),
[periodic_node/validate_periodic.py](periodic_node/validate_periodic.py),
[periodic_node/data_periodic.py](periodic_node/data_periodic.py).

### 1.5 Empirically validated experiments

| Setting | File / dir | Status |
|---|---|---|
| LASA 2D, single obstacle, hard-mode CBF | [train_inline.py](train_inline.py) + [results/](results/) | done |
| LASA 3D | [3d/](../3d/) | done |
| Moving obstacle inference (any motion fn) | [dynamic_obstacle/](dynamic_obstacle/) | done |
| Phase-conditioned periodic (circle / figure-8 / lemniscate) | [periodic_node/](periodic_node/) | implemented, experiments pending |
| Penalty-shape sweep on Sshape | scattered logs | partial |

### 1.6 Closest related work

| | Xiao 2023 (ICML) | Nawaz 2024 (ICRA) | Miao 2025 (L4DC, Opt-ODENet) | v2 |
|---|---|---|---|---|
| Projection | QP at every step on parameters/inputs | Runtime QP filter on top of NODE | **Differentiable QP layer** in forward pass | **Analytic closed-form** in forward pass |
| Stability | Auxiliary CLF stabilizing parameter dynamics | Implicit via convergence to virtual targets | CLF in *loss* (soft) | **Joint task-driven CLF in projection (hard)** |
| Safety | (HO)CBF via QP on parameters or inputs | Standard Ames-2017 CBF-QP at runtime | CBF inside QP (hard) | **CBF in same analytic projection** |
| Setting | Autonomous + controlled NODE | Imitation + control | Model-based optimal control (controlled) | **Autonomous imitation only** |
| Demonstrations | Not required | Required | **Not required** | Required |
| Periodic motion | Not directly | ✓ via virtual targets | Not addressed | ✓ via phase-conditioning (B1) |
| Real robot | Walker, AV | Franka | Toy / sim only | Not yet |

→ v2's identity: **specialized to autonomous imitation, where the smaller scope
unlocks closed-form analytic projection that broader frameworks can't have**.

### 1.7 Detailed comparison vs Opt-ODENet (Miao et al., L4DC 2025)

Opt-ODENet ([arxiv 2504.17139](https://arxiv.org/abs/2504.17139)) is the closest
*architectural* analogue to v2 — both put a "constraint-enforcing layer" inside
the Neural ODE forward pass, both combine CLF and CBF for stability + safety.
But the design choices and target settings are systematically different:

#### Where they overlap

- Both **embed the safety constraint inside the network's forward pass** (rather
  than as a runtime filter as in Nawaz 2024 or Ames-style CBF-QP).
- Both train with **adjoint-method gradients flowing through the constraint layer**.
- Both target **stability + safety simultaneously**, not just one.
- Both are positioned as alternatives to the Xiao-2023 IP framework that operates
  on neural-ODE *parameters*; both work on the *output* (vector field or input).

#### Where they diverge

| Axis | Opt-ODENet | v2 |
|---|---|---|
| **Constraint layer** | Differentiable QP (cvxpylayers / qpth style) | Analytic half-space projection (closed-form) |
| **CLF placement** | Soft term in *loss* | Hard projection *and* soft loss penalty |
| **CBF placement** | Hard inside QP | Hard in analytic projection |
| **Class-𝒦 function** | Learnable (α(·) is part of the network) | Fixed scalar gain α |
| **Problem framing** | Model-based optimal control: known dynamics + cost, learn controller | Imitation: learn vector field from (x, ẋ) demos |
| **Demo requirement** | None (objective is task cost, not imitation) | Required (objective is `‖f − ẋ_demo‖²`) |
| **Inference cost** | QP solve per step (≈ 5–50 ms on small problems) | MLP forward + analytic ops (≈ 1 ms) |
| **Scalability with `n_obs`** | O(n_obs²) or worse (QP) | O(n_obs) (per-obstacle half-space sums) |
| **Differentiability** | Through KKT conditions (implicit-function theorem) | Trivial — projection is just `relu` + linear ops |
| **Theory carried over from CBF lit.** | Yes (uses Ames-style QP formulation directly) | Partial — CBF feasibility holds, but POCS analysis is new (§4.1) |
| **Open-source** | Yes (referenced in proceedings) | This codebase |

#### Where v2 wins

1. **Speed**: 10–100× faster inference. Opt-ODENet's QP solve is the bottleneck;
   v2 has none. This matters most for high-frequency control (>200 Hz) and
   for many-obstacle scenes (`n_obs ≥ 5`).
2. **Multi-obstacle scaling**: v2's analytic projection is *linear* in obstacle
   count; QP is at least quadratic. v2 stays feasible and fast; QP-based
   methods hit infeasibility or wall-clock budget.
3. **No QP infeasibility risk**: when the joint CLF + CBF half-spaces are
   dense, QP can return infeasible (or rely on slack heuristics). v2's
   iterative analytic projection handles this gracefully via `n_iter` POCS-style
   alternation, with a clean detection mechanism for empty intersection
   (planned, §4.1).
4. **Imitation as a first-class setting**: Opt-ODENet has no notion of
   demonstration data; if you have `(x, ẋ)` demos, v2 uses them directly,
   Opt-ODENet doesn't.

#### Where Opt-ODENet wins

1. **Generality**: Opt-ODENet covers controlled systems with cost-based
   optimal control. v2 is restricted to autonomous imitation. The two cover
   different problem classes.
2. **Learnable class-𝒦 function**: lets the CBF gain adapt per state.
   v2 uses a fixed α; this is a cheap incremental extension if needed but
   not currently in the framework.
3. **Established QP machinery**: leverages all CBF-QP literature directly
   without re-deriving feasibility / convergence properties. v2 needs its
   own POCS-style analysis (§4.1) to establish equivalents.

#### Positioning paragraph (drop into method or related-work)

> Opt-ODENet (Miao et al., 2025) is the closest architectural cousin to our
> approach: both place the safety/stability constraint inside the NODE forward
> pass and propagate gradients through it. We make two design departures.
> First, we replace the differentiable QP with an *analytic half-space
> projection* — the autonomous imitation setting reduces both CLF and CBF to
> single half-spaces in `f`-space, so closed-form projection (with `n_iter`
> POCS-style iteration for joint feasibility) is exact and 10–100× faster
> than QP. Second, we treat *both* CLF and CBF as hard projection constraints
> rather than putting the CLF in the loss, which provides Lyapunov decrease
> *by construction* during training rather than only asymptotically. The
> trade-off is scope: Opt-ODENet handles cost-based optimal control of
> controlled systems; we restrict to autonomous imitation, which is the
> regime where the analytic projection is tight.

#### Required experiments to substantiate the comparison

- **Direct speed benchmark**: re-implement (or call open-source) Opt-ODENet on
  identical LASA configurations, plot inference wall-clock vs `n_obs`.
- **Joint-feasibility stress test**: configure CLF and CBF half-spaces to
  near-intersect, show v2's iterative projection converges; report Opt-ODENet
  QP solve status (feasible / slack-relaxed / failed).
- **Quality**: at equal Task MSE on demos, report safety violation rates and
  imitation error, both in-distribution and OOD initial conditions.

This comparison is the cornerstone of any claim that v2's analytic
projection is a *contribution*, not just an engineering shortcut. Without it,
reviewers will assume Opt-ODENet covers v2 as a special case.

---

## 2. Why we should not add control input `u`

Adding control-affine actuation `ẋ = f₀(x) + g₀(x) u` would directly collide
with Nawaz 2024 (Franka, controlled, QP), Xiao 2023's `walker` experiment,
**and especially Opt-ODENet (Miao 2025), whose entire framework is
controlled-system QP-CBF**. In multi-input space (`m ≥ 2`), single CBF + multi-input
no longer admits a single-half-space projection — analytic projection
degenerates to QP, removing v2's only non-overlapping advantage.

**Decision**: keep v2 strictly autonomous. Innovate by deepening the
autonomous setting in directions Nawaz 2024, Xiao 2023, and Opt-ODENet 2025
do not touch.

---

## 3. Innovation directions for a publishable paper

### 3.1 B1 — Phase-conditioned NODE (implemented, experiments TODO)

**Problem solved**: Nawaz 2024's only clear advantage over v2 was handling
*periodic / non-attractor* motions. v2 (and SEDS / CLF-DM lineage) all assume
a single attractor `x*` and CLF `V(x) → 0` only there.

**Method**:

1. Lift state to `(x, ϕ) ∈ ℝᴰ × S¹`. Phase dynamics `ϕ̇ = ω₀` (fixed for now).
2. Parametrize the limit cycle as a Fourier series:
   ```
   γ_θ(ϕ) = a₀ + Σ_{k=1..K} a_k cos(kϕ) + b_k sin(kϕ),     K = 6–10
   ```
3. Phase-locked Lyapunov: `V(x, ϕ) = W(x − γ_θ(ϕ))`, W = WarpedICNN, target=0.
4. CLF condition becomes
   ```
   dV/dt + α V = ∇_x V · f − ω₀ ∇_x V · γ'(ϕ) + α V ≤ 0
   ```
   which is **linear in `f`** with an extra slack term `−ω₀ ∇_x V · γ'(ϕ)`.
   Analytic projection identical in form to static v2.
5. CBF on `x`-space obstacles is unchanged.

**Loss**:
```
L = ‖f_proj(x, ϕ) − ẋ_demo‖² + λ_γ ‖γ_θ(ϕ_i) − x_i‖² + λ_V L^V_proj + λ_H L^h_proj
```
The `L_γ` term explicitly fits γ to the demo cycle; `L^V_proj` is the
phase-aware CLF correction penalty.

**Implementation**: [periodic_node/](periodic_node/) — done.

**Pending experiments**:
- Synthetic limit cycles (circle / ellipse / figure-8 / lemniscate) with x_noise → recovery rate, basin of attraction
- Periodic-LASA (`periodicize_lasa`): wrap a non-periodic LASA shape into
  start → goal → start, train v2-B1, compare against Nawaz's runtime virtual-target approach (re-implement their baseline if needed)
- Add obstacle on the rim → CLF + CBF coexist on a periodic system
- Long-horizon stability: run 50 cycles, measure cycle drift

**Novelty positioning**: SEDS / CLF-DM / Manek 2019 / v2 all stuck at attractors;
Nawaz handles periodic via runtime trick. **B1 is the first method that
represents periodic structure inside the network's function class with
formal CLF stability of the limit cycle**.

**Target venue**: ICRA / RAL / L4DC.

---

### 3.2 C1 — Inverse CBF: learn `h_θ` from demonstrations alone

**Problem**: All current CBF-NODE methods (Ames 2017, Xiao 2023, Nawaz 2024,
v2) **assume the unsafe set is given** as analytic geometry or labeled states.
In practice, demonstrations *implicitly* avoid certain regions; the unsafe
set is latent.

**Method**: jointly learn `(f_θ, V_φ, h_θ)` where `h_θ : ℝᴰ → ℝ` is a neural
barrier whose `{h_θ ≥ 0}` super-level set will be discovered from demos.

**Loss**:
```
L = L_task + λ_V L^V_proj + λ_h L^h_proj
  + λ_+  L^{h+}      # demos must be in safe set
  + λ_-  L^{h-}      # anti-samples must be unsafe
  + λ_TV L_TV(h_θ)   # smoothness
```

| Term | Definition |
|---|---|
| `L^{h+}` | `mean ReLU(margin − h_θ(x_demo))` |
| `L^{h-}` | `mean ReLU(h_θ(x_anti) + margin)` |
| `L_TV` | `mean ‖∇h_θ‖²` or `‖∇²h_θ‖²` |
| `L^h_proj` | v2 CBF correction magnitude, with `∇h` from autograd on `h_θ` |

**Anti-sample sources** (combine 1 + 3 by default):

1. **Distance-from-demo weighting**: sample uniformly in workspace, weight by `1 − exp(−d²_to_demo / σ²)`. Far points → likely anti-samples.
2. **Adversarial inner loop**: `x* = argmax_x [h_θ(x) − β · d_to_demo(x)]`. Points where `h_θ` thinks safe but demos avoid.
3. **User-provided sparse anti-demos**: 5–10 short trajectories of "do not go here". High-quality anchors.
4. **GAN-style game**: `h_θ` discriminates; `f_θ` generates rollouts that should fall in `{h ≥ 0}`. Riskier — saved for future work.

**Architecture**:

```python
class LearnedBarrierFunction(nn.Module):
    def __init__(self, dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

    def grad(self, x):
        x = x.requires_grad_(True)
        h = self(x)
        gh, = torch.autograd.grad(h.sum(), x, create_graph=True)
        return h, gh
```

The v2 CBF projection step uses `(h, ∇h)` from autograd instead of the
closed-form ellipsoidal expression — everything else is identical.

**Validation experiments**:

| Experiment | Metric |
|---|---|
| LASA Sshape with hidden ground-truth obstacle, train without telling network | IoU(`{h_θ ≤ 0}`, `O_true`); compare to v2-with-known-h baseline |
| Multi-obstacle: 3 separated obstacles | Does `h_θ` discover 3 disjoint unsafe islands? |
| Partial demos (50%) | Robustness of recovery |
| `λ_TV` sweep | Avoid h overfitting demo |
| `h_θ` capacity sweep | Trade-off between expressivity and overfit |

**Novelty positioning**: Inverse-CBF formulation has not been attempted in
the v2 / Nawaz / Xiao / Ames / NCBF / PNCBF lineage. Bridges to inverse-RL /
inverse-OC literature, broadening audience.

**Target venue**: CoRL / L4DC / RAL — independent paper potential.

**Risk**: loss balancing (λ_+, λ_-, λ_TV, anti-sample strategy) is the main
炼丹 surface; needs careful ablations to make the contribution defensible.

---

### 3.3 HJB / Reachability series — replace ellipsoidal CBF with HJ value function

**Motivation**: ellipsoidal `h` is *conservative* (the true safe set is
generally a strict superset of `{h ≥ 0}`). HJ reachability gives the
**exact** safe / unsafe partition by solving a Hamilton-Jacobi-Bellman PDE,
at the cost of offline computation.

**Key fact**: a (correctly signed) HJ value function `V_HJ(x, t)` *is* a CBF.
v2's analytic projection layer takes any `(h, ∇h)` regardless of how `h` is
obtained. So plugging HJ into v2 is a clean substitution — projection
machinery is unchanged.

#### 3.3.1 Path A — Offline HJ + v2 (low-risk, easy first cut)

1. Pre-compute `V_HJ` on a grid using `optimized_dp` / `helperOC` for each
   LASA obstacle configuration (LASA 2D: 50×50 grid, seconds; 3D: ~100k
   cells, minutes).
2. Fit a small MLP `h̃_θ` to the grid (or use bilinear interpolation).
3. Use `h̃_θ` as the barrier in v2's CBF projection — autograd gives `∇h̃_θ`.

**Wins**:
- Demos can hug the *true* safe boundary instead of the conservative
  ellipsoid → better imitation quality near obstacles.
- Non-convex / multi-component unsafe sets handled naturally.
- v2's analytic projection and inference speed unchanged.

**Caveats**:
- Pre-computation cost (acceptable in 2D / 3D, infeasible in 6D+).
- Obstacles must be known at training time; no zero-shot to new shapes.

**Implementation sketch**:
```python
class HJBarrier(nn.Module):
    def __init__(self, grid, values, dim=2):
        super().__init__()
        # Either fit MLP, or wrap a torch.functional.grid_sample interpolator.
        ...
    def forward(self, x):
        # bilinear-interpolate value at x
        ...
    def grad(self, x):
        x = x.requires_grad_(True)
        h = self(x)
        gh, = torch.autograd.grad(h.sum(), x)
        return h, gh
```

#### 3.3.2 Path B — Neural HJ + v2 (high-novelty, joint training)

DeepReach-style: train a neural `V_θ(x, t)` to satisfy the HJB PDE residual:
```
L_HJB = E_x | ∂V_θ/∂t + ∇V_θ · f_θ |² + λ_bd E_{x ∈ ∂Unsafe} V_θ²
```
**joint** with v2's `f_θ` learning. Iterate or alternating-optimize:
- Step 1: fix `f_θ`, train `V_θ` on HJB residual + boundary.
- Step 2: fix `V_θ`, run v2 imitation with `h = -V_θ` as barrier.
- Repeat.

Or do simultaneous optimization with a careful loss schedule.

**Wins**:
- Resolves CBF conservatism *and* C1's "obstacle-given" assumption in one stroke.
- Connects two largely disjoint literatures: imitation learning (CLF-DM lineage)
  and HJ reachability (Bansal / Tomlin / Fisac / DeepReach).
- Time-varying naturally (`V_θ(x, t)`) → moving obstacles principled.
- Genuinely novel — neither line has done this combination.

**Risks**:
- Joint training of `(f_θ, V_θ)` is harder to stabilize than v2 alone.
- HJB PDE residual is sensitive to collocation strategy.
- More moving parts → more dials to tune.

**Implementation sketch**:
```python
class NeuralHJBarrier(nn.Module):
    def __init__(self, dim, T_max=5.0, hidden=64):
        super().__init__()
        self.net = MLP(dim + 1, [hidden, hidden, hidden], 1)  # input: (x, t)
    def forward(self, x, t):
        ...

# In the training loop:
def hjb_residual(V_theta, f_theta, x, t):
    x = x.requires_grad_(True); t = t.requires_grad_(True)
    V = V_theta(x, t)
    Vt, = torch.autograd.grad(V.sum(), t, create_graph=True)
    Vx, = torch.autograd.grad(V.sum(), x, create_graph=True)
    f = f_theta(x)                               # current vector field
    return (Vt + (Vx * f).sum(-1)).pow(2).mean()
```

#### 3.3.3 Path C — BRT to goal as global Lyapunov surrogate

Replace heuristic CLF with backward reachable tube to the attractor:
- Compute `BRT_to_goal(t)` = states that can reach `x*` within time `t`.
- Define `V_BRT(x) = inf{t : x ∈ BRT_to_goal(t)}` — exact "time-to-go".
- Constraint: `dV_BRT/dt ≤ -1` (level set decreases at unit rate).

This gives **global** stability (exact basin of attraction) instead of v2's
**local** Lyapunov certificate. Strong theoretical statement.

**Caveat**: `V_BRT` is non-smooth at the boundary; needs viscosity-solution
treatment. Fancier than Path A/B, easier to mess up.

#### 3.3.4 Path D — FRS as demonstration-tube barrier

Use forward reachable set of the demonstration set under bounded perturbation
as a "tube barrier" `h_tube ≥ 0`, in addition to obstacle barriers.

This formalizes v2's existing `off_demo_tube_radius` heuristic — instead of
a hand-tuned tube radius, use the FRS of demos under `‖d‖ ≤ ε` perturbation.

**Wins**:
- Resolves v2's "watershed-routing" failures on Sshape (demos on no-man's-land
  side get pulled by spurious V signal).
- Gives reachability-based **OOD generalization bound**.

**Caveats**:
- Practical FRS computation in 2D is fine; 3D borderline; 6D+ infeasible.

#### Summary of HJB paths

| Path | Effort | Novelty | Risk |
|---|---|---|---|
| A: Offline HJ + v2 | 1 week | Medium | Low |
| B: Neural HJ + v2 (joint) | 4–6 weeks | **High** | Medium-High |
| C: BRT replaces CLF | 3–4 weeks | High (theory) | Medium |
| D: FRS demo tube | 2 weeks | Medium | Low-Medium |

**Recommended sequence**: do **A first** (cheap, useful), then commit to **B
or D** depending on whether you want a methodological flagship (B) or a
practical robustness story (D).

---

## 4. Cross-cutting additions (small but essential)

These are not standalone novelties but are needed for *any* of the above to
land in a top venue.

### 4.1 POCS / Dykstra theoretical analysis

The `n_iter × (CLF; CBF)` iteration is **alternating projection onto two
half-spaces** — classical setting. Provide:
- Linear convergence rate as a function of the angle between `∇V` and `∇h`.
- Sufficient condition for `n_iter = 1` to be exact.
- Detection mechanism for empty intersection (CLF-CBF infeasibility).
- Connection to Dykstra (1983) / Boyle-Dykstra (1986) — gives v2 a
  mathematical pedigree.

This is ~1.5 pages of method + 0.5 pages of proof. **Xiao 2023 doesn't
analyze convergence (their iteration is an IP framework, not POCS); Nawaz
2024 has no convergence theory.** Cheap differentiator.

### 4.2 ISS robust v2

For bounded disturbance `d` with `‖d‖ ≤ ε`, the worst-case CBF condition is
```
∇h · f + α h ≥ ‖∇h‖ · ε
```
Still analytic — slack shifted. Provides a margin-based ISS guarantee.

Add as a new section / experiment ε-sweep. Three lines of code change in the
projection; one paragraph of theorem-statement.

### 4.3 Inference benchmark vs Nawaz-style baseline

Re-implement Nawaz's runtime CBF-QP filter (or use their open-source if
available) on identical LASA configurations. Plot wall-clock vs `n_obs`,
report 10–100× speedup at equal safety / imitation quality. This is the
quantitative cornerstone of the speed claim.

### 4.4 Multi-obstacle and over-constrained stress test

Sweep `n_obs ∈ {1, 3, 5, 10, 20}` and corridor-width settings. Show:
- v2 success rate stays high.
- QP baselines hit infeasibility above some threshold; v2 stays feasible
  thanks to iterative projection (or auto-relaxes via slack).

---

## 5. Suggested paper structure (synthesizing v2 + B1 + selected additions)

A possible "v2 paper" outline:

1. **Introduction** — autonomous imitation with formal stability + safety, why analytic projection.
2. **Background** — Neural ODE imitation (LASA / SEDS / CLF-DM lineage), CBF-QP, Xiao 2023, Nawaz 2024, Opt-ODENet (Miao 2025).
3. **Method**:
   - 3.1 Analytic CLF + CBF projection (v2 core)
   - 3.2 Penalty-shaping for joint training
   - 3.3 Phase-conditioned extension (B1)
   - 3.4 Time-varying obstacles (dynamic_obstacle)
   - 3.5 Robust extension (ISS, §4.2)
4. **Theory**: POCS convergence (§4.1), ISS bound, feasibility conditions.
5. **Experiments**:
   - LASA 2D / 3D, full 26-shape sweep
   - Periodic motions (B1) — circle, figure-8, periodic-LASA
   - Multi-obstacle stress (§4.4)
   - Moving obstacles (dynamic_obstacle)
   - Inference speed vs Nawaz-QP and Opt-ODENet differentiable-QP (§4.3, §1.7)
6. **Discussion** — limits (autonomous only), extensions (HJB, inverse CBF as future work).

This is a tight, scope-coherent paper. Adding C1 or HJB-B would push to a
second paper (or a longer journal version).

---

## 6. Decision checklist for next steps

- [ ] Run B1 experiments (circle, figure-8, periodic-LASA) — already implemented.
- [ ] Implement Nawaz-style baseline for direct speed comparison (§4.3).
- [ ] Multi-obstacle stress test (§4.4) — extend `train_inline.py` CLI, no new code.
- [ ] Decide: HJB Path A (cheap addon) vs B (paper flagship) vs C1 (independent paper).
- [ ] Write POCS proof section (theoretical depth — small effort, high value).
- [ ] Pick venue: ICRA late-breaking / RAL / L4DC / CoRL.

---

## References (informal)

- Xiao et al., "On the Forward Invariance of Neural ODEs", ICML 2023. arXiv:2210.04763.
- Nawaz, Li, Matni, Figueroa, "Learning Complex Motion Plans using Neural ODEs with Safety and Stability Guarantees", ICRA 2024. arXiv:2308.00186.
- Miao, Zhao, Wang, Gatsis, Papachristodoulou, "Opt-ODENet: A Neural ODE Framework with Differentiable QP Layers for Safe and Stable Control Design", L4DC 2025. arXiv:2504.17139.
- Ames et al., "Control Barrier Function Based Quadratic Programs for Safety Critical Systems", IEEE TAC 2017.
- Xiao & Belta, "High-Order Control Barrier Functions", IEEE TAC 2022.
- Manek & Kolter, "Learning Stable Deep Dynamics Models", NeurIPS 2019.
- Khansari-Zadeh & Billard, "Learning Stable Nonlinear Dynamical Systems with Gaussian Mixture Models", IEEE T-RO 2011 (SEDS).
- Boyle & Dykstra, "A method for finding projections onto the intersection of convex sets in Hilbert spaces", 1986.
- Bansal & Tomlin, "DeepReach: A Deep Learning Approach to High-Dimensional Reachability", ICRA 2021.

