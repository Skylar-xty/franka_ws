---
title: "Stable, Safe Imitation of Neural ODEs"
subtitle: "Theoretical foundation, reachability machinery, and per-system implementations"
author: "Project summary — InvarianceNODE / iflow"
date: "2026-05-02"
---

# Part I — Theoretical Foundation

The whole project sits on the framework laid out in *Stable, Safe Imitation of Neural ODEs*. This part summarizes that framework before the implementation tracks.

## 1. Problem statement

We have demonstrations $\{(x_i, \dot x_i)\}_{i=1}^N \subset \mathbb{R}^D$ converging to an attractor $x^*$, and a fixed obstacle set $\mathcal{O} = \{(c_j, r_j)\}_{j=1}^M$ (centres + radii). We want to learn a vector field $f_\theta : \mathbb{R}^D \to \mathbb{R}^D$ such that the closed-loop $\dot x = f_\theta(x)$ satisfies, for **every** $x \in \mathbb{R}^D$:

$$\nabla V_\phi \cdot f_\theta \,+\, \alpha\,V_\phi \;\le\; 0 \qquad\text{(CLF — stability)}$$
$$\nabla h_j \cdot f_\theta \,+\, \alpha_h\,h_j \;\ge\; 0,\qquad \forall j \qquad\text{(CBF — safety)}$$

Both constraints must hold **by construction** during training and inference, while $f_\theta$ still imitates the demonstrations. Here $V_\phi$ is a learnable Lyapunov function and $h_j(x) = \|x - c_j\|^2 - r_j^2$ are the per-obstacle pointwise safety functions.

## 2. The two projections (closed form)

### 2.1 CLF projection — Manek-Kolter

For any candidate vector field $\hat f$, the CLF projection
$$\boxed{\;\pi_{\text{CLF}}(\hat f) \;=\; \hat f \,-\, \nabla V \cdot \frac{\mathrm{ReLU}\bigl(\nabla V^\top \hat f + \alpha V\bigr)}{\|\nabla V\|^2}\;}$$
returns the **closest** vector to $\hat f$ (in $\ell^2$) that satisfies $\nabla V^\top \cdot + \alpha V \le 0$. Single linear inequality → KKT closed form.

### 2.2 CBF projection — multi-obstacle

For $M$ obstacle constraints simultaneously:
$$\boxed{\;\pi_{\text{CBF}}(f) \;=\; f \,+\, \sum_{j=1}^M \nabla h_j \cdot \frac{\mathrm{ReLU}\bigl(-(\nabla h_j^\top f + \alpha_h\,h_j)\bigr)}{\|\nabla h_j\|^2}\;}$$
This applies a correction *per obstacle* whose constraint is currently violated; correction magnitudes are non-negative and aligned with $\nabla h_j$ (outward).

## 3. Composition — `SafeNeuralODE` forward pass

Each projection by itself enforces only its own constraint. Their composition cycles between feasibility sets, in the spirit of **Projection Onto Convex Sets (POCS)**:

$$\boxed{\;f(x) \;=\; \bigl(\pi_{\text{CBF}} \circ \pi_{\text{CLF}}\bigr)^{n_{\text{iter}}}\!\bigl(\hat f(x)\bigr)\;}$$

```
function FORWARD(x; θ, φ, x*, O, α, α_h, h_cap, n_iter):
    f ← f_θ(x)                                  ▷ raw network
    for k = 1, …, n_iter do
        f ← π_CLF(x, f, V_φ, x*, α)
        f ← π_CBF(x, f, O, α_h, h_cap)
    end for
    return f
```

Default $n_{\text{iter}} = 2$. Because the **last** operation is CBF, the safety constraint is exact at the output for any $n_{\text{iter}} \ge 1$.

## 4. Single-stage joint training

$f_\theta$ and $V_\phi$ are trained **simultaneously** on the demonstrations:

$$\boxed{\;\mathcal{L} \;=\; \mathcal{L}_{\text{task}} \,+\, \lambda_V\,\mathcal{L}_{\text{proj}}^V \,+\, \lambda_H\,\mathcal{L}_{\text{proj}}^h \,+\, \lambda_s\,\mathcal{L}_{\text{smooth}} \,+\, \lambda_{vc}\,\mathcal{L}_{vc}\;}$$

| Term | Definition | Purpose |
|---|---|---|
| $\mathcal{L}_{\text{task}}$ | $\|f_{\text{proj}}(x_i) - \dot x_i\|^2$ | Imitate demos *through* the projection |
| $\mathcal{L}_{\text{proj}}^V$ | $\|\Delta f_{\text{CLF}}(\hat f)\|^2$ | Shape raw $\hat f$ to already be CLF-feasible |
| $\mathcal{L}_{\text{proj}}^h$ | $\|\Delta f_{\text{CBF}}(\hat f)\|^2$ | Shape raw $\hat f$ to already be CBF-feasible |
| $\mathcal{L}_{\text{smooth}}$ | $\mathrm{ReLU}\bigl(V(x_i + \epsilon\dot x_i) - V(x_i)\bigr)$ | $V_\phi$ decreasing along demonstration directions |
| $\mathcal{L}_{vc}$ | kNN-weighted $\|f(x_{\text{off}}) - v_{\text{nn}}\|^2$ | Tangent-velocity copy at off-demo samples |

Penalties drive POCS toward a **1-step fixed point**: in the limit, raw $\hat f$ is already feasible and the projection is the identity. So training time projection iterations don't waste capacity, and inference time projection costs essentially zero.

## 5. Backward reachability — what $V$ should be

The classical Hamilton-Jacobi reachability value is
$$V(x, t) \;=\; \min_{\tau \in [0, t]}\,\max_u\, h\bigl(x(\tau)\bigr).$$

For infinite time, $V(x) = V(x, \infty) = \min_{\tau \in [0, \infty)} \max_u h(x(\tau))$ is the stationary solution of
$$\min\bigl[\,h(x) - V(x),\;\; \nabla V(x)^\top \dot x + \gamma\,V(x)\,\bigr] \;=\; 0,$$
but this stationary $V$ has nasty properties — discontinuities, level-set flatness — that make it hard to learn with a neural network.

### 5.1 Two simplifications make the problem tractable

1. **No control variable** (autonomous dynamics). The $\max_u$ disappears:
$$V(x) \;=\; \min_{\tau \in [0,\infty)}\,h\bigl(x(\tau)\bigr).$$
2. **Lyapunov exponential stability** $\Rightarrow$ trajectory reaches an $\eta$-neighbourhood of $x^*$ in **finite** time $T_{\text{fin}}$, after which it stays there. So
$$\boxed{\;V(x, \infty) \;\approx\; V(x, T_{\text{fin}}) \;=\; \min_{\tau \in [0,\,T_{\text{fin}}]}\,h\bigl(x(\tau)\bigr)\;}$$
exactly when $\eta$ is below the obstacle's safety margin.

**Insight 1.** Show invariance for $T_{\text{fin}}$ ⇒ invariance forever.

### 5.2 Exponential-stability bookkeeping

By Stage-1 construction, $\dot V_\phi \le -\alpha V_\phi$ and $c_1\|x\|^2 \le V_\phi(x) \le c_2\|x\|^2$, with $c_1$ a parameter of choice and $c_2$ fixed by the trained network. The time to reach the $\eta$-ball is
$$\boxed{\;T_{\text{fin}}(x) \;=\; \frac{2}{\alpha}\,\ln\!\Bigl(\sqrt{c_2/c_1}\,\|x\|\,/\,\eta\Bigr)\;}$$

### 5.3 Lyapunov-shadow decomposition

Pick $V_{\text{crit}}$ as the value of $V_\phi$ at any point on the obstacle boundary. Lyapunov monotonicity gives the diagram:

- **Inside the basin** ($V_\phi(x) < V_{\text{crit}}$): the trajectory cannot reach a $V_\phi$-level above $V_{\text{crit}}$, hence cannot reach the obstacle. **No collision possibility**, and $V$ collapses to closed-form (the trajectory's $h$ stays bounded below by Lyapunov decay).
- **Outside the basin** ($V_\phi(x) > V_{\text{crit}}$): the trajectory could still pass near the obstacle. **$V(x)$ requires rollout-based learning**.

**Insight 2.** Need to ensure safety only for points in the rollout region. Sample heavy there for learning $V(x)$.

## 6. Training and inference for $V$

**Training set.** Sample $x$ in the rollout region. Roll out the projected $f_\theta$ until $\|x(\tau) - x^*\| < \eta$ or $\tau = T_{\text{fin}}$. Record $\min_\tau h(x(\tau))$. Data pair: $(x,\;\min_\tau h(x(\tau)))$.

**Loss.** Plain MSE.

**Modifications.** kNN smoothing, variance penalization, or a Sobolev penalty on $\nabla V$ — for stable training and continuous $\nabla V$ (which is what the inference QP actually consumes).

**Inference QP.** Add a single linear constraint $\dot V(x) \ge \beta V(x)$ to the projection QP:
$$\min_u\,\tfrac12\|u\|^2 \quad\text{s.t.}\quad \nabla V(x)^\top \bigl(f(x) + u\bigr) \;\ge\; -\gamma\,V(x)$$
with the same closed-form solution
$$u^*(x) \;=\; \nabla V \cdot \frac{\bigl[-\gamma V - \nabla V^\top f\bigr]_+}{\|\nabla V\|^2}.$$

---

# Part II — Implementation tracks in this repository

The framework above is realized across several systems with different complexity. Each track answers the same questions — *what is $V$? what is $\nabla V$? how does the QP look?* — but with different machinery for the inner reachability minimization.

## 7. Family overview

| Track | System | $V$ computation | $\nabla V$ |
|---|---|---|---|
| **A. Linear DS** | $\dot x = A(x-x^*)$, $A$ Hurwitz | grid + Newton on transcendental $g'$, or closed-form quadratic for $A=-\alpha I$ | envelope, $J=e^{A\tau^*}$ |
| **B. Spiral DS** | $A = \begin{bmatrix}-\sigma & \omega\\ -\omega & -\sigma\end{bmatrix}$ | grid + Newton with $\tau$-warm-start | envelope, $J=e^{-\sigma\tau^*}R(-\omega\tau^*)$ |
| **C. Eflow** | learned $\psi$ + radial latent $\dot y = -y/\|y\|$ | closed-form 1-D projection in latent | autograd through clamped $\tau^*$ |
| **D. LASA Stage 1+2** | NODE + ICNN Lyapunov + supervised SIREN $V_\theta$ | offline rollout (Region B) + closed-form $h$ (Region A) | autograd $\nabla V_\theta$ + closed-form $\nabla h$ |
| **E. HOCBF** (Xiao 2023) | NODE with parameter-modification QP | high-order CBF on $h$ directly | analytic Lie derivatives |
| **F. Polyhedral** (stochastic) | ImitationFlow latent SDE | MC + sigmoid surrogate over reach-tube rectangle | autograd via envelope theorem |

The first three are **online (training-free)** — they exploit closed-form flows. The fourth is the **paper headline pipeline** with offline supervised regression realising the framework of Part I. The fifth is the original ICML-2023 baseline. The sixth is a new **stochastic** extension layered on top of ImitationFlow.

---

# 8. Track A — Linear DS  (`linear/online_hjb.py`)

**Setting.** $\dot x = A(x-x^*)$, $A$ Hurwitz. Closed-form trajectory: $\phi_\tau(x) = x^* + e^{A\tau}(x - x^*)$.

**Stage-1 collapse.** Pick $Q\succ 0$, solve $A^\top P + PA = -Q$ for $P\succ 0$. Then $V_\phi(x) = (x-x^*)^\top P (x-x^*)$ satisfies $\dot V_\phi \le -\alpha V_\phi$ with $\alpha = \lambda_{\min}(Q)/\lambda_{\max}(P)$ and the sandwich $c_1\|x-x^*\|^2 \le V_\phi \le c_2\|x-x^*\|^2$ ($c_1=\lambda_{\min}(P),\;c_2=\lambda_{\max}(P)$).

**Time-to-equilibrium.** $T_{\text{fin}}(x_0) \le (2/\alpha)\ln(\sqrt{\kappa(P)}\,\|x_0-x^*\|/\eta)$.

**Inner argmin.** Solve $g'(\tau) = 2(\phi_\tau - x_{\text{obs}})^\top A(\phi_\tau - x^*) = 0$ on $[0, T_{\text{fin}}]$ via grid (K=200–300) + Newton (3–4 iters).

**Pure-decay closed form.** When $A = -\alpha I$, substitute $u = e^{-\alpha\tau}$:
$$g(\tau) = au^2 + bu + c,\quad a = \|x_0-x^*\|^2,\;b = 2(x_0-x^*)^\top(x^*-x_{\text{obs}}),\;c = \|x^*-x_{\text{obs}}\|^2 - r^2.$$
Vertex $u^* = \mathrm{clip}(-b/(2a), e^{-\alpha T_{\text{fin}}}, 1)$, $\tau^* = -\log u^*/\alpha$.

**Envelope gradient.** $\nabla_x V = (e^{A\tau^*})^\top (\phi_{\tau^*} - x_{\text{obs}})/\|\phi_{\tau^*} - x_{\text{obs}}\|$.

---

# 9. Track B — Spiral DS  (`spiral/online_hjb.py`)

**Setting.** 2-D rotation+contraction:
$$A = \begin{bmatrix}-\sigma & \omega\\ -\omega & -\sigma\end{bmatrix},\qquad e^{A\tau} = e^{-\sigma\tau}R(-\omega\tau),\qquad R(\theta) = \begin{bmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{bmatrix}.$$
Lyapunov collapses to $V_\phi(x) = \|x-x^*\|^2$, $\alpha = 2\sigma$, $c_1 = c_2 = 1$. So $T_{\text{fin}}(x_0,\eta) = (1/\sigma)\log(\|x_0-x^*\|/\eta)$ (equality, not bound).

**Inner argmin.** With $r_0 = \|x_0-x^*\|$, $d = \|x_{\text{obs}}-x^*\|$, $\psi = \theta_0 - \theta_{\text{obs}}$:
$$g(\tau) \;=\; r_0^2 e^{-2\sigma\tau} \,-\, 2 r_0 d\,e^{-\sigma\tau}\cos(\omega\tau - \psi) \,+\, d^2 - r^2.$$
Stationarity:
$$\sigma r_0\,e^{-\sigma\tau} \;=\; d\,\bigl[\sigma\cos(\omega\tau-\psi) + \omega\sin(\omega\tau-\psi)\bigr].$$
Transcendental — grid + Newton with $\tau$-warm-start across rollout steps to keep the optimizer on the same local-minimum branch (the rotation generates multiple minima per period).

**Envelope gradient.** $\nabla_x V = e^{-\sigma\tau^*} R(-\omega\tau^*)^\top (\phi_{\tau^*} - x_{\text{obs}})/\|\phi_{\tau^*} - x_{\text{obs}}\|$.

---

# 10. Track C — Euclideanizing Flow (deterministic)  (`euclideanizing_flows/online_hjb_latent.py`)

**Setting.** A trained bijective map $\psi: \mathbb{R}^2 \to \mathbb{R}^2$ (BijectionNet, 10 RFFN coupling blocks) and a latent flow
$$\dot y = -y/\|y\|, \qquad y(\tau) = y_0\cdot\max(1 - \tau/L, 0),\qquad L = \|y_0\|.$$
Origin shifted so $y^* = 0$ in latent.

**Obstacle pushforward.** Sample task-space boundary $\partial B(y_c, r)$, push through $\psi$, fit a smallest-enclosing circle $(y_c^{\text{lat}}, r_y)$ in latent.

**Closed-form latent V.** With $\hat e = y_0/L$ and $\delta = y_0 - y_c^{\text{lat}}$:
$$\tau^*(y_0) \;=\; \mathrm{clip}(\hat e^\top\delta,\;0,\;L),\qquad V(y_0) \;=\; \|y_0 - \tau^*\hat e - y_c^{\text{lat}}\| - r_y.$$
PyTorch's `clamp` is autograd-friendly; the envelope theorem is implicit.

**Latent CBF, then $\psi^{-1}$.** The QP is solved in latent, integrated, then the trajectory is mapped back via $\psi^{-1}$ for plotting.

---

# 11. Track D — LASA Stage 1 + Stage 2  (`lasa/`)

This is the **paper headline pipeline** for LASA handwriting demos and the direct realisation of Part I.

## 11.1 Stage 1 — joint NODE + ICNN Lyapunov  (`stage1.py`)

The Manek–Kolter projection from §2.1 is applied at the **architecture level**:
$$f_\theta(x) \;=\; \hat f(x) - \nabla V_\phi \cdot \frac{\bigl[\nabla V_\phi^\top \hat f + \alpha V_\phi\bigr]_+}{\|\nabla V_\phi\|^2}.$$
By construction $\dot V_\phi + \alpha V_\phi \le 0$. The training loss exactly mirrors §4:
$$\mathcal L = \mathcal L_{\text{task}} + s_v\mathcal L_{\text{smooth}} + \lambda_V\mathcal L_{pV} + \lambda_{vc}\mathcal L_{vc}$$
with the kNN velocity-copy and tube-around-demo penalties for stability.

## 11.2 Stage 2 — Lyapunov-shadow decomposition  (`stage2_value.py`)

Per §6.3 the state space splits at $V_{\text{crit}} = V_\phi(x_{\text{critical}})$ where
$$x_{\text{critical}} = x_{\text{obs}} - r\,\hat u, \qquad \hat u = (x^* - x_{\text{obs}})/\|x^* - x_{\text{obs}}\|.$$

- **Region A** (closed-form): $V_\phi(x) < V_{\text{crit}} \Rightarrow V(x) = h(x)$, no learning.
- **Region B** (rollout): $V_\phi(x) \ge V_{\text{crit}} \Rightarrow V(x) = \min_{\tau\in[0,T_{\text{fin}}(x)]} h(\phi_\tau(x))$.

**Training.** Generate $(x, V_{\text{target}})$ pairs offline:
- Region A — $V_{\text{target}} = h(x)$.
- Region B — batched lockstep Euler rollout of projected $f_\theta$ for $T_{\text{fin}}(x) = (2/\alpha)\log(\kappa\|x-x^*\|/\eta)$, take $\min_\tau h$.

Train $V_\theta$ via plain MSE, with **best-val checkpointing** (since $\nabla V_\theta$ degrades faster than $V_\theta$ does on overfit). Default activation: **ReLU** (SIREN's $\omega_0=30$ init proved too high-frequency on this smooth target).

**Inference safety filter.** Region-routed: $V_\phi$ checks region, then either closed-form $V=h$ or $V_\theta$ + autograd. Two QP modes:

*Closed-form CBF with gated class-K restoring term:*
$$u^*(z) = \nabla V \cdot \frac{\bigl[\gamma(\text{buf}-V) - \nabla V^\top f\bigr]_+}{(1/w_{\text{slack}}) + \|\nabla V\|^2}\,\cdot\,\mathbb{1}\{V<\text{buf}\}.$$

*2-constraint slack QP (CBF + auxiliary CLF on $V_\phi$):* analytic 4-case enumeration (no projection / only CBF binds / only CLF binds / both bind).

---

# 12. Track E — HOCBF baseline (Xiao et al. 2023)  (`spiral/train_with_CBFs.py`)

**Setting.** Train a NODE $\dot x = N_\theta(x^3)$ jointly with a high-order CBF QP that modifies the *last-layer weights* to enforce $\dot b + \alpha b \ge 0$ for $b(x) = \|x - x_{\text{obs}}\|^2 - r^2$.

The QP uses `qpth.QPFunction` (batched) during training and `cvxpy` at inference. Constraint is per-obstacle, modification is to a chosen subset of last-layer columns. Original baseline the LASA Stage 2 method is benchmarked against in the paper of Part I.

---

# 13. Track F — Polyhedral reachability for stochastic ImitationFlow  (`iflow/online_polyhedral.py`)

The new track, layered on top of the ImitationFlow paper (Urain et al., IROS 2020).

## 13.1 The setting

ImitationFlow learns a *stochastic* SDE in latent space with a bijective normalizing flow as emission:
$$dz = f_\phi(z)\,dt + \sqrt{Q_\phi}\,dB,\qquad y = h_\theta(z).$$
Two latent dynamics options trained in `examples/train_lasa.py`:

- **TanhStochasticDynamics** (default in the original code): $f_\phi(z) = K_v\tanh(K_p z)$ with $K_p$ fixed at $100\,I$, $K_v$ learned. Saturates almost everywhere; near $z=0$ the linearization is $A = K_v K_p$.
- **LinearStochasticDynamics** (recommended for safety analysis): $f_\phi(z) = A_\phi z$ with $A_\phi$ a learned Hurwitz matrix. Linearization is exact.

**Stationary covariance.**
$$A_\phi\,\Sigma_\infty + \Sigma_\infty\,A_\phi^\top + Q_\phi \;=\; 0 \qquad (\text{continuous-time Lyapunov}).$$

## 13.2 Polyhedral reach tube

Define the chord-aligned frame at the current state $z$:
$$\hat u(z) = -\frac{z}{\|z\|},\qquad \hat v(z) = R_{+90}\hat u,\qquad \sigma_v^2(z) = \hat v^\top\Sigma_\infty\hat v.$$

The reach-tube polyhedron $\mathcal P(z)$ is a *closed rectangle* running from $z$ to the origin with $k\sigma_v$ cross-thickness:

| Face | Normal $n_i$ | RHS $d_i$ | Meaning |
|------|------|------|------|
| 1 | $-\hat v$ | $k\sigma_v$ | top of strip |
| 2 | $+\hat v$ | $k\sigma_v$ | bottom of strip |
| 3 | $+\hat u$ | $0$ | cap at goal end (origin) |
| 4 | $-\hat u$ | $\|z\|$ | cap at start end (passes through $z$) |

Equivalently, $\mathcal P(z) = \{x : |\hat v^\top x| \le k\sigma_v,\;0 \le -\hat u^\top x \le \|z\|\}$.

## 13.3 Monte-Carlo + sigmoid surrogate

For each of $N$ samples $\{x_i\}$ drawn from the obstacle:
$$\text{margin}_i(z) = \min_j\bigl(d_j(z) - n_j(z)^\top x_i\bigr),\qquad \text{soft\_in}_i = \sigma\bigl(\beta\,\text{margin}_i\bigr),$$
$$\boxed{\;V_{\text{MC}}(z) \;=\; -r_y^2 \cdot \frac{1}{N}\sum_{i=1}^N \text{soft\_in}_i \;\in\; [-r_y^2,\,0]\;}$$

- $V_{\text{MC}} = 0$ when no sample sits in the rectangle (or near it).
- $V_{\text{MC}} = -r_y^2$ when the entire obstacle disc is inside the rectangle.
- $1/\beta$ is the transition-zone width; recommended $\beta \approx 1/\sigma_v$.
- $\nabla V_{\text{MC}}$ via autograd through the smooth tensor expressions $n_j(z), d_j(z)$ (samples are constants).

**Sample source: true obstacle (not enclosing circle).** We sample uniformly in the *task-space* disc $B(y_c, r)$ and push each sample through $\psi$:
$$x_i = \psi\bigl(y_c + r\,(\sqrt{u_i}\cos\theta_i,\;\sqrt{u_i}\sin\theta_i)\bigr),\quad u_i\sim U[0,1],\;\theta_i\sim U[0,2\pi).$$
The latent samples are non-uniform in latent area but uniform in *task-space* probability mass — exactly the right measure for a task-space chance constraint.

## 13.4 Stochastic CBF and chance bound

Same closed-form QP. The chance-constraint interpretation (for the linear latent SDE):
$$\Pr\bigl[z(t) \notin \mathcal P(z(t))\bigr] \;\le\; \Phi(-k) \quad\text{per instant.}$$
$k=2 \Rightarrow$ ~2.3% per instant; $k=3 \Rightarrow$ ~0.13%. Asymptotically tight only when $A_\phi$ matches the actual dynamics (LinearStochasticDynamics). Tanh dynamics' transient saturated phase has variance growing linearly, exceeding $\Sigma_\infty$.

## 13.5 Empirical validation

Per IC the rollout machinery produces three curves:
- **Nominal (unfiltered)** — $dz = f_\phi(z)\,dt$, drawn dashed.
- **Filtered deterministic mean** — $dz = (f_\phi + u^*)\,dt$, drawn solid bold.
- **Filtered noisy ensemble** — $dz = (f_\phi + u^*)\,dt + \sqrt{Q_\phi\,dt}\cdot\xi$, drawn solid translucent.

The empirical safe-fraction over the noisy ensemble compared to $1-\Phi(-k)$ verifies the chance bound.

---

# 14. File map

```
linear/online_hjb.py              Track A — Hurwitz linear DS, online HJB
spiral/online_hjb.py              Track B — spiral DS, online HJB
spiral/train_with_CBFs.py         Track E — Xiao et al. HOCBF baseline
euclideanizing_flows/
   online_hjb_latent.py           Track C — eflow, deterministic
lasa/
   stage1.py                      Track D Stage 1 — NODE + ICNN
   stage2_value.py                Track D Stage 2 — supervised SIREN V_θ
   stage2_value_softmin.py        ablation: softmin V (smooth ∇V)
   stage2_value_residual.py       ablation: PDE-residual loss
   stage2_value_knn.py            ablation: kNN supervision
   value_model.py                 V_Net + safety_filter (4-case QP)
   model.py                       NeuralODE + ICNN/PICNN/PosDefICNN/WarpedICNN
iflow/
   examples/train_lasa.py         IFlow training (LASA goto)
   online_polyhedral.py           Track F — stochastic polyhedral CBF
online_hjb_analytic_DS.md         Track A/B design note
polyhedral_reachability_safety.md Track F design note (theory)
Safe_and_Stable_Neural_ODEs__0428.pdf  source paper for Part I
iflow/Imitation.pdf               source paper for ImitationFlow
```

---

# 15. Comparison

| Method | Conservatism | Inference cost | Training | Failure modes |
|---|---|---|---|---|
| HOCBF (Track E) | High (exponential decay only) | $O(1)$ QP | None | Over-conservative |
| Fisac learned $V$ | Medium | $O(1)$ MLP | Bellman residual + $\gamma$ annealing | Deadly triad, $\gamma$ tuning |
| DeepReach | Low | $O(1)$ MLP | PDE residual + time curriculum | Curriculum sensitivity |
| **LASA Stage 2** (Track D) | Low | $O(1)$ MLP | Pure MSE on rollout targets | Rollout cost (one-time) |
| **Online HJB analytic** (A/B/C) | Lowest (exact) | $O(K)$ grid + Newton | None | Multi-min branch switching |
| **Polyhedral stochastic** (F) | Tunable via $k$ | $O(N)$ MC | None | Linearization gap on saturated dynamics |

---

# 16. Key practical knobs

- `--alpha-cbf` ($\gamma$): class-K rate. $1$–$3$ usual. Larger = more aggressive recovery, larger discrete-step jumps.
- `--k-cbf` ($k$): $\sigma_v$ multiplier for the strip half-width. $k=2 \approx 95.4\%$ per-instant chance; $k=3 \approx 99.7\%$.
- `--mc-samples` ($N$), `--mc-beta` ($\beta$), `--mc-source {obstacle, disc}`: MC-mode controls. The "obstacle" source (default) samples from the true mapped obstacle, eliminating the enclosing-circle approximation.
- `--noise-vis-scale`: stress-test the chance bound by amplifying the diffusion in the visualization rollouts.
- For Tanh dynamics, the linearization $A=K_v K_p$ underestimates transient variance — switch to `LinearStochasticDynamics` for tight asymptotic chance bounds.
