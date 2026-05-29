# Online HJB Reachability for Analytic Dynamical Systems

Design note. Specialization of the safe-and-stable neural-ODE method
(`safe_stable_neural_odes_method_new.pdf`) to dynamical systems where the flow
$\phi_\tau$ has a closed form. The Stage-1 ICNN/projection machinery and the
Stage-2 supervised value-function learning both collapse: $V$ becomes a
quadratic, the value function $V(x)=\min_\tau h(\phi_\tau(x))$ is the exact
viscosity solution of the stationary HJ variational inequality, and both can
be computed online at every control step.

Two target systems:

- **Linear DS:** $\dot x = A(x-x^*)$, $A$ Hurwitz.
- **Spiral DS (2-D):** $A = \begin{bmatrix}-\sigma & \omega\\ -\omega & -\sigma\end{bmatrix}$, $\sigma>0$, $\omega\neq 0$. Repo default $\sigma=0.1$, $\omega=2$ (`spiral/train.py:36`).

---

## 1. Stage 1 collapses to a quadratic Lyapunov function

### 1.1 Linear DS

Pick any $Q\succ 0$, solve the continuous Lyapunov equation $A^\top P + PA = -Q$
(unique $P\succ 0$ since $A$ Hurwitz; `scipy.linalg.solve_continuous_lyapunov`).
Then $V(x)=(x-x^*)^\top P(x-x^*)$ gives

| quantity | value |
|---|---|
| $\dot V(x)$ | $-(x-x^*)^\top Q (x-x^*)$ |
| decay rate $\alpha$, $\dot V \le -\alpha V$ | $\alpha = \lambda_{\min}(Q)/\lambda_{\max}(P)$ |
| sandwich $c_1\|x-x^*\|^2 \le V \le c_2\|x-x^*\|^2$ | $c_1=\lambda_{\min}(P),\ c_2=\lambda_{\max}(P)$ |
| GES bound | $\|x(t)-x^*\| \le \sqrt{\kappa(P)}\,\|x_0-x^*\|\,e^{-\alpha t/2}$ |
| time-to-$\eta$ | $T_*(x_0,\eta) \le (2/\alpha)\log\!\big(\sqrt{\kappa(P)}\,\|x_0-x^*\|/\eta\big)$ |

with $\kappa(P) = \lambda_{\max}(P)/\lambda_{\min}(P)$. Sandwich is **global, exact** —
no "bounded operating domain" hedge as in the ICNN case. Convenient recipe:
choose $Q = \alpha P$ to fix a prescribed decay rate.

### 1.2 Spiral DS

$A^\top + A = -2\sigma I$, so $P=I$, $Q = 2\sigma I$. Then

$$V(x) = \|x-x^*\|^2,\qquad \dot V = -2\sigma V,\qquad \alpha = 2\sigma,\qquad c_1=c_2=1.$$

GES bound is tight: $\|x(t)-x^*\| = \|x_0-x^*\|\,e^{-\sigma t}$.
Time-to-$\eta$ is **equality**: $T_*(x_0,\eta) = (1/\sigma)\log(\|x_0-x^*\|/\eta)$.

### 1.3 Closed-form trajectory

For both:

$$x(t) \;=\; x^* + e^{A(t-t_0)}(x_0-x^*).$$

For the spiral, $A = -\sigma I + \omega J$ with $J=\bigl[\begin{smallmatrix}0&1\\-1&0\end{smallmatrix}\bigr]$, $J^2=-I$:

$$e^{At} \;=\; e^{-\sigma t}\bigl(\cos(\omega t)\,I + \sin(\omega t)\,J\bigr) \;=\; e^{-\sigma t}\,R(-\omega t).$$

Polar form (centred at $x^*$): $r(t)=r_0 e^{-\sigma t}$, $\theta(t) = \theta_0 - \omega t$.
Complex form: $z(t) = z_0\,\exp((-\sigma - i\omega)t)$.

The Lyapunov projection layer
$f = \hat f - \nabla V \cdot \mathrm{ReLU}(\nabla V^\top \hat f + \alpha V)/\|\nabla V\|^2$
is a **no-op** on the nominal $\hat f(x) = A(x-x^*)$ because
$\nabla V^\top \hat f = -2(x-x^*)^\top P(x-x^*) Q\, \cdots \le -\alpha V$ already.
No imitation learning, no ICNN, no projection layer needed.

---

## 2. Stage 2 value function in closed form

### 2.1 Definition and HJ-VI

Safety function $h(x) = \|x - x_{\text{obs}}\| - r$, safe set $\{h\ge 0\}$.
The viability value function

$$V(x_0) \;=\; \min_{\tau\in[0,\,T_*(x_0)]} h(\phi_\tau(x_0))$$

is the unique viscosity solution of the stationary HJ variational inequality

$$\min\bigl\{\;\nabla V(x)^\top f(x),\;\; h(x)-V(x)\;\bigr\} \;=\; 0.$$

Either $V(x)=h(x)$ (Region A: minimum is now) or $\nabla V^\top f = 0$
(Region B: minimum is in the future, value is locally invariant along $f$).
This is exactly the residual the safe-stable note suggests as an *optional*
PDE-consistency regularizer for $V_\theta$ (§1.5.5,
`torch.min(H, h_val - V)`). With analytic $\phi_\tau$ the relation is satisfied
**by construction**, no regularizer needed.

The Lyapunov-derived horizon $T_*(x_0)$ guarantees the minimum is attained on a
finite interval, so the formulation is well-posed.

### 2.2 Spiral: 1-D transcendental minimization

With $r_0=\|x_0-x^*\|$, $d_{\text{obs}}=\|x_{\text{obs}}-x^*\|$, $\psi=\theta_0-\theta_{\text{obs}}$:

$$g(\tau) \;=\; \|x(\tau)-x_{\text{obs}}\|^2 - r^2
\;=\; r_0^2 e^{-2\sigma\tau} \;-\; 2 r_0 d_{\text{obs}}\,e^{-\sigma\tau}\cos(\omega\tau-\psi) \;+\; d_{\text{obs}}^2 - r^2.$$

Stationarity $g'(\tau)=0$:

$$\sigma r_0\,e^{-\sigma\tau} \;=\; d_{\text{obs}}\bigl(\sigma\cos(\omega\tau-\psi) + \omega\sin(\omega\tau-\psi)\bigr).$$

Transcendental — solve with grid + Newton on $[0, T_*]$. Multiple local minima
are possible because of the rotation; dense grid initialization is safer than
single-point Newton.

### 2.3 Pure-decay linear ($A=-\alpha I$): closed-form quadratic in $u=e^{-\alpha\tau}$

$$\|x-x_{\text{obs}}\|^2 - r^2 \;=\;
\underbrace{\|x_0-x^*\|^2}_{a}u^2
\;+\; \underbrace{2(x_0-x^*)^\top(x^*-x_{\text{obs}})}_{b}u
\;+\; \underbrace{\|x^*-x_{\text{obs}}\|^2-r^2}_{c}.$$

With $u\in[u_{\min},1]$, $u_{\min}=e^{-\alpha T_*}$:

$$u^\star = \mathrm{clip}\bigl(-b/(2a),\, u_{\min},\, 1\bigr),
\qquad V(x_0) = \sqrt{c - b^2/(4a)} - r \quad\text{if interior}.$$

No grid, no Newton — full closed form for $V$ and $\nabla V$.

### 2.4 General linear: sum of complex exponentials

Eigendecompose $A=U\Lambda U^{-1}$, let $w=U^{-1}(x_0-x^*)$, $v=U^{-1}(x^*-x_{\text{obs}})$:

$$\|x(\tau)-x_{\text{obs}}\|^2 = \sum_{i,j} (\bar U^\top U)_{ij}\bigl(w_i e^{\lambda_i\tau}+v_i\bigr)\overline{\bigl(w_j e^{\lambda_j\tau}+v_j\bigr)}.$$

1-D smooth, not quadratic. Same grid+Newton strategy as the spiral.

---

## 3. Online control loop

No offline training, no dataset generation, no NN. Each control step:

```
input: state x, goal x*, obstacle (x_obs, r), DS (A or σ,ω), tolerance ε

1. T_star  = (1/σ) · log(‖x - x*‖ / ε)            # spiral
   T_star  = (2/α) · log(√κ(P) · ‖x - x*‖ / ε)    # linear
2. τ_grid  = linspace(0, T_star, K)                # K ≈ 100-300
3. φ_grid  = analytic_flow(x, τ_grid)              # vectorized closed form
4. h_grid  = ‖φ_grid - x_obs‖ - r
5. τ_★     = argmin(h_grid)                        # coarse argmin
6. τ_★     = newton_refine(τ_★, g'(τ)=0, 2-3 iters)
7. V       = ‖φ(τ_★) - x_obs‖ - r
8. ∇_x V   = (∂φ_τ/∂x at τ_★)ᵀ · (φ(τ_★)-x_obs)/‖φ(τ_★)-x_obs‖    # envelope
9. project (closed form, single linear constraint):
   if ∇V·f ≥ 0:  apply f(x)
   else:         δ = ∇V · ReLU(-∇V·f) / ‖∇V‖²
                 apply f(x) + δ
10. integrate one step Δt; goto 1.
```

Step 8 uses the envelope theorem: at $\tau^\star$, $\nabla_x V(x) = \nabla_x h(\phi_{\tau^\star}(x))$, and
$\partial\phi_\tau/\partial x = e^{A\tau}$ is closed form
($e^{-\sigma\tau}R(-\omega\tau)$ for the spiral).

Step 9 is the Manek–Kolter projection formula re-applied at the safety level —
no QP solver call needed when there's a single safety constraint.

### 3.1 Cost (2-D, $K=200$)

| step | flops |
|---|---|
| analytic flow over grid | $\sim 2K$ trig/exp |
| h evaluation | $K$ vector subtracts + norms |
| Newton refine | 3 evals of $g, g'$ |
| envelope $\nabla V$ | $O(1)$ |
| projection | 4 mults |

CPU: tens of microseconds per step. GPU: launch-overhead-bound below ~1k
states. Real-time at any reasonable control rate.

### 3.2 Pure-decay linear is even cheaper

Steps 2–6 collapse to one line (§2.3). Step 8 is closed-form. Step 9 unchanged.

---

## 4. Failure modes and mitigations

1. **Multiple local minima in $\tau$ (spiral only).** With $\omega \ne 0$, the
   trajectory may pass near the obstacle more than once on the way in. Single
   Newton from $\tau=0$ misses outer minima.
   - *Mitigation:* grid search with $K$ large enough that angular spacing
     $\omega T_*/K < \pi$. For repo values $\sigma=0.1,\omega=2,\varepsilon=10^{-3}$,
     $T_* \approx 60$, so $K\ge 200$ keeps spacing under ~0.6 rad.

2. **$\nabla V$ jumps when $\tau^\star$ switches between minima.** At states
   where two local minima are tied, $\nabla V$ is multi-valued; the envelope
   formula picks one branch and the next step picks the other → chatter in the
   safety correction $\delta$.
   - *Warm start:* track $\tau^\star_{\text{prev}}$ and warm-start Newton from
     it. Stays on the same branch as long as it remains a local min.
   - *Smooth min:* replace $\min_\tau$ with a soft min
     $-\frac{1}{\beta}\log\sum e^{-\beta\,h(\phi_\tau)}$ for $\beta\gg 1$.
     Slightly conservative ($V_\beta \le V$) but $C^\infty$ in $x$.

3. **$\nabla V$ near obstacle boundary.** The envelope expression involves
   $1/\|\phi(\tau^\star)-x_{\text{obs}}\|$, which blows up when the trajectory
   grazes the obstacle. Practical guard: use the squared form
   $\tilde V(x) = \min_\tau (\|\phi-\text{obs}\|^2 - r^2)$ for the QP, which
   has the same zero set and a smooth gradient. The "metres" interpretation
   is lost but the safety guarantee is unchanged.

4. **Spiral with $\omega \gg \sigma$.** Many revolutions before convergence,
   so $T_*$ is long and grid resolution requirements grow. For very rotational
   regimes consider:
   - Adaptive grid: dense around the most recent $\tau^\star$, sparse elsewhere.
   - Closed-form *all* local-minima enumeration via the transcendental
     stationarity equation §2.2 (each period of $\omega\tau$ contributes at
     most a bounded number of stationary points; can be enumerated in closed
     form using Lambert-W or fixed-point iteration per period).

---

## 5. Trade-off vs. offline learning

| | offline (SIREN $V_\theta$, §1.5 of safe-stable) | online (analytic) |
|---|---|---|
| training cost | hours per shape | zero |
| dataset generation | ODE rollouts, minutes-hours | none |
| per-step cost | 1 MLP fwd + 1 autograd bwd, ~10 µs | 200-pt grid + Newton, ~30-50 µs |
| approximation error | nonzero, depends on training | exact viscosity solution |
| handles new obstacle without retraining | only if $x_{\text{obs}}$ is a network input | yes, recompute on the fly |
| debugging | opaque NN | every quantity inspectable |

For the spiral and linear baselines the online version is the natural
choice. Same wall-clock per step, exact, no training pipeline, no
generalization gap. The offline version earns its keep only in higher
dimensions where the inner $\partial\phi_\tau/\partial x$ matrix-vec gets
expensive, or when amortizing over many obstacles via state augmentation.

---

## 6. Why these baselines matter for the project

1. **Ground truth for $V_\theta$ in LASA.** Train SIREN $V_\theta$ on a spiral
   or linear DS where the analytic $V$ is exact. Compare $V_\theta$ vs $V$
   pointwise — isolates value-function-learning error from any Stage-1
   learning error in the LASA pipeline.

2. **No-rollout training data.** Even if a learned $V_\theta$ is desired (e.g.
   for $(x, x_{\text{obs}})$-augmented inputs), generate the supervision
   analytically. Eliminates the §1.5.2 ODE-solver bottleneck for these cases.

3. **Fully closed-form safe-stable controller as paper baseline.** Strongest
   "no learning needed" version of the method, on systems where Stage 1 itself
   collapses. Useful contrast against the LASA Stage-1 + Stage-2 pipeline.

---

## 7. Suggested implementation layout

```
spiral/
  online_hjb.py         # online loop §3, spiral DS
  analytic_V.py         # spiral g(τ), g'(τ), envelope ∇V
  test_online_vs_gt.py  # rollout under projection, compare with closed-form
linear/                 # new directory
  online_hjb.py
  analytic_V.py         # general linear (eigendecomp) + pure-decay closed form
  test_online_vs_gt.py
```

Shared utilities (Lyapunov solve, projection, grid+Newton) factor cleanly into
a small module reusable by both.
