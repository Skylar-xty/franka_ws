# Polyhedral Reachability Safety Function for Lyapunov-Stable Systems

A reachability-based safety function for autonomous Lyapunov-stable linear dynamical systems, where the trajectory's reachable tube is approximated by a polyhedral strip and obstacle clearance is computed via a closed-form projection QP.

## Setting

Consider a Lyapunov-stable linear latent system
$$\dot{x} = Ax, \qquad x(0) = x_0$$
with all eigenvalues of $A$ having strictly negative real parts. The deterministic mean trajectory is
$$\mu(t) = e^{At}x_0, \qquad t \in [0, T_{\text{fin}}],$$
which spirals/decays from $x_0$ toward the equilibrium at the origin.

For the stochastic version $dx = Ax\,dt + K\,dB$, the trajectory has a stationary covariance $\Sigma_\infty$ satisfying the continuous-time Lyapunov equation
$$A\Sigma_\infty + \Sigma_\infty A^\top + KK^\top = 0,$$
which gives a conservative bound on uncertainty: $\Sigma(t) \preceq \Sigma_\infty$ for all $t$.

We have a circular obstacle in latent space:
$$\mathcal{O} = \{x : \|x - c\| \le r\}.$$

**Goal:** Define a reachability-based safety function $V(x_0)$ that approximates "minimum signed distance to the obstacle along the entire trajectory," computable in closed form.

## Geometric construction

Approximate the curved trajectory by a **strip** running along the chord from $x_0$ to the origin, with width determined by the stochastic uncertainty $\Sigma_\infty$.

### Strip orientation

- **Chord direction:** $\hat u = -x_0/\|x_0\|$ (unit vector pointing from $x_0$ toward origin).
- **Perpendicular direction:** $\hat v = R_{90}\,\hat u$ (90° rotation of $\hat u$).

If $\hat u = (\cos\theta, \sin\theta)$, the chord has slope $A = \tan\theta$. The strip is bounded by:
- Two **parallel lines** of slope $A$, offset by $\pm b$ along $\hat v$.
- One **perpendicular cap line** of slope $-1/A$, passing through the origin.

### Strip width from $\Sigma_\infty$

The perpendicular standard deviation of the stationary distribution is
$$\sigma_v^2 = \hat v^\top \Sigma_\infty \hat v.$$

For a $k\sigma$ safety buffer (e.g., $k = 2$ for ~95.4% per-instant credibility, $k = 3$ for ~99.7%):
$$\boxed{b = k\sigma_v \sqrt{1 + A^2}.}$$

This choice ensures the lines $y = Ax \pm b$ are exactly $k\sigma_v$ away from the chord in perpendicular Euclidean distance.

## Polyhedron definition

| Line | Equation | Half-plane form |
|------|----------|-----------------|
| $L_1$ | $y = Ax + b$ | $-Ax + y \le b$ |
| $L_2$ | $y = Ax - b$ | $Ax - y \le b$ |
| $L_3$ | $y = -x/A$ | $x + Ay \le 0$ |

After normalizing by $\sqrt{1 + A^2}$:
$$\mathbf{n}_1 = \frac{(-A, 1)}{\sqrt{1+A^2}}, \quad \mathbf{n}_2 = \frac{(A, -1)}{\sqrt{1+A^2}}, \quad \mathbf{n}_3 = \frac{(1, A)}{\sqrt{1+A^2}}$$

with right-hand sides
$$d_1 = d_2 = k\sigma_v, \qquad d_3 = 0.$$

Note: $\mathbf{n}_1 = -\hat v$, $\mathbf{n}_2 = \hat v$, $\mathbf{n}_3 = -\hat u$. The polyhedron has a clean intrinsic form:

$$\mathcal{P}(x_0) = \left\{x \in \mathbb{R}^2 :
\begin{array}{l}
-\hat v^\top x \le k\sigma_v \\
\phantom{-}\hat v^\top x \le k\sigma_v \\
-\hat u^\top x \le 0
\end{array}\right\}.$$

This is a **half-strip**: extends along $-\hat u$ direction (from origin past $x_0$ and beyond), bounded by perpendicular thickness $\pm k\sigma_v$ in the $\hat v$ direction, capped at the origin in the $\hat u$ direction.

## Safety function

$$\boxed{V(x_0) = \min_{x \in \mathcal{P}(x_0)} \|x - c\|^2 - r^2}$$

### Interpretation

- $V(x_0) > 0$: obstacle entirely outside the strip; trajectory is safe under chance-constraint $\Pr[\text{collision}] \le \delta$ where $\delta$ is determined by $k$.
- $V(x_0) = 0$: strip tangent to obstacle.
- $V(x_0) < 0$: obstacle penetrates the strip; $\sqrt{r^2 + V}$ is the actual distance from $c$ to the strip, and $r - \sqrt{r^2 + V}$ is the maximum penetration depth (when $V > -r^2$).
- $V(x_0) = -r^2$: obstacle center inside the strip (worst case).

## Solving the inner QP

The inner problem
$$x^*(x_0) = \arg\min_{x \in \mathcal{P}(x_0)} \|x - c\|^2$$
is a **convex projection** onto a 3-constraint polyhedron. Solve by KKT case enumeration with at most 5 candidate points.

### Step 1: Compute signed distances of $c$ from each face

$$s_1 = k\sigma_v - \mathbf{n}_1^\top c = k\sigma_v + \hat v^\top c$$
$$s_2 = k\sigma_v - \mathbf{n}_2^\top c = k\sigma_v - \hat v^\top c$$
$$s_3 = -\mathbf{n}_3^\top c = \hat u^\top c$$

Sign convention: $s_i \ge 0$ means $c$ is on the polyhedron's side of face $i$.

### Step 2: Check if $c \in \mathcal{P}$

If all $s_i \ge 0$: obstacle center is inside strip, $x^* = c$, distance $= 0$, return $V = -r^2$.

### Step 3: Face projections

For each face $i$ with $s_i < 0$:
$$x_i^* = c + s_i\,\mathbf{n}_i, \qquad \|x_i^* - c\|^2 = s_i^2.$$

Add $x_i^*$ to candidates iff feasible against the other two constraints:
$$\mathbf{n}_j^\top x_i^* \le d_j \quad \forall j \ne i.$$

### Step 4: Vertex projections

The polyhedron has two finite vertices (where $L_3$ meets $L_1$ and $L_2$); $L_1 \cap L_2$ are parallel and don't intersect.

**Vertex $V_{13} = L_1 \cap L_3$:** since $\mathbf{n}_1 \perp \mathbf{n}_3$ in this construction,
$$V_{13} = k\sigma_v\,\mathbf{n}_1 = -k\sigma_v\,\hat v.$$

**Vertex $V_{23} = L_2 \cap L_3$:**
$$V_{23} = k\sigma_v\,\mathbf{n}_2 = k\sigma_v\,\hat v.$$

These are the two "corners" of the strip at the equilibrium end, perpendicular distance $k\sigma_v$ from the origin in directions $\pm\hat v$.

For each vertex, add $\|V_{ij} - c\|^2$ to candidates iff feasible against the third constraint.

### Step 5: Take minimum

$$\|x^* - c\|^2 = \min(\text{all feasible candidates}), \qquad V(x_0) = \|x^* - c\|^2 - r^2.$$

## Algorithm pseudocode

```python
def V_safety(x0, c, r, Sigma_inf, k=2.0):
    """
    Reachability-based safety function for Lyapunov-stable linear system
    with stationary covariance Sigma_inf.
    
    Returns V(x0) = (squared distance from obstacle to strip) - r^2.
    V > 0 → safe, V < 0 → potential collision.
    """
    # Strip orientation
    u_hat = -x0 / np.linalg.norm(x0)
    v_hat = np.array([-u_hat[1], u_hat[0]])   # 90° rotation
    sigma_v = np.sqrt(v_hat @ Sigma_inf @ v_hat)
    
    # Face normals (intrinsic form)
    n1, d1 = -v_hat, k * sigma_v
    n2, d2 =  v_hat, k * sigma_v
    n3, d3 = -u_hat, 0.0
    faces = [(n1, d1), (n2, d2), (n3, d3)]
    
    # Signed distances from c
    s = [d - n @ c for n, d in faces]
    
    # Case 0: c inside polyhedron
    if all(si >= 0 for si in s):
        return -r**2
    
    candidates_sq = []
    
    # Face projections
    for i, (n_i, d_i) in enumerate(faces):
        if s[i] < 0:
            x_proj = c + s[i] * n_i
            feasible = all(
                faces[j][0] @ x_proj <= faces[j][1] + 1e-9
                for j in range(3) if j != i
            )
            if feasible:
                candidates_sq.append(s[i]**2)
    
    # Vertex projections (L1∩L3 and L2∩L3 only; L1∥L2)
    for (i, j) in [(0, 2), (1, 2)]:
        n_i, d_i = faces[i]
        n_j, d_j = faces[j]
        # Solve 2x2 linear system
        M = np.array([n_i, n_j])
        rhs = np.array([d_i, d_j])
        try:
            x_vert = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            continue
        # Check feasibility against the third constraint
        k_idx = 3 - i - j
        if faces[k_idx][0] @ x_vert <= faces[k_idx][1] + 1e-9:
            candidates_sq.append(np.linalg.norm(x_vert - c)**2)
    
    d_sq_star = min(candidates_sq)
    return d_sq_star - r**2
```

## Properties

1. **Closed-form computable.** No numerical optimization at runtime — only signed distances, vertex linear solves, and feasibility checks.

2. **Piecewise smooth in $x_0$.** Smooth within each active-set regime; kinks occur when the active set of the inner QP changes (subgradients available at kinks).

3. **Conservative chance constraint.** If $V(x_0) > 0$, the actual stochastic trajectory satisfies $\Pr[z(t) \in \mathcal{O}] \le \Phi(-k)$ at each instant $t$ along the trajectory, modulo chord approximation error.

4. **Differentiable through active set.** Suitable for gradient-based methods (CBF QP filter, learning-based safety filters).

## Approximation analysis

The true reachability-based value function is
$$V_{\text{true}}(x_0) = \min_{t \in [0, T_{\text{fin}}]} h(\mu(t; x_0)),$$
where $\mu(t; x_0)$ is the actual curved trajectory.

This polyhedral construction approximates the curve by its chord and adds a buffer. The buffer must cover:
1. **Stochastic uncertainty** — covered exactly by $k\sigma_v$ for chance-constraint level $\delta = \Phi(-k)$.
2. **Curve-chord deviation** — the deterministic spiral excursion away from the chord.

### When the approximation is tight

- $A$ has only real eigenvalues (no rotation): $\mu(t)$ lies along chord; only stochastic buffer matters.
- Slow rotation, fast contraction: minimal lateral excursion.

### When the approximation is loose

- Heavily rotational dynamics (large imaginary eigenvalue components): trajectory spirals significantly off the chord. Need to either:
  - Inflate $k\sigma_v$ to absorb worst-case lateral spiral excursion, or
  - Use a thicker / curve-aligned tube approximation.

The lateral excursion can be bounded analytically in terms of the eigenvalues of $A$:
$$\delta_{\text{spiral}} \le \|x_0\| \cdot \max_t \left|e^{(\Re\lambda + i\Im\lambda)t} - e^{\Re\lambda \cdot t}\right|.$$

For $A = -\alpha I + \omega R_{90}$ (pure spiral), this is $O(\|x_0\|)$ during the half-period before contraction dominates.

## Connection to CBF inference

The function $V(x_0)$ slots directly into a CBF QP safety filter on the latent dynamics:

$$\dot V(x) \ge \beta V(x)$$

enforced via QP on the latent control $u$ in $\dot x = Ax + u$. The gradient $\nabla V$ is the gradient of squared-distance-to-strip, which is closed-form available from the projection result $x^*$:
$$\nabla \|x^* - c\|^2 = 2(x^* - c) \cdot \nabla x^*(x_0)$$
where $\nabla x^*(x_0)$ depends on which face/vertex is active and how it varies with $x_0$.

For the active-face case ($x^* = c + s_i \mathbf{n}_i$ for face $i$ with $s_i < 0$): $\nabla x^*$ depends only on how $\mathbf{n}_i$ and $\sigma_v$ vary with $x_0$, both smooth functions.

For the vertex case ($x^* = k\sigma_v \mathbf{n}_i$ for vertex $V_{i3}$): $\nabla x^*$ depends on variations in $\mathbf{n}_i$ and $\sigma_v$, again smooth.

## Summary

The polyhedral reachability safety function

$$V(x_0) = \min_{x \in \mathcal{P}(x_0)} \|x - c\|^2 - r^2$$

with $\mathcal{P}(x_0)$ a $k\sigma_v$-buffered half-strip oriented along the chord from $x_0$ to the equilibrium, is:

- **Closed-form computable** via projection-onto-polyhedron QP with at most 5 candidates.
- **Piecewise smooth** and differentiable for gradient-based use.
- **Conservatively safe** at chance level $\Phi(-k)$ per-instant.
- **Tight** for non-rotational dynamics; degrades gracefully for rotational dynamics.
- **Suitable as a CBF** in stochastic safety filtering pipelines.

Half-width $b = k\sigma_v\sqrt{1+A^2}$ is determined entirely by the stationary covariance $\Sigma_\infty$ (closed form via the continuous-time Lyapunov equation) and the chosen safety multiplier $k$.
