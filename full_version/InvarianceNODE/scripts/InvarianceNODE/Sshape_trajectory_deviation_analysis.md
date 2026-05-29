# 为什么轨迹远离 demo 数据

核心原因：**你的模型现在确实学到了“CLF/CBF 投影后满足稳定和安全”，但没有学到“沿着 demo 的 S-shape 走”。** 这里不是单纯 validate 画错，而是训练目标、投影机制和代码实现之间有冲突。

最重要的一个代码问题是：**`V_phi` 现在没有被训练。**

你在 `train_inline.py` 里初始化了 `V_phi`，并且马上用它做 CLF projection，但 optimizer 只包含了：

```python
optimizer = torch.optim.Adam(f_theta.parameters(), lr=lr)
```

也就是说 **Lyapunov function 是随机初始化后基本固定的**，只有 `f_theta` 在适配这个随机 Lyapunov 地形。参考的 stable dynamics 方法强调的是 jointly learning dynamics model and Lyapunov function；你的代码现在没有 joint learning `V_phi`。这会导致图里左下角的 Lyapunov contour 不一定沿着 S-shape demo 设计，而 projection 会强迫系统沿这个固定/随机的 `V_phi` 下降。

先改成：

```python
optimizer = torch.optim.Adam(
    list(f_theta.parameters()) + list(V_phi.parameters()),
    lr=lr
)
```

然后重新训练。这个应该是第一优先级。

---

## 第二个原因：obstacle 放在 demo 轨迹附近/轨迹上，但又没有修改 demo velocity

你的代码注释里明确写了：不做 tangent/target-velocity projection、不过滤 obstacle 内点，`L_task` 始终拿 projected output 去拟合原始 demo velocity。

也就是说，如果原始 demo 本身穿过或贴近 obstacle，那么训练目标就是矛盾的：CBF 要把速度推离 obstacle，而 imitation loss 要速度继续沿 demo 走。

参考的 *On the Forward Invariance of Neural ODEs* 里，spiral experiment 为了让训练数据避开 critical regions，是先用 CBF 最小修改原 ODE 来生成 safe data；不是直接拿穿过 obstacle 的原始轨迹去拟合。论文也说明，如果 class-K / CBF 参数没调好，轨迹会 over-conservative，甚至远离原始轨迹。

所以你现在的设置本质上是：

```math
\min_\theta \|\pi_{\mathrm{CBF}}(\pi_{\mathrm{CLF}}(\hat f_\theta(x))) - v_{\mathrm{demo}}(x)\|^2
```

但如果 `v_demo` 不在 CLF+CBF feasible half-space 里，这个 loss 不可能降到很好。

---

## 第三个原因：validate rollout 积分的是 projected field，不是 raw field

`validate.py` 里 rollout 是：

```python
x_dot = f_theta(None, x_t)
x = x + dt * x_dot
```

此时 projection 已经 enable，所以 rollout 实际走的是 CLF+CBF 投影后的向量场。

你的右下角 correction heatmap 显示：

```math
\|f_{\text{proj}} - \hat f\|
```

在 demo 通道附近很大，这说明 projection 不是 near-identity，rollout 当然会偏离 demo。

而且 `SafeNeuralODE` 的顺序是 **CLF first, CBF last**，也就是当 tracking 和 safety 冲突时，CBF 最后覆盖，安全优先。

---

## 这张图里暴露的问题

- **Task MSE = 1.379**：这个已经很高，说明 projected velocity 本身没拟合好 demo。
- **V along rollout 一直下降**：说明 CLF 目标成功了，但这不等价于 tracking 成功。
- **CBF post-proj violation 只有 0.1%**：说明 CBF 安全基本成功。
- **correction heatmap 很亮，而且亮区在 rollout/demo 附近**：说明投影正在大幅改速度，不是小修正。
- **raw field 和 projected field 都不像 demo vector field**：说明 nominal field 没学到 S-shape，projection 又进一步改变了它。

一句话：**现在是 safety/stability 成功，imitation 失败。**

---

## 建议按这个顺序 debug

### 1. 先修 optimizer

```python
optimizer = torch.optim.Adam(
    list(f_theta.parameters()) + list(V_phi.parameters()),
    lr=lr
)
```

重新训练后先看 no-obstacle / CLF-only 能不能跟 S-shape。

---

### 2. 先跑无 obstacle baseline

```bash
python train_inline.py \
  --shape Sshape \
  --no-obstacles \
  --alpha 0.01 \
  --n-epochs 18000 \
  --lr 0.002 \
  --smooth-v 0.02 \
  --lambda-proj 0.1
```

然后：

```bash
python validate.py \
  --shape Sshape \
  --no-obstacles \
  --ckpt-prefix <your_prefix>
```

如果这个都偏离 demo，那问题主要是 CLF/Lyapunov 学习和 autonomous DS 表达能力，不是 CBF。

---

### 3. 检查 obstacle 是否和 demo 冲突

加一个统计：

```python
with torch.no_grad():
    diff = positions[:, None, :] - centers_t[None, :, :]
    h_vals = ((diff / radii_t[None, :, :]) ** 2).sum(dim=2) - 1.0
    h_min = h_vals.min(dim=1).values
    print("demo inside obstacle %:", (h_min < 0).float().mean().item())
    print("demo near obstacle %:", (h_min < 0.2).float().mean().item())
    print("min h:", h_min.min().item())
```

如果 `demo inside obstacle %` 不是接近 0，那么现在的训练目标本身不可行：原始 demo 要穿 obstacle，但 CBF 不允许。

---

### 4. 如果 obstacle 确实压在 demo 上，有两个选择

#### 选择 A：Stage 1 只学 nominal stable NODE，不加 CBF

这更符合“先学收敛 dynamics，再用 CBF-QP safety filter”的路线。

#### 选择 B：保留 CBF，但必须修改 demo / obstacle

要么减小 `--obs-radius`，要么手动放 obstacle 到 demo 外侧；要么像论文一样先生成 safe demo，再训练。

---

### 5. CBF 加回来时不要一开始 hard-conflict 太强

可以试：

```bash
python train_inline.py \
  --shape Sshape \
  --obs-fracs 0.33 0.66 \
  --obs-radius 0.03 \
  --alpha 0.01 \
  --alpha-cbf 1.0 \
  --cbf-mode soft \
  --lambda-proj 0.1 \
  --lambda-cbf-proj 0.02 \
  --penalty-mask-active \
  --penalty-warmup-epochs 5000 \
  --n-epochs 20000 \
  --lr 0.001
```

但前提是：先确认 obstacle 不直接覆盖大量 demo 点。

---

## 更本质的结论

**S-shape 这种多弯曲轨迹，用一个 autonomous first-order DS**

```math
\dot x = f(x)
```

**加全局 Lyapunov 收敛，本来就容易产生 shortcut。**

如果 demo 的不同 branch 很近，单纯 `x -> dot x` 可能表达不出“同一片区域不同 phase 应该往不同方向走”。这时可以考虑加 phase/time variable，例如：

```math
\dot x = f(x, s)
```

或者先用 diffeomorphism / LPV-DS / mixture DS 学 nominal，再叠 safety layer。

---

## Source notes

This analysis refers to the uploaded files and papers:

- `train_inline.py`
- `validate.py`
- `model_safe.py`
- `2210.04763v2.pdf` — *On the Forward Invariance of Neural ODEs*
- `LearningDeepStableRead.pdf` — *Learning Stable Deep Dynamics Models*
