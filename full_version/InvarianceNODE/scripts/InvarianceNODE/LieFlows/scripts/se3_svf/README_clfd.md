# CLFD SE(3) — 运行命令速查

CLFD 数据集（`pouring` / `bottle2shelf` / `openbox` / `platestandingtolying`）上学习稳定 SE(3) 向量场、评估、避障的全部命令。

- **运行目录**：所有命令都在仓库根 `LieFlows/` 下执行。
- **Python**：用 `robo` 环境（`KMP_DUPLICATE_LIB_OK` 已在脚本内自动设置）。
- **每条命令一行**，直接复制。把 `pouring` 换成其它任务名即可。

---

## 0. 环境

```
conda activate robo
```

(或直接用绝对路径 `C:/Users/skyla/miniconda3/envs/robo/python.exe` 代替下面的 `python`)

---

## 1. 训练

### 1a. 自治模型（**CBF 避障必须用这个**，输出 ManifoldSVF）

```
python scripts/se3_svf/learn_clfd_dynamics.py --task pouring --epochs 8000 --save scripts/se3_svf/runs_clfd/pouring_9demo
```

```
python scripts/se3_svf/learn_clfd_dynamics.py --task bottle2shelf --epochs 8000 --save scripts/se3_svf/runs_clfd/bottle2shelf_9demo
```

```
python scripts/se3_svf/learn_clfd_dynamics.py --task openbox --epochs 8000 --save scripts/se3_svf/runs_clfd/openbox_9demo
```

```
python scripts/se3_svf/learn_clfd_dynamics.py --task platestandingtolying --epochs 8000 --save scripts/se3_svf/runs_clfd/platestandingtolying_9demo
```

### 1b. 单 demo 快速验证（任一脚本加 `--max-trjs 1`）

```
python scripts/se3_svf/learn_clfd_dynamics.py --task pouring --max-trjs 1 --epochs 4000
```

### 1c. 高保真模型（**不支持 CBF**，仅模仿研究）

相位（非自治，模仿最好，丢全局 Lyapunov）：

```
python scripts/se3_svf/learn_clfd_phase.py --task pouring --epochs 8000
```

学习型 Lyapunov + 轨迹 rollout loss（保全局 Lyapunov 的高保真）：

```
python scripts/se3_svf/learn_clfd_lyapunov.py --task pouring --max-trjs 1 --train-mode rollout --warmup 1500 --epochs 2500 --horizon 20 --alpha 0.1 --save scripts/se3_svf/runs_clfd_lyap/pouring_rollout
```

二阶能量增广（保全局 Lyapunov，但 rollout 漂移大）：

```
python scripts/se3_svf/learn_clfd_second_order.py --task pouring --max-trjs 1 --epochs 4000
```

### 1d. 重画已训练模型（不重训）

```
python scripts/se3_svf/learn_clfd_lyapunov.py --task pouring --max-trjs 1 --eval-only --substep 10 --save scripts/se3_svf/runs_clfd_lyap/pouring_rollout
```

---

## 2. 评估 + CBF 避障（静态障碍物）

脚本：`scripts/se3_svf/test_trained_models/load_and_test_clfd.py`
**改顶部常量再跑**（`TASK`、`CKPT`、`ENABLE_SAFETY`）。**必须先跑第①步生成基线，再跑第②步避障。**

### ① 无障碍基线（设 `ENABLE_SAFETY = False`）

```
python scripts/se3_svf/test_trained_models/load_and_test_clfd.py
```

### ② 避障（设 `ENABLE_SAFETY = True`，再跑同一条命令）

```
python scripts/se3_svf/test_trained_models/load_and_test_clfd.py
```

输出在 `scripts/se3_svf/test_trained_models/runs_clfd_eval/<task>/`：
- `eval_rollouts_way1[_cbf].png`、`eval_metrics_way1[_cbf].csv`
- `nominal_ee_paths_way1.npz`（基线）/ `safety_ee_paths_way1.npz`（避障）

---

## 3. 动态（移动）障碍物避障

脚本：`scripts/se3_svf/test_trained_models/test_dynamic_obstacle.py`
顶部常量 `OBS_MODE`（`linear`/`oscillate`/`circular`）、`OBS_SPEED`/`OBS_AMP`/`OBS_FREQ`、`SAFETY_BUFFER`。
（依赖第 2 步①生成的 `nominal_ee_paths_way1.npz` 作为障碍物锚点。）

```
python scripts/se3_svf/test_trained_models/test_dynamic_obstacle.py
```

输出：`runs_clfd_eval/<task>/dynamic_obstacle.png` + `dynamic_obstacle.gif`

---

## 换任务完整流程（以 bottle2shelf 为例）

```
python scripts/se3_svf/learn_clfd_dynamics.py --task bottle2shelf --epochs 8000 --save scripts/se3_svf/runs_clfd/bottle2shelf_9demo
```

然后在 `load_and_test_clfd.py` 顶部设 `TASK='bottle2shelf'`，先 `ENABLE_SAFETY=False` 跑一次、再 `ENABLE_SAFETY=True` 跑一次（命令同第 2 节）。

---

## 关键参数提示

| 参数 | 在哪 | 作用 |
|---|---|---|
| `--downsample 5` | 训练脚本 | 1000→200 点，dt 0.05（评估要一致）|
| `--pos-scale 0.01` | 训练脚本 | cm→m |
| `SAFETY_BUFFER` | 测试脚本 | CBF 膨胀半径，动态障碍要加（≈障碍速度×反应步数）|
| `SAFETY_ALPHA` | 测试脚本 | CBF 积极度，大→更早避让 |
| `--alpha`（Lyapunov）| lyapunov 脚本 | 小→模仿好/收敛慢，近目标自动升到 `--alpha-near` |

**模型↔CBF 兼容性**：只有 `learn_clfd_dynamics.py` 训的自治 ManifoldSVF（`runs_clfd/*/model.pth`）能套 CBF；相位/Lyapunov/二阶模型不行。
