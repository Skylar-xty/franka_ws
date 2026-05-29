# `test_lieflows/` — LieFlows SE(3) DS + Reachability-V CBF on Franka

Drives the Franka EE through a trained **LieFlows SE(3) `ManifoldSVF`**
(`runs_clfd/<task>_fs<N>/model.pth`, trained by
[`learn_clfd_dynamics.py`](../learn_clfd_dynamics.py)), with optional **latent
Reachability-V obstacle avoidance** (`liesvf.safety.WorkspaceVCBFWrapper`) around
a sphere whose centre can be read live from **mocap**. The state is the full 4×4
EE pose and the controller produces a 6-DOF target pose.

Same scaffolding as `franka/test_se3_lpvds/` and `franka/test_se3/`
(`ros_bridge` + `safety_envelope` + `eval_logger` + `obstacle_tracker`), but the
DS is the neural LieFlows model and the obstacle is handled by the CBF inside the
policy.

| File | Role |
|---|---|
| `lieflows_policy.py` | Loads `model.pth`; maps EE pose → base-frame twist; wraps `msvf.dynamics` with the latent CBF |
| `run_lieflows_sim.py` | 100 Hz ROS loop, Gazebo/sim. Target = **measured** pose ⊕ DS·dt |
| `run_lieflows_ref.py` | 100 Hz ROS loop, hardware. Target = **running reference** ⊕ DS·dt |
| `configs/demo.yaml` | Sim config (static obstacle) |
| `configs/hardware.yaml` | Hardware config (slower caps, mocap obstacle, CBF buffer for the trailing arm) |

## What the EE is tracking

The **DS rollout** of the trained SE(3) field, *not* a demo replay. Each tick:

```
x_hat  = SE3.log(inv(H_o_world) @ g_world)    # body-twist chart at the goal H_o
dx_hat = msvf(x_hat)                          # chart velocity (CBF-filtered if near obstacle)
xi     = Ad_{H_o_world} @ dx_hat              # spatial twist in the world (panda_link0) frame
```

The model's goal `H_o_demo` (Karcher mean of the demo finals, in the cm→m demo
frame) is rigidly placed at the user-chosen world pose `H_o_world` so the
trajectory lands in the Franka workspace. Because the chart `inv(H_o_world) @ g`
is **left-invariant**, the learned field is preserved and we build the model
directly with `H_origin = H_o_world`. Side benefit: the CBF's predicted
workspace positions then come out **directly in the world frame**, so the mocap
obstacle centre feeds in as-is (no demo↔world transform).

## Reachability-V CBF (obstacle avoidance)

With `policy.cbf.enable: true`, `msvf.dynamics` is replaced — **per tick, only
when the EE is within `skip_far_dist` of the obstacle surface** (a cheap gate
that mirrors the rollout's `cbf_skip_far_dist` speedup) — by
`WorkspaceVCBFWrapper`. It predicts the future EE trajectory in latent space,
forms a smooth-min signed distance to the spherical obstacle, and projects the
latent velocity onto the CBF-safe halfspace `∇V·ż + α_v·V ≥ 0`. This is exactly
the filter validated offline by
[`test_trained_models/load_and_test_clfd.py`](../test_trained_models/load_and_test_clfd.py),
here driven by the live EE pose.

The obstacle is a **sphere in the world frame** of radius `radius + buffer`. Its
centre is updated each tick by the `obstacle:` source:
- `source: static` → fixed `obstacle.xyz` (sim / bench tests).
- `source: mocap` → `ObstacleTracker(mode='apriltag')` looks up `tf_frame` in
  `base_frame` over TF (EMA-smoothed). Point `tf_frame` at the rigid-body frame
  your mocap bridge publishes onto `/tf`; use `tag_offset` to shift the marker to
  the geometric centre.

The runner logs `cbf_active`, `d_obs_m` (signed clearance), `cbf_V`, and
`cbf_corr` (latent correction norm).

## `pos_scale` and `flow_steps` MUST match training

- `pos_scale`: the model lives in the dataset's units. CLFD ships in **cm**, so
  use `0.01` to get the right physical size. (Meters dataset → `1.0`.) Mismatch
  silently rescales the whole trajectory.
- `flow_steps`: the neural-ODE depth. It defines the network shape, so it MUST
  equal the value you trained with (openbox recipe = `10`). Mismatch fails to
  load the checkpoint.
- `downsample` only affects the RViz demo trace here, not the field; keep it
  consistent (CLFD default `5`) for clarity.

## Run

### 0. Train + save the model (once, produces `model.pth`)

From the LieFlows repo:

```bash
cd scripts/se3_svf
python3 learn_clfd_dynamics.py --task openbox --flow_steps 10   # -> runs_clfd/openbox_fs10/model.pth
```

(Use the same recipe for the other CLFD tasks; just change `--task` and the
`runs_clfd/<task>_fs<N>` stem you point the config at.)

### 1. Point the config at your run

In `configs/demo.yaml`:
- `policy.ckpt_path` → the saved `model.pth` (paths resolve relative to
  `scripts/se3_svf`, or use absolute / `~`).
- `policy.data_path` → the `.npy` it was trained on (recovers `goal_H` + the
  demo traces for the RViz trace and pre-roll).
- `policy.flow_steps`, `policy.pos_scale`, `policy.downsample` → match training.
- `policy.goal_world_xyz` → a reachable point inside `envelope.workspace_box`.
- `policy.cbf` + `obstacle` → enable/tune the CBF and choose the obstacle source.

> **Cross-repo paths.** The franka ROS package lives in a separate checkout. The
> runners auto-detect it; override with `export FRANKA_PKG_ROOT=/path/to/franka_ws/src/franka`.
> The LieFlows repo is found relative to this file (no env var needed).

### 2. Deploy in the Franka simulator

Source the workspace cleanly first:

```bash
unset CMAKE_PREFIX_PATH ROS_PACKAGE_PATH && source /opt/ros/noetic/setup.bash && source ~/franka_ws/devel/setup.bash
```

**Terminal 1 — Gazebo + the *pose* impedance controller:**
```bash
roslaunch franka_interactive_controllers simulate_panda_gazebo.launch controller:=cartesian_pose_impedance headless:=false
```

**Terminal 2 — run the LieFlows DS (+ CBF):**
```bash
cd <LieFlows>/scripts/se3_svf
python3 -m test_lieflows.run_lieflows_sim --config test_lieflows/configs/demo.yaml
```

RViz: add a `MarkerArray` on `/lieflows_scene` to see the green goal, the gray
demo trace, and the red obstacle sphere (diameter = 2·(radius+buffer)).

### 3. Run on hardware (real robot, slow)

Pre-flight: robot powered, joints unlocked, **FCI activated** and Ready;
`ping -c2 172.16.0.2` replies; workspace clear; enabling device / e-stop in hand
(the pre-roll moves the arm immediately). If using mocap, confirm the obstacle
TF frame is live (`rosrun tf tf_echo panda_link0 obstacle`). Source cleanly.

**Terminal 1 — real robot bring-up + pose controller:**
```bash
roslaunch franka_interactive_controllers franka_interactive_bringup.launch \
    controller:=cartesian_pose_impedance robot_ip:=172.16.0.2
```

**Terminal 2 — run the running-reference runner** (recommended on hardware):
```bash
cd <LieFlows>/scripts/se3_svf
python3 -m test_lieflows.run_lieflows_ref --config test_lieflows/configs/hardware.yaml
```

## `sim` vs `ref` runner

| | `run_lieflows_sim.py` | `run_lieflows_ref.py` |
|---|---|---|
| Target pose | **measured** EE ⊕ DS·dt_lookahead | **running reference** ⊕ DS·dt |
| DS/CBF evaluated at | measured pose | the reference pose (on-manifold) |
| Convergence judged on | measured pose | measured pose |
| Best for | Gazebo (controller snaps to target) | hardware (compliant controller; arm trails) |

On a compliant controller the measured-pose target barely leads the arm, so the
arm under-tracks and the DS is evaluated off-manifold. The reference runner
marches a virtual setpoint along the DS at the control rate and lets the arm
trail; `runner.ref_trail_max_m` pauses the reference if the arm lags too far.

**CBF on hardware:** the CBF shapes the *reference* trajectory; the physical arm
trails by up to `ref_trail_max_m`. Keep **`cbf.buffer ≥ ref_trail_max_m`** for a
hard physical clearance guarantee (the ref runner warns if it isn't). Logs carry
both `d_obs_ref` (CBF-anchored) and `d_obs_meas` (true measured clearance).

## World placement

```yaml
goal_world_xyz: [0.50, 0.00, 0.40]   # where the demo GOAL lands (m)
goal_world_rpy: null                 # null -> keep the demo goal orientation; else [r,p,y] rad
```

The trajectory is rigidly placed so its attractor sits at `goal_world_xyz`; the
DS shape is preserved. If the pre-roll trips `envelope:out_of_box`, move
`goal_world_xyz` inside `envelope.workspace_box`. If the wrist pose is awkward,
set `goal_world_rpy`.

## Common variants

Skip the pre-roll and run the DS from the EE's current pose:
```yaml
# in the config: goto.start_demo_idx: null
```

Bench test the CBF without mocap — static obstacle on the rollout path:
```yaml
obstacle: { source: static, xyz: [0.50, 0.08, 0.42] }
```

Custom step budget / log path / trial id:
```bash
python3 -m test_lieflows.run_lieflows_sim --config test_lieflows/configs/demo.yaml \
    --max-steps 8000 --log-dir ~/franka_logs/lieflows --trial-id lieflows_run01
```

## What success looks like

- `p_err` / `r_err` (printed every 50 steps) shrink toward 0; `chart = ||x_hat||`
  → 0 (the DS contracts to the goal).
- When near the obstacle, `cbf=ON` and `d_obs` stays ≥ 0 (never penetrates the
  radius+buffer shell); `|corr|` > 0 shows the CBF actively steering.
- Trial ends with `Trial ended: converged (success=True, ...)`.

## Logs

`~/franka_logs/<trial-id>_meta.json` + `<trial-id>_log.npz` (override with
`--log-dir`, `--trial-id`). The `.npz` carries the per-step pose, `x_hat`,
`dx_hat`, `xi_safe`, `H_target`, errors, and the CBF diagnostics.

## Differences vs `test_se3/` and `test_se3_lpvds/`

| | `test_se3/` | `test_se3_lpvds/` | `test_lieflows/` (this) |
|---|---|---|---|
| Model | LieFlows `msvf` (`.pth`) | `se3_class` LPV-DS (`.pkl`) | LieFlows `msvf` (`.pth`) |
| Per-tick map | `xi = Ad·msvf(x_hat)` | demo-frame split, `xi = R_T·se3._step` | `xi = Ad·msvf(x_hat)` |
| Obstacle avoidance | none | none | **Reachability-V latent CBF** |
| Obstacle source | n/a | n/a | **static or mocap (TF)** |
| Runners | sim + ref | sim + ref | sim + ref |
| Controller | `cartesian_pose_impedance` (PoseStamped) | same | same |
