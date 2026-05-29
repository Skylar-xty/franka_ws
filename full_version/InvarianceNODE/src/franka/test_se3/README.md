# `test_se3/` — LieFlows SE(3) policy in Gazebo

Drives the Franka EE through a trained **LieFlows SE(3)** dynamical system
(saved by `test_external_datasets.py`). Same scaffolding as `test_ds/`, but
the state is the full 4×4 EE pose and the controller produces a 6-D world-frame
spatial twist.

| File | Role |
|---|---|
| `se3_policy.py` | Loads `msvf` + recovers `goal_H_demo` from the dataset; converts EE pose to a base-frame twist |
| `run_se3_sim.py` | 100 Hz ROS loop — reuses `franka.ros_bridge`, `safety_envelope`, `eval_logger` |
| `configs/pouring.yaml` | CLFD pouring run config (checkpoint, dataset, world placement, envelope) |

## What is the EE actually tracking?

Exactly the **DS rollout** of the trained LieFlows model from the chosen demo's
first pose — *not* a verbatim demo replay. Each tick we compute:

```
x_hat   = SE3.log(inv(H_o_world) @ g_world)      # body-twist chart at H_o
dx_hat  = msvf(x_hat)                            # body twist at H_o (from net)
xi      = Ad_{H_o_world} @ dx_hat                # spatial twist in world frame
```

and publish `xi` as the base-frame `Twist` setpoint. This matches the **way-2**
rollout in `test_external_datasets.py`, which is the correct world-frame
formulation for continuous-time control (left-compose interpretation).

The model's goal `H_o_demo` (SE(3) Karcher mean of demo final poses) is
**pose-shifted** to the user-specified `goal_world_xyz` (and optional rpy) so
the entire demo trajectory lands inside the Franka workspace. All chart math
uses `H_o_world` directly, which is left-equivalent to running the DS in the
demo frame and rigidly transforming the twist.

## Pre-roll start point

```yaml
goto:
  start_demo_idx: 0       # use rot_trajs[idx][0] -> world pose; mirrors test_external_datasets demo_x[0]
  tol_pos_m: 0.02
  tol_rot_rad: 0.10
```

Set `start_demo_idx: null` to skip pre-roll entirely and start from wherever
the EE happens to be.

## World placement

```yaml
goal_world_xyz: [0.55, 0.0, 0.3]   # where the demo's goal pose lands
goal_world_rpy: null               # null -> keep demo orientation
```

If the demo orientation is awkward for the Franka wrist (common with
external datasets), pick a reachable `[roll, pitch, yaw]` (rad, ZYX). The
trajectory shape is preserved because the chart `inv(H_o_world) @ g_world`
is left-invariant.

## `pos_scale` MUST match training

CLFD ships in cm — train with `--pos-scale 0.01` and set `pos_scale: 0.01`
here. Otherwise the chart-coordinate scale will be 100× off and the twist
will be nonsense.

## Run

### 0. Train the SE(3) model (once, produces `model.pth`)

Skip if `runs_external/pouring_m/model.pth` already exists. From the LieFlows
repo root:

```bash
cd ~/franka_ws/scripts/InvarianceNODE/LieFlows && python3 scripts/se3_svf/test_external_datasets.py --data ~/franka_ws/scripts/InvarianceNODE/se3-dataset/Dataset/clfd_data/pouring.npy --format auto --pos-scale 0.01 --model dynamic_flows --epochs 8000 --save scripts/se3_svf/runs_external/pouring_m
```

The checkpoint lands at `scripts/se3_svf/runs_external/pouring_m/model.pth`
(this is exactly what `configs/pouring.yaml` points at). To skip training and
only re-evaluate a saved checkpoint, append `--no-train --ckpt <path-to-model.pth>`.

### 1. Deploy on the Franka simulator

Source the workspace cleanly first (avoids the `meam520_ws` shadowing noted in `src/franka/README.md`):

```bash
unset CMAKE_PREFIX_PATH ROS_PACKAGE_PATH && source /opt/ros/noetic/setup.bash && source ~/franka_ws/devel/setup.bash
```

**Terminal 1 — Gazebo + controller (use the *pose* impedance controller — see note below):**
```bash
roslaunch franka_interactive_controllers simulate_panda_gazebo.launch controller:=cartesian_pose_impedance headless:=false
```

> **Why not `cartesian_twist_impedance`?** Both twist-based controllers in
> `franka_interactive_controllers` (`cartesian_twist_impedance_controller` and
> `passiveDS_impedance_controller`) read only `msg->linear.{x,y,z}` from the
> `geometry_msgs/Twist` setpoint and **silently drop `msg->angular.*`**.
> SE(3) DS needs to rotate the wrist (pouring tips ~90°), so we must publish
> a full 6-DOF target. `cartesian_pose_impedance_controller` subscribes to
> `geometry_msgs/PoseStamped` on `/cartesian_impedance_controller/desired_pose`
> and tracks both position and orientation. The runner integrates the DS twist
> one `dt_lookahead` step into a target pose and publishes that each tick.

**Terminal 2 — stiffness (optional).** The pose controller's 6-DOF stiffness
is loaded from `franka_interactive_controllers/config/pose_impedance_control_additional_params.yaml`
(default `cartesian_stiffness_target: [300, 300, 300, 50, 50, 50]` for
`[x, y, z, rx, ry, rz]`). Edit that YAML and relaunch if you want stiffer
or softer tracking; the runtime dynparam only toggles tool compensation, not
stiffness.

**Terminal 3 — run the SE(3) DS:**
```bash
cd ~/franka_ws/src/franka && python3 -m test_se3.run_se3_sim --config test_se3/configs/pouring.yaml
```

### Common variants

Pick a different demo as the pre-roll start:
```bash
# edit test_se3/configs/pouring.yaml -> goto.start_demo_idx: 3
python3 -m test_se3.run_se3_sim --config test_se3/configs/pouring.yaml
```

Skip pre-roll and run the DS from the EE's current pose:
```bash
# in pouring.yaml, set:  goto.start_demo_idx: null
python3 -m test_se3.run_se3_sim --config test_se3/configs/pouring.yaml
```

Custom step budget, log path, and trial id:
```bash
python3 -m test_se3.run_se3_sim --config test_se3/configs/pouring.yaml --max-steps 8000 --log-dir ~/franka_logs/se3_pouring --trial-id pouring_run01
```

Use a different trained model / dataset without writing a new config — just
clone `pouring.yaml`, point `ckpt_path` and `data_path` at the new run, keep
`pos_scale` in sync with training:
```bash
cp test_se3/configs/pouring.yaml test_se3/configs/mymodel.yaml
# edit ckpt_path, data_path, pos_scale, goal_world_xyz...
python3 -m test_se3.run_se3_sim --config test_se3/configs/mymodel.yaml
```

## What success looks like

- `p_err` and `r_err` (printed every 50 steps) shrink toward 0.
- `chart_dist = ||x_hat||` decreases monotonically (the DS is contracting at H_o).
- Trial ends with `Trial ended: converged (success=True, ...)`.

## Logs

`~/franka_logs/<trial-id>_meta.json` + `<trial-id>_log.npz` (override with
`--log-dir`, `--trial-id`).
