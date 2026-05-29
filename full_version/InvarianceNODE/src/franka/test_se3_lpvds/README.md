# `test_se3_lpvds/` — SE(3) LPV-DS policy in Gazebo / hardware

Drives the Franka EE through a trained **SE(3) LPV-DS** (`se3_class` from
[`InvarianceNODE/se3_lpvds`](../../../../../InvarianceNODE/se3_lpvds)). Same
scaffolding as `test_se3/`, but the dynamical system is the LPV-DS
(position `lpvds` + orientation `quaternion_ds`) instead of LieFlows. The state
is the full 4×4 EE pose and the controller produces a 6-DOF target pose.

| File | Role |
|---|---|
| `lpvds_policy.py` | Loads a saved `se3_class` `.pkl`; maps EE pose → base-frame twist via `se3._step` |
| `run_lpvds_sim.py` | 100 Hz ROS loop — reuses `franka.ros_bridge`, `safety_envelope`, `eval_logger` |
| `configs/demo.yaml` | Run config (model path, se3_lpvds root, world placement, envelope) |

## What is the EE actually tracking?

The **DS rollout** of the trained LPV-DS, *not* a verbatim demo replay. Each tick:

```
H_demo  = T^{-1} @ g_world                 # current EE in the (scaled) demo frame
p,q     = H_demo                            # split into position + scipy Rotation
v,w     = se3._step(p, q, dt)               # LPV-DS twist in the demo frame
v_world = R_T @ (pos_scale * v)             # base-frame linear velocity
w_world = R_T @ w                           # base-frame angular velocity
```

`T = H_goal_world @ inv(H_att_demo)` is a constant rigid placement of the demo
**attractor** `(p_att, q_att)` (read from `se3.pos_ds.x_att` / `se3.ori_ds.q_att`)
onto the user-chosen `goal_world_*`. Because `T` is rigid, the demo-frame
velocity field just rotates by `R_T` (linear also scales by `pos_scale`) — the
DS shape is preserved.

## Why a *pose* controller (not twist)?

Same reason as `test_se3/`: both twist controllers in
`franka_interactive_controllers` (`cartesian_twist_impedance` and
`passiveDS_impedance`) read only `msg->linear.*` from `geometry_msgs/Twist` and
**silently drop `angular.*`**. SE(3) needs to rotate the wrist, so the runner
integrates the DS twist one `dt_lookahead` step into a target **pose** and
publishes `geometry_msgs/PoseStamped` to
`/cartesian_impedance_controller/desired_pose`, tracked by
`cartesian_pose_impedance_controller` (position **and** orientation).

## `pos_scale` MUST match the dataset units

The LPV-DS operates in whatever units its dataset used. If the demos are in
**meters** (default for `load_demo_dataset`), keep `pos_scale: 1.0`. If they
ship in **cm** (e.g. CLFD), set `pos_scale: 0.01` so the world trajectory is the
right physical size. Orientation is unaffected by scale.

## Run

### 0. Train + save the LPV-DS model (once, produces the `.pkl`)

`main.py` now saves the trained model, **tagged with the clfd task name**. From
the se3_lpvds repo root:

```bash
cd ~/test/InvarianceNODE/se3_lpvds       # adjust to your checkout
python main.py                            # task_id=1 -> models/se3_lpvds_bottle2shelf.pkl
```

The filename stem follows `task_id` (set near the top of `main.py`):

| `task_id` | task name | saved file |
|---|---|---|
| 0 | openbox | `models/se3_lpvds_openbox.pkl` |
| 1 | bottle2shelf | `models/se3_lpvds_bottle2shelf.pkl` |
| 2 | platestandingtolying | `models/se3_lpvds_platestandingtolying.pkl` |
| 3 | pouring | `models/se3_lpvds_pouring.pkl` |

(The save line is `se3_obj.save(f"models/se3_lpvds_{task_name}.pkl")`, where
`task_name = load_tools.get_clfd_task_name(task_id)`.)

### 1. Point the config at your checkout

In `configs/demo.yaml` set:
- `policy.model_path` → the saved `.pkl` (the stem MUST match the task you trained)
- `policy.se3_lpvds_root` → the se3_lpvds repo root (so joblib can unpickle the
  `src.se3_class` module path). Alternatively export `SE3_LPVDS_ROOT`.
- `policy.pos_scale` → `1.0` (meters) or `0.01` (cm), matching the dataset.

> **Dependencies:** the unpickled model imports `src.lpvds`, `src.quaternion_ds`
> and `damm`. Run with the se3_lpvds Python env (its `requirements.txt`) on
> `PYTHONPATH`, or install those into the ROS env.

### 2. Deploy on the Franka simulator

Source the workspace cleanly first:

```bash
unset CMAKE_PREFIX_PATH ROS_PACKAGE_PATH && source /opt/ros/noetic/setup.bash && source ~/franka_ws/devel/setup.bash
```

**Terminal 1 — Gazebo + the *pose* impedance controller:**
```bash
roslaunch franka_interactive_controllers simulate_panda_gazebo.launch controller:=cartesian_pose_impedance headless:=false
```

**Terminal 2 — stiffness (optional).** 6-DOF stiffness is loaded from
`franka_interactive_controllers/config/pose_impedance_control_additional_params.yaml`
(default `[300,300,300,50,50,50]`). Edit + relaunch to change it.

**Terminal 3 — run the LPV-DS:**
```bash
cd ~/franka_ws/src/franka && python3 -m test_se3_lpvds.run_lpvds_sim --config test_se3_lpvds/configs/demo.yaml
```

### 3. Run on hardware (real robot, slow)

Pre-flight: robot powered, joints unlocked, **FCI activated** and in
Execution/Ready; `ping -c2 172.16.0.2` replies; workspace clear; keep the
enabling device / e-stop in hand (the pre-roll moves the arm immediately).
Source cleanly first.

**Terminal 1 — real robot bring-up + pose controller:**
```bash
roslaunch franka_interactive_controllers franka_interactive_bringup.launch     controller:=cartesian_pose_impedance robot_ip:=172.16.0.2
```

**Terminal 2 — run the LPV-DS:** clone `demo.yaml` to a hardware config first
(slower `v_max`/`w_max`, tighter `envelope.workspace_box`, smaller
`runner.dt_lookahead`), then:
```bash
cd ~/franka_ws/src/franka && python3 -m test_se3_lpvds.run_lpvds_sim --config test_se3_lpvds/configs/hardware.yaml
```

```bash
python3 -m test_se3_lpvds.run_lpvds_ref --config test_se3_lpvds/configs/hardware.yaml
```

## World placement

```yaml
goal_world_xyz: null    # null -> keep the demo attractor position; else [x,y,z] m
goal_world_rpy: null    # null -> keep the demo attractor orientation; else [roll,pitch,yaw] rad
```

If the pre-roll trips `envelope:out_of_box`, set `goal_world_xyz` to a reachable
point inside `envelope.workspace_box`. If the demo orientation is awkward for the
Franka wrist, set `goal_world_rpy` to a reachable pose — the trajectory shape is
preserved because `T` is a rigid transform.

## Common variants

Skip pre-roll and run the DS from the EE's current pose:
```bash
# in demo.yaml: goto.use_demo_start: false
python3 -m test_se3_lpvds.run_lpvds_sim --config test_se3_lpvds/configs/demo.yaml
```

Custom step budget, log path, trial id:
```bash
python3 -m test_se3_lpvds.run_lpvds_sim --config test_se3_lpvds/configs/demo.yaml \
    --max-steps 8000 --log-dir ~/franka_logs/lpvds --trial-id lpvds_run01
```

## What success looks like

- `p_err` and `r_err` (printed every 50 steps) shrink toward 0.
- `demo_dist = ||p − p_att||` decreases (the DS is contracting to the attractor).
- Trial ends with `Trial ended: converged (success=True, ...)`.

## Logs

`~/franka_logs/<trial-id>_meta.json` + `<trial-id>_log.npz` (override with
`--log-dir`, `--trial-id`).

## Differences vs `test_se3/`

| | `test_se3/` (LieFlows) | `test_se3_lpvds/` (LPV-DS) |
|---|---|---|
| Model | `msvf` neural SE(3) DS, `model.pth` | `se3_class` (lpvds + quaternion_ds), `.pkl` |
| Loaded via | `build_model` + `torch.load` | `se3_class.load` (joblib) |
| Per-tick map | chart `x_hat`, `xi = Ad·msvf(x_hat)` | demo-frame split, `xi = R_T·se3._step(p,q)` |
| Goal | SE(3) Karcher mean of demo finals | DS attractor `(p_att, q_att)` |
| Controller | `cartesian_pose_impedance` (PoseStamped) | same |
