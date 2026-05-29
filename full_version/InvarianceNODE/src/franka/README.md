# franka — Gazebo run book

Two runners share the same Gazebo bring-up:

- `testA/`  — minimal placeholder (proportional controller + simple position CBF). Used to validate the algorithm → ROS → Gazebo plumbing.
- `test_ds/` — LASA dynamical-system policy (`SafeNeuralODE` with CLF + optional CBF).

## 0. One-time build

```bash
cd ~/franka_ws && rm -rf build devel && catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
```

## 1. Source workspace (every new terminal)

```bash
unset CMAKE_PREFIX_PATH ROS_PACKAGE_PATH && source /opt/ros/noetic/setup.bash && source ~/franka_ws/devel/setup.bash
```

> Don't source `meam520_ws` in the same shell — its `franka_ros` will shadow this workspace's.

## 2. Bring up Gazebo + controller (Terminal 1)

```bash
roslaunch franka_interactive_controllers simulate_panda_gazebo.launch controller:=cartesian_twist_impedance headless:=false
```

## 3. Bump linear stiffness (Terminal 2 — default config is grav-comp)

```bash
rosrun dynamic_reconfigure dynparam set /cartesian_twist_impedance_controller/dynamic_reconfigure_compliance_param_node "{'translational_stiffness': 400.0, 'rotational_stiffness': 25.0, 'nullspace_stiffness': 0.5}"
```

## 4a. Run testA (Terminal 3)

Generate setup data once:
```bash
cd ~/franka_ws/src/franka && python3 -m testA.make_test_setup
```

Passthrough (no filter):
```bash
cd ~/franka_ws/src/franka && python3 -m testA.run_sim --goal-pose testA/checkpoints/g_star.npz --obstacle-pose testA/checkpoints/p_obs.npz --method no_filter
```

Position CBF:
```bash
cd ~/franka_ws/src/franka && python3 -m testA.run_sim --goal-pose testA/checkpoints/g_star.npz --obstacle-pose testA/checkpoints/p_obs.npz --method cbf
```

## 4b. Run test_ds (Terminal 3)

Default config (Sshape, CLF only):
```bash
cd ~/franka_ws/src/franka && python3 -m test_ds.run_ds_sim --config test_ds/configs/default.yaml
```

Custom log id:
```bash
cd ~/franka_ws/src/franka && python3 -m test_ds.run_ds_sim --config test_ds/configs/default.yaml --trial-id ds_sshape_run1
```

With one obstacle in the path (CBF active, also spawned as a static sphere in Gazebo):
```bash
cd ~/franka_ws/src/franka && python3 -m test_ds.run_ds_sim --config test_ds/configs/obstacle.yaml --trial-id ds_sshape_obs1
```

Skip the Gazebo spawn (RViz marker only — useful when running on hardware or against a custom world):
```bash
cd ~/franka_ws/src/franka && python3 -m test_ds.run_ds_sim --config test_ds/configs/obstacle.yaml --no-spawn-gazebo
```

(Add more obstacles by appending entries under `obstacles_world:` in either YAML — spawn / marker / CBF all read the same list.)

## EE trajectory in RViz (optional)

Run the visualizer in a 4th terminal (any time after Gazebo is up):

```bash
rosrun franka ee_trajectory_visualizer.py
```

Then in RViz: **Add → By topic → `/ee_trajectory` → Path**. Set the global fixed frame to `panda_link0` (default). The path latches, so it survives RViz reconnects.

The DS runner also publishes the obstacles and goal it's using as a `visualization_msgs/MarkerArray` on `/ds_obstacles` (latched). In RViz: **Add → By topic → `/ds_obstacles` → MarkerArray**. Red translucent spheres = CBF obstacles; small green sphere = goal.

Reset the trail between trials:

```bash
rosservice call /ee_trajectory_visualizer/clear "{}"
```

Tunable params (pass with `_param:=value`): `~frame_id`, `~state_topic`, `~path_topic`, `~publish_hz` (default 10), `~max_points` (default 5000), `~min_step` meters (default 0.002 — drops near-duplicate samples while stationary).

## Diagnostics

```bash
rostopic list | grep -E 'franka_state|desired_twist'
```
```bash
rostopic hz /franka_state_controller/franka_states
```
```bash
rostopic echo -n 5 /cartesian_impedance_controller/desired_twist
```
```bash
rosservice call /controller_manager/list_controllers
```

Manual sanity check — drive EE down 5 cm/s:
```bash
rostopic pub -r 100 /cartesian_impedance_controller/desired_twist geometry_msgs/Twist '{linear: {x: 0.0, y: 0.0, z: -0.05}, angular: {x: 0.0, y: 0.0, z: 0.0}}'
```

## Logs

Per-trial outputs land in `~/franka_logs/`: `<trial-id>_meta.json` and `<trial-id>_log.npz`. Override the dir or id with `--log-dir` / `--trial-id`.

## Dependencies

### `testA/`
Self-contained — only uses `franka.ros_bridge`, `franka.safety_envelope`, `franka.eval_logger`, `franka.se3_utils`, plus `numpy` / `torch` / `rospy`.

### `test_ds/`
Pulls from `~/franka_ws/scripts/InvarianceNODE/lasa/` at runtime via `sys.path` injection in `ds_policy.py`:

| Module (LASA repo) | Used for | File |
|---|---|---|
| `model` | `ICNN`, `PosDefICNN`, `PICNN`, `WarpedICNN` Lyapunov nets | `lasa/model.py` |
| `model_safe` | `SafeNeuralODE` — analytic CLF + CBF projection (no QP) | `lasa/v2/model_safe.py` |
| `data_loader.data` | `load_lasa_raw`, `load_lasa_numpy` (mean / std / goal_norm) | `lasa/data_loader/data.py` |

On disk it reads:
- Checkpoint: `lasa/checkpoint/<ckpt_prefix>_ode.pt` and `<ckpt_prefix>_lyapunov.pt`
- LASA `.mat` files: `lasa/LASAHandwritingDataset/DataSet/<shape_name>.mat`

From this ROS package: `franka.ros_bridge`, `franka.safety_envelope`, `franka.eval_logger`.

Standard libs: `numpy`, `torch`, `pyyaml`, `rospy`. **No `qpth` or `cvxpy`** — inference uses `model_safe._forward_projected_safe`, which is purely analytic projection.

> If you ever see `ModuleNotFoundError: qpth`, something pulled in `stage2_train.py` (the deprecated Stage-2 trainer). `test_ds/` deliberately avoids it; the active Stage-2 trainer is `stage2_value_knn.py`.
