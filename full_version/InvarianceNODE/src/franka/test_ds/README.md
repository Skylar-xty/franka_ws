# `test_ds/` — LASA dynamical-system policy in Gazebo

Drives the Franka EE in a 2D plane using a v2 `SafeNeuralODE` checkpoint
(CLF + optional CBF projection) trained on a LASA shape.

| File | Role |
|---|---|
| `ds_policy.py` | Loads `SafeNeuralODE` + Lyapunov; converts EE pose to base-frame twist |
| `run_ds_sim.py` | 100 Hz ROS loop — reuses `franka.ros_bridge`, `safety_envelope`, `eval_logger` |
| `configs/default.yaml` | CLF-only run config (checkpoint, plane embedding, envelope) |
| `configs/obstacle.yaml` | Same as default + one CBF obstacle on the path |
| `configs/hardware.yaml` | Real-robot run config — slow speeds + tight workspace box |

## What is the EE actually tracking?

The EE traces the **DS rollout** of the trained `SafeNeuralODE` from the same
starting state used by `lasa/v2/validate.py` — *not* a verbatim demo replay.

Concretely:

- At startup, the runner loads the LASA shape and computes
  `(mean, std) = stats(demos_pos_raw)` and
  `goal_norm = (goal_raw − mean) / std`.
- The pre-roll drives the EE to the world point that maps to
  `policy.demo_start_norm(idx) = (demos_pos_raw[idx][0] − mean) / std` —
  bit-identical to validate.py's rollout init.
- The 100 Hz loop then runs `x ← x + dt · f_θ(x)` *implicitly* via velocity
  control: each tick publishes `v_world_xy = scale · f_θ(x_norm)` plus the
  Z- and orientation-hold P-terms.
- `f_θ` is the `_forward_projected_safe` field — raw NN output projected
  analytically onto the CLF (and, if `obstacles_world` is non-empty, the CBF)
  half-space at every step.

Because `f_θ` was trained to fit the demos *and* satisfy the CLF, the rollout
**closely mimics the chosen demo** in well-trained regions but can deviate
where the field has been smoothed during training, or where projections
deflect it (e.g. bowing around a CBF obstacle). For a side-by-side, panel
`(0, 0)` of the validate.py PNG (rollouts vs demos in raw space) is exactly
what RViz now shows live in world XY (modulo `scale` / `origin_xy`).

## Pre-roll start point

```yaml
goto:
  start_demo_idx: 0     # use demos_pos_raw[0][0]; matches validate.py
  start_x_norm: null    # explicit override (ignored when start_demo_idx is set)
```

Set `start_demo_idx: null` and `start_x_norm: null` to skip pre-roll entirely
and start the DS from wherever the EE happens to be.

## State embedding

```
p_world_xy = origin_xy + scale * x_norm           (2D state in world XY plane)
v_world_xy = scale * f_theta(x_norm)              (DS forward through CLF/CBF)
v_world_z  = k_z * (z_fixed - z_current)          (Z hold)
omega      = k_rot * axis_angle(R_target Rᵀ)      (orientation hold)
```

Defaults: `scale=0.15 m`, `origin=(0.5, 0)`, `z_fixed=0.4 m`, `R_target = Rx(π)`.

## Run

Source workspace cleanly first (avoid the meam520_ws shadowing seen in `~/franka_ws/src/franka/README.md`):

```bash
unset CMAKE_PREFIX_PATH ROS_PACKAGE_PATH && source /opt/ros/noetic/setup.bash && source ~/franka_ws/devel/setup.bash
```

**Terminal 1 — Gazebo + controller:**
```bash
roslaunch franka_interactive_controllers simulate_panda_gazebo.launch controller:=cartesian_twist_impedance headless:=false
```

**Terminal 2 — bump linear stiffness (default config is grav-comp):**
```bash
rosrun dynamic_reconfigure dynparam set /cartesian_twist_impedance_controller/dynamic_reconfigure_compliance_param_node "{'translational_stiffness': 400.0, 'rotational_stiffness': 25.0, 'nullspace_stiffness': 0.5}"
```

**Terminal 3 — run the DS:**
```bash
cd ~/franka_ws/src/franka && python3 -m test_ds.run_ds_sim --config test_ds/configs/default.yaml
```

## Run on hardware (real robot, slow)

Uses `configs/hardware.yaml` (5 cm/s cap, tight workspace box with a safe Z
floor). Pre-flight: robot powered, joints unlocked, **FCI activated** and in
Execution/Ready mode; `ping -c2 172.16.0.2` replies; workspace clear; keep the
enabling device / e-stop in hand (the pre-roll moves the arm immediately).
Source cleanly first (see above).

**Terminal 1 — bring up the real robot + twist controller + RViz:**
```bash
roslaunch franka_interactive_controllers franka_interactive_bringup.launch controller:=cartesian_twist_impedance robot_ip:=172.16.0.2
```

**Terminal 2 — run the DS (no Gazebo):**
```bash
cd ~/franka_ws/src/franka && python3 -m test_ds.run_ds_sim --config test_ds/configs/hardware.yaml --no-spawn-gazebo
```

Once trusted, raise `policy.v_max` gradually (keep `envelope.v_max` just above
it). If it stops with `outcome=envelope:out_of_box`, widen `workspace_box` to
match the rollout extent seen in RViz.

## Adding obstacles (CBF)

Edit `obstacles_world` in `configs/default.yaml`:

```yaml
obstacles_world:
  - center_world_xy: [0.55, 0.05]
    radius_world: 0.04
```

Coordinates are in METERS in the robot base frame. The policy converts to
normalized 2D internally and registers the projection on `f_theta`.

## What success looks like

- `pos_err_2d` (printed every 50 steps) shrinks toward 0.
- `V` decreases monotonically along the trajectory.
- With obstacles: arm bends around them; never `cbf_active=False` while inside.
- Trial ends with `Trial ended: converged (success=True, ...)`.

## Logs

`~/franka_logs/<trial-id>_meta.json` + `<trial-id>_log.npz` (override with `--log-dir`, `--trial-id`).
