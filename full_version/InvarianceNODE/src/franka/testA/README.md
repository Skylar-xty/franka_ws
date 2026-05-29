# `testA/` — Path A sandbox

Self-contained minimal implementation of the SE(3) HJB filter chain, used
to verify the **algorithm → ROS → Gazebo** pipeline before the real
algorithm in `../franka/` is filled in.

Contents are intentionally simple:

| File | What it does |
|---|---|
| `se3_utils.py` | Lie group ops (hat/vee/log/exp/inv) in PyTorch |
| `model.py` | `SE3NeuralODE` = proportional controller toward goal; `ICNNLyapunov` = quadratic Lyapunov |
| `value_model.py` | `safety_filter_se3` = passthrough OR position-only CBF; `safety_h` = sphere obstacle |
| `make_test_setup.py` | Generates `g_star.npz`, `p_obs.npz`, dummy `franka_stage1.pt` |
| `run_sim.py` | 100 Hz control loop — reuses `franka.ros_bridge` + `franka.safety_envelope` |

**Frame convention here**: outputs are **base-frame** twists, matching what
`/cartesian_impedance_controller/desired_twist` expects in
`franka_interactive_controllers`.

## Run order

```bash
# 1. Generate setup data
cd ~/franka_ws/src/franka/testA
python3 make_test_setup.py            # writes ./checkpoints/*

# 2. Bring up sim (separate terminal)
source ~/franka_ws/devel/setup.bash
roslaunch franka_interactive_controllers simulate_panda_gazebo.launch controller:=cartesian_twist_impedance headless:=false

# 3. Run Path A filter
source ~/franka_ws/devel/setup.bash
cd ~/franka_ws/src/franka
python3 -m testA.run_sim \
    --goal-pose testA/checkpoints/g_star.npz \
    --obstacle-pose testA/checkpoints/p_obs.npz \
    --method no_filter
```

Switch `--method cbf` to engage the simple position CBF.

## What success looks like

- Arm in Gazebo drifts toward `g_star`.
- Logs show `pos_err` shrinking each step.
- Safety envelope clip messages appear if speed > `v_max`.
- With `--method cbf`, watch `cbf_active=True` when EE approaches `p_obs`.
