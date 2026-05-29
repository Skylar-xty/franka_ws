# `franka/` — Real-robot deployment for HJB safety filter

Python implementation of the SE(3) HJB safety filter for the Franka Emika
Panda. Uses the upstream `franka_interactive_controllers` C++ Cartesian
impedance controller as the 1 kHz inner loop; this package supplies the
100 Hz outer loop (state subscription, region-routed safety filter,
twist publishing).

**Algorithm code (Stage-1 model, value function, safety filter math)
is stubbed with `NotImplementedError`** — fill in by porting from
`../lasa/` and adapting to SE(3).

---

## Layout

```
franka/
├── README.md                    you are here
├── __init__.py
│
│  --- core algorithm (STUBS) ---
├── se3_utils.py                 log / exp / hat / vee / Pose <-> tensor
├── model.py                     SE(3) Neural ODE + log-Euclidean ICNN
├── value_model.py               V_theta network + safety_filter()
├── data_loader.py               load demo .npz
├── train_stage1.py              Stage-1 training entry point
├── train_stage2.py              Stage-2 training entry point
│
│  --- runtime (FULLY IMPLEMENTED) ---
├── ros_bridge.py                /franka_states sub, /desired_twist pub
├── obstacle_tracker.py          AprilTag or static preset obstacle pose
├── safety_envelope.py           workspace box + speed cap + e-stop
├── eval_logger.py               per-trial JSON + npz logging
├── online_filter.py             100 Hz main control loop
│
├── launch/
│   ├── hjb_filter.launch        bring up filter against running impedance ctrl
│   └── record_demo.launch       wrap kinesthetic teaching + rosbag
│
└── scripts/
    ├── rosbag_to_npz.py         demo bag -> .npz
    ├── run_e1_trials.py         E1 static-obstacle quantitative trials
    ├── run_e2_perturbation.py   E2 human-perturbed obstacle (video)
    └── run_e3_wipe.py           E3 wipe-on-plane SE(3) imitation + safety
```

---

## Runtime stack (3 terminals)

### Terminal 1 — Cartesian impedance controller (provided by penn-figueroa-lab/franka_interactive_controllers)
```bash
roslaunch franka_interactive_controllers \
    cartesian_twist_impedance_controller.launch \
    robot_ip:=172.16.0.2
```
This brings up the upstream 1 kHz controller. Topics afterwards:
- pub: `/franka_state_controller/franka_states`  (1 kHz)
- sub: `/cartesian_impedance_controller/desired_twist`

### Terminal 2 — AprilTag (only for E2 / E4 with moving obstacle)
```bash
roslaunch apriltag_ros continuous_detection.launch \
    camera_name:=/camera/color image_topic:=image_raw
```

### Terminal 3 — HJB filter (this package)
```bash
roslaunch franka hjb_filter.launch \
    stage1:=$(pwd)/checkpoints/franka_stage1.pt \
    v_theta:=$(pwd)/checkpoints/franka_v_theta.pt \
    mode:=supervised \
    obstacle_mode:=static
```

---

## Demo collection

```bash
# Terminal 1: gravity comp
roslaunch franka_interactive_controllers \
    joint_gravity_compensation_controller.launch

# Terminal 2: record
rosbag record -O demos/reach_001.bag /franka_state_controller/franka_states

# Hand-guide arm through the demo, ~15 s.

# Convert
python scripts/rosbag_to_npz.py \
    --bag demos/reach_001.bag \
    --out demos/reach_001.npz
```

---

## Train -> deploy

```bash
# Stage 1: SE(3) Neural ODE + ICNN Lyapunov
python train_stage1.py \
    --demos demos/reach_*.npz \
    --out checkpoints/franka_stage1.pt

# Stage 2: V_theta on Region B
python train_stage2.py \
    --stage1 checkpoints/franka_stage1.pt \
    --obstacle-pose checkpoints/p_obs.npz \
    --obstacle-radius 0.04 \
    --out checkpoints/franka_v_theta.pt
```

---

## Experiments

```bash
# E1: 4 methods x 20 ICs static obstacle
python scripts/run_e1_trials.py \
    --stage1 checkpoints/franka_stage1.pt \
    --v-theta checkpoints/franka_v_theta.pt

# E2: human-perturbed obstacle (video)
python scripts/run_e2_perturbation.py \
    --stage1 checkpoints/franka_stage1.pt \
    --mode online                          # Region B uses online rollout

# E3: wipe-on-plane with obstacle
python scripts/run_e3_wipe.py \
    --stage1 checkpoints/franka_wipe_stage1.pt \
    --v-theta checkpoints/franka_wipe_v_theta.pt
```

---

## Safety notes

The application-layer safety envelope (`safety_envelope.py`) is the LAST
line of defense, independent of the HJB filter. It enforces:
- Workspace box (default `x in [0.30, 0.70], y in [-0.30, 0.30], z in [0.05, 0.40]` m)
- Speed cap (`v_max = 0.25 m/s, w_max = 1.0 rad/s`)
- Deep-violation e-stop (`h < -0.02 m` -> publish zero twist + halt)
- State-staleness watchdog (no new state for 50 ms -> publish zero twist)

The Franka teach pendant remains the hardware-level e-stop at all times.
