#!/usr/bin/env python3
"""Run a 2D LASA DS policy on the Franka EE in Gazebo (or hardware).

Usage:
    cd ~/franka_ws/src/franka
    python3 -m test_ds.run_ds_sim --config test_ds/configs/default.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

try:
    import rospy
    from visualization_msgs.msg import Marker, MarkerArray
    from gazebo_msgs.srv import SpawnModel, DeleteModel
    from geometry_msgs.msg import Pose
except ImportError:
    print("rospy not importable. Source ~/franka_ws/devel/setup.bash first.")
    sys.exit(2)

from franka.ros_bridge import FrankaROSBridge
from franka.safety_envelope import SafetyEnvelope
from franka.eval_logger import EvalLogger

from .ds_policy import DSPolicy


def _build_scene_markers(cfg, policy) -> MarkerArray:
    """One SPHERE per obstacle (red, semi-transparent) + one for the goal (green)."""
    arr = MarkerArray()
    z = float(cfg['policy'].get('z_fixed', 0.4))
    now = rospy.Time.now()

    for i, obs in enumerate(cfg['policy'].get('obstacles_world') or []):
        m = Marker()
        m.header.frame_id = 'panda_link0'
        m.header.stamp = now
        m.ns = 'ds_obstacles'
        m.id = i
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = float(obs['center_world_xy'][0])
        m.pose.position.y = float(obs['center_world_xy'][1])
        m.pose.position.z = z
        m.pose.orientation.w = 1.0
        d = 2.0 * float(obs['radius_world'])
        m.scale.x = m.scale.y = m.scale.z = d
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.2, 0.2, 0.6
        arr.markers.append(m)

    g = Marker()
    g.header.frame_id = 'panda_link0'
    g.header.stamp = now
    g.ns = 'ds_goal'
    g.id = 0
    g.type = Marker.SPHERE
    g.action = Marker.ADD
    gxy = policy.goal_world_xy()
    g.pose.position.x = float(gxy[0])
    g.pose.position.y = float(gxy[1])
    g.pose.position.z = z
    g.pose.orientation.w = 1.0
    g.scale.x = g.scale.y = g.scale.z = 0.03
    g.color.r, g.color.g, g.color.b, g.color.a = 0.1, 1.0, 0.1, 1.0
    arr.markers.append(g)
    return arr


CONTROL_HZ = 100
EPS_CONV_POS_2D = 0.05      # convergence in normalized 2D space (~7 mm world @ scale=0.15)
STATE_STALE_TIMEOUT = 0.05


def _sphere_sdf(name: str, radius: float,
                rgba: tuple = (1.0, 0.2, 0.2, 0.6)) -> str:
    r, g, b, a = rgba
    return f"""<?xml version='1.0'?>
<sdf version='1.6'>
  <model name='{name}'>
    <static>true</static>
    <link name='link'>
      <collision name='collision'>
        <geometry><sphere><radius>{radius}</radius></sphere></geometry>
      </collision>
      <visual name='visual'>
        <geometry><sphere><radius>{radius}</radius></sphere></geometry>
        <material>
          <ambient>{r} {g} {b} {a}</ambient>
          <diffuse>{r} {g} {b} {a}</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""


def _spawn_obstacles_in_gazebo(cfg) -> list:
    """Spawn one static SDF sphere per CBF obstacle. Returns list of model names."""
    obstacles = cfg['policy'].get('obstacles_world') or []
    if not obstacles:
        return []
    z = float(cfg['policy'].get('z_fixed', 0.4))
    try:
        rospy.wait_for_service('/gazebo/spawn_sdf_model', timeout=10.0)
    except rospy.ROSException as e:
        rospy.logwarn(f"gazebo spawn service unavailable ({e}); "
                      "skipping physical obstacle spawn")
        return []
    spawn = rospy.ServiceProxy('/gazebo/spawn_sdf_model', SpawnModel)
    delete = rospy.ServiceProxy('/gazebo/delete_model', DeleteModel)
    spawned = []
    for i, obs in enumerate(obstacles):
        name = f'ds_obs_{i}'
        radius = float(obs['radius_world'])
        pose = Pose()
        pose.position.x = float(obs['center_world_xy'][0])
        pose.position.y = float(obs['center_world_xy'][1])
        pose.position.z = z
        pose.orientation.w = 1.0
        # Idempotent: best-effort delete a stale duplicate from a previous run
        try:
            delete(name)
        except rospy.ServiceException:
            pass
        try:
            resp = spawn(model_name=name,
                         model_xml=_sphere_sdf(name, radius),
                         robot_namespace='', initial_pose=pose,
                         reference_frame='world')
            if resp.success:
                spawned.append(name)
                rospy.loginfo(
                    f"spawned Gazebo obstacle {name} r={radius} "
                    f"@ ({pose.position.x:.3f},{pose.position.y:.3f},{pose.position.z:.3f})"
                )
            else:
                rospy.logwarn(f"spawn {name} failed: {resp.status_message}")
        except rospy.ServiceException as e:
            rospy.logwarn(f"spawn {name} service exception: {e}")
    return spawned


def _delete_obstacles_in_gazebo(names: list) -> None:
    if not names:
        return
    try:
        rospy.wait_for_service('/gazebo/delete_model', timeout=2.0)
    except rospy.ROSException:
        return
    delete = rospy.ServiceProxy('/gazebo/delete_model', DeleteModel)
    for n in names:
        try:
            delete(n)
        except rospy.ServiceException as e:
            rospy.logwarn(f"delete {n} failed: {e}")


def parse_args():
    ap = argparse.ArgumentParser(description='LASA DS in Gazebo')
    ap.add_argument('--config', required=True, help='YAML config path')
    ap.add_argument('--max-steps', type=int, default=5000)
    ap.add_argument('--log-dir', default=str(Path.home() / 'franka_logs'))
    ap.add_argument('--trial-id', default=time.strftime('ds_%Y%m%d_%H%M%S'))
    ap.add_argument('--no-spawn-gazebo', action='store_true',
                    help='skip spawning physical obstacles in Gazebo '
                         '(visualization marker is still published)')
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    policy = DSPolicy(**cfg['policy'])

    rospy.init_node('test_ds_run', anonymous=True)
    rospy.loginfo(
        f"DS policy ready | shape={cfg['policy'].get('shape_name', 'Sshape')} "
        f"| goal_world_xy={policy.goal_world_xy().tolist()} "
        f"| cbf={policy.cbf_enabled}"
    )

    # Optional `bridge:` config section selects state/twist topics so the same
    # runner works with cartesian_twist_impedance (default topic) or passiveDS
    # (twist_topic: /passiveDS/desired_twist).
    bridge = FrankaROSBridge(**(cfg.get('bridge') or {}))
    rospy.loginfo(f"bridge publishing twist on {bridge._twist_topic}")
    bridge.start()

    # Publish the obstacle + goal scene markers. Latched + a 1 Hz republish:
    # latching alone is racy because the first publish() can fire before the
    # master finishes registering the topic, and RViz reconnects also benefit
    # from a steady stream.
    scene_pub = rospy.Publisher('/ds_obstacles', MarkerArray,
                                queue_size=1, latch=True)
    rospy.sleep(0.3)  # let topic registration settle before the first publish
    scene_pub.publish(_build_scene_markers(cfg, policy))
    rospy.Timer(rospy.Duration(1.0),
                lambda _e: scene_pub.publish(_build_scene_markers(cfg, policy)))
    rospy.loginfo(
        f"published /ds_obstacles | obstacles="
        f"{len(cfg['policy'].get('obstacles_world') or [])} + 1 goal"
    )

    # Spawn matching physical spheres into Gazebo (collisions enabled).
    spawned_models: list = []
    if not args.no_spawn_gazebo:
        rospy.on_shutdown(lambda: _delete_obstacles_in_gazebo(spawned_models))
        spawned_models.extend(_spawn_obstacles_in_gazebo(cfg))

    env_cfg = cfg.get('envelope', {})
    envelope = SafetyEnvelope(
        workspace_box=tuple(map(tuple, env_cfg.get(
            'workspace_box', [[-0.5, 1.0], [-1.0, 1.0], [-0.5, 1.0]]))),
        v_max=env_cfg.get('v_max', 0.5),
        w_max=env_cfg.get('w_max', 2.0),
        deep_violation=env_cfg.get('deep_violation', -0.10),
    )

    logger = EvalLogger(
        log_dir=args.log_dir, trial_id=args.trial_id,
        meta=dict(mode='test_ds',
                  shape=cfg['policy'].get('shape_name', 'Sshape'),
                  ckpt_prefix=cfg['policy']['ckpt_prefix'],
                  control_hz=CONTROL_HZ),
    )

    try:
        snap0 = bridge.wait_for_state(timeout=10.0)
    except TimeoutError as e:
        rospy.logerr(str(e))
        bridge.stop()
        sys.exit(3)
    x0_norm = policy.x_norm(snap0.g)
    rospy.loginfo(
        f"Got first state seq={snap0.seq} | "
        f"start x_norm={x0_norm.tolist()} | goal_norm={policy.goal_norm.tolist()}"
    )

    rate = rospy.Rate(CONTROL_HZ)

    # ----- Optional: pre-roll to a chosen start point inside the demo support ----
    goto_cfg = cfg.get('goto', {}) or {}
    start_x_norm = goto_cfg.get('start_x_norm')
    start_demo_idx = goto_cfg.get('start_demo_idx')
    if start_demo_idx is not None:
        start_x_norm = policy.demo_start_norm(int(start_demo_idx))
        rospy.loginfo(
            f"goto-start: using demo[{start_demo_idx}] start "
            f"({policy.n_demos()} demos available) — same as validate.py rollouts"
        )
    if start_x_norm is not None:
        start_x_norm = np.asarray(start_x_norm, dtype=np.float64)
        tol = float(goto_cfg.get('tol', 0.1))
        timeout_s = float(goto_cfg.get('timeout', 10.0))
        k_pos = float(goto_cfg.get('k_pos', 0.6))
        rospy.loginfo(
            f"goto-start phase | target x_norm={start_x_norm.tolist()} "
            f"| tol={tol} | timeout={timeout_s}s"
        )
        t0 = time.time()
        arrived = False
        while not rospy.is_shutdown():
            if time.time() - t0 > timeout_s:
                rospy.logwarn(
                    f"goto-start timeout after {timeout_s}s; "
                    "entering DS phase from current pose")
                break
            if bridge.get_age() > STATE_STALE_TIMEOUT:
                bridge.publish_zero(); rate.sleep(); continue
            snap = bridge.get_latest_state()
            x_n = policy.x_norm(snap.g)
            if float(np.linalg.norm(x_n - start_x_norm)) < tol:
                arrived = True
                rospy.loginfo(f"goto-start arrived (x_norm={x_n.tolist()})")
                break
            xi = policy.goto_twist(snap.g, start_x_norm, k_pos=k_pos)
            xi_pub, ok, env_reason = envelope.filter(xi, snap.g[:3, 3], 1.0)
            if not ok:
                bridge.publish_zero()
                rospy.logerr(f"envelope tripped during goto-start: {env_reason}")
                bridge.stop(); sys.exit(4)
            bridge.publish_twist(xi_pub)
            rate.sleep()
        bridge.publish_zero()
        # Brief settle so the DS phase starts from rest
        time.sleep(0.2)
        if not arrived:
            rospy.logwarn("Pre-roll did not converge — DS may still shortcut.")

    rospy.loginfo("Entering DS control loop")
    step = 0
    outcome = "step_budget_exhausted"
    success = False

    while not rospy.is_shutdown() and step < args.max_steps:
        loop_t0 = time.perf_counter()

        if bridge.get_age() > STATE_STALE_TIMEOUT:
            bridge.publish_zero()
            rospy.logwarn_throttle(1.0, "State stale; publishing zero")
            rate.sleep()
            continue

        snap = bridge.get_latest_state()
        try:
            xi, info = policy.step(snap.g)
        except Exception as e:
            rospy.logerr(f"Policy exception: {e}")
            bridge.publish_zero()
            outcome = f"policy_exception:{type(e).__name__}"
            break

        # Envelope expects an h value; pass +inf so it never trips the CBF check.
        xi_pub, ok, env_reason = envelope.filter(xi, snap.g[:3, 3], 1.0)
        if not ok:
            bridge.publish_zero()
            outcome = f"envelope:{env_reason}"
            break

        bridge.publish_twist(xi_pub)

        if info.pos_err_2d < EPS_CONV_POS_2D:
            outcome = "converged"
            success = True
            break

        latency = time.perf_counter() - loop_t0
        logger.step(
            step,
            t=rospy.Time.now().to_sec(),
            g=snap.g, p=snap.g[:3, 3],
            x_norm=info.x_norm, v_norm=info.v_norm,
            xi_safe=xi_pub,
            V=info.V, pos_err_2d=info.pos_err_2d,
            latency=latency,
        )

        if step % 50 == 0:
            rospy.loginfo(
                f"step={step} pos_err_2d={info.pos_err_2d:.3f} "
                f"V={info.V:.3f} z={snap.g[2, 3]:.3f}"
            )

        step += 1
        rate.sleep()

    bridge.publish_zero()
    bridge.stop()
    logger.set_outcome(success, outcome)
    logger.close()
    rospy.loginfo(f"Trial ended: {outcome} (success={success}, steps={step})")
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
