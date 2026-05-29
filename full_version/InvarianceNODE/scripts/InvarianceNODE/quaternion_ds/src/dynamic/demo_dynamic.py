"""Demo: SE(3) HJB safety filter against a moving obstacle.

Trains the coupled SE(3) LPV-DS (same pipeline as ``main.py``), constructs a
``DynamicPoseObstacle`` whose pose evolves over time (the user can pick
constant-velocity, waypoints, or any custom function), then produces:

    results_main/figure_hjb_se3_dynamic.png       # 5-panel static figure
    results_main/animation_hjb_se3_dynamic.mp4    # synchronised animation
                  (falls back to .gif if ffmpeg is not installed)

Run from the project root:

    cd quaternion_ds
    python -m src.dynamic.demo_dynamic
"""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

# Make ``import src...`` work whether run as a module or as a script.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "..")))

from src.se3_lpv_class import se3_lpv_class
from src.util import load_tools, process_tools
from src.dynamic.dynamic_obstacle import DynamicPoseObstacle
from src.dynamic.plot_hjb_dynamic import (
    plot_se3_hjb_dynamic, animate_se3_hjb_dynamic,
)


def main():
    # =========================================================================
    # 1. Train SE(3) LPV-DS  (same as main.py)
    # =========================================================================
    T = 5.0
    p_raw, q_raw, t_raw, dt = load_tools.load_clfd_dataset(
        task_id=2, num_traj=5, sub_sample=1, duration=T,
    )
    T = t_raw[0][-1] - t_raw[0][0]

    p_in_list, q_in_list, t_in_list = process_tools.pre_process(
        p_raw, q_raw, t_raw, opt="savgol",
    )
    p_out_list, q_out_list = process_tools.compute_output(
        p_in_list, q_in_list, t_in_list,
    )
    p_init, q_init_list, p_att, q_att = process_tools.extract_state(
        p_in_list, q_in_list,
    )
    p_in, q_in, p_out, q_out = process_tools.rollout_list(
        p_in_list, q_in_list, p_out_list, q_out_list,
    )

    print("[demo] training SE(3) LPV-DS ...")
    se3_obj = se3_lpv_class(
        p_in=p_in, q_in=q_in, p_out=p_out, q_out=q_out,
        p_att=p_att, q_att=q_att, dt=dt, K_init=4,
        eps_stable=0.01,
    )
    se3_obj.begin()
    print("[demo] training done.")

    # =========================================================================
    # 2. Build a moving obstacle
    #
    # Strategy: pick a TARGET intercept time (e.g. 30% of the rollout
    # duration) and place the obstacle so that, at that time, it is
    # exactly on the ego's nominal trajectory. The obstacle approaches
    # perpendicular to the path with constant velocity, so it MUST cross
    # the ego at the chosen time -- the CBF then has to actually work.
    # =========================================================================
    p_init_np = np.asarray(p_in_list[0][0], dtype=float).reshape(-1)
    p_att_np = np.asarray(p_att, dtype=float).reshape(-1)
    q_init = R.from_quat(q_init_list[0].as_quat())
    path_radius = float(np.linalg.norm(p_init_np - p_att_np))

    # (a) Quick nominal pre-rollout to find where the ego will be at t_intercept.
    from src.safety.online_hjb import SE3DS, rollout as static_rollout
    se3_wrap = SE3DS(se3_obj, se3_obj, dt=dt)
    pre_max = 300
    ps_pre, qs_pre, *_ = static_rollout(
        se3_wrap, p_init_np, q_init, obs=None, safety=False,
        max_steps=pre_max, eps_p=1e-2, eps_q=5e-2,
    )

    # (b) Pick the intercept step (30% of the pre-rollout).
    intercept_frac = 0.30
    idx_intercept = max(1, min(int(intercept_frac * len(ps_pre)),
                                len(ps_pre) - 2))
    t_intercept = idx_intercept * dt
    p_intercept = np.asarray(ps_pre[idx_intercept], dtype=float)
    q_intercept = qs_pre[idx_intercept]
    print(f"[demo] intercept @ step {idx_intercept} (t={t_intercept:.3f}s),"
          f" ego position will be {p_intercept.round(2).tolist()}")

    # (c) Pick the approach direction: perpendicular to ego's velocity at
    #     the intercept (so the obstacle visibly cuts across the path).
    tangent = ps_pre[idx_intercept + 1] - ps_pre[idx_intercept]
    tangent = tangent / (np.linalg.norm(tangent) + 1e-9)
    seed = (np.array([0.0, 1.0, 0.0])
            if abs(tangent[1]) < 0.9 else np.array([1.0, 0.0, 0.0]))
    perp = seed - (seed @ tangent) * tangent
    perp = perp / (np.linalg.norm(perp) + 1e-9)

    # (d) Initial offset and matching velocity to land on p_intercept at t_intercept.
    init_offset = 0.35 * path_radius       # perpendicular distance at t=0
    p_obs_0 = p_intercept + init_offset * perp
    v_cross = (p_intercept - p_obs_0) / t_intercept    # arrives exactly at t_intercept
    q_obs_0 = q_intercept * R.from_rotvec(0.40 * perp)  # offset orientation a bit
    omega_obs = np.array([0.0, 0.0, 0.3])              # slow z-spin

    # (e) Smaller obstacle than before -- but it WILL pass through the path.
    r_p_obs = 0.03 * path_radius        # ~ 2 units in CLFD coords
    r_q_obs = 0.10                       # rad ~ 5.7 deg

    dyn_obs = DynamicPoseObstacle.from_constant_velocity(
        p0=p_obs_0, q0=q_obs_0,
        v_p=v_cross, omega_q=omega_obs,
        r_p=r_p_obs, r_q=r_q_obs,
        t_start=0.0,
        label="intercept mover",
    )
    print(f"[demo] obstacle: p_obs(0)={p_obs_0.round(2).tolist()}, "
          f"v={v_cross.round(2).tolist()}, |v|={np.linalg.norm(v_cross):.3f}, "
          f"r_p={r_p_obs:.3f}, r_q={r_q_obs:.3f}")
    print(f"[demo] obstacle will land at p={p_intercept.round(2).tolist()} "
          f"at t={t_intercept:.3f}s (same point + same time as ego)")

    # =========================================================================
    # 3. Static 5-panel figure
    # =========================================================================
    out_dir = "results_main"
    print("\n[demo] === static figure ===")
    result = plot_se3_hjb_dynamic(
        quat_obj=se3_obj,
        p_init=p_init_np, q_init=q_init, p_att=p_att_np,
        dyn_obs=dyn_obs, dt=dt,
        out_dir=out_dir,
        fname="figure_hjb_se3_dynamic.png",
        alpha_cbf=3.0,
        max_steps=300,
        inner_max_steps=40,
        eps_p=1e-2, eps_q=5e-2,
        title_suffix="task_id=2 (platestandingtolying), K_init=4, dynamic obstacle",
        progress_every=30,
    )

    # =========================================================================
    # 4. Animation (MP4 / GIF fallback)
    # =========================================================================
    print("\n[demo] === animation ===")
    animate_se3_hjb_dynamic(
        result, dyn_obs, p_att_np,
        out_dir=out_dir,
        fname="animation_hjb_se3_dynamic.mp4",
        stride=4,                    # 1/4 of frames -> shorter movie
        fps=20,
    )
    print("\n[demo] done.")


if __name__ == "__main__":
    main()
