"""Demo: analytical (closed-form inner HJB) safety filter on the LEARNED LPV-DS.

Pipeline:

  1. Train ``se3_lpv_class`` on the CLFD task (same as ``main.py``).
  2. Place a static pose obstacle on the nominal path.
  3. Run ``rollout_analytical``: outer integration uses the trained
     non-linear LPV-DS; the CBF QP's V / grad V / tau* are computed in
     closed form on a local linearisation of the LPV-DS at the current
     pose. The whole filtered rollout finishes in *seconds*, vs. minutes
     for the LPV+FD version in ``src.safety``.
  4. Save a 5-panel figure.

Run:
    cd quaternion_ds
    python -m src.analytical.demo_analytical
"""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

# Make ``import src...`` work when invoked as a script.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "..")))

from src.se3_lpv_class import se3_lpv_class
from src.util import load_tools, process_tools
from src.safety.online_hjb import PoseObstacle, rollout
from src.analytical.plot_hjb_analytical import plot_se3_hjb_analytical


def main():
    # =========================================================================
    # 1. Train SE(3) LPV-DS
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

    print("[demo-analytical] training SE(3) LPV-DS ...")
    se3_obj = se3_lpv_class(
        p_in=p_in, q_in=q_in, p_out=p_out, q_out=q_out,
        p_att=p_att, q_att=q_att, dt=dt, K_init=4,
        eps_stable=0.01,
    )
    se3_obj.begin()
    print("[demo-analytical] training done.")

    # =========================================================================
    # 2. Place obstacle on the nominal path (mid-spatial-path)
    # =========================================================================
    p_init_np = np.asarray(p_in_list[0][0], dtype=float).reshape(-1)
    p_att_np = np.asarray(p_att, dtype=float).reshape(-1)
    q_init = R.from_quat(q_init_list[0].as_quat())

    # LPV pre-rollout (safety=False -> cheap, no inner rollout). Run it long
    # enough to CONVERGE so it covers the FULL spatial path; otherwise the
    # "midpoint" is biased toward the start.
    from src.safety.online_hjb import SE3DS
    se3_wrap = SE3DS(se3_obj, se3_obj, dt=dt)
    ps_pre, qs_pre, _, _, _ = rollout(
        se3_wrap, p_init_np, q_init, obs=None, safety=False,
        max_steps=1200, eps_p=1e-2, eps_q=5e-2,
    )
    # Obstacle placement: STEP-COUNT fraction along the converged pre-rollout.
    # This indexes directly into the actual trajectory, so it moves
    # monotonically as you change the fraction (geometric start->goal
    # interpolation fails here because the CLFD path is highly curved and
    # never passes near the straight-line interpolation point).
    #   obstacle_step_frac = 0.0 -> start,  1.0 -> goal/attractor.
    # Because of exponential convergence the ego spends most of its STEPS
    # near the goal, so e.g. frac=0.30 already sits well past the start
    # (around d_p ~ 14 on this task).
    obstacle_step_frac = 0.30         # raise toward 0.5 to push obstacle back
    idx = int(obstacle_step_frac * len(ps_pre))
    idx = max(1, min(idx, len(ps_pre) - 2))

    tangent = ps_pre[idx + 1] - ps_pre[idx]
    tangent = tangent / (np.linalg.norm(tangent) + 1e-9)
    seed = (np.array([1.0, 0.0, 0.0]) if abs(tangent[0]) < 0.9
            else np.array([0.0, 1.0, 0.0]))
    perp = seed - (seed @ tangent) * tangent
    perp = perp / (np.linalg.norm(perp) + 1e-9)

    path_radius = float(np.linalg.norm(p_init_np - p_att_np))
    r_p = 0.05 * path_radius
    r_q = 0.10
    p_obs = ps_pre[idx] + 0.6 * r_p * perp
    q_obs = R.from_rotvec(0.6 * r_q * np.array([0.0, 0.0, 1.0])) * qs_pre[idx]
    obs = PoseObstacle(p_obs=p_obs, q_obs=q_obs, r_p=r_p, r_q=r_q)
    print(f"[demo-analytical] obstacle @ step-frac {obstacle_step_frac}: "
          f"step {idx}/{len(ps_pre)} (d_p={np.linalg.norm(ps_pre[idx]-p_att_np):.2f}), "
          f"p_obs={p_obs.round(2).tolist()}")

    # =========================================================================
    # 3. Analytical HJB rollout + figure
    # =========================================================================
    out_dir = "results_main"
    plot_se3_hjb_analytical(
        se3_obj=se3_obj,
        p_init=p_init_np,
        q_init=q_init,
        p_att=p_att_np,
        obs=obs,
        dt=dt,
        out_dir=out_dir,
        fname="figure_hjb_se3_analytical.png",
        alpha_cbf=8.0,                 # more aggressive CBF (reacts earlier)
        max_steps=1400,                # 7s; gives the detoured path room to converge
        eps_p=1e-2, eps_q=5e-2,
        eps_horizon=1e-3,
        T_horizon_max=0.5,             # cap inner HJB horizon at 0.5s so
                                        # the local linearisation stays valid
        mode="min",                    # unsafe if EITHER pos or ori inside radius
        safety_margin=0.15,            # CBF buffers obstacle by 15% -> guarantees
                                        # true min h >= 0 despite discrete overshoot
        title_suffix="task_id=2 (openbox), K_init=4, analytical inner HJB",
        progress_every=100,
    )

    print("\n[demo-analytical] done.")


if __name__ == "__main__":
    main()
