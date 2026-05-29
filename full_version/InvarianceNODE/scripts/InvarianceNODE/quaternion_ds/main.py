import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from src.quat_class import quat_class
from src.se3_lpv_class import se3_lpv_class
from src.util import plot_tools, load_tools, process_tools

T = 5.0
p_raw, q_raw, t_raw, dt = load_tools.load_clfd_dataset(task_id=2, num_traj=5, sub_sample=1, duration=T)
T = t_raw[0][-1] - t_raw[0][0]

p_in_list, q_in_list, t_in_list   = process_tools.pre_process(p_raw, q_raw, t_raw, opt="savgol")
p_out_list, q_out_list            = process_tools.compute_output(p_in_list, q_in_list, t_in_list)
p_init, q_init_list, p_att, q_att = process_tools.extract_state(p_in_list, q_in_list)
p_in, q_in, p_out, q_out          = process_tools.rollout_list(p_in_list, q_in_list, p_out_list, q_out_list)

# -----------------------------------------------------------------------------
# Original Quaternion-DS (orientation only) -- kept for backward-compatible
# figures 1-5 below.
# -----------------------------------------------------------------------------
quat_obj = quat_class(q_in, q_out, q_att, dt, K_init=4)
quat_obj.begin()

q_init = R.from_quat(q_init_list[0].as_quat())
q_test, gamma_test, omega_test = quat_obj.sim(q_init, step_size=dt, duration=T)

# -----------------------------------------------------------------------------
# Full SE(3) LPV-DS (coupled position + orientation, Sun et al. IROS 2024)
# -----------------------------------------------------------------------------
print("\n[main] training SE(3) LPV-DS (joint GMM in R^6) ...")
se3_obj = se3_lpv_class(
    p_in=p_in, q_in=q_in,
    p_out=p_out, q_out=q_out,
    p_att=p_att, q_att=q_att,
    dt=dt, K_init=4,
    eps_stable=0.01,             # strict NSD: forces exponential convergence,
                                  # kills the steady-state drift around the attractor
)
se3_obj.begin()

plot_tools.plot_traj(q_in_list, q_test)             # figure 1: quat components
plot_tools.plot_gmm(p_in, quat_obj.gmm)             # figure 2
plot_tools.plot_gamma(gamma_test)                   # figure 3
plot_tools.plot_omega(omega_test)                   # figure 4
# Pass q_in_list (nested) so each demo is drawn as its own grey line.
plot_tools.plot_ds(q_in_list, q_test, q_att)       # figure 5: 3D tangent space

# Save figure 1 (trajectories) and figure 5 (DS in tangent space) before show().
out_dir = "results_main"
os.makedirs(out_dir, exist_ok=True)
plt.figure(1).savefig(os.path.join(out_dir, "figure_1_traj.png"),
                      dpi=140, bbox_inches="tight")
plt.figure(5).savefig(os.path.join(out_dir, "figure_5_ds.png"),
                      dpi=140, bbox_inches="tight")
print(f"saved figure 1 and figure 5 to {out_dir}/")

# ----- SE(3) HJB safety filter on the learned SO(3) DS -----------------------
from src.safety.plot_hjb import plot_se3_hjb
plot_se3_hjb(
    quat_obj=se3_obj,                                   # coupled SE(3) LPV-DS
    p_init=np.asarray(p_in_list[0][0], dtype=float).reshape(-1),
    q_init=q_init,
    p_att=np.asarray(p_att, dtype=float).reshape(-1),
    dt=dt,
    out_dir=out_dir,
    title_suffix="task_id=2 (platestandingtolying), K_init=4, coupled SE(3) LPV-DS",
    # alpha_pos is ignored in coupled mode (no LinearPosDS used).
    max_steps=1200,            # ~1.5s; learned DS won't fully converge but enough to show filter
    inner_max_steps=40,        # cut inner cost to compensate the 4x outer growth
    idx_frac=0.15,             # ~step 180/1200 -> spatial mid (~d_p=30, halfway)
                               # smaller than 0.5 because eps_stable=0.01 causes
                               # exponential decay: step 600 is already at d_p~3.6
    r_p_frac=0.05,             # smaller position radius (was 0.12 * 72.65 = 8.7)
    r_q=0.10,                  # smaller orientation radius ~5.7 deg (was 0.18 ~10 deg)
    progress_every=30,
)

plt.show()