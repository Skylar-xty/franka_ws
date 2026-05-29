"""Visualisation of the analytical (closed-form) SE(3) HJB safety filter.

5-panel static figure mirroring ``src.safety.plot_hjb`` but driven by
``rollout_analytical`` (LPV-DS outer + linearised closed-form inner).
"""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  registers '3d'
from scipy.spatial.transform import Rotation as R

from src.safety.online_hjb import PoseObstacle, angle_between
from src.analytical.online_hjb_analytical import rollout_analytical


def _t_attractor(ps, max_steps: int, dt: float) -> float | None:
    converged = len(ps) <= max_steps
    return ((len(ps) - 1) * dt) if converged else None


def _fmt_t(t: float | None, max_steps: int, dt: float) -> str:
    return f"{t:.2f}s" if t is not None else f">{max_steps * dt:.2f}s (no conv)"


def _margins(ps, qs, obs: PoseObstacle):
    h_p = np.array([np.linalg.norm(p - obs.p_obs) - obs.r_p for p in ps])
    h_q = np.array([angle_between(q, obs.q_obs) - obs.r_q for q in qs])
    return h_p, h_q


def plot_se3_hjb_analytical(
    se3_obj: Any,
    p_init: np.ndarray,
    q_init: R,
    p_att: np.ndarray,
    obs: PoseObstacle,
    dt: float,
    *,
    out_dir: str = "results_main",
    fname: str = "figure_hjb_se3_analytical.png",
    alpha_cbf: float = 3.0,
    max_steps: int = 300,
    eps_p: float = 1e-2, eps_q: float = 5e-2,
    eps_horizon: float = 1e-3,
    T_horizon_max: float = 0.5,
    mode: str = "min",
    safety_margin: float = 0.0,
    title_suffix: str = "",
    show_progress: bool = True,
    progress_every: int = 30,
) -> dict:
    """5-panel figure for the analytical HJB filter on the learned SE(3) LPV-DS.

    ``mode="min"`` (default): SE(3) safety value is min(h_p, h_q) -- unsafe
    when EITHER position or orientation is inside its radius.
    """
    _combine = np.minimum if mode == "min" else np.maximum
    p_init_np = np.asarray(p_init, dtype=float).reshape(-1)
    p_att_np = np.asarray(p_att, dtype=float).reshape(-1)
    path_radius = max(float(np.linalg.norm(p_init_np - p_att_np)), 1e-2)

    if show_progress:
        print(f"[hjb-analytical] obstacle p_obs={obs.p_obs.round(3).tolist()}, "
              f"r_p={obs.r_p:.3f}, r_q={obs.r_q:.3f}")

    # ---- nominal (safety=False) ------------------------------------------
    t0 = time.perf_counter()
    if show_progress:
        print("[hjb-analytical] running nominal rollout ...")
    ps_nom, qs_nom, Vs_nom, _, _, _ = rollout_analytical(
        se3_obj, p_init_np, q_init, obs,
        dt=dt, max_steps=max_steps,
        eps_p=eps_p, eps_q=eps_q, safety=False,
        eps_horizon=eps_horizon,
        T_horizon_max=T_horizon_max, mode=mode,
    )
    t_nom = time.perf_counter() - t0

    # ---- filtered (safety=True) -----------------------------------------
    t0 = time.perf_counter()
    if show_progress:
        print(f"[hjb-analytical] running filtered rollout (max_steps={max_steps}) ...")
    ps_safe, qs_safe, Vs_safe, taus_safe, us_safe, Vs_cbf_safe = rollout_analytical(
        se3_obj, p_init_np, q_init, obs,
        dt=dt, max_steps=max_steps,
        eps_p=eps_p, eps_q=eps_q, safety=True, alpha_cbf=alpha_cbf,
        eps_horizon=eps_horizon,
        T_horizon_max=T_horizon_max, mode=mode,
        safety_margin=safety_margin,
        verbose=progress_every,
    )
    t_filt = time.perf_counter() - t0

    if show_progress:
        print(f"[hjb-analytical] wall time:  nominal={t_nom:.2f}s   "
              f"filtered={t_filt:.2f}s   (cf. ~minutes for the LPV+FD version)")

    # ---- statistics ------------------------------------------------------
    hp_nom, hq_nom = _margins(ps_nom, qs_nom, obs)
    hp_safe, hq_safe = _margins(ps_safe, qs_safe, obs)
    h_nom = float(np.min(_combine(hp_nom, hq_nom)))
    h_safe = float(np.min(_combine(hp_safe, hq_safe)))
    qp_active = int((us_safe > 1e-6).sum())
    t_nom_v = _t_attractor(ps_nom, max_steps, dt)
    t_safe_v = _t_attractor(ps_safe, max_steps, dt)
    # HJB value extrema (forward-looking; can dip below 0 even when realized
    # margin h stays positive -- see note in the demo output).
    Vtrue_min = float(np.min(Vs_safe)) if len(Vs_safe) else float("nan")
    Vcbf_min = float(np.min(Vs_cbf_safe)) if len(Vs_cbf_safe) else float("nan")
    Vnom_min = float(np.min(Vs_nom)) if len(Vs_nom) else float("nan")
    if show_progress:
        print(f"[hjb-analytical] t_attractor: nom={_fmt_t(t_nom_v, max_steps, dt)}   "
              f"filt={_fmt_t(t_safe_v, max_steps, dt)}")
        print(f"[hjb-analytical] min h:   nominal={h_nom:+.4f}   "
              f"filtered={h_safe:+.4f}   QP active {qp_active}/{len(us_safe)}")
        print(f"[hjb-analytical] min V:   nominal={Vnom_min:+.4f}   "
              f"filtered(true obs)={Vtrue_min:+.4f}   "
              f"filtered(CBF/inflated)={Vcbf_min:+.4f}")

    # ---- figure ----------------------------------------------------------
    P_nom = np.asarray(ps_nom)
    P_safe = np.asarray(ps_safe)
    t_nom_arr = np.arange(len(ps_nom)) * dt
    t_safe_arr = np.arange(len(ps_safe)) * dt

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.4, 1.0, 1.0],
                          hspace=0.30, wspace=0.30,
                          top=0.93, bottom=0.07, left=0.05, right=0.97)

    # (a) 3D trajectory + obstacle
    ax_a = fig.add_subplot(gs[:, 0], projection="3d")
    ax_a.plot(P_nom[:, 0], P_nom[:, 1], P_nom[:, 2], "-",
              color="#1f77b4", lw=2, label="nominal")
    ax_a.plot(P_safe[:, 0], P_safe[:, 1], P_safe[:, 2], "--",
              color="crimson", lw=2, label="filtered")
    ax_a.scatter([obs.p_obs[0]], [obs.p_obs[1]], [obs.p_obs[2]],
                 c="black", s=80, marker="o", label=r"$p_{obs}$")
    ax_a.scatter([p_att_np[0]], [p_att_np[1]], [p_att_np[2]],
                 c="black", s=150, marker="*", label=r"$p_{att}$")
    ax_a.scatter([p_init_np[0]], [p_init_np[1]], [p_init_np[2]],
                 c="green", s=80, marker="^", label=r"$p_0$")
    u_, v_ = np.mgrid[0:2*np.pi:18j, 0:np.pi:10j]
    ax_a.plot_wireframe(
        obs.p_obs[0] + obs.r_p * np.cos(u_) * np.sin(v_),
        obs.p_obs[1] + obs.r_p * np.sin(u_) * np.sin(v_),
        obs.p_obs[2] + obs.r_p * np.cos(v_),
        color="black", alpha=0.25, lw=0.4,
    )
    frame_scale = 0.10 * path_radius
    stride = max(1, len(qs_safe) // 12)
    for i in range(0, len(qs_safe), stride):
        Rmat = qs_safe[i].as_matrix()
        for j, col in enumerate(["#FF6666", "#33AA33", "#3388EE"]):
            ax_a.quiver(P_safe[i, 0], P_safe[i, 1], P_safe[i, 2],
                        Rmat[0, j], Rmat[1, j], Rmat[2, j],
                        length=frame_scale, color=col, alpha=0.85,
                        lw=1.0, arrow_length_ratio=0.25)
    ax_a.set_xlabel("x"); ax_a.set_ylabel("y"); ax_a.set_zlabel("z")
    ax_a.set_title("(a) SE(3) pose trajectory + obstacle\n"
                   "(closed-form inner HJB)")
    ax_a.legend(loc="best", fontsize=8)

    # (b) Quaternion components
    ax_b = fig.add_subplot(gs[0, 1])
    qn_arr = np.array([q.as_quat() for q in qs_nom])
    qs_arr = np.array([q.as_quat() for q in qs_safe])
    comp_labels = [r"$q_x$", r"$q_y$", r"$q_z$", r"$q_w$"]
    comp_colors = ["lightsalmon", "red", "peru", "maroon"]
    for k in range(4):
        ax_b.plot(t_nom_arr, qn_arr[:, k], "-", color=comp_colors[k],
                  alpha=0.45, lw=1.5)
        ax_b.plot(t_safe_arr, qs_arr[:, k], "--", color=comp_colors[k],
                  alpha=1.0, lw=1.8, label=comp_labels[k])
    ax_b.set_xlabel("time (s)"); ax_b.set_ylabel("quaternion")
    ax_b.set_title("(b) quaternion (solid: nom, dashed: filt)")
    ax_b.legend(fontsize=8, ncol=4); ax_b.grid(alpha=0.3)

    # (c) HJB value V(t)  --  true obstacle (solid) + CBF/inflated (dashed)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.plot(np.arange(len(Vs_nom)) * dt, Vs_nom, "-",
              color="#1f77b4", lw=2, label="nominal (true obs)")
    ax_c.plot(np.arange(len(Vs_safe)) * dt, Vs_safe, "-",
              color="crimson", lw=2, label="filtered (true obs)")
    if safety_margin > 0.0:
        ax_c.plot(np.arange(len(Vs_cbf_safe)) * dt, Vs_cbf_safe, "--",
                  color="darkorange", lw=1.3, alpha=0.9,
                  label=f"filtered (CBF, +{safety_margin:.0%} obs)")
    ax_c.axhline(0.0, color="k", lw=0.6, ls=":")
    ax_c.set_xlabel("time (s)"); ax_c.set_ylabel(r"$V(p, q)$")
    ax_c.set_title(r"(c) HJB value ($\geq 0$ = safe);"
                   "\nsolid=true obstacle, dashed=CBF (inflated)")
    ax_c.legend(fontsize=7); ax_c.grid(alpha=0.3)

    # (d) Margins
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.plot(t_nom_arr, hp_nom, "-", color="#1f77b4", label=r"nom $h_p$")
    ax_d.plot(t_nom_arr, hq_nom, "-", color="#1f77b4", alpha=0.55, label=r"nom $h_q$")
    ax_d.plot(t_safe_arr, hp_safe, "--", color="crimson", label=r"filt $h_p$")
    ax_d.plot(t_safe_arr, hq_safe, "--", color="crimson", alpha=0.55, label=r"filt $h_q$")
    ax_d.axhline(0.0, color="k", lw=0.6, ls=":")
    ax_d.set_xlabel("time (s)"); ax_d.set_ylabel(r"$h$ (m / rad)")
    ax_d.set_title("(d) position & orientation margins")
    ax_d.legend(fontsize=8); ax_d.grid(alpha=0.3)

    # (e) CBF correction
    ax_e = fig.add_subplot(gs[1, 2])
    ax_e.semilogy(np.arange(len(us_safe)) * dt, us_safe + 1e-12, "-",
                  color="crimson", lw=1.5)
    ax_e.set_xlabel("time (s)"); ax_e.set_ylabel(r"$\|u_{6\mathrm{D}}\|$ (log)")
    ax_e.set_title(f"(e) CBF correction ({qp_active}/{len(us_safe)} active)")
    ax_e.grid(alpha=0.3, which="both")

    title = (
        f"SE(3) HJB safety filter -- ANALYTICAL (closed-form inner) on "
        f"learned LPV-DS  |  "
        f"min h: nom={h_nom:+.3f}  filt={h_safe:+.3f}  |  "
        f"t_att: nom={_fmt_t(t_nom_v, max_steps, dt)}  "
        f"filt={_fmt_t(t_safe_v, max_steps, dt)}  |  "
        f"wall: nom={t_nom:.1f}s  filt={t_filt:.1f}s"
    )
    if title_suffix:
        title += f"   [{title_suffix}]"
    fig.suptitle(title, fontsize=10)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, fname)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    if show_progress:
        print(f"[hjb-analytical] figure saved: {out_path}")
    return {
        "fig_path": out_path,
        "ps_nom": ps_nom, "qs_nom": qs_nom,
        "ps_safe": ps_safe, "qs_safe": qs_safe,
        "Vs_safe": Vs_safe, "us_safe": us_safe, "taus_safe": taus_safe,
        "h_nom": h_nom, "h_safe": h_safe,
        "qp_active": qp_active,
        "wall_nom": t_nom, "wall_filt": t_filt,
    }
