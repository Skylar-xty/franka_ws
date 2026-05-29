"""Visualisation of the dynamic-obstacle HJB safety filter.

Two outputs:

* ``plot_se3_hjb_dynamic(...) -> path/to/figure_hjb_se3_dynamic.png``
    5-panel static figure mirroring ``src.safety.plot_hjb``, with the
    moving obstacle shown as a fading TRAIL of spheres + a solid
    ``p_obs(t)`` line in panel (a).

* ``animate_se3_hjb_dynamic(...) -> path/to/animation_hjb_se3.mp4``
    matplotlib FuncAnimation: each frame plots the ego pose + the
    obstacle pose SYNCHRONISED at the same absolute time. Requires ffmpeg
    in PATH; falls back to an ``.gif`` via ``PillowWriter`` if ffmpeg is
    unavailable.

Both functions internally call the dynamic-aware rollouts in
``src.dynamic.online_hjb_dynamic``.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as manim
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  registers '3d'
from scipy.spatial.transform import Rotation as R

from src.safety.online_hjb import SE3DS, angle_between, LinearPosDS
from src.dynamic.dynamic_obstacle import DynamicPoseObstacle
from src.dynamic.online_hjb_dynamic import (
    rollout_dynamic, safety_h_dynamic,
)


# =============================================================================
# Helpers
# =============================================================================

def _build_se3(quat_obj: Any, dt: float, alpha_pos: float,
               p_att_np: np.ndarray) -> tuple[SE3DS, str]:
    """Coupled SE(3) LPV-DS if ``quat_obj.velocity`` exists, else decoupled."""
    if hasattr(quat_obj, "velocity") and hasattr(quat_obj, "p_att"):
        return SE3DS(quat_obj, quat_obj, dt=dt), "coupled SE(3) LPV-DS"
    pos_ds = LinearPosDS(p_att=p_att_np, alpha=alpha_pos)
    return SE3DS(pos_ds, quat_obj, dt=dt), f"decoupled (LinearPosDS alpha={alpha_pos})"


def _t_attractor(ps, max_steps: int, dt: float) -> float | None:
    converged = len(ps) <= max_steps
    return ((len(ps) - 1) * dt) if converged else None


def _fmt_t(t: float | None, max_steps: int, dt: float) -> str:
    return f"{t:.2f}s" if t is not None else f">{max_steps * dt:.2f}s (no conv)"


def _margins_dynamic(ps, qs, ts, dyn_obs: DynamicPoseObstacle):
    """Compute per-step (h_p, h_q) margins against the MOVING obstacle."""
    h_p = np.zeros(len(ps))
    h_q = np.zeros(len(ps))
    for i, (p, q, t) in enumerate(zip(ps, qs, ts)):
        p_obs_t, q_obs_t = dyn_obs.pose_at(t)
        h_p[i] = float(np.linalg.norm(p - p_obs_t)) - dyn_obs.r_p
        h_q[i] = angle_between(q, q_obs_t) - dyn_obs.r_q
    return h_p, h_q


# =============================================================================
# Static figure
# =============================================================================

def plot_se3_hjb_dynamic(
    quat_obj: Any,
    p_init: np.ndarray,
    q_init: R,
    p_att: np.ndarray,
    dyn_obs: DynamicPoseObstacle,
    dt: float,
    *,
    out_dir: str = "results_main",
    fname: str = "figure_hjb_se3_dynamic.png",
    alpha_pos: float = 1.0,
    alpha_cbf: float = 3.0,
    max_steps: int = 300,
    inner_max_steps: int = 50,
    eps_p: float = 1e-2,
    eps_q: float = 5e-2,
    t_start: float = 0.0,
    n_obs_snapshots: int = 8,
    mode: str = "min",
    title_suffix: str = "",
    show_progress: bool = True,
    progress_every: int = 30,
) -> str:
    """5-panel static figure for the dynamic-obstacle HJB filter.

    Panels:
        (a) 3D pose trajectory + moving-obstacle trail (snapshot spheres) +
            body frames on the filtered trajectory.
        (b) Quaternion components nominal vs filtered.
        (c) HJB value V(t).
        (d) Position / orientation safety margins h_p(t), h_q(t) -- both
            evaluated against the *time-varying* obstacle.
        (e) CBF correction magnitude ||u_6D||(t).
    """
    p_init_np = np.asarray(p_init, dtype=float).reshape(-1)
    p_att_np = np.asarray(p_att, dtype=float).reshape(-1)
    se3, mode_str = _build_se3(quat_obj, dt, alpha_pos, p_att_np)
    path_radius = max(float(np.linalg.norm(p_init_np - p_att_np)), 1e-2)
    if show_progress:
        print(f"[hjb-dyn] SE(3) DS built [{mode_str}]; "
              f"obstacle='{dyn_obs.label}', r_p={dyn_obs.r_p:.3f}, "
              f"r_q={dyn_obs.r_q:.3f}rad")

    # ---- nominal vs filtered (both see the SAME moving obstacle) ----------
    if show_progress:
        print("[hjb-dyn] running nominal rollout ...")
    out_nom = rollout_dynamic(
        se3, p_init_np, q_init, dyn_obs,
        t_start=t_start, max_steps=max_steps,
        eps_p=eps_p, eps_q=eps_q, safety=False, mode=mode,
    )
    ps_nom, qs_nom, ts_nom, Vs_nom, _, _, hs_nom = out_nom

    if show_progress:
        print(f"[hjb-dyn] running filtered rollout  "
              f"(max_steps={max_steps}, inner={inner_max_steps}) ...")
    out_safe = rollout_dynamic(
        se3, p_init_np, q_init, dyn_obs,
        t_start=t_start, max_steps=max_steps,
        eps_p=eps_p, eps_q=eps_q, safety=True, alpha_cbf=alpha_cbf,
        inner_max_steps=inner_max_steps, mode=mode,
        verbose=progress_every,
    )
    ps_safe, qs_safe, ts_safe, Vs_safe, _, us_safe, hs_safe = out_safe

    # ---- statistics --------------------------------------------------------
    hp_nom, hq_nom = _margins_dynamic(ps_nom, qs_nom, ts_nom, dyn_obs)
    hp_safe, hq_safe = _margins_dynamic(ps_safe, qs_safe, ts_safe, dyn_obs)
    _combine = np.minimum if mode == "min" else np.maximum
    h_nom = float(np.min(_combine(hp_nom, hq_nom)))
    h_safe = float(np.min(_combine(hp_safe, hq_safe)))
    qp_active = int((us_safe > 1e-6).sum())
    t_nom_v = _t_attractor(ps_nom, max_steps, dt)
    t_safe_v = _t_attractor(ps_safe, max_steps, dt)
    if show_progress:
        print(f"[hjb-dyn] t_attractor: nominal={_fmt_t(t_nom_v, max_steps, dt)}   "
              f"filtered={_fmt_t(t_safe_v, max_steps, dt)}")
        print(f"[hjb-dyn] nominal min h = {h_nom:+.4f}   "
              f"filtered min h = {h_safe:+.4f}   "
              f"QP active {qp_active}/{len(us_safe)}")

    # ---- obstacle snapshot times for the trail ----------------------------
    snap_times = np.linspace(ts_safe[0], ts_safe[-1], n_obs_snapshots)
    p_obs_snap, q_obs_snap = dyn_obs.sample(snap_times.tolist())
    # Continuous obstacle path for a smooth line
    dense_times = np.linspace(ts_safe[0], ts_safe[-1], 200)
    p_obs_dense, _ = dyn_obs.sample(dense_times.tolist())

    # ---- 5-panel figure ----------------------------------------------------
    P_nom = np.asarray(ps_nom)
    P_safe = np.asarray(ps_safe)

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.4, 1.0, 1.0],
                          hspace=0.30, wspace=0.30,
                          top=0.93, bottom=0.07, left=0.05, right=0.97)

    # ----- (a) 3D pose + obstacle trail -----
    ax_a = fig.add_subplot(gs[:, 0], projection="3d")
    ax_a.plot(P_nom[:, 0], P_nom[:, 1], P_nom[:, 2], "-",
              color="#1f77b4", lw=2, label="nominal")
    ax_a.plot(P_safe[:, 0], P_safe[:, 1], P_safe[:, 2], "--",
              color="crimson", lw=2, label="filtered")
    ax_a.scatter([p_att_np[0]], [p_att_np[1]], [p_att_np[2]],
                 c="black", s=150, marker="*", label=r"$p_{att}$")
    ax_a.scatter([p_init_np[0]], [p_init_np[1]], [p_init_np[2]],
                 c="green", s=80, marker="^", label=r"$p_0$")

    # Obstacle continuous trail
    ax_a.plot(p_obs_dense[:, 0], p_obs_dense[:, 1], p_obs_dense[:, 2],
              "-", color="gray", lw=1.0, alpha=0.5,
              label=r"$p_{obs}(t)$ path")

    # Obstacle snapshot spheres (fading from light to dark)
    u_sphere, v_sphere = np.mgrid[0:2 * np.pi:14j, 0:np.pi:8j]
    for k, (p_o, t_k) in enumerate(zip(p_obs_snap, snap_times)):
        alpha = 0.20 + 0.55 * (k / max(1, n_obs_snapshots - 1))
        ax_a.plot_wireframe(
            p_o[0] + dyn_obs.r_p * np.cos(u_sphere) * np.sin(v_sphere),
            p_o[1] + dyn_obs.r_p * np.sin(u_sphere) * np.sin(v_sphere),
            p_o[2] + dyn_obs.r_p * np.cos(v_sphere),
            color="black", alpha=alpha, lw=0.3,
        )
        ax_a.scatter([p_o[0]], [p_o[1]], [p_o[2]],
                     c="black", s=20, marker="o",
                     alpha=alpha,
                     label=(r"$p_{obs}$ snapshots" if k == 0 else None))

    # Body frame triads on filtered trajectory
    frame_scale = 0.10 * path_radius
    stride = max(1, len(qs_safe) // 12)
    for i in range(0, len(qs_safe), stride):
        Rmat = qs_safe[i].as_matrix()
        for j, col in enumerate(["#FF6666", "#33AA33", "#3388EE"]):
            ax_a.quiver(P_safe[i, 0], P_safe[i, 1], P_safe[i, 2],
                        Rmat[0, j], Rmat[1, j], Rmat[2, j],
                        length=frame_scale, color=col, alpha=0.85,
                        lw=1.0, arrow_length_ratio=0.25)

    # Convergence marker on the filtered trajectory (if reached)
    converged_safe = (t_safe_v is not None)
    if converged_safe:
        ax_a.scatter([P_safe[-1, 0]], [P_safe[-1, 1]], [P_safe[-1, 2]],
                     c="lime", s=200, marker="*", edgecolors="black",
                     linewidths=1.5, zorder=10,
                     label=fr"$\star$ converged $t={t_safe_v:.2f}$s")

    ax_a.set_xlabel("x"); ax_a.set_ylabel("y"); ax_a.set_zlabel("z")
    ax_a.set_title("(a) SE(3) pose trajectory + moving obstacle\n"
                   r"(black spheres: $p_{obs}(t)$ snapshots, dark = late)")
    ax_a.legend(loc="best", fontsize=7)

    # ----- (b) Quaternion components -----
    t_nom = ts_nom - ts_nom[0]
    t_safe = ts_safe - ts_safe[0]
    ax_b = fig.add_subplot(gs[0, 1])
    qn_arr = np.array([q.as_quat() for q in qs_nom])
    qs_arr = np.array([q.as_quat() for q in qs_safe])
    comp_labels = [r"$q_x$", r"$q_y$", r"$q_z$", r"$q_w$"]
    comp_colors = ["lightsalmon", "red", "peru", "maroon"]
    for k in range(4):
        ax_b.plot(t_nom, qn_arr[:, k], "-", color=comp_colors[k],
                  alpha=0.45, lw=1.5)
        ax_b.plot(t_safe, qs_arr[:, k], "--", color=comp_colors[k],
                  alpha=1.0, lw=1.8, label=comp_labels[k])
    ax_b.set_xlabel("time (s)"); ax_b.set_ylabel("quaternion")
    ax_b.set_title("(b) quaternion (solid: nom, dashed: filt)")
    ax_b.legend(fontsize=8, ncol=4); ax_b.grid(alpha=0.3)

    # ----- (c) HJB value V(t) -----
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.plot(t_nom[:-1], Vs_nom, "-", color="#1f77b4", lw=2, label="nominal")
    ax_c.plot(t_safe[:-1], Vs_safe, "--", color="crimson", lw=2, label="filtered")
    ax_c.axhline(0.0, color="k", lw=0.6, ls=":")
    ax_c.set_xlabel("time (s)"); ax_c.set_ylabel(r"$V(p, q; t)$")
    ax_c.set_title(r"(c) HJB value  ($\geq 0$ = safe)")
    ax_c.legend(fontsize=8); ax_c.grid(alpha=0.3)

    # ----- (d) Safety margins -----
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.plot(t_nom, hp_nom, "-", color="#1f77b4", label=r"nom $h_p$")
    ax_d.plot(t_nom, hq_nom, "-", color="#1f77b4", alpha=0.55, label=r"nom $h_q$")
    ax_d.plot(t_safe, hp_safe, "--", color="crimson", label=r"filt $h_p$")
    ax_d.plot(t_safe, hq_safe, "--", color="crimson", alpha=0.55, label=r"filt $h_q$")
    ax_d.axhline(0.0, color="k", lw=0.6, ls=":")
    ax_d.set_xlabel("time (s)"); ax_d.set_ylabel(r"$h$  (m / rad)")
    ax_d.set_title("(d) position & orientation margins (vs moving obs)")
    ax_d.legend(fontsize=8); ax_d.grid(alpha=0.3)

    # ----- (e) CBF correction -----
    ax_e = fig.add_subplot(gs[1, 2])
    ax_e.semilogy(t_safe[:-1], us_safe + 1e-12, "-", color="crimson", lw=1.5)
    ax_e.set_xlabel("time (s)"); ax_e.set_ylabel(r"$\|u_{6\mathrm{D}}\|$ (log)")
    ax_e.set_title(f"(e) CBF correction  ({qp_active}/{len(us_safe)} active)")
    ax_e.grid(alpha=0.3, which="both")

    title = (
        f"SE(3) HJB filter -- DYNAMIC obstacle '{dyn_obs.label}'  |  "
        f"min h: nom={h_nom:+.3f}  filt={h_safe:+.3f}  |  "
        f"t_att: nom={_fmt_t(t_nom_v, max_steps, dt)}  "
        f"filt={_fmt_t(t_safe_v, max_steps, dt)}"
    )
    if title_suffix:
        title += f"   [{title_suffix}]"
    fig.suptitle(title, fontsize=11)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, fname)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    if show_progress:
        print(f"[hjb-dyn] figure saved: {out_path}")
    # Stash rollout outputs for the animate_* helper to reuse
    return {
        "fig_path": out_path,
        "ps_nom": ps_nom, "qs_nom": qs_nom, "ts_nom": ts_nom,
        "ps_safe": ps_safe, "qs_safe": qs_safe, "ts_safe": ts_safe,
        "Vs_safe": Vs_safe, "us_safe": us_safe,
        "h_nom": h_nom, "h_safe": h_safe,
        "qp_active": qp_active,
        "converged_safe": converged_safe,
        "t_convergence_safe": t_safe_v,                 # None if not converged
        "p_convergence_safe": (np.asarray(ps_safe[-1])
                                if converged_safe else None),
        "max_steps": max_steps,
        "dt": dt,
    }


# =============================================================================
# Animation (MP4 if ffmpeg, else GIF)
# =============================================================================

def animate_se3_hjb_dynamic(
    rollout_result: dict,
    dyn_obs: DynamicPoseObstacle,
    p_att: np.ndarray,
    *,
    out_dir: str = "results_main",
    fname: str = "animation_hjb_se3_dynamic.mp4",
    stride: int = 5,
    fps: int = 20,
    show_progress: bool = True,
) -> str:
    """Render a synchronised ego + obstacle MP4 animation.

    Parameters
    ----------
    rollout_result : dict
        The dict returned by :func:`plot_se3_hjb_dynamic` (must contain
        ``ps_safe``, ``qs_safe``, ``ts_safe``).
    dyn_obs : DynamicPoseObstacle
    p_att : (3,) ndarray
    stride : int
        Use every ``stride``-th frame from the rollout (1 = full resolution).
    fps : int
        Frames per second of the output MP4/GIF.
    """
    ps_safe = np.asarray(rollout_result["ps_safe"])
    qs_safe = rollout_result["qs_safe"]
    ts_safe = rollout_result["ts_safe"]
    p_att_np = np.asarray(p_att, dtype=float).reshape(-1)

    # Convergence info (if the rollout reached the attractor early)
    converged_safe = rollout_result.get("converged_safe", False)
    t_conv = rollout_result.get("t_convergence_safe", None)
    p_conv = rollout_result.get("p_convergence_safe", None)
    conv_idx = len(ts_safe) - 1 if converged_safe else None   # last frame == converge

    frame_idxs = list(range(0, len(ts_safe), stride))
    if frame_idxs[-1] != len(ts_safe) - 1:
        frame_idxs.append(len(ts_safe) - 1)
    n_frames = len(frame_idxs)

    # Pre-compute obstacle poses at every shown frame
    obs_ps = np.array([dyn_obs.position_at(ts_safe[i]) for i in frame_idxs])

    # Path-radius for sphere mesh scale
    path_radius = max(float(np.linalg.norm(ps_safe[0] - p_att_np)), 1e-2)
    frame_scale = 0.10 * path_radius

    # Figure setup
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    all_p = np.concatenate([ps_safe, obs_ps], axis=0)
    pad = 0.10 * (all_p.max(axis=0) - all_p.min(axis=0) + 1e-9)
    ax.set_xlim(all_p[:, 0].min() - pad[0], all_p[:, 0].max() + pad[0])
    ax.set_ylim(all_p[:, 1].min() - pad[1], all_p[:, 1].max() + pad[1])
    ax.set_zlim(all_p[:, 2].min() - pad[2], all_p[:, 2].max() + pad[2])
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.scatter(*p_att_np, c="black", s=150, marker="*", label=r"$p_{att}$")
    ax.scatter(*ps_safe[0], c="green", s=80, marker="^", label=r"$p_0$")

    # Persistent artists (updated per frame)
    line_ego, = ax.plot([], [], [], "-", color="crimson",
                        lw=2, label="filtered ego")
    line_obs, = ax.plot([], [], [], "-", color="gray",
                        lw=1.0, alpha=0.6, label=r"$p_{obs}(t)$ trail")
    pt_ego = ax.scatter([], [], [], c="crimson", s=60,
                        marker="o", label="ego now")
    pt_obs = ax.scatter([], [], [], c="black", s=120,
                        marker="o", label="obstacle now")

    # Convergence marker -- drawn once we reach the converge frame, stays after.
    pt_conv = ax.scatter([], [], [], c="lime", s=220, marker="*",
                         edgecolors="black", linewidths=1.5, zorder=10,
                         label="converged"
                         if converged_safe else "_nolegend_")
    # Hide initially by placing at NaN (matplotlib 3D doesn't support set_visible
    # cleanly on a scatter, so we update offsets3d).
    pt_conv._offsets3d = ([np.nan], [np.nan], [np.nan])

    # Body-frame triad: 3 quivers we replace each frame
    triad_artists = []

    # Obstacle wireframe sphere -- re-drawn each frame
    sphere_artist = [None]

    u_sphere, v_sphere = np.mgrid[0:2 * np.pi:14j, 0:np.pi:8j]
    legend_done = [False]

    def update(frame_count):
        idx = frame_idxs[frame_count]
        # Trails
        line_ego.set_data(ps_safe[:idx + 1, 0], ps_safe[:idx + 1, 1])
        line_ego.set_3d_properties(ps_safe[:idx + 1, 2])
        obs_ps_so_far = obs_ps[:frame_count + 1]
        line_obs.set_data(obs_ps_so_far[:, 0], obs_ps_so_far[:, 1])
        line_obs.set_3d_properties(obs_ps_so_far[:, 2])

        # Current points
        pt_ego._offsets3d = ([ps_safe[idx, 0]], [ps_safe[idx, 1]],
                              [ps_safe[idx, 2]])
        pt_obs._offsets3d = ([obs_ps[frame_count, 0]],
                              [obs_ps[frame_count, 1]],
                              [obs_ps[frame_count, 2]])

        # Body-frame triad
        for art in triad_artists:
            art.remove()
        triad_artists.clear()
        Rmat = qs_safe[idx].as_matrix()
        for j, col in enumerate(["#FF6666", "#33AA33", "#3388EE"]):
            q = ax.quiver(ps_safe[idx, 0], ps_safe[idx, 1], ps_safe[idx, 2],
                          Rmat[0, j], Rmat[1, j], Rmat[2, j],
                          length=frame_scale, color=col, lw=1.5,
                          arrow_length_ratio=0.25)
            triad_artists.append(q)

        # Obstacle sphere
        if sphere_artist[0] is not None:
            sphere_artist[0].remove()
        po = obs_ps[frame_count]
        sphere_artist[0] = ax.plot_wireframe(
            po[0] + dyn_obs.r_p * np.cos(u_sphere) * np.sin(v_sphere),
            po[1] + dyn_obs.r_p * np.sin(u_sphere) * np.sin(v_sphere),
            po[2] + dyn_obs.r_p * np.cos(v_sphere),
            color="black", alpha=0.35, lw=0.5,
        )

        # Convergence marker: show once we reach the converge frame.
        if converged_safe and conv_idx is not None and idx >= conv_idx:
            pt_conv._offsets3d = (
                [p_conv[0]], [p_conv[1]], [p_conv[2]],
            )
            conv_tag = fr"  $\star$ CONVERGED @ t={t_conv:.2f}s"
        else:
            conv_tag = ""

        ax.set_title(f"t = {ts_safe[idx]:.2f}s   "
                     f"(frame {frame_count+1}/{n_frames}){conv_tag}")
        if not legend_done[0]:
            ax.legend(loc="upper left", fontsize=8)
            legend_done[0] = True

    anim = manim.FuncAnimation(
        fig, update, frames=n_frames, interval=1000 // fps, blit=False,
    )

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, fname)

    saved_path = None
    try:
        if show_progress:
            print(f"[hjb-dyn] rendering MP4 ({n_frames} frames @ {fps}fps)...")
        writer = manim.FFMpegWriter(fps=fps, bitrate=2400)
        anim.save(out_path, writer=writer, dpi=120)
        saved_path = out_path
    except (FileNotFoundError, RuntimeError) as e:
        # ffmpeg unavailable -> fall back to GIF
        if show_progress:
            print(f"[hjb-dyn] ffmpeg failed ({e.__class__.__name__}: {e}); "
                  f"falling back to .gif")
        gif_path = os.path.splitext(out_path)[0] + ".gif"
        writer = manim.PillowWriter(fps=fps)
        anim.save(gif_path, writer=writer, dpi=100)
        saved_path = gif_path

    plt.close(fig)
    if show_progress:
        print(f"[hjb-dyn] animation saved: {saved_path}")
    return saved_path
