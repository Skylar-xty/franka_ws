"""Plot the SE(3) HJB / CBF safety filter on a *trained* Quaternion-DS.

Public entry point: :func:`plot_se3_hjb`.

The function takes a learned ``quat_class`` (orientation DS on SO(3)), pairs it
with a trivial :class:`LinearPosDS` (this repo doesn't learn a position DS --
see README), drops a single ``PoseObstacle`` on the joint nominal path, then
runs nominal vs HJB-filtered SE(3) rollouts and saves a 5-panel figure:

    (a) 3D position trajectory + body-frame triads on the filtered run
    (b) Quaternion components vs time (nominal vs filtered)
    (c) HJB value V(t)
    (d) Position / orientation safety margins  h_p, h_q
    (e) CBF correction magnitude  ||u_6D||(t)
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  registers '3d'
from scipy.spatial.transform import Rotation as R

from src.safety.online_hjb import (
    LinearPosDS, SE3DS, PoseObstacle, rollout, angle_between,
)


__all__ = ["plot_se3_hjb"]


def _place_obstacle(
    ps_pre, qs_pre, p_att_np: np.ndarray,
    idx_frac: float, r_p: float, r_q: float,
) -> PoseObstacle:
    """Drop a pose obstacle on the nominal path, offset perpendicular to it.

    ``idx_frac`` is interpreted as a **step-count** fraction of the
    pre-rollout:  idx = int(idx_frac * len(ps_pre)).

    Note: with exponential-decay dynamics, the step-count midpoint
    (idx_frac=0.5) is NOT the spatial midpoint -- the rollout slows down
    as it approaches the attractor, so half-the-steps already corresponds
    to ~5-20% of the original distance remaining. If you want the obstacle
    earlier in the spatial path, use a smaller idx_frac (e.g. 0.10-0.20).
    """
    idx = int(idx_frac * len(ps_pre))
    idx = max(1, min(idx, len(ps_pre) - 2))           # keep tangent well-defined

    tangent = ps_pre[idx + 1] - ps_pre[idx]
    tangent = tangent / (np.linalg.norm(tangent) + 1e-9)
    seed = (np.array([1.0, 0.0, 0.0])
            if abs(tangent[0]) < 0.9 else np.array([0.0, 1.0, 0.0]))
    perp = seed - (seed @ tangent) * tangent
    perp = perp / (np.linalg.norm(perp) + 1e-9)

    p_obs = ps_pre[idx] + 0.6 * r_p * perp
    q_obs = R.from_rotvec(0.6 * r_q * np.array([0.0, 0.0, 1.0])) * qs_pre[idx]
    return PoseObstacle(p_obs=p_obs, q_obs=q_obs, r_p=r_p, r_q=r_q)


def _margins(ps, qs, obs: PoseObstacle):
    h_p = np.array([np.linalg.norm(p - obs.p_obs) - obs.r_p for p in ps])
    h_q = np.array([angle_between(q, obs.q_obs) - obs.r_q for q in qs])
    return h_p, h_q


def _t_attractor(ps, max_steps: int, dt: float) -> float | None:
    """Time (s) at which the outer rollout entered the (eps_p, eps_q) ball
    around the attractor. ``None`` if it never converged in ``max_steps``.

    ``rollout`` appends ``(p0, q0)`` first and adds one element per
    integration step, breaking *before* the append on convergence, so
    ``len(ps) = step_at_break + 1`` and ``t = step_at_break * dt``.
    """
    converged = len(ps) <= max_steps        # i.e. broke out of the for loop
    return ((len(ps) - 1) * dt) if converged else None


def _fmt_t(t: float | None, max_steps: int, dt: float) -> str:
    return f"{t:.2f}s" if t is not None else f">{max_steps * dt:.2f}s (no conv)"


def plot_se3_hjb(
    quat_obj: Any,
    p_init: np.ndarray,
    q_init: R,
    p_att: np.ndarray,
    dt: float,
    *,
    out_dir: str = "results_main",
    fname: str = "figure_hjb_se3.png",
    alpha_pos: float = 1.0,
    r_p_frac: float = 0.12,
    r_q: float = 0.18,
    idx_frac: float = 0.40,
    alpha_cbf: float = 3.0,
    max_steps: int = 300,
    inner_max_steps: int = 50,
    eps_p: float = 1e-2,
    eps_q: float = 5e-2,
    mode: str = "min",
    title_suffix: str = "",
    show_progress: bool = True,
    progress_every: int = 10,
) -> str:
    """Run SE(3) HJB safety-filter visualization on a learned SO(3) DS.

    Parameters
    ----------
    quat_obj
        A trained ``quat_class`` instance (``begin()`` already called).
    p_init, q_init
        Initial pose. ``p_init`` is ``(3,)``; ``q_init`` is a scipy ``Rotation``.
    p_att
        Position attractor ``(3,)``. The orientation attractor is read from
        ``quat_obj.q_att``.
    dt
        Integration step (seconds). Typically the dataset ``dt``.
    out_dir, fname
        Where to save the figure. Defaults to ``results_main/figure_hjb_se3.png``.
    alpha_pos
        Position-DS decay rate (``LinearPosDS(p_att, alpha)``).
    r_p_frac
        Position obstacle radius as a fraction of ``||p_init - p_att||``.
    r_q
        Orientation obstacle radius (radians).
    idx_frac
        Place obstacle at ``idx_frac`` along the nominal pre-rollout.
    alpha_cbf
        CBF rate; larger = more conservative (tighter to the boundary).
    max_steps, inner_max_steps
        Outer rollout length and inner gradient rollout length.
    eps_p, eps_q
        Convergence tolerances on position (m) and orientation (rad).
    title_suffix
        Free-form text appended to the figure title.
    show_progress
        If True, print phase-level progress (build / pre / nominal / filtered).
    progress_every
        Print one progress line every ``progress_every`` outer steps inside the
        filtered rollout. Set to 0 to silence.

    Returns
    -------
    str
        Absolute path of the saved figure.
    """
    p_init_np = np.asarray(p_init, dtype=float).reshape(-1)
    p_att_np  = np.asarray(p_att,  dtype=float).reshape(-1)

    # Detect coupled SE(3) LPV-DS (Sun et al. 2024):
    # if quat_obj exposes .velocity(p, q) AND .p_att, use it as a *joint*
    # DS (pos_ds is ori_ds is quat_obj) so the joint mixing function
    # gamma_k(p, q) drives both halves. Otherwise fall back to the legacy
    # decoupled wiring (LinearPosDS + quat_class).
    coupled = hasattr(quat_obj, "velocity") and hasattr(quat_obj, "p_att")
    if coupled:
        se3 = SE3DS(quat_obj, quat_obj, dt=dt)            # coupled mode
        mode_str = "coupled SE(3) LPV-DS"
    else:
        pos_ds = LinearPosDS(p_att=p_att_np, alpha=alpha_pos)
        se3    = SE3DS(pos_ds, quat_obj, dt=dt)           # decoupled mode
        mode_str = f"decoupled (LinearPosDS alpha={alpha_pos})"

    path_radius = max(float(np.linalg.norm(p_init_np - p_att_np)), 1e-2)
    r_p = r_p_frac * path_radius
    if show_progress:
        print(f"[hjb] SE(3) DS built [{mode_str}]. "
              f"path_radius={path_radius:.3f},  "
              f"r_p={r_p:.3f}, r_q={r_q:.3f} rad")

    # ---- 1. obstacle-free pre-rollout to choose obstacle location -----------
    ps_pre, qs_pre, *_ = rollout(
        se3, p_init_np, q_init, obs=None, safety=False,
        max_steps=max_steps, eps_p=eps_p, eps_q=eps_q,
    )
    obs = _place_obstacle(ps_pre, qs_pre, p_att_np, idx_frac, r_p, r_q)
    if show_progress:
        print(f"[hjb] obstacle: p_obs={obs.p_obs.round(3).tolist()}")

    # ---- 2. nominal vs filtered rollouts ------------------------------------
    if show_progress:
        print("[hjb] running nominal rollout ...")
    ps_nom, qs_nom, Vs_nom, _, _ = rollout(
        se3, p_init_np, q_init, obs, safety=False,
        max_steps=max_steps, eps_p=eps_p, eps_q=eps_q, mode=mode,
    )
    if show_progress:
        print(f"[hjb] running filtered rollout  "
              f"(max_steps={max_steps}, inner={inner_max_steps}) ...")
    ps_safe, qs_safe, Vs_safe, _, us_safe = rollout(
        se3, p_init_np, q_init, obs, safety=True, alpha_cbf=alpha_cbf,
        max_steps=max_steps, inner_max_steps=inner_max_steps,
        eps_p=eps_p, eps_q=eps_q, mode=mode,
        verbose=progress_every,
    )

    # ---- 3. safety stats ----------------------------------------------------
    hp_nom,  hq_nom  = _margins(ps_nom,  qs_nom,  obs)
    hp_safe, hq_safe = _margins(ps_safe, qs_safe, obs)
    _combine  = np.minimum if mode == "min" else np.maximum
    h_nom     = float(np.min(_combine(hp_nom,  hq_nom)))
    h_safe    = float(np.min(_combine(hp_safe, hq_safe)))
    qp_active = int((us_safe > 1e-6).sum())

    # t_attractor:  time the outer rollout took to reach (p_att, q_att)
    t_pre_v  = _t_attractor(ps_pre,  max_steps, dt)
    t_nom_v  = _t_attractor(ps_nom,  max_steps, dt)
    t_safe_v = _t_attractor(ps_safe, max_steps, dt)
    if show_progress:
        print(f"[hjb] t_attractor:  pre={_fmt_t(t_pre_v, max_steps, dt)}   "
              f"nominal={_fmt_t(t_nom_v, max_steps, dt)}   "
              f"filtered={_fmt_t(t_safe_v, max_steps, dt)}")
        print(f"[hjb] nominal  min h = {h_nom:+.4f}"
              f"   filtered min h = {h_safe:+.4f}"
              f"   QP active {qp_active}/{len(us_safe)}")

    # ---- 4. figure  ---------------------------------------------------------
    P_nom  = np.asarray(ps_nom)
    P_safe = np.asarray(ps_safe)
    t_nom  = np.arange(len(ps_nom))  * dt
    t_safe = np.arange(len(ps_safe)) * dt

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.4, 1.0, 1.0],
                          hspace=0.30, wspace=0.30,
                          top=0.93, bottom=0.07, left=0.05, right=0.97)

    # (a) 3D pose trajectory + body frames on filtered ------------------------
    ax_a = fig.add_subplot(gs[:, 0], projection="3d")
    ax_a.plot(P_nom[:, 0],  P_nom[:, 1],  P_nom[:, 2],  "-",
              color="#1f77b4", lw=2, label="nominal")
    ax_a.plot(P_safe[:, 0], P_safe[:, 1], P_safe[:, 2], "--",
              color="crimson", lw=2, label="filtered")
    ax_a.scatter([obs.p_obs[0]], [obs.p_obs[1]], [obs.p_obs[2]],
                 c="black", s=80,  marker="o", label=r"$p_{obs}$")
    ax_a.scatter([p_att_np[0]], [p_att_np[1]], [p_att_np[2]],
                 c="black", s=150, marker="*", label=r"$p_{att}$")
    ax_a.scatter([p_init_np[0]], [p_init_np[1]], [p_init_np[2]],
                 c="green", s=80,  marker="^", label=r"$p_0$")
    u_, v_ = np.mgrid[0:2 * np.pi:18j, 0:np.pi:10j]
    ax_a.plot_wireframe(
        obs.p_obs[0] + r_p * np.cos(u_) * np.sin(v_),
        obs.p_obs[1] + r_p * np.sin(u_) * np.sin(v_),
        obs.p_obs[2] + r_p * np.cos(v_),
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
    ax_a.set_title("(a) SE(3) pose trajectory  (body frames on filtered)")
    ax_a.legend(loc="best", fontsize=8)

    # (b) Quaternion components vs time --------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    qn_arr = np.array([q.as_quat() for q in qs_nom])
    qs_arr = np.array([q.as_quat() for q in qs_safe])
    comp_labels = [r"$q_x$", r"$q_y$", r"$q_z$", r"$q_w$"]
    comp_colors = ["lightsalmon", "red", "peru", "maroon"]
    for k in range(4):
        ax_b.plot(t_nom,  qn_arr[:, k], "-",  color=comp_colors[k],
                  alpha=0.45, lw=1.5)
        ax_b.plot(t_safe, qs_arr[:, k], "--", color=comp_colors[k],
                  alpha=1.0,  lw=1.8, label=comp_labels[k])
    ax_b.set_xlabel("time (s)"); ax_b.set_ylabel("quaternion")
    ax_b.set_title("(b) quaternion components  (solid: nom, dashed: filt)")
    ax_b.legend(fontsize=8, ncol=4); ax_b.grid(alpha=0.3)

    # (c) HJB value V(t) ------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.plot(np.arange(len(Vs_nom))  * dt, Vs_nom,  "-",
              color="#1f77b4", lw=2, label="nominal")
    ax_c.plot(np.arange(len(Vs_safe)) * dt, Vs_safe, "--",
              color="crimson", lw=2, label="filtered")
    ax_c.axhline(0.0, color="k", lw=0.6, ls=":")
    ax_c.set_xlabel("time (s)"); ax_c.set_ylabel(r"$V(p, q)$")
    ax_c.set_title(r"(c) HJB value  ($\geq 0$ = safe)")
    ax_c.legend(fontsize=8); ax_c.grid(alpha=0.3)

    # (d) Safety margins ------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.plot(t_nom,  hp_nom,  "-",  color="#1f77b4", label=r"nom $h_p$")
    ax_d.plot(t_nom,  hq_nom,  "-",  color="#1f77b4", alpha=0.55, label=r"nom $h_q$")
    ax_d.plot(t_safe, hp_safe, "--", color="crimson", label=r"filt $h_p$")
    ax_d.plot(t_safe, hq_safe, "--", color="crimson", alpha=0.55, label=r"filt $h_q$")
    ax_d.axhline(0.0, color="k", lw=0.6, ls=":")
    ax_d.set_xlabel("time (s)"); ax_d.set_ylabel(r"$h$  (m / rad)")
    ax_d.set_title("(d) position & orientation margins")
    ax_d.legend(fontsize=8); ax_d.grid(alpha=0.3)

    # (e) CBF correction magnitude -------------------------------------------
    ax_e = fig.add_subplot(gs[1, 2])
    ax_e.semilogy(np.arange(len(us_safe)) * dt, us_safe + 1e-12, "-",
                  color="crimson", lw=1.5)
    ax_e.set_xlabel("time (s)"); ax_e.set_ylabel(r"$\|u_{6\mathrm{D}}\|$  (log)")
    ax_e.set_title(f"(e) CBF correction   ({qp_active}/{len(us_safe)} active)")
    ax_e.grid(alpha=0.3, which="both")

    title = (
        f"SE(3) HJB safety filter -- learned SO(3) DS  |  "
        f"min h: nom={h_nom:+.3f}  filt={h_safe:+.3f}  |  "
        f"t_att: nom={_fmt_t(t_nom_v, max_steps, dt)}  "
        f"filt={_fmt_t(t_safe_v, max_steps, dt)}"
    )
    if title_suffix:
        title += f"   [{title_suffix}]"
    fig.suptitle(title, fontsize=12)
    # Layout is set explicitly via add_gridspec(..., top/bottom/left/right=...)
    # above; do NOT call tight_layout (conflicts with 3D Axes) or
    # constrained_layout (can interfere with backend init on some systems).

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, fname)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    if show_progress:
        print(f"[hjb] figure saved: {out_path}")
    return out_path
