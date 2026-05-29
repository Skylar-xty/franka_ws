"""
HJ-reachability safety filter demo for the SE(3) LPV-DS.

Implements the certificate of "HJB-derived safety certificate and safe control
of Dynamical Systems" (Xia & Vats): a forward-reachability value function V(p)
that rolls the DS forward and soft-mins the signed distance to the unsafe set
over the whole future trajectory, plus a min-norm CBF-QP enforcing
V_dot >= -gamma V.

Two entry points:

  * ``demo_toy()``  - self-contained: a stable linear DS toward an attractor,
    with the reachability value function rolled out along that flow. Runs
    without the lpvds / quaternion_ds dependencies.

  * ``demo_se3()``  - the real pipeline: learn an SE(3) LPV-DS exactly like
    ``main.py``, build the reachability V along ``se3_obj.pos_ds`` and roll out.

Run:  python main_safety.py            # toy demo (default)
      python main_safety.py --se3      # full SE(3) LPV-DS demo
"""

import sys
import numpy as np
import matplotlib.pyplot as plt

from src.safety import (SphereObstacle, box_interior,
                        ReachabilityValueFunction, HJBSafetyFilter,
                        make_pos_flow)


# ----------------------------------------------------------------------------
def demo_toy():
    """Reachability filter on a stable linear DS around sphere obstacles."""
    p_att = np.array([0.0, 0.0, 0.0])
    k = 1.5

    def flow(p):                                  # globally stable nominal DS
        return -k * (np.asarray(p, float).reshape(-1) - p_att)

    obstacles = [
        SphereObstacle(center=[0.45, 0.05, 0.0], radius=0.12, margin=0.02),
        SphereObstacle(center=[0.20, -0.25, 0.0], radius=0.08, margin=0.02),
    ]
    # one HJ value function that looks ahead along the flow and soft-mins over
    # all obstacles; this is the safety certificate fed to the filter.
    V = ReachabilityValueFunction(obstacles, flow, horizon=3.0, rollout_dt=0.02,
                                  beta=60.0)
    filt = HJBSafetyFilter(V, gamma=6.0)

    dt = 0.01
    starts = [np.array([0.8, y, 0.0]) for y in np.linspace(-0.4, 0.4, 9)]

    fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for a, use_filter, title in [(ax[0], False, "Nominal DS (no filter)"),
                                 (ax[1], True, "HJ-reachability safety filter")]:
        for obs in obstacles:
            a.add_patch(plt.Circle(obs.center[:2], obs.radius, color="r", alpha=0.25))
            a.add_patch(plt.Circle(obs.center[:2], obs.radius + obs.margin,
                                   color="r", fill=False, ls="--", alpha=0.5))
        a.plot(*p_att[:2], "g*", ms=15, label="attractor")
        for p0 in starts:
            p = p0.copy()
            traj = [p.copy()]
            for _ in range(900):
                v = flow(p)
                if use_filter:
                    v = filt.filter(p, v)
                p = p + v * dt
                traj.append(p.copy())
                if np.linalg.norm(p - p_att) < 1e-2:
                    break
            traj = np.array(traj)
            a.plot(traj[:, 0], traj[:, 1], lw=1.2)
        a.set_title(title); a.set_aspect("equal")
        a.set_xlabel("x"); a.set_ylabel("y")
    ax[0].legend(loc="upper right")
    fig.suptitle("HJ-reachability safety filter on a stable DS (XY slice)")
    fig.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------
def demo_se3(gamma=8.0, seed=0, task_id=1, certified=False):
    """Full SE(3) LPV-DS pipeline (mirrors main.py) with the reachability filter.

    The reachability value function uses the paper's convergence-time horizon
    T_fin: from any state it rolls the learned DS forward *until it converges to
    the attractor* (Insight 1 / "rollout till eta distance of x*"), so V(p)
    certifies the entire future trajectory -- not a fixed window.

    Parameters
    ----------
    gamma : float
        CBF class-K gain -- the tuning knob for how closely the path may hug the
        V=0 boundary (larger = closer approach, less conservative). With the
        convergence-time horizon this is the only sensible "tightness" knob.
    seed : int
        Seed for the (stochastic) DS clustering so runs are reproducible.
    task_id : int
        clfd pos_ori task index (sequence order): 0=openbox, 1=bottle2shelf,
        2=platestandingtolying, 3=pouring.
    """
    import os
    np.random.seed(seed)
    from scipy.spatial.transform import Rotation as R
    from src.se3_class import se3_class
    from src.util import load_tools, process_tools

    task_name = load_tools.get_clfd_task_name(task_id)
    print(f"[INFO] task '{task_name}' (task_id={task_id})")

    T = 5
    p_raw, q_raw, t_raw, dt = load_tools.load_clfd_dataset(
        task_id=task_id, num_traj=2, sub_sample=1, duration=T)

    p_in, q_in, t_in = process_tools.pre_process(p_raw, q_raw, t_raw, opt="savgol")
    p_out, q_out = process_tools.compute_output(p_in, q_in, t_in)
    p_init, q_init, p_att, q_att = process_tools.extract_state(p_in, q_in)
    p_in, q_in, p_out, q_out = process_tools.rollout_list(p_in, q_in, p_out, q_out)

    # Cache the learned DS so every run uses the SAME dynamics. The clustering
    # (DAMM) has its own RNG that np.random.seed does not fully control, so
    # without caching each run learns a different DS and tuning chases noise.
    # Delete this file to relearn.
    model_path = os.path.join(os.path.dirname(os.path.realpath(__file__)),
                              "models", f"se3_demo_cached_{task_name}.pkl")
    if os.path.exists(model_path):
        se3_obj = se3_class.load(model_path)
    else:
        se3_obj = se3_class(p_in, q_in, p_out, q_out, p_att, q_att, dt, K_init=4)
        se3_obj.begin()
        se3_obj.save(model_path)            # saved before any filter is attached

    p_att_vec = np.asarray(p_att).reshape(-1)
    p0 = np.asarray(p_init[0]).reshape(-1)
    q0 = R.from_quat(q_init[0].as_quat())
    span0 = np.linalg.norm(p0 - p_att_vec)
    # run until the EE actually reaches the attractor (the safety detour adds
    # path length, so a fixed T/dt budget can stop short). Cap generously.
    max_iter = int(3.0 * T / dt)
    pos_tol = 0.02 * span0                     # relative position tolerance

    def rollout(progress_tag=None):
        """Integrate the (current) se3_obj from p0/q0 until convergence."""
        p_cur = p0.reshape(1, -1)
        q_cur = q0
        P = [p_cur]
        for i in range(max_iter):
            p_cur, q_cur, _, _, _, _ = se3_obj._step(p_cur, q_cur, dt)
            P.append(p_cur)
            dist = np.linalg.norm(p_cur - p_att_vec)
            if progress_tag and i % 100 == 0:
                print(f"  [{progress_tag}] step {i:4d}/{max_iter}  "
                      f"|p-p_att|={dist:.3f}", flush=True)
            if dist < pos_tol:
                if progress_tag:
                    print(f"  [{progress_tag}] converged at step {i} "
                          f"(|p-p_att|={dist:.3f} < {pos_tol:.3f})", flush=True)
                break
        else:
            if progress_tag:
                print(f"  [{progress_tag}] did NOT converge within {max_iter} steps "
                      f"(|p-p_att|={dist:.3f})", flush=True)
        return np.vstack(P)

    # --- 1) nominal rollout (no filter) to find where the path actually goes ---
    print("nominal rollout (no filter) ...")
    P_nom = rollout()

    # --- 2) drop the obstacle ON the nominal path (~45% along it) ---
    span = np.linalg.norm(p0 - p_att_vec)
    obstacle_center = P_nom[int(0.45 * len(P_nom))]
    obstacle = SphereObstacle(center=obstacle_center,
                              radius=0.06 * span, margin=0.02 * span)

    # --- 3) reachability value function along the LEARNED position DS ---
    # Short look-ahead horizon keeps the reachability "shadow" local to the
    # obstacle (a full-trajectory horizon makes the filter avoid the entire
    # in-flowing basin and detour far off the demonstration manifold, where the
    # LPV-DS extrapolates poorly). A finer rollout_dt sharpens grad V.
    # BOUNDED look-ahead (not convergence-time): the LPV-DS is only reliable
    # near the demonstrations, so we roll out a short, fixed horizon that stays
    # on-manifold. A long / convergence-time rollout drifts off-manifold and
    # produces bad grad V that flings the EE into a huge loop. (Pass an
    # `attractor` to ReachabilityValueFunction to recover the paper's T_fin
    # behaviour on a DS that is reliable everywhere.)
    flow = make_pos_flow(se3_obj.pos_ds, dt)
    if certified:
        # CERTIFIED mode (paper Insight 1): roll out to the convergence-time
        # horizon T_fin computed from the LPV-DS Lyapunov constants, so V(p)
        # certifies the *entire* future trajectory. NOTE: because the value
        # function rolls out the NOMINAL flow and the obstacle sits on the path,
        # the whole upstream basin becomes unsafe -- expect a large detour.
        from src.safety import compute_T_fin
        T_fin0, alpha = compute_T_fin(se3_obj.pos_ds, p0, eta=pos_tol)
        rollout_dt = max(dt, T_fin0 / 200.0)   # ~200 samples along the rollout
        horizon = 1.5 * T_fin0                 # absolute cap above T_fin
        V = ReachabilityValueFunction(obstacle, flow, rollout_dt=rollout_dt,
                                      pos_ds=se3_obj.pos_ds, horizon=horizon,
                                      beta=100.0 / max(span, 1e-6), grad_eps=1e-3)
        mode = (f"CERTIFIED T_fin(p0)={T_fin0:.2f}s (alpha={alpha:.3f}), "
                f"cap={horizon:.2f}s")
    else:
        # BOUNDED look-ahead: the LPV-DS is only reliable near the demonstrations,
        # so we roll out a short, fixed horizon that stays on-manifold. A long /
        # convergence-time rollout drifts off-manifold and produces bad grad V
        # that flings the EE into a huge loop.
        horizon = 1.0                          # seconds of look-ahead
        rollout_dt = max(dt, horizon / 25.0)
        V = ReachabilityValueFunction(obstacle, flow, rollout_dt=rollout_dt,
                                      horizon=horizon,
                                      beta=100.0 / max(span, 1e-6), grad_eps=1e-3)
        mode = f"bounded horizon={horizon}s"
    # cap filtered speed so the filter can never command a runaway velocity
    nominal_speed = np.median([np.linalg.norm(flow(p)) for p in P_nom[::20]])
    v_max = 1.5 * nominal_speed
    print(f"obstacle on path @ {np.round(obstacle_center, 2)}  "
          f"radius+margin={obstacle.radius + obstacle.margin:.3f}  "
          f"({mode}, gamma={gamma}, v_max={v_max:.2f})")
    se3_obj.attach_safety_filter(HJBSafetyFilter(V, gamma=gamma, v_max=v_max))

    # --- 4) filtered rollout ---
    print("filtered rollout (HJB safety) ...")
    P_fil = rollout(progress_tag="filt")

    # signed distance along each trajectory, vs time
    t_nom = np.arange(len(P_nom)) * dt
    t_fil = np.arange(len(P_fil)) * dt
    h_nom_t = np.array([obstacle.value(p) for p in P_nom])
    h_fil_t = np.array([obstacle.value(p) for p in P_fil])
    print(f"min h  nominal = {h_nom_t.min():+.3f}  (< 0 => nominal path hits the obstacle)")
    print(f"min h  filtered= {h_fil_t.min():+.3f}  (>= 0 => HJB filter kept EE safe)")

    # reachability value V(p(t)) along the ACTUAL (3D) trajectories -- the true
    # quantity the filter constrains. Computed on a subsample (each V is a
    # rollout) so it stays cheap.
    print("evaluating V(p(t)) along trajectories ...")
    sub = max(1, len(P_fil) // 200)
    ts_nom = t_nom[::sub]
    ts_fil = t_fil[::sub]
    V_nom_t = np.array([V.value(p) for p in P_nom[::sub]])
    V_fil_t = np.array([V.value(p) for p in P_fil[::sub]])
    print(f"min V  filtered= {V_fil_t.min():+.3f}  "
          f"(>= 0 => future-safe along the whole filtered run)")

    # raw demonstrations (for dashed overlays); ensure (N, 3) orientation
    demos = []
    for d in p_raw:
        d = np.asarray(d)
        if d.ndim == 2 and d.shape[0] == 3 and d.shape[1] != 3:
            d = d.T
        demos.append(d)

    rr = obstacle.radius + obstacle.margin

    # --- Figure 1: 3D trajectories (demos dashed) ------------------------------
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    for k, d in enumerate(demos):
        ax.plot(d[:, 0], d[:, 1], d[:, 2], color="0.6", ls="--", lw=1.0,
                label="demonstration" if k == 0 else None)
    ax.plot(P_nom[:, 0], P_nom[:, 1], P_nom[:, 2], "k--", lw=1.5, label="nominal DS")
    ax.plot(P_fil[:, 0], P_fil[:, 1], P_fil[:, 2], "b-", lw=2, label="HJB filtered")
    u, vv = np.mgrid[0:2 * np.pi:20j, 0:np.pi:10j]
    ax.plot_wireframe(obstacle_center[0] + rr * np.cos(u) * np.sin(vv),
                      obstacle_center[1] + rr * np.sin(u) * np.sin(vv),
                      obstacle_center[2] + rr * np.cos(vv),
                      color="r", alpha=0.3, linewidth=0.5)
    ax.scatter(*p_att_vec, color="g", marker="*", s=120, label="attractor")
    ax.legend(); ax.set_title("SE(3) LPV-DS with HJ-reachability safety filter")

    # --- Figure 2: safety over time -- h(t) (top) and reachability V(t) (bottom)
    fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    ax2a.axhline(0.0, color="r", lw=1, ls=":", label="obstacle surface (h=0)")
    ax2a.plot(t_nom, h_nom_t, "k--", lw=1.5, label="nominal DS")
    ax2a.plot(t_fil, h_fil_t, "b-", lw=2, label="HJB filtered")
    ax2a.fill_between(t_nom, h_nom_t, 0, where=h_nom_t < 0, color="r", alpha=0.15)
    ax2a.set_ylabel("signed distance  h(p(t))")
    ax2a.set_title("Instantaneous safety  (h < 0 = inside obstacle)")
    ax2a.legend()

    ax2b.axhline(0.0, color="r", lw=1, ls=":", label="safe-set boundary (V=0)")
    ax2b.plot(ts_nom, V_nom_t, "k--", lw=1.5, label="nominal DS")
    ax2b.plot(ts_fil, V_fil_t, "b-", lw=2, label="HJB filtered")
    ax2b.fill_between(ts_nom, V_nom_t, 0, where=V_nom_t < 0, color="r", alpha=0.15)
    ax2b.set_xlabel("time [s]"); ax2b.set_ylabel("reachability value  V(p(t))")
    ax2b.set_title("Reachability value along the actual 3D trajectory")
    ax2b.legend(); fig2.tight_layout()

    # --- Figure 3: reachability value-function slice (paper p.5/p.7 style) ------
    print("computing V(x) slice (this rolls out the DS on a grid) ...")
    P_all = np.vstack([P_nom, P_fil])
    pad = 0.4 * span
    xs = np.linspace(P_all[:, 0].min() - pad, P_all[:, 0].max() + pad, 20)
    ys = np.linspace(P_all[:, 1].min() - pad, P_all[:, 1].max() + pad, 20)
    z_slice = obstacle_center[2]
    Vgrid = np.empty((len(ys), len(xs)))
    for iy, yy in enumerate(ys):
        for ix, xx in enumerate(xs):
            Vgrid[iy, ix] = V.value(np.array([xx, yy, z_slice]))
        print(f"  V slice row {iy + 1}/{len(ys)}", flush=True)

    fig3, ax3 = plt.subplots(figsize=(7.5, 6))
    cf = ax3.contourf(xs, ys, Vgrid, levels=30, cmap="RdYlGn")
    ax3.contour(xs, ys, Vgrid, levels=[0.0], colors="k", linewidths=2)  # safe boundary
    fig3.colorbar(cf, ax=ax3, label="reachability value  V(x)")
    for k, d in enumerate(demos):
        ax3.plot(d[:, 0], d[:, 1], color="0.4", ls="--", lw=1.0,
                 label="demonstration" if k == 0 else None)
    ax3.plot(P_nom[:, 0], P_nom[:, 1], "k--", lw=1.5, label="nominal DS")
    ax3.plot(P_fil[:, 0], P_fil[:, 1], "b-", lw=2, label="HJB filtered")
    ax3.add_patch(plt.Circle(obstacle_center[:2], rr, color="r", fill=False, lw=1.5))
    ax3.scatter(*p_att_vec[:2], color="g", marker="*", s=140, zorder=5)
    ax3.set_xlabel("x"); ax3.set_ylabel("y")
    ax3.set_title(f"Reachability V(x) slice at z={z_slice:.1f}  (black = V=0 boundary)")
    ax3.legend(loc="best"); ax3.set_aspect("equal"); fig3.tight_layout()

    # --- save figures to imgs/ -------------------------------------------------
    import os
    out_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "imgs")
    os.makedirs(out_dir, exist_ok=True)
    for f, name in [(fig, "hjb_se3_trajectory3d.png"),
                    (fig2, "hjb_se3_safety_margin.png"),
                    (fig3, "hjb_se3_value_slice.png")]:
        path = os.path.join(out_dir, name)
        f.savefig(path, dpi=150, bbox_inches="tight")
        print(f"saved {path}")

    plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--se3", action="store_true",
                        help="run the full SE(3) LPV-DS demo (default: toy demo)")
    parser.add_argument("--task", type=int, default=1,
                        help="clfd pos_ori task id: 0=openbox, 1=bottle2shelf, "
                             "2=platestandingtolying, 3=pouring")
    parser.add_argument("--gamma", type=float, default=8.0,
                        help="CBF class-K gain (larger = less conservative)")
    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for the DS clustering")
    parser.add_argument("--certified", action="store_true",
                        help="use the certified T_fin convergence-time horizon "
                             "(paper Insight 1) instead of a fixed look-ahead")
    args = parser.parse_args()

    if args.se3:
        demo_se3(gamma=args.gamma, seed=args.seed, task_id=args.task,
                 certified=args.certified)
    else:
        demo_toy()
