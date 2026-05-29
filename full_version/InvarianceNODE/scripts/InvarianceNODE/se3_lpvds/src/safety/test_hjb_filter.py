"""Sanity checks for the HJ-reachability safety filter (no DS dependencies).

Uses a closed-form stable linear flow as a stand-in for the LPV-DS, so the
rollout-based value function can be validated against an analytic reference.

Run:  python src/safety/test_hjb_filter.py
"""
from types import SimpleNamespace

import numpy as np

from src.safety import (SphereObstacle, box_interior,
                        ReachabilityValueFunction, HJBSafetyFilter,
                        compute_T_fin, lyapunov_certificate, make_pos_flow)
from src.safety.value_function import _as_vec


def linear_flow(x_star, k=1.5):
    """Globally stable DS  p_dot = -k (p - x_star)  (closed-form phi available)."""
    x_star = _as_vec(x_star)
    return lambda p: -k * (_as_vec(p) - x_star)


def linear_pos_ds(x_star, k=1.5):
    """Minimal LPV-DS stub: a single linear piece ``A = -k I`` certified by the
    quadratic Lyapunov function ``V = e^T e`` (``P = I``). Mimics the attributes
    ``lyapunov_certificate`` / ``make_pos_flow`` read off ``se3_obj.pos_ds``."""
    x_star = _as_vec(x_star)
    N = x_star.shape[0]
    A = (-k * np.eye(N))[None]                       # (1, N, N)
    x_att = x_star.reshape(1, -1)

    def _step(x, dt):
        x = np.asarray(x, float).reshape(1, -1)
        v = (A[0] @ (x - x_att).T)                   # (N, 1)
        return x + v.T * dt, np.ones((1, 1)), v

    return SimpleNamespace(ds_opt=SimpleNamespace(P=np.eye(N)), A=A,
                           x_att=x_att, _step=_step)


def analytic_V(p, x_star, obstacle, T, n, k=1.5):
    """Reference reachability value: true min over the closed-form rollout
    phi_tau(p) = x* + e^{-k tau}(p - x*)."""
    p = _as_vec(p); x_star = _as_vec(x_star)
    taus = np.linspace(0, T, n)
    pts = x_star + np.exp(-k * taus)[:, None] * (p - x_star)
    return min(obstacle.value(q) for q in pts)


def test_reachability_looks_ahead():
    # A point that is far from the obstacle *now* but whose future trajectory
    # plunges through it must have V < 0, unlike an instantaneous distance.
    x_star = np.array([0.0, 0.0, 0.0])
    obs = SphereObstacle([0.5, 0.0, 0.0], 0.1, margin=0.0)
    flow = linear_flow(x_star)
    V = ReachabilityValueFunction(obs, flow, horizon=4.0, rollout_dt=0.01, beta=200.0)

    p = np.array([1.0, 0.0, 0.0])           # heads straight through the obstacle
    assert obs.value(p) > 0                  # instantaneously "safe"
    assert V.hard_value(p) < 0               # reachability sees the future collision


def test_softmin_approaches_hardmin():
    x_star = np.array([0.0, 0.0, 0.0])
    obs = SphereObstacle([0.5, 0.0, 0.0], 0.1)
    flow = linear_flow(x_star)
    p = np.array([1.0, 0.05, 0.0])
    V = ReachabilityValueFunction(obs, flow, horizon=4.0, rollout_dt=0.005, beta=500.0)
    assert abs(V.value(p) - V.hard_value(p)) < 1e-2


def test_value_matches_analytic_rollout():
    x_star = np.array([0.0, 0.0, 0.0])
    obs = SphereObstacle([0.5, 0.0, 0.0], 0.1)
    flow = linear_flow(x_star)
    V = ReachabilityValueFunction(obs, flow, horizon=4.0, rollout_dt=0.002, beta=2000.0)
    for p in [np.array([1.0, 0.0, 0.0]), np.array([0.8, 0.2, 0.0]),
              np.array([-0.3, 0.4, 0.0])]:
        ref = analytic_V(p, x_star, obs, T=4.0, n=4000)
        assert abs(V.hard_value(p) - ref) < 5e-3, (p, V.hard_value(p), ref)


def test_gradient_finite_difference_consistency():
    x_star = np.array([0.0, 0.0, 0.0])
    obs = SphereObstacle([0.5, 0.0, 0.0], 0.1)
    flow = linear_flow(x_star)
    V = ReachabilityValueFunction(obs, flow, horizon=4.0, rollout_dt=0.005, beta=300.0)
    p = np.array([0.9, 0.08, 0.0])
    g = V.gradient(p)
    # central-difference reference
    gc = np.zeros(3)
    for i in range(3):
        e = 1e-4
        dp = p.copy(); dp[i] += e
        dm = p.copy(); dm[i] -= e
        gc[i] = (V.value(dp) - V.value(dm)) / (2 * e)
    assert np.linalg.norm(g - gc) < 1e-2, (g, gc)


def test_no_intervention_when_future_is_safe():
    x_star = np.array([0.0, 0.0, 0.0])
    obs = SphereObstacle([0.5, 0.5, 0.5], 0.05)   # off to the side
    flow = linear_flow(x_star)
    V = ReachabilityValueFunction(obs, flow, horizon=4.0, rollout_dt=0.01, beta=100.0)
    filt = HJBSafetyFilter(V, gamma=5.0)
    p = np.array([1.0, 0.0, 0.0])
    v_nom = flow(p)
    v = filt.filter(p, v_nom)
    assert not filt.last_intervened
    assert np.allclose(v, v_nom)


def test_forward_invariance_closed_loop():
    # Roll out the *filtered* dynamics; the actual trajectory must stay outside
    # the obstacle even though the nominal DS would plough through it.
    x_star = np.array([0.0, 0.0, 0.0])
    obs = SphereObstacle([0.5, 0.0, 0.0], 0.12, margin=0.0)
    flow = linear_flow(x_star)
    V = ReachabilityValueFunction(obs, flow, horizon=4.0, rollout_dt=0.05, beta=120.0)
    filt = HJBSafetyFilter(V, gamma=4.0)

    p = np.array([1.0, 0.001, 0.0])
    dt = 0.02
    min_h = np.inf
    for _ in range(600):
        v = filt.filter(p, flow(p))
        p = p + v * dt
        min_h = min(min_h, obs.value(p))
    assert min_h > -3e-2, f"safety violated, min_h={min_h}"


def test_box_walls_in_value_function():
    # Spiral DS overshoots toward the origin; a +x wall must contain it while it
    # still converges to the (safe, interior) attractor at the origin.
    sigma, omega = 0.4, 2.5

    def spiral_flow(p):
        p = _as_vec(p)
        return np.array([-sigma * p[0] + omega * p[1],
                         -omega * p[0] - sigma * p[1],
                         -1.5 * p[2]])

    walls = box_interior([-2, -2, -2], [0.55, 2, 2], margin=0.0)  # +x wall at 0.55
    V = ReachabilityValueFunction(walls, spiral_flow, horizon=5.0,
                                  rollout_dt=0.04, beta=200.0)
    filt = HJBSafetyFilter(V, gamma=8.0)
    p = np.array([0.0, 0.5, 0.0])              # spirals out toward +x first
    dt = 0.01
    max_x = -np.inf
    for _ in range(1200):
        v = filt.filter(p, spiral_flow(p))
        p = p + v * dt
        max_x = max(max_x, p[0])
    assert max_x < 0.55 + 4e-2, f"left the box, max_x={max_x}"
    assert np.linalg.norm(p) < 0.15, f"did not converge to attractor, |p|={np.linalg.norm(p)}"


def test_infeasible_spec_is_bounded_by_v_max():
    # Degenerate / infeasible case: attractor lies OUTSIDE the safe box, so V is
    # deeply negative everywhere and the CBF recovery term wants an unbounded
    # push. A control bound v_max must keep the command finite and bounded.
    x_star = np.array([1.5, 0.0, 0.0])
    walls = box_interior([-1, -1, -1], [1.0, 1, 1])
    flow = linear_flow(x_star)
    V = ReachabilityValueFunction(walls, flow, horizon=4.0, rollout_dt=0.05, beta=200.0)
    filt = HJBSafetyFilter(V, gamma=6.0, v_max=1.0)
    p = np.array([0.0, 0.0, 0.0])
    v = filt.filter(p, flow(p))
    assert np.all(np.isfinite(v))
    assert np.linalg.norm(v) <= 1.0 + 1e-6, np.linalg.norm(v)


def test_certificate_matches_analytic_convergence_time():
    # For the symmetric single linear DS (P = I, kappa = 1) the paper's T_fin
    # bound is *tight*: e(t) = e0 e^{-k t} reaches the eta-ball at exactly
    # t* = (1/k) ln(||e0||/eta), and the certificate must reproduce it.
    k = 1.5
    x_star = np.array([0.0, 0.0, 0.0])
    pos_ds = linear_pos_ds(x_star, k=k)

    alpha, c1, c2, x_att = lyapunov_certificate(pos_ds)
    assert abs(alpha - 2 * k) < 1e-9, alpha          # alpha = lambda_min(2kI)/1
    assert abs(c1 - 1.0) < 1e-9 and abs(c2 - 1.0) < 1e-9
    assert np.allclose(x_att, x_star)

    x0 = np.array([3.0, 0.0, 0.0]); eta = 1e-2
    T_fin, _ = compute_T_fin(pos_ds, x0, eta)
    t_star = (1.0 / k) * np.log(np.linalg.norm(x0 - x_star) / eta)
    assert abs(T_fin - t_star) < 1e-9, (T_fin, t_star)


def test_certificate_is_an_upper_bound_when_anisotropic():
    # With kappa(P) > 1 the bound is conservative but must still upper-bound the
    # true time for the closed-form flow to enter the eta-ball.
    k = 1.5
    x_star = np.array([0.0, 0.0, 0.0])
    pos_ds = linear_pos_ds(x_star, k=k)
    pos_ds.ds_opt.P = np.diag([1.0, 4.0, 1.0])       # anisotropic -> kappa = 4

    x0 = np.array([2.0, 1.0, 0.0]); eta = 1e-2
    T_fin, _ = compute_T_fin(pos_ds, x0, eta)

    # integrate the closed-form flow and time the entry into the eta-ball
    dt = 1e-3; p = x0.copy(); t = 0.0
    flow = linear_flow(x_star, k=k)
    for _ in range(2_000_000):
        p = p + flow(p) * dt; t += dt
        if np.linalg.norm(p - x_star) < eta:
            break
    assert T_fin >= t - 1e-6, (T_fin, t)


def test_certificate_drives_rollout_budget():
    # Passing pos_ds auto-sets the attractor and caps each rollout at the
    # per-start-point T_fin (in steps), never exceeding the horizon cap.
    k = 1.5
    x_star = np.array([0.0, 0.0, 0.0])
    pos_ds = linear_pos_ds(x_star, k=k)
    obs = SphereObstacle([1.5, 0.0, 0.0], 0.1)
    rollout_dt = 0.01
    V = ReachabilityValueFunction(obs, make_pos_flow(pos_ds, rollout_dt),
                                  rollout_dt=rollout_dt, pos_ds=pos_ds,
                                  horizon=60.0, beta=200.0)
    assert np.allclose(V.attractor, x_star)          # auto-set from pos_ds

    p = np.array([3.0, 0.0, 0.0]); eta = V.eta
    T_fin, _ = compute_T_fin(pos_ds, p, eta)
    assert V._step_budget(p) == int(np.ceil(T_fin / rollout_dt))
    assert V._step_budget(p) <= V.max_steps

    # closer start -> strictly smaller budget
    assert V._step_budget(np.array([0.5, 0.0, 0.0])) < V._step_budget(p)


def test_certificate_value_matches_long_fixed_horizon():
    # The certified-budget rollout is long enough to capture the whole future,
    # so its reachability value matches a generously long fixed-horizon rollout.
    k = 1.5
    x_star = np.array([0.0, 0.0, 0.0])
    pos_ds = linear_pos_ds(x_star, k=k)
    obs = SphereObstacle([0.5, 0.0, 0.0], 0.1)
    flow = make_pos_flow(pos_ds, 0.005)

    V_cert = ReachabilityValueFunction(obs, flow, rollout_dt=0.005,
                                       pos_ds=pos_ds, horizon=60.0, beta=2000.0)
    V_fixed = ReachabilityValueFunction(obs, flow, rollout_dt=0.005,
                                        horizon=20.0, beta=2000.0)
    for p in [np.array([1.0, 0.0, 0.0]), np.array([0.8, 0.2, 0.0])]:
        assert abs(V_cert.hard_value(p) - V_fixed.hard_value(p)) < 5e-3


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
    print(f"\nAll {len(tests)} HJ-reachability safety-filter checks passed.")
