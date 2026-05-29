"""Analytical SE(3) HJB safety filter (closed-form, no LPV-DS, no FD gradient).

Mirrors the design philosophy of `InvarianceNODE/linear/online_hjb.py`:

    state    z = [p - p*, psi] in R^6   (psi = map(q*, log_{q*} q))
    dyn      z_dot = A z,    A in R^{6x6} Hurwitz
    flow     z(tau) = exp(A tau) z              (closed form via scipy.la.expm)
    horizon  T*(z) = (2/alpha) log(sqrt(c2/c1) ||z|| / eps)   (Lyapunov sandwich)
    tau*     closed form quadratic in u = exp(-alpha tau) for A = -alpha I,
             grid + Newton otherwise
    grad V   envelope theorem:  J^T (subgradient at active piece of max{h_p, h_q})

This version is the FAST baseline (~100-1000x speedup over the LPV+FD version
in src/safety/). It is exact for linear DS and uses a small-angle linearisation
of angle(q, q_obs) around q*.

Modules:
    se3_linear_ds      -- Linear_SE3_DS class
    online_hjb_analytical -- closed-form HJB / CBF
    plot_hjb_analytical  -- 5-panel figure + V field slices
    demo_analytical    -- example run
"""
