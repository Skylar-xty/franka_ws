import numpy as np
import cvxpy as cp

from .quat_tools import *
from .plot_tools import *


def optimize_se3(p_in, q_in, p_out, q_out, p_att, q_att, dt, postProb,
                 eps_stable=0.01):
    """Fit K matrices A_k in R^{6x6} with A_k + A_k.T + eps*I <= 0 such that

        z_displ_i  approx  sum_k  gamma_k(i) * A_k @ z_diff_i

    where  (K, M) postProb = gamma,  z_diff is the centred augmented state,
    and z_displ is the one-step joint displacement (consistent with the way
    ``optimize_ori`` defines its orientation target, just extended to R^6).

    Augmented state at z_att = [p_att, 0]:
        z_diff = [p - p_att,
                  map(q_att, riem_log(q_att, q))]               in R^6

    One-step displacement target (parallel-transported to q_att for the
    orientation half, mirroring ``optimize_ori``):
        z_displ = [p_out * dt,                            # p_out is velocity
                   map(q_att, parallel_transport(q_in, q_att,
                                                  riem_log(q_in, q_out)))] in R^6

    NOTE on the position target: ``process_tools.compute_output`` returns
    ``p_out = (p_{i+1} - p_i)/dt`` (i.e. velocity), so the one-step
    DISPLACEMENT is ``p_out * dt``. The orientation target is already a
    one-step displacement (``riem_log`` is not divided by dt), so the two
    halves of ``z_displ`` are now on consistent units. Without the
    ``* dt`` factor the position residual dominates the Frobenius cost by
    ~dt^-1 (typically 200x for CLFD dt=5ms) and the SDP produces wildly
    over-amplified A matrices that diverge at inference.

    Stability constraint ``A_k + A_k.T + eps_stable * I << 0`` ensures
    d/dt V(z) = z.T (A_k + A_k.T) z / 2 <= -eps_stable * V   for the Lyapunov
    V = 0.5 z.T z, so V decays exponentially with rate >= eps_stable PER STEP
    (per training dt). With eps_stable=0 the constraint allows zero
    eigenvalues -- which is the textbook LPV-DS formulation but produces a
    drifting steady-state error near the attractor. eps_stable > 0 (default
    0.01) forces strict negative definiteness, eliminating limit-cycle
    behaviour at the cost of slightly larger residual on the demo fit.

    Decay-rate math:  ||z||^2 decays by factor (1 - eps_stable) per training
    step. After N steps  ||z_N|| / ||z_0|| <= (1 - eps_stable)^(N/2). For
    eps_stable=0.01, N=1200 (CLFD), ||z_1200|| <= 0.0025 * ||z_0||  -> ~0.4%
    of initial.
    """
    p_in = np.asarray(p_in, dtype=float)
    p_out = np.asarray(p_out, dtype=float)
    p_att = np.asarray(p_att, dtype=float).reshape(-1)

    # ---- input z_diff (N, 6) ------------------------------------------------
    log_in_4 = riem_log(q_att, q_in)                       # (N, 4)
    psi_in = map(q_att, log_in_4)                          # (N, 3)
    z_diff = np.concatenate([p_in - p_att, psi_in], axis=1)  # (N, 6)

    # ---- target z_displ (N, 6) ---------------------------------------------
    delta_p = p_out * dt                                    # (N, 3) velocity -> step displacement
    log_qout_body = riem_log(q_in, q_out)                   # (N, 4)  tangent at q_in
    log_qout_at_qatt = parallel_transport(q_in, q_att, log_qout_body)  # (N, 4)
    psi_displ = map(q_att, log_qout_at_qatt)                # (N, 3)
    z_displ = np.concatenate([delta_p, psi_displ], axis=1)  # (N, 6)

    K, _ = postProb.shape
    D = 6

    A_vars = []
    constraints = []
    eps_I = float(eps_stable) * np.eye(D)
    for k in range(K):
        A_vars.append(cp.Variable((D, D), symmetric=False))
        # Strict NSD on the symmetric part (eps_stable=0 -> classical NSD):
        #   A + A.T + eps*I  <<  0
        # Equivalent to all eigenvalues of (A + A.T) being <= -eps.
        constraints += [A_vars[k] + A_vars[k].T + eps_I << np.zeros((D, D))]

    # Predicted z_displ (D, N): sum_k diag(gamma_k) * A_k @ z_diff.T
    for k in range(K):
        z_pred_k = A_vars[k] @ z_diff.T                     # (D, N)
        if k == 0:
            z_pred = cp.multiply(np.tile(postProb[k, :], (D, 1)), z_pred_k)
        else:
            z_pred += cp.multiply(np.tile(postProb[k, :], (D, 1)), z_pred_k)
    z_pred = z_pred.T                                       # (N, D)

    objective = cp.norm(z_displ - z_pred, 'fro')
    problem = cp.Problem(cp.Minimize(objective), constraints)

    A_res = np.zeros((K, D, D))
    success = False
    try:
        problem.solve(solver=cp.MOSEK, verbose=False)
        success = True
    except Exception:
        try:
            problem.solve(solver=cp.CLARABEL, verbose=False)
            success = True
        except Exception:
            print("Retrying SE(3) optimization")

    if success:
        for k in range(K):
            A_res[k, :, :] = A_vars[k].value
            print("A_norm_se3", np.linalg.norm(A_res[k], 'fro'))

    return A_res, success


def optimize_ori(q_in, q_out, q_att, postProb):

    q_in_att    = riem_log(q_att, q_in)

    q_out_body = riem_log(q_in, q_out)            
    q_out_att  = parallel_transport(q_in, q_att, q_out_body)

    K, _ = postProb.shape
    N = 4
    # max_norm = 0.5
    A_vars = []
    constraints = []
    for k in range(K):
        A_vars.append(cp.Variable((N, N), symmetric=False))

        constraints += [A_vars[k]<< np.zeros((4, 4))]
        
        # constraints += [A_vars[k].T + A_vars[k] << np.zeros((4, 4))]
        # constraints += [cp.norm(A_vars[k], 'fro') <= max_norm]
        
    for k in range(K):
        q_pred_k = A_vars[k] @ q_in_att.T
        if k == 0:
            q_pred  = cp.multiply(np.tile(postProb[k, :], (N, 1)), q_pred_k)
        else:
            q_pred += cp.multiply(np.tile(postProb[k, :], (N, 1)), q_pred_k)
    q_pred = q_pred.T

    
    objective = cp.norm(q_out_att-q_pred, 'fro')


    problem = cp.Problem(cp.Minimize(objective), constraints)

    A_res = np.zeros((K, N, N))
    success = False
    try:
        problem.solve(solver=cp.MOSEK, verbose=False)
        success = True
    except Exception:
        # Fall back to CLARABEL when MOSEK is unavailable (no license).
        try:
            problem.solve(solver=cp.CLARABEL, verbose=False)
            success = True
        except Exception:
            print("Retrying orientation optimization")

    if success:
        for k in range(K):
            A_res[k, :, :] = A_vars[k].value
            print("A_norm_ori", np.linalg.norm(A_res[k], 'fro'))


    return A_res, success