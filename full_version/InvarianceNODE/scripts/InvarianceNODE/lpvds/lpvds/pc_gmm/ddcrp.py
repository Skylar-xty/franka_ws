"""Distance-dependent CRP mixture-model collapsed Gibbs sampler.

Ports ``phys-gmm/dd-crp/run_ddCRP_sampler.m``, ``sample/sample_ddCRPMM.m``,
``helper/{extract_TableIds,get_Connections}.m`` and ``probs/logPr_spcmCRP.m``.

Cluster labels (``Z_C``) and customer indices (``C``) are 0-based; ``Z_C`` always
holds contiguous labels ``0 .. K-1``.
"""

from __future__ import annotations

import numpy as np

from .niw import NiwHyperparams, sample_table_params, table_log_lik


def extract_table_ids(C: np.ndarray) -> np.ndarray:
    """Connected components of the customer-link graph, port of ``extract_TableIds.m``.

    ``C`` is a length-``N`` array of customer assignments; returns contiguous
    0-based table labels.
    """
    N = len(C)
    K = 0
    Z_C = np.full(N, -1, dtype=int)
    for i in range(N):
        if Z_C[i] == -1:
            label = K
            K += 1
            Piold = Z_C.copy()
            curr = i
            Z_C[curr] = label
            while not np.array_equal(Z_C, Piold):
                Piold = Z_C.copy()
                curr = int(C[curr])
                if Z_C[curr] == -1:
                    Z_C[curr] = label
                elif Z_C[curr] < label:
                    k = Z_C[curr]
                    Z_C[Z_C == label] = k
                    K -= 1
                    break
    return Z_C


def get_connections(C: np.ndarray, i: int) -> np.ndarray:
    """Customers connected (directly or indirectly) to ``i``, port of ``get_Connections.m``."""
    idxs = np.arange(len(C))
    customers = np.array([i])
    n, nn = 1, 0
    while n > nn:
        nn = n
        back = idxs[np.isin(C, customers)]
        customers = np.unique(np.concatenate([back, C[customers], [i]]))
        n = len(customers)
    return customers


def sample_ddcrp_mm(
    Y: np.ndarray, S_alpha: list[np.ndarray], psi: dict, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, list, list]:
    """One Gibbs sweep over all customers, port of ``sample_ddCRPMM.m``."""
    N = Y.shape[1]
    C = psi["C"].copy()
    Z_C = psi["Z_C"].copy()
    lam: NiwHyperparams = psi["lambda"]
    table_members = [tm.copy() for tm in psi["table_members"]]
    table_logLiks = list(psi["table_logLiks"])
    K = int(Z_C.max()) + 1

    for c_i in rng.permutation(N):
        c_i = int(c_i)
        # --- Step 1: detach customer c_i (break its outgoing link) ---
        ci_old = int(C[c_i])
        old_conn = table_members[Z_C[c_i]]
        C[c_i] = c_i
        new_conn = get_connections(C, c_i)

        if len(new_conn) != len(old_conn):
            # Detaching split the table: create a new one.
            new_label = K
            K += 1
            table_members.append(new_conn)
            table_logLiks.append(0.0)
            old_label = int(Z_C[c_i])
            keep = ~np.isin(old_conn, new_conn)
            table_members[old_label] = old_conn[keep]
            Z_C[new_conn] = new_label

            old_table_id = int(Z_C[ci_old])
            table_logLiks[old_table_id] = table_log_lik(Y[:, Z_C == old_table_id], lam)
            table_logLiks[new_label] = table_log_lik(Y[:, Z_C == new_label], lam)

        # --- Conditional distribution over reseatings (Eq. 30-31) ---
        table_id_curr = int(Z_C[c_i])
        table_ids = np.unique(Z_C)
        tables = len(table_ids)
        old_logLiks = np.array([table_logLiks[k] for k in table_ids])
        new_logLiks = np.zeros(tables)
        sum_logLiks = np.zeros(tables)
        curr_pos = int(np.where(table_ids == table_id_curr)[0][0])

        for j, k in enumerate(table_ids):
            if table_id_curr == k:
                sum_logLiks[j] = np.sum(old_logLiks)
            else:
                others = np.ones(tables, dtype=bool)
                others[j] = False
                others[curr_pos] = False
                merged = Y[:, (Z_C == k) | (Z_C == table_id_curr)]
                new_logLiks[j] = table_log_lik(merged, lam)
                sum_logLiks[j] = np.sum(old_logLiks[others]) + new_logLiks[j]

        # Map per-table likelihood onto every customer.
        pos_of_label = {int(k): j for j, k in enumerate(table_ids)}
        data_logLik = np.array([sum_logLiks[pos_of_label[int(z)]] for z in Z_C])
        data_logLik = data_logLik - data_logLik.max()

        # --- Step 2: sample a new customer assignment ---
        # Zero-similarity links give log(0) = -inf, i.e. zero assignment
        # probability after exp() -- the intended behaviour, so silence the warning.
        with np.errstate(divide="ignore"):
            log_cond = np.log(S_alpha[c_i]) + data_logLik
        cond = np.exp(log_cond)
        cond = cond / cond.sum()
        cond_cdf = np.cumsum(cond)
        c_i_sample = int(np.argmax(cond_cdf > rng.random()))

        # --- Adjust seating / table assignments if a different table was chosen ---
        if not np.isin(c_i_sample, new_conn):
            table_id_sample = int(Z_C[c_i_sample])
            swap = sorted((table_id_curr, table_id_sample))  # [min, max]

            merged_members = np.concatenate(
                [table_members[table_id_curr], table_members[table_id_sample]]
            )
            table_members[swap[0]] = merged_members
            del table_members[swap[1]]

            Z_C[Z_C == swap[1]] = swap[0]
            Z_C[Z_C > swap[1]] -= 1

            table_logLiks[swap[0]] = new_logLiks[
                int(np.where(table_ids == Z_C[c_i_sample])[0][0])
            ]
            del table_logLiks[swap[1]]
            K -= 1

        C[c_i] = c_i_sample

    return C, Z_C, table_members, table_logLiks[:K]


def log_pr_spcm_crp(
    Y: np.ndarray, S_alpha: list[np.ndarray], psi: dict
) -> tuple[float, float]:
    """Posterior log-probability of the current partition, port of ``logPr_spcmCRP.m``.

    Returns ``(post_log_prob, data_log_lik)``.
    """
    N = Y.shape[1]
    C = psi["C"]
    Z_C = psi["Z_C"]
    alpha = psi["alpha"]
    lam = psi["lambda"]

    prior_log_lik = 0.0
    for i in range(N):
        if i == C[i]:
            prior_log_lik += np.log(alpha / (alpha + N))
        else:
            prior_log_lik += np.log(
                S_alpha[i][C[i]] / (alpha + np.sum(S_alpha[i]))
            )

    data_log_lik = 0.0
    for k in np.unique(Z_C):
        data_log_lik += table_log_lik(Y[:, Z_C == k], lam)

    return float(prior_log_lik + data_log_lik), float(data_log_lik)


def run_ddcrp_sampler(
    Y: np.ndarray, S: np.ndarray, options: dict, rng: np.random.Generator
) -> tuple[dict, dict]:
    """Run the dd-CRP mixture-model Gibbs sampler, port of ``run_ddCRP_sampler.m``.

    Parameters
    ----------
    Y : (M, N) array
        Observations.
    S : (N, N) array
        Similarity matrix.
    options : dict
        ``T`` (iterations), ``alpha`` (concentration), ``lambda`` (NiwHyperparams).
    rng : numpy.random.Generator

    Returns
    -------
    Psi : dict
        MAP state with keys ``Z_C``, ``Theta_Mu``, ``Theta_Sigma``.
    stats : dict
        Per-iteration sampler statistics.
    """
    N = Y.shape[1]
    T = int(options["T"])
    alpha = float(options["alpha"])
    lam: NiwHyperparams = options["lambda"]

    # Augment the similarity matrix with alpha on the diagonal (self-similarity).
    S_aug = np.asarray(S, dtype=float) + np.eye(N) * alpha
    S_alpha = [S_aug[i, :].copy() for i in range(N)]

    C = np.arange(N)
    Z_C = extract_table_ids(C)
    K = int(Z_C.max()) + 1
    table_members = [np.where(Z_C == k)[0] for k in range(K)]
    table_logLiks = [table_log_lik(Y[:, Z_C == k], lam) for k in range(K)]

    psi = {
        "C": C,
        "Z_C": Z_C,
        "lambda": lam,
        "alpha": alpha,
        "table_members": table_members,
        "table_logLiks": table_logLiks,
    }

    stats: dict[str, list] = {
        "post_logprobs": [],
        "log_liks": [],
        "total_clusters": [],
    }
    max_logprob = -np.inf
    map_Z_C = Z_C.copy()

    for _ in range(T):
        C, Z_C, table_members, table_logLiks = sample_ddcrp_mm(Y, S_alpha, psi, rng)
        psi["C"] = C
        psi["Z_C"] = Z_C
        psi["table_members"] = table_members
        psi["table_logLiks"] = table_logLiks

        logprob, data_loglik = log_pr_spcm_crp(Y, S_alpha, psi)
        stats["post_logprobs"].append(logprob)
        stats["log_liks"].append(data_loglik)
        stats["total_clusters"].append(int(Z_C.max()) + 1)

        if logprob > max_logprob:
            max_logprob = logprob
            map_Z_C = Z_C.copy()

    Theta_Mu, Theta_Sigma = sample_table_params(Y, map_Z_C, lam, rng)
    Psi = {"Z_C": map_Z_C, "Theta_Mu": Theta_Mu, "Theta_Sigma": Theta_Sigma}
    return Psi, stats
