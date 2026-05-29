"""Smoke tests for the LPV-DS Python port.

Run with::

    pytest tests/

The tests use the bundled CoRL datasets shipped with the ``ds-opt`` repo and are
skipped if that repo cannot be located.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_TEST_DIR, ".."))

import lpvds  # noqa: E402
from lpvds.gmm import gaussian_pdf  # noqa: E402

_DS_OPT_DIR = os.path.normpath(os.path.join(_TEST_DIR, "..", "..", "ds-opt"))
_HAS_DATA = os.path.isdir(os.path.join(_DS_OPT_DIR, "datasets"))
_skip_no_data = pytest.mark.skipif(not _HAS_DATA, reason="ds-opt datasets not found")


@pytest.fixture(scope="module")
def ashape():
    """Processed 2D A-shape demonstration set."""
    return lpvds.load_dataset(_DS_OPT_DIR, 3, sub_sample=2)


@pytest.fixture(scope="module")
def ashape_ds(ashape):
    """An LPV-DS fitted on the A-shape with the fast GMM-EM estimator."""
    return lpvds.fit_lpvds(ashape, ctr_type=0, est_type=1, max_K=6, seed=0)


@_skip_no_data
def test_process_data_structure(ashape):
    M = ashape.M
    assert ashape.Data.shape[0] == 2 * M
    assert ashape.Data_sh.shape == ashape.Data.shape
    # Data_sh positions are shifted so the attractor is at the origin.
    endpoints = ashape.Data_sh[:M, np.cumsum(ashape.traj_lengths) - 1]
    assert np.allclose(endpoints, 0.0, atol=1e-6)
    # Terminal velocities are zeroed.
    term_vel = ashape.Data[M:, np.cumsum(ashape.traj_lengths) - 1]
    assert np.allclose(term_vel, 0.0, atol=1e-9)


def test_gaussian_pdf_matches_scipy():
    rng = np.random.default_rng(0)
    mu = np.array([0.3, -0.4])
    sigma = np.array([[1.2, 0.3], [0.3, 0.8]])
    x = rng.normal(size=(2, 20))
    from scipy.stats import multivariate_normal

    ref = multivariate_normal(mu, sigma).pdf(x.T)
    got = gaussian_pdf(x, mu, sigma)
    assert np.allclose(got, ref, rtol=1e-8, atol=1e-12)


@_skip_no_data
def test_gmm_posteriors_sum_to_one(ashape_ds, ashape):
    M = ashape.M
    h = ashape_ds.gmm.posterior(ashape.Data[:M, :], "norm")
    assert h.shape[0] == ashape_ds.gmm.K
    assert np.allclose(h.sum(axis=0), 1.0, atol=1e-8)


@_skip_no_data
def test_optimize_ctr0_constraints(ashape_ds):
    # ctr_type 0: every A_k + A_k^T must be negative-definite.
    for k in range(ashape_ds.gmm.K):
        Ak = ashape_ds.A[:, :, k]
        assert np.max(np.linalg.eigvalsh(Ak + Ak.T)) < 1e-6


@_skip_no_data
def test_optimize_ctr2_constraints(ashape):
    ds = lpvds.fit_lpvds(ashape, ctr_type=2, est_type=1, max_K=6, seed=0)
    # ctr_type 2: every A_k^T P + P A_k must be negative-definite.
    P = ds.P
    assert np.allclose(P, P.T, atol=1e-8)
    assert np.min(np.linalg.eigvalsh(P)) > 0
    for k in range(ds.gmm.K):
        Ak = ds.A[:, :, k]
        sym = Ak.T @ P + P @ Ak
        assert np.max(np.linalg.eigvalsh(sym)) < 1e-6


@_skip_no_data
def test_simulate_converges(ashape_ds, ashape):
    sims = ashape_ds.simulate_all(ashape.x0_all, max_steps=20000, tol=5e-3)
    att = ashape_ds.att.reshape(-1)
    for x_sim in sims:
        assert np.linalg.norm(x_sim[:, -1] - att) < 0.05


@_skip_no_data
def test_fit_pipeline_metrics(ashape_ds, ashape):
    metrics = lpvds.evaluate_all(ashape_ds, ashape, verbose=False)
    assert np.isfinite(metrics["rmse"]) and metrics["rmse"] < 5.0
    assert 0.0 <= metrics["edot"] < 1.0


@_skip_no_data
def test_pc_gmm_runs(ashape):
    # PC-GMM with a short sampler run; just check it produces a stable DS.
    ds = lpvds.fit_lpvds(ashape, ctr_type=2, est_type=0, samplerIter=8, seed=0)
    assert ds.gmm.K >= 1
    for k in range(ds.gmm.K):
        Ak = ds.A[:, :, k]
        sym = Ak.T @ ds.P + ds.P @ Ak
        assert np.max(np.linalg.eigvalsh(sym)) < 1e-4
