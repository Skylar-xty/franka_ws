"""Python port of the LPV-DS dynamical-system learning toolbox.

Faithful reimplementation of the MATLAB ``ds-opt`` + ``phys-gmm`` toolboxes
(Figueroa & Billard, "A Physically-Consistent Bayesian Non-Parametric Mixture
Model for Dynamical System Learning", CoRL 2018).

The learned model is

    xi_dot = sum_k  h_k(xi) * (A_k @ xi + b_k)

where ``h_k`` are GMM posterior probabilities and each ``(A_k, b_k)`` is a
stability-constrained local linear dynamical system.
"""

import os as _os

# Limit OpenMP threads before numpy / scikit-learn load: avoids the KMeans
# memory-leak warning on Windows + MKL. Set before importing the submodules.
_os.environ.setdefault("OMP_NUM_THREADS", "1")

from .data_loader import (
    LASA_NAMES,
    ProcessedData,
    load_dataset,
    load_lasa_dataset,
    process_data_structure,
)
from .gmm import GmmModel
from .fit_gmm import fit_gmm
from .lpv_ds import LpvDs, fit_lpvds, lpv_ds
from .evaluate import evaluate_all

__all__ = [
    "ProcessedData",
    "load_dataset",
    "load_lasa_dataset",
    "LASA_NAMES",
    "process_data_structure",
    "GmmModel",
    "fit_gmm",
    "LpvDs",
    "fit_lpvds",
    "lpv_ds",
    "evaluate_all",
]
