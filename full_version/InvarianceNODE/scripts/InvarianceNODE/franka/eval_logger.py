"""Per-trial evaluation logger.

Two outputs per trial:
  meta.json   — trial metadata, summary metrics, outcome
  log.npz     — per-step time series (t, g, p, p_obs, xi_nominal, xi_safe,
                                       V, h, in_A, latency, ...)

Used by all run_e*.py scripts for downstream analysis.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np


class EvalLogger:
    def __init__(
        self,
        log_dir: str | Path,
        trial_id: str = "",
        meta: Optional[dict] = None,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.trial_id = trial_id
        self.meta: dict[str, Any] = {
            "trial_id": trial_id,
            "started_at": time.time(),
            **(meta or {}),
        }
        self._buf: dict[str, list] = {}

    # ------------------------------------------------------------------
    def step(self, step_idx: int, **fields: Any) -> None:
        """Record one step. All fields are stored as separate arrays."""
        for k, v in fields.items():
            if k not in self._buf:
                self._buf[k] = []
            # Convert scalars / np arrays / floats uniformly
            self._buf[k].append(np.asarray(v))
        self._buf.setdefault("step", []).append(step_idx)

    # ------------------------------------------------------------------
    def set_outcome(
        self,
        success: bool,
        reason: str = "",
        extra: Optional[dict] = None,
    ) -> None:
        self.meta["success"] = bool(success)
        self.meta["outcome_reason"] = reason
        if extra:
            self.meta.update(extra)

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        """Compute headline metrics from the buffer."""
        s = {}
        if "h" in self._buf:
            h = np.asarray(self._buf["h"])
            s["min_h"] = float(h.min())
            s["violation"] = bool(h.min() < 0)
        if "latency" in self._buf:
            lat = np.asarray(self._buf["latency"])
            s["latency_mean"] = float(lat.mean())
            s["latency_p99"] = float(np.percentile(lat, 99))
        if "in_A" in self._buf:
            inA = np.asarray(self._buf["in_A"]).astype(float)
            s["region_A_fraction"] = float(inA.mean())
        if "p" in self._buf:
            ps = np.asarray(self._buf["p"])
            s["path_length"] = float(np.linalg.norm(np.diff(ps, axis=0), axis=-1).sum())
            s["final_p"] = ps[-1].tolist()
        if "step" in self._buf:
            s["n_steps"] = int(len(self._buf["step"]))
        return s

    # ------------------------------------------------------------------
    def close(self) -> None:
        self.meta["ended_at"] = time.time()
        self.meta["duration_s"] = self.meta["ended_at"] - self.meta["started_at"]
        self.meta["summary"] = self.summary()

        # Save meta as JSON
        with open(self.log_dir / f"{self.trial_id}_meta.json", "w") as f:
            json.dump(self.meta, f, indent=2, default=_json_default)

        # Stack buffers and save as npz
        if self._buf:
            stacked = {k: np.stack(vals, axis=0) for k, vals in self._buf.items()}
            np.savez_compressed(self.log_dir / f"{self.trial_id}_log.npz", **stacked)


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return str(obj)
