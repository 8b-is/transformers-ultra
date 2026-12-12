"""Persistent local logging — JSONL step log + final JSON report.

Writes to a local log directory so the output can be further processed
for blog posts, dashboards, or regression analysis.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .collectors import RunReport, StepSample


class RunLogger:
    """Append JSONL step log + write final JSON report to a local directory."""

    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.steps_path = self.log_dir / "steps.jsonl"
        self.report_path = self.log_dir / "run_report.json"
        self.meta_path = self.log_dir / "run_meta.json"
        self._step_count = 0
        # Count existing steps if resuming
        if self.steps_path.exists():
            with open(self.steps_path, "r") as f:
                self._step_count = sum(1 for _ in f)

    def log_step(self, step_sample: StepSample) -> None:
        """Append a single step as a JSONL line."""
        entry: Dict[str, Any] = {
            "step": step_sample.step,
            "loss": step_sample.loss,
            "lr": step_sample.lr,
            "sec_per_step": step_sample.sec_per_step,
            "mps_alloc_gb": step_sample.mps_alloc_gb,
            "mps_driver_gb": step_sample.mps_driver_gb,
            "rail_ok": step_sample.rail_ok,
            "adm_ok": step_sample.adm_ok,
            "timestamp": step_sample.timestamp,
            "ts_iso": datetime.fromtimestamp(
                step_sample.timestamp, tz=timezone.utc
            ).isoformat(),
        }
        with open(self.steps_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        self._step_count += 1

    def flush_report(self, report: RunReport, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        """Write the final run report JSON and metadata."""
        report_dict = report.to_dict()
        with open(self.report_path, "w") as f:
            json.dump(report_dict, f, indent=2)

        meta: Dict[str, Any] = {
            "log_dir": str(self.log_dir),
            "steps_path": str(self.steps_path),
            "report_path": str(self.report_path),
            "step_count": self._step_count,
            "finished_at_utc": datetime.now(tz=timezone.utc).isoformat(),
            "device": report.device,
            "dtype": report.dtype,
            "final_loss": report.final_loss,
            "elapsed_sec": report.elapsed_sec,
            "peak_mps_driver_gb": report.peak_mps_driver_gb,
            "rail_parity_pass": report.rail_parity_pass,
            "adm_aborts": report.adm_aborts,
            "gguf_seal_valid": report.gguf_seal_valid,
            "gguf_sha256": report.gguf_sha256,
        }
        if extra_meta:
            meta.update(extra_meta)
        with open(self.meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    def read_steps(self) -> List[Dict[str, Any]]:
        """Read all logged steps as a list of dicts."""
        steps: List[Dict[str, Any]] = []
        if not self.steps_path.exists():
            return steps
        with open(self.steps_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    steps.append(json.loads(line))
        return steps

    def step_count(self) -> int:
        return self._step_count


def default_log_dir() -> Path:
    """Default local log directory: <project_root>/logs/"""
    here = Path(__file__).resolve()  # .../minimax-ternary/src/minimax_ternary/logging.py
    project_root = here.parents[2]  # .../minimax-ternary
    return project_root / "logs"


__all__ = ["RunLogger", "default_log_dir"]
