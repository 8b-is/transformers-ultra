"""Runtime collectors: memory high-watermark, timing, rail parity, provenance.

Designed so a blog post can pull a single JSON snapshot after any run.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import torch

from .device import DEVICE, DTYPE, MPS_HEAP_LIMIT_GB
from .quant import LitanyWireFrameV2, verify_all_trit_combos


def mps_allocated_gb() -> float:
    if torch.backends.mps.is_available():
        try:
            return torch.mps.current_allocated_memory() / (1024 ** 3)
        except Exception:
            return 0.0
    return 0.0


def mps_driver_allocated_gb() -> float:
    if torch.backends.mps.is_available():
        try:
            return torch.mps.driver_allocated_memory() / (1024 ** 3)
        except Exception:
            return 0.0
    return 0.0


@dataclass
class StepSample:
    step: int
    loss: float
    lr: float
    sec_per_step: float
    mps_alloc_gb: float
    mps_driver_gb: float
    rail_ok: bool
    adm_ok: bool
    timestamp: float = field(default_factory=time.time)


@dataclass
class RunReport:
    device: str
    dtype: str
    total_steps: int
    final_loss: float
    elapsed_sec: float
    peak_mps_alloc_gb: float
    peak_mps_driver_gb: float
    rail_parity_pass: bool
    adm_aborts: int
    steps: List[StepSample] = field(default_factory=list)
    gguf_seal_valid: Optional[bool] = None
    gguf_sha256: Optional[str] = None

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["steps"] = [asdict(s) for s in self.steps]
        return d

    def write_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


class LiveMonitor:
    """ASCII progress + parameter dashboard updated every refresh_interval s."""

    def __init__(self, total_steps: int, refresh_interval: float = 1.0,
                 width: int = 62):
        self.total_steps = total_steps
        self.refresh_interval = refresh_interval
        self.width = width
        self._stop = False
        self.step = 0
        self.loss = float("nan")
        self.lr = 0.0
        self.mem_peak_gb = 0.0
        self.rail_ok = True
        self.adm_ok = True
        self.sec_per_step = 0.0

    def start(self):
        import threading
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        getattr(self, "_thread", None) and self._thread.join(timeout=2)

    def _bar(self, frac: float) -> str:
        frac = min(max(frac, 0.0), 1.0)
        filled = int(frac * self.width)
        return "\u2588" * filled + "\u2591" * (self.width - filled)

    def _render(self, final: bool = False):
        pct = (self.step / self.total_steps * 100) if self.total_steps else 0.0
        bar = self._bar(pct / 100.0)
        loss_s = f"{self.loss:.4f}" if self.loss == self.loss else "nan"
        rail = "OK " if self.rail_ok else "FAIL"
        adm = "OK " if self.adm_ok else "ABORT"
        line = (
            f"\r[{bar}] {pct:5.1f}% | step {self.step}/{self.total_steps} "
            f"| loss {loss_s} | lr {self.lr:.2e} | "
            f"peak_mem {self.mem_peak_gb:.1f} GB | rail {rail} | adm {adm} | "
            f"{self.sec_per_step:.3f}s/step"
        )
        import sys
        sys.stdout.write(line + ("\n" if final else ""))
        sys.stdout.flush()

    def _loop(self):
        import threading, time
        while not self._stop:
            self._render()
            time.sleep(self.refresh_interval)
        self._render(final=True)


def rail_snapshot() -> Dict:
    """One-shot LitanyWireFrameV2 parity audit."""
    all_ok = verify_all_trit_combos()
    sample = LitanyWireFrameV2.from_trits([1, -1, 0, 1, -1])
    return {
        "all_243_combos_pass": all_ok,
        "sample_spqt_idx": sample.spqt_lut_idx,
        "sample_gate": hex(sample.gate),
        "sample_valid": sample.verify_parity_rail(),
        "frame_size_bytes": LitanyWireFrameV2.size(),
    }


def guardrail_snapshot() -> Dict:
    return {
        "device": str(DEVICE),
        "dtype": str(DTYPE),
        "mps_heap_limit_gb": MPS_HEAP_LIMIT_GB,
        "mps_alloc_gb": mps_allocated_gb(),
        "mps_driver_gb": mps_driver_allocated_gb(),
        "within_heap_limit": mps_driver_allocated_gb() < MPS_HEAP_LIMIT_GB,
    }


__all__ = [
    "mps_allocated_gb",
    "mps_driver_allocated_gb",
    "StepSample",
    "RunReport",
    "LiveMonitor",
    "rail_snapshot",
    "guardrail_snapshot",
]
