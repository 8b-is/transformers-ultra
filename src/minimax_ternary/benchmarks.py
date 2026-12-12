"""
Benchmarks: ternary forward/backward timing, memory high-watermark,
rail parity, and CORDIC rotation — outputs JSON for blog post.

All benchmarks print progress to stdout so it is never ambiguous whether the
run is stuck. Results are written incrementally to benchmark_results.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

import torch

from .device import DEVICE, DTYPE, MPS_HEAP_LIMIT_GB
from .model import TernaryLinearSTE, MiniMaxTernaryBlock, master_parameters
from .pq import MULTI_LANG_ENGRAMS, engram_rotation_score
from .quant import LitanyWireFrameV2, verify_all_trit_combos
from .collectors import mps_allocated_gb, mps_driver_allocated_gb


@dataclass(frozen=True)
class BenchResult:
    name: str
    value: float
    unit: str
    meta: Dict = field(default_factory=dict)


def _log(msg: str) -> None:
    """Print a timestamped progress line (flushed immediately)."""
    print(f"[bench] {msg}", flush=True)


def _sync() -> None:
    if DEVICE == "mps":
        torch.mps.synchronize()


def bench_rail() -> List[BenchResult]:
    _log("rail parity: verifying all 3^5 = 243 trit combos ...")
    t0 = time.perf_counter()
    ok = verify_all_trit_combos()
    dt = time.perf_counter() - t0
    _log(f"rail parity: {'PASS' if ok else 'FAIL'} in {dt*1e3:.1f} ms")
    return [
        BenchResult("rail_parity_all_combos_pass", 1.0 if ok else 0.0,
                    "bool", {"combos": 3 ** 5}),
        BenchResult("rail_verify_ms", dt * 1e3, "ms", {}),
    ]


def bench_cordic(iters: int = 500) -> List[BenchResult]:
    pq_vals = [(e.p, e.q) for e in MULTI_LANG_ENGRAMS.values()]
    total = iters * len(pq_vals)
    _log(f"SO(4) CORDIC: {iters} iters x {len(pq_vals)} engrams = {total} rotations ...")
    t0 = time.perf_counter()
    done = 0
    for i in range(iters):
        for p, q in pq_vals:
            engram_rotation_score(p, q, stages=18)
            done += 1
            if done % 20000 == 0:
                elapsed = time.perf_counter() - t0
                rate = done / elapsed if elapsed > 0 else 0
                _log(f"CORDIC progress: {done}/{total} ({rate:.0f} rot/s, {elapsed:.1f}s elapsed)")
    dt = time.perf_counter() - t0
    rate = done / dt if dt > 0 else 0
    _log(f"CORDIC complete: {done} rotations in {dt:.1f}s ({rate:.0f} rot/s)")
    return [
        BenchResult("cordic_so4_rotate_us_per_engram",
                    dt / done * 1e6 if done > 0 else 0.0, "us",
                    {"engrams": len(pq_vals), "stages": 18, "total_rotations": done}),
    ]


def bench_ternary_linear(d_model: int = 4096, iters: int = 20,
                         warmup: int = 5) -> List[BenchResult]:
    _log(f"ternary linear: d_model={d_model}, iters={iters}, warmup={warmup} ...")
    layer = TernaryLinearSTE(d_model, d_model)
    x = torch.randn(2, 4096, d_model, device=DEVICE, dtype=DTYPE)
    for i in range(warmup):
        _ = layer(x)
        _log(f"  warmup {i+1}/{warmup}")
    _sync()
    t0 = time.perf_counter()
    for i in range(iters):
        out = layer(x)
        loss = out.pow(2).mean()
        loss.backward()
        if (i + 1) % 5 == 0 or i == iters - 1:
            elapsed = time.perf_counter() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            _log(f"  ternary linear iter {i+1}/{iters} ({rate:.1f} iter/s, {elapsed:.1f}s elapsed)")
    _sync()
    dt = time.perf_counter() - t0
    _log(f"ternary linear complete: {dt/iters*1e3:.1f} ms/iter over {iters} iters")
    return [
        BenchResult("ternary_linear_fwd_bwd_ms", dt / iters * 1e3, "ms",
                    {"d_model": d_model, "iters": iters}),
        BenchResult("mps_alloc_gb", mps_allocated_gb(), "GB",
                    {"device": str(DEVICE)}),
        BenchResult("mps_driver_gb", mps_driver_allocated_gb(), "GB",
                    {"device": str(DEVICE)}),
    ]


def bench_block_forward(d_model: int = 4096, n_heads: int = 32,
                        num_experts: int = 8, top_k: int = 2,
                        hidden: int = 11008, seq: int = 4096,
                        batch: int = 2, iters: int = 5) -> List[BenchResult]:
    _log(f"transformer block: d_model={d_model}, heads={n_heads}, experts={num_experts}, "
         f"top_k={top_k}, hidden={hidden}, seq={seq}, batch={batch}, iters={iters} ...")
    block = MiniMaxTernaryBlock(d_model, n_heads, num_experts, top_k, hidden)
    # LayerNorms to device
    for m in block.modules():
        if isinstance(m, torch.nn.LayerNorm):
            m.to(DEVICE, dtype=DTYPE)
    x = torch.randn(batch, seq, d_model, device=DEVICE, dtype=DTYPE)
    x = x * (1.0 / math.sqrt(d_model))  # stable ternary input
    for i in range(2):
        _ = block(x)
        _log(f"  warmup {i+1}/2")
    _sync()
    t0 = time.perf_counter()
    for i in range(iters):
        out = block(x)
        loss = out.pow(2).mean()
        loss.backward()
        elapsed = time.perf_counter() - t0
        rate = (i + 1) / elapsed if elapsed > 0 else 0
        _log(f"  block iter {i+1}/{iters} ({rate:.2f} iter/s, {elapsed:.1f}s elapsed, "
             f"mem={mps_driver_allocated_gb():.1f}GB)")
    _sync()
    dt = time.perf_counter() - t0
    _log(f"block forward complete: {dt/iters*1e3:.1f} ms/iter over {iters} iters, "
         f"peak mem={mps_driver_allocated_gb():.1f}GB")
    return [
        BenchResult("block_fwd_bwd_ms", dt / iters * 1e3, "ms",
                    {"d_model": d_model, "seq": seq, "batch": batch,
                     "num_experts": num_experts}),
        BenchResult("peak_mps_driver_gb", mps_driver_allocated_gb(), "GB",
                    {"limit_gb": MPS_HEAP_LIMIT_GB,
                     "within_limit": mps_driver_allocated_gb() < MPS_HEAP_LIMIT_GB}),
    ]


def run_all() -> Dict:
    results: List[BenchResult] = []
    results += bench_rail()
    results += bench_cordic()
    results += bench_ternary_linear()
    try:
        results += bench_block_forward()
    except Exception as e:
        _log(f"block forward FAILED: {e}")
        results.append(BenchResult("block_fwd_bwd_error", 0.0, "str",
                                   {"error": str(e)}))
    return {
        "device": str(DEVICE),
        "dtype": str(DTYPE),
        "mps_heap_limit_gb": MPS_HEAP_LIMIT_GB,
        "results": [asdict(r) for r in results],
    }


def main():
    out_path = Path("benchmark_results.json")
    _log(f"starting benchmark suite on device={DEVICE} dtype={DTYPE}")
    out = run_all()
    print(json.dumps(out, indent=2))
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    _log(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    _log("benchmark suite complete")


if __name__ == "__main__":
    main()
