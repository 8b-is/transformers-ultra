"""Benchmarks: ternary forward/backward timing, memory high-watermark,
rail parity, and CORDIC rotation — outputs JSON for blog post."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List

import torch

from .device import DEVICE, DTYPE, MPS_HEAP_LIMIT_GB
from .model import TernaryLinearSTE, MiniMaxTernaryBlock, master_parameters
from .pq import MULTI_LANG_ENGRAMS, engram_rotation_score
from .quant import LitanyWireFrameV2, verify_all_trit_combos
from .collectors import mps_allocated_gb, mps_driver_allocated_gb


@dataclass
class BenchResult:
    name: str
    value: float
    unit: str
    meta: Dict = field(default_factory=dict)


def bench_ternary_linear(d_model: int = 4096, iters: int = 20,
                         warmup: int = 5) -> List[BenchResult]:
    layer = TernaryLinearSTE(d_model, d_model)
    x = torch.randn(2, 4096, d_model, device=DEVICE, dtype=DTYPE)
    # warmup
    for _ in range(warmup):
        _ = layer(x)
    if DEVICE == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = layer(x)
        loss = out.pow(2).mean()
        loss.backward()
    if DEVICE == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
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
    block = MiniMaxTernaryBlock(d_model, n_heads, num_experts, top_k, hidden)
    x = torch.randn(batch, seq, d_model, device=DEVICE, dtype=DTYPE)
    x = x * (1.0 / math.sqrt(d_model))  # stable ternary input
    for _ in range(2):
        _ = block(x)
    if DEVICE == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = block(x)
        loss = out.pow(2).mean()
        loss.backward()
    if DEVICE == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    return [
        BenchResult("block_fwd_bwd_ms", dt / iters * 1e3, "ms",
                    {"d_model": d_model, "seq": seq, "batch": batch,
                     "num_experts": num_experts}),
        BenchResult("peak_mps_driver_gb", mps_driver_allocated_gb(), "GB",
                    {"limit_gb": MPS_HEAP_LIMIT_GB,
                     "within_limit": mps_driver_allocated_gb() < MPS_HEAP_LIMIT_GB}),
    ]


def bench_cordic(iters: int = 10000) -> List[BenchResult]:
    pq_vals = [(e.p, e.q) for e in MULTI_LANG_ENGRAMS.values()]
    t0 = time.perf_counter()
    for _ in range(iters):
        for p, q in pq_vals:
            engram_rotation_score(p, q, stages=18)
    dt = time.perf_counter() - t0
    return [
        BenchResult("cordic_so4_rotate_us_per_engram",
                    dt / (iters * len(pq_vals)) * 1e6, "us",
                    {"engrams": len(pq_vals), "stages": 18}),
    ]


def bench_rail() -> List[BenchResult]:
    t0 = time.perf_counter()
    ok = verify_all_trit_combos()
    dt = time.perf_counter() - t0
    return [
        BenchResult("rail_parity_all_combos_pass", 1.0 if ok else 0.0,
                    "bool", {"combos": 3 ** 5}),
        BenchResult("rail_verify_ms", dt * 1e3, "ms", {}),
    ]


def run_all() -> Dict:
    results: List[BenchResult] = []
    results += bench_rail()
    results += bench_cordic()
    results += bench_ternary_linear()
    try:
        results += bench_block_forward()
    except Exception as e:
        results.append(BenchResult("block_fwd_bwd_error", 0.0, "str",
                                   {"error": str(e)}))
    return {
        "device": str(DEVICE),
        "dtype": str(DTYPE),
        "mps_heap_limit_gb": MPS_HEAP_LIMIT_GB,
        "results": [asdict(r) for r in results],
    }


def main():
    out = run_all()
    print(json.dumps(out, indent=2))
    with open("benchmark_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nWrote benchmark_results.json")


if __name__ == "__main__":
    main()
