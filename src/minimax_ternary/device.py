"""Device selection + M1 64 GB UMA guardrails for PyTorch/MPS.

Sanitizes the broken host env var (PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 breaks
MPS backward on this torch build) and probes MPS with a training-representative
f16 forward+backward before committing to it.
"""
from __future__ import annotations

import os
import math
import torch

# ── M1 64 GB UMA partitioning (per spec) ─────────────────────────────────────
METAL_HEAP_GB = 36      # MiniMax Base GGUF weights + KV-cache + activations
L1L2_PINNED_GB = 8      # LitanyWireFrameV2 cache lines + dual-rail bitmasks
HOST_HEADROOM_GB = 16   # macOS + Python + master weights + optimizer states

MPS_HEAP_LIMIT_GB = 36.0   # hard ceiling for MPS allocations


def sanitize_env() -> None:
    """Remove/fix host env vars that break MPS on this torch build."""
    # 0.0 breaks MPS backward; explicitly setting 0.75 is rejected ("1.4").
    # MPS works when the var is entirely absent.
    os.environ.pop("PYTORCH_MPS_HIGH_WATERMARK_RATIO", None)
    os.environ.setdefault("METAL_DEVICE_WRAPPER_TYPE", "1")
    os.environ.setdefault("UNSLOTH_METAL_SIMD_GEMM", "1")


def probe_mps() -> bool:
    """Return True only if MPS survives a training-representative f16 fwd+bwd."""
    if not torch.backends.mps.is_available():
        return False
    try:
        x = torch.randn(8, 256, device="mps", dtype=torch.float16,
                        requires_grad=True)
        w = torch.randn(256, 256, device="mps", dtype=torch.float16,
                        requires_grad=True)
        y = torch.nn.functional.linear(x, w)
        y = torch.nn.functional.softmax(y, dim=-1)
        y = torch.matmul(y, w.t())
        y.sum().backward()
        return x.grad is not None and w.grad is not None
    except Exception:
        return False


def pick_device() -> str:
    """Pick 'mps' if healthy, else 'cpu'. Sanitizes env first."""
    sanitize_env()
    if probe_mps():
        return "mps"
    return "cpu"


DEVICE = pick_device()
# NOTE: MPS half scalar-ops (mul_dense_scalar_cast_half_half,
# add_dense_scalar_cast_half_half) are broken on this torch build.
# Use float32 activations on MPS; ternary weights stay int8 via STE.
DTYPE = torch.float32
MASTER = torch.float32

__all__ = ["DEVICE", "DTYPE", "MASTER", "pick_device", "probe_mps",
           "sanitize_env", "MPS_HEAP_LIMIT_GB", "METAL_HEAP_GB",
           "L1L2_PINNED_GB", "HOST_HEADROOM_GB"]
