"""P/Q multi-lingual engram + SO(4) integer CORDIC weight-programming.

Each language maps to a rational (p, q) in Z^2. SO(4) rotates the engram
vector through 18 integer shift-add stages (no floating-point ALU), aligning
the expert's syntactic subspace.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from .device import DEVICE

# ── CORDIC arctan table (Q15 fixed-point), 18 stages ────────────────────────
CORDIC_ATAN_TABLE = torch.tensor(
    [0x4000, 0x25C5, 0x13F6, 0x0A22, 0x0516, 0x028C, 0x0146, 0x00A3, 0x0051,
     0x0028, 0x0014, 0x000A, 0x0005, 0x0002, 0x0001, 0x0000, 0x0000, 0x0000],
    dtype=torch.int32,
    device=DEVICE,
)


@dataclass
class PQEngram:
    """Rational (p, q) engram for one language / syntactic subspace."""
    lang: str
    p: int
    q: int
    expert_id: int
    norm: float = 0.0
    angle_rad: float = 0.0

    def __post_init__(self):
        self.norm = math.hypot(self.p, self.q)
        self.angle_rad = math.atan2(self.q, self.p)


# Multi-lingual engram registry (state-of-the-art specialization map)
MULTI_LANG_ENGRAMS: Dict[str, PQEngram] = {
    "sanskrit":   PQEngram("sanskrit",   13,  5,  1),   # E1 wave alignment
    "hungarian":  PQEngram("hungarian",  17,  7,  3),   # E3 suffix stacking
    "arabic":     PQEngram("arabic",     23, 11,  6),   # E6 trilateral root
    "finnish":    PQEngram("finnish",    29, 13,  7),   # E7 case stack
    "mandarin":   PQEngram("mandarin",   31, 17,  2),   # E2 tonal
    "swahili":    PQEngram("swahili",    37, 19,  4),   # E4 noun class
    "icelandic":  PQEngram("icelandic",  41, 23,  5),   # E5 strong verb
    "common":     PQEngram("common",     1,   0,  0),   # E0 fallback
}


def engram_to_pq_packed(eng: PQEngram) -> int:
    """Pack (p, q) into int32: (p<<16) | (q & 0xFFFF) for CORDIC."""
    return ((eng.p & 0xFFFF) << 16) | (eng.q & 0xFFFF)


def cordic_so4_rotate_p_q(pq: torch.Tensor, stage: int) -> torch.Tensor:
    """18-stage integer shift-add SO(4) rotation on packed (p<<16)|q.

    No floating-point ALU in the forward path.
    """
    p = (pq >> 16).to(torch.int16)
    q = (pq & 0xFFFF).to(torch.int16)
    dir_ = torch.where(
        p > 0,
        torch.tensor(1, dtype=torch.int16, device=pq.device),
        torch.tensor(-1, dtype=torch.int16, device=pq.device),
    )
    np_ = p - (dir_ * (q >> stage))
    nq = q + (dir_ * (p >> stage))
    return ((np_.to(torch.int32) << 16) | (nq.to(torch.int32) & 0xFFFF))


def cordic_rotate_full(pq: torch.Tensor, stages: int = 18) -> torch.Tensor:
    out = pq.clone()
    for s in range(stages):
        out = cordic_so4_rotate_p_q(out, s)
    return out


def engram_rotation_score(p: int, q: int, stages: int = 18) -> Tuple[int, int, float]:
    """Rotate (p, q) through SO(4) CORDIC; return final (p', q') and energy."""
    pq = torch.tensor(
        [((p & 0xFFFF) << 16) | (q & 0xFFFF)],
        dtype=torch.int32,
        device=DEVICE,
    )
    final = cordic_rotate_full(pq, stages)[0]
    pf = (final >> 16).item()
    qf = (final & 0xFFFF).item()
    if pf >= 0x8000:
        pf -= 0x10000
    if qf >= 0x8000:
        qf -= 0x10000
    energy = math.hypot(pf, qf)
    return pf, qf, energy


__all__ = [
    "PQEngram",
    "MULTI_LANG_ENGRAMS",
    "engram_to_pq_packed",
    "cordic_so4_rotate_p_q",
    "cordic_rotate_full",
    "engram_rotation_score",
    "CORDIC_ATAN_TABLE",
]
