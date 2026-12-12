"""
SPQT Base-243 — Symmetric Packed Ternary Quantization.

Five signed trits t_k in {-1, 0, +1} pack into one byte:
    B = sum_{k=0}^{4} (t_k + 1) * 3^k,   digits in {0,1,2},  3^5 = 243 <= 256

Provides pack/unpack plus helpers to pack a full trit vector into bytes
and to set dual-rail bit-planes on a LitanyWireFrameV2.
"""
from __future__ import annotations

from typing import List

try:
    from .wireframe import LitanyWireFrameV2, MASK32
except ImportError:
    from wireframe import LitanyWireFrameV2, MASK32

POW3 = [1, 3, 9, 27, 81]


def trits_to_byte(trits: List[int]) -> int:
    """Pack 5 signed trits into a Base-243 byte (0..242)."""
    if len(trits) != 5 or any(t not in (-1, 0, 1) for t in trits):
        raise ValueError("trits must be a list of 5 values in {-1,0,+1}")
    b = 0
    for k, t in enumerate(trits):
        b += (t + 1) * POW3[k]
    return b


def byte_to_trits(b: int) -> List[int]:
    """Unpack a Base-243 byte into 5 signed trits."""
    if not 0 <= b <= 242:
        raise ValueError("byte must be in 0..242")
    return [((b // POW3[k]) % 3) - 1 for k in range(5)]


def pack_tensor_ternary(w) -> bytes:
    """Pack a rank-1 tensor of trits (length multiple of 5) into bytes."""
    n = len(w)
    if n % 5 != 0:
        raise ValueError("tensor length must be a multiple of 5")
    out = bytearray()
    for i in range(0, n, 5):
        out.append(trits_to_byte(list(w[i : i + 5])))
    return bytes(out)


def unpack_tensor_ternary(data: bytes) -> List[int]:
    """Unpack bytes into a flat list of trits."""
    if len(data) % 1 != 0:
        raise ValueError("data must be whole bytes")
    trits = []
    for b in data:
        trits.extend(byte_to_trits(b))
    return trits


def set_dual_rail(frame: LitanyWireFrameV2, trits: List[int]) -> LitanyWireFrameV2:
    """Populate dual-rail bit-planes from 5 trits.

    t == +1  -> assert bit k on both pos rails
    t == -1  -> assert bit k on both neg rails
    t ==  0  -> assert nothing (neutral)
    """
    if len(trits) != 5:
        raise ValueError("need exactly 5 trits")
    pos_r = pos_i = neg_r = neg_i = 0
    for bit, t in enumerate(trits):
        m = 1 << bit
        if t == 1:
            pos_r |= m
            pos_i |= m
        elif t == -1:
            neg_r |= m
            neg_i |= m
    frame.bfp64_pos = (pos_i << 32) | pos_r
    frame.bfp64_neg = (neg_i << 32) | neg_r
    return frame


def rail_collision(frame: LitanyWireFrameV2) -> int:
    """Return the mutual-exclusion collision mask; 0 == valid."""
    return (
        (frame.bfp64_pos & frame.bfp64_neg)
        & 0xFFFFFFFF
    ) | (((frame.bfp64_pos >> 32) & (frame.bfp64_neg >> 32)) & MASK32)




def verify_rail(frame: LitanyWireFrameV2) -> bool:
    return frame.verify_parity()


__all__ = [
    "POW3",
    "trits_to_byte",
    "byte_to_trits",
    "pack_tensor_ternary",
    "unpack_tensor_ternary",
    "set_dual_rail",
    "rail_collision",
    "verify_rail",
    "MASK32",
]
