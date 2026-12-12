"""
18-Stage Integer Shift-Add SO(4) CORDIC Phase Rotation.

Implements integer-only CORDIC over Z_{2^32} for rotating packed
(p, q) coordinates without floating-point arithmetic.

    CORDIC_ATAN_TABLE[k] = round(2^15 * atan(2^-k)),  k = 0..17
"""
from __future__ import annotations

from dataclasses import dataclass

# Q15 fixed-point atan(2^-k) table, k=0..17
CORDIC_ATAN_TABLE = (
    0x4000, 0x25C5, 0x13F6, 0x0A22, 0x0516, 0x028C, 0x0146, 0x00A3,
    0x0051, 0x0028, 0x0014, 0x000A, 0x0005, 0x0002, 0x0001, 0x0000,
    0x0000, 0x0000,
)
NUM_STAGES = 18
MASK16 = 0xFFFF
MASK32 = 0xFFFFFFFF


def _s16(x: int) -> int:
    """Sign-extend a 16-bit value."""
    x &= 0xFFFF
    return x - 0x10000 if x & 0x8000 else x


def _u16(x: int) -> int:
    return x & 0xFFFF


@dataclass
class PQ:
    """Rational coordinate pair (p, q) in Z^2, packed as (p<<16)|q."""

    p: int
    q: int

    def pack(self) -> int:
        return ((self.p & 0xFFFF) << 16) | (self.q & 0xFFFF)

    @classmethod
    def unpack(cls, packed: int) -> "PQ":
        p = _s16(packed >> 16)
        q = _s16(packed & 0xFFFF)
        return PQ(p, q)

    def __repr__(self) -> str:
        return f"PQ(p={self.p}, q={self.q})"


def cordic_so4_rotate_p_q(pq: int, stage: int) -> int:
    """One 18-stage CORDIC rotation step on packed (p<<16)|q.

    stage in [0, 18).  Integer shift-add only: no floating point.
    """
    if not 0 <= stage < NUM_STAGES:
        raise ValueError(f"stage must be in [0, {NUM_STAGES}), got {stage}")

    p = _s16(pq >> 16)
    q = _s16(pq & 0xFFFF)

    # Direction: +1 rotate CCW if p > 0, else -1 (CW)
    dir_ = 1 if p > 0 else -1

    # Integer shift-add rotation
    np_ = _s16(p - (dir_ * (q >> stage)))
    nq = _s16(q + (dir_ * (p >> stage)))

    return ((np_ & 0xFFFF) << 16) | (nq & 0xFFFF)


def cordic_rotate_full(pq: int, stages: int = NUM_STAGES) -> int:
    """Apply all `stages` CORDIC rotations to packed (p,q)."""
    out = pq & MASK32
    for s in range(stages):
        out = cordic_so4_rotate_p_q(out, s)
    return out


def rotate_pq(p: int, q: int, stages: int = NUM_STAGES) -> PQ:
    """Rotate (p, q) through `stages` CORDIC stages; return PQ."""
    packed = ((p & 0xFFFF) << 16) | (q & 0xFFFF)
    return PQ.unpack(cordic_rotate_full(packed, stages))


__all__ = [
    "CORDIC_ATAN_TABLE",
    "NUM_STAGES",
    "MASK16",
    "MASK32",
    "PQ",
    "cordic_so4_rotate_p_q",
    "cordic_rotate_full",
    "rotate_pq",
]
