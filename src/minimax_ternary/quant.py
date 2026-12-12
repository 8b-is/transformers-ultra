"""
SPQT Base-243 ternary quantization + LitanyWireFrameV2 parity rails.

SPQT packing: 5 signed trits t0..t4 in {-1,0,+1} -> 1 byte:
    B = sum (t_k + 1) * 3^k,  3^5 = 243 <= 256
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from .device import DEVICE, DTYPE

POW3 = [1, 3, 9, 27, 81]
MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF


def trits_to_byte(trits: List[int]) -> int:
    """Pack 5 signed trits into a Base-243 byte (0..242)."""
    if len(trits) != 5 or any(t not in (-1, 0, 1) for t in trits):
        raise ValueError("trits must be a list of 5 values in {-1,0,+1}")
    return sum((t + 1) * POW3[k] for k, t in enumerate(trits))


def byte_to_trits(b: int) -> List[int]:
    """Unpack a Base-243 byte into 5 signed trits."""
    if not 0 <= b <= 242:
        raise ValueError("byte must be in 0..242")
    return [((b // POW3[k]) % 3) - 1 for k in range(5)]


def pack_tensor_ternary(w: List[int]) -> bytes:
    """Pack a rank-1 tensor of trits (length multiple of 5) into bytes."""
    n = len(w)
    if n % 5 != 0:
        raise ValueError("tensor length must be a multiple of 5")
    return bytes(trits_to_byte(list(w[i : i + 5])) for i in range(0, n, 5))


def unpack_tensor_ternary(data: bytes) -> List[int]:
    """Unpack bytes into a flat list of trits."""
    return [t for b in data for t in byte_to_trits(b)]


@dataclass(frozen=True)
class LitanyWireFrameV2:
    """64-byte, align(64) cache-line frame.

    Layout (per pq-asm Spec v1.0, byte offsets):
      0x00-0x07  raw_fold     u64   Raw uncompressed input/state hash fold
      0x08-0x0F  packed_fold  u64   Base-243 bit-packed trit stream hash fold
      0x10-0x17  pq_ratio_p   i64   Global frame numerator p
      0x18-0x1F  pq_ratio_q   i64   Global frame denominator q
      0x20-0x27  bfp64_pos    u64   Positive bit-plane mask B^{R+} (lo32) / B^{I+} (hi32)
      0x28-0x2F  bfp64_neg    u64   Negative bit-plane mask B^{R-} (lo32) / B^{I-} (hi32)
      0x30-0x37  gate_seal    u64   Hardware authority gate (0x62) and seal
      0x38-0x3F  litany_seal  u64   64-byte XOR parity seal and checksum
    """

    bfp64_pos: int = 0   # lo32 = B^{R+}, hi32 = B^{I+}
    bfp64_neg: int = 0   # lo32 = B^{R-}, hi32 = B^{I-}
    gate_byte: int = 0x62

    def __post_init__(self):
        self.bfp64_pos &= MASK64
        self.bfp64_neg &= MASK64
        self.gate_byte &= MASK64

    # ── Dual-rail accessors ──────────────────────────────────────────

    @property
    def bfp64_pos_r(self) -> int:
        return self.bfp64_pos & MASK32

    @property
    def bfp64_pos_i(self) -> int:
        return (self.bfp64_pos >> 32) & MASK32

    @property
    def bfp64_neg_r(self) -> int:
        return self.bfp64_neg & MASK32

    @property
    def bfp64_neg_i(self) -> int:
        return (self.bfp64_neg >> 32) & MASK32

    # ── Parity / attestation ─────────────────────────────────────────

    def bitplane_collision(self) -> int:
        """(B^{R+} & B^{R-}) | (B^{I+} & B^{I-}).  Must be 0 for valid frame."""
        return (
            (self.bfp64_pos_r & self.bfp64_neg_r)
            | (self.bfp64_pos_i & self.bfp64_neg_i)
        ) & MASK32

    def verify_parity(self) -> bool:
        """1-Cycle Bit-Plane Mutual-Exclusion Check.

        Returns True iff gate_byte == 0x62 and (B^{R+} & B^{R-}) |
        (B^{I+} & B^{I-}) == 0.
        """
        return self.gate_byte == 0x62 and self.bitplane_collision() == 0

    # ── Seal ─────────────────────────────────────────────────────────

    def compute_litany_seal(self) -> int:
        """XOR parity seal across the frame (excluding the seal field)."""
        fields = (
            self.raw_fold,
            self.packed_fold,
            self.pq_ratio_p,
            self.pq_ratio_q,
            self.bfp64_pos,
            self.bfp64_neg,
            self.gate_byte,
        )
        seal = 0
        for f in fields:
            seal ^= f & MASK64
        return seal & MASK64

    def seal(self) -> "LitanyWireFrameV2":
        """Compute and store the litany_seal checksum."""
        object.__setattr__(self, "litany_seal", self.compute_litany_seal())
        return self

    # ── Serialization ────────────────────────────────────────────────

    def to_bytes(self) -> bytes:
        """Serialize to exactly 64 bytes (little-endian)."""
        return struct.pack(
            "<8Q",
            self.raw_fold,
            self.packed_fold,
            self.pq_ratio_p,
            self.pq_ratio_q,
            self.bfp64_pos,
            self.bfp64_neg,
            self.gate_byte,
            self.litany_seal,
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "LitanyWireFrameV2":
        """Deserialize from exactly 64 bytes."""
        if len(data) != WIREFRAME_SIZE:
            raise ValueError(
                f"LitanyWireFrameV2 requires exactly {WIREFRAME_SIZE} bytes, "
                f"got {len(data)}"
            )
        vals = struct.unpack("<8Q", data)
        return cls(
            bfp64_pos=vals[4],
            bfp64_neg=vals[5],
            gate_byte=vals[6],
        )

    def __repr__(self) -> str:
        return (
            f"LitanyWireFrameV2("
            f"gate_byte=0x{self.gate_byte:02X}, "
            f"pos_r=0x{self.bfp64_pos_r:08X}, pos_i=0x{self.bfp64_pos_i:08X}, "
            f"neg_r=0x{self.bfp64_neg_r:08X}, neg_i=0x{self.bfp64_neg_i:08X}, "
            f"p={self.pq_ratio_p}, q={self.pq_ratio_q}, "
            f"seal=0x{self.litany_seal:016X}, valid={self.verify_parity()})"
        )


def verify_all_trit_combos() -> bool:
    """Exhaustive parity check over all 3^5 = 243 trit combinations."""
    for t0 in (-1, 0, 1):
        for t1 in (-1, 0, 1):
            for t2 in (-1, 0, 1):
                for t3 in (-1, 0, 1):
                    for t4 in (-1, 0, 1):
                        f = LitanyWireFrameV2.from_trits([t0, t1, t2, t3, t4])
                        if not f.verify_parity():
                            return False
    return True


__all__ = [
    "SOL8_MAGIC",
    "SOL8_GATE",
    "WIREFRAME_SIZE",
    "WIREFRAME_ALIGN",
    "LitanyWireFrameV2",
    "trits_to_byte",
    "byte_to_trits",
    "pack_tensor_ternary",
    "unpack_tensor_ternary",
    "verify_all_trit_combos",
]


SOL8_MAGIC = 0x534F4C38  # "SOL8"
SOL8_GATE = 0x62
WIREFRAME_SIZE = 64
WIREFRAME_ALIGN = 64

import struct  # noqa: E402
