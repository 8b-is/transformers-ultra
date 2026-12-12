"""
LitanyWireFrameV2 — 64-byte, align(64) hardware cache-line frame.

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
from __future__ import annotations

import struct
from dataclasses import dataclass


SOL8_MAGIC = 0x534F4C38  # "SOL8"
SOL8_GATE  = 0x62
WIREFRAME_SIZE = 64
WIREFRAME_ALIGN = 64

MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF


@dataclass
class LitanyWireFrameV2:
    """64-byte hardware-aligned cache-line frame."""

    raw_fold: int = 0
    packed_fold: int = 0
    pq_ratio_p: int = 0
    pq_ratio_q: int = 1
    bfp64_pos: int = 0   # lo32 = B^{R+}, hi32 = B^{I+}
    bfp64_neg: int = 0   # lo32 = B^{R-}, hi32 = B^{I-}
    gate_seal: int = SOL8_GATE
    litany_seal: int = 0

    def __post_init__(self):
        self.raw_fold &= MASK64
        self.packed_fold &= MASK64
        self.pq_ratio_p &= MASK64
        self.pq_ratio_q &= MASK64
        self.bfp64_pos &= MASK64
        self.bfp64_neg &= MASK64
        self.gate_seal &= MASK64
        self.litany_seal &= MASK64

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

        Returns True iff gate == 0x62 and (B^{R+} & B^{R-}) |
        (B^{I+} & B^{I-}) == 0.
        """
        return self.gate_seal == SOL8_GATE and self.bitplane_collision() == 0

    # ── Seal ─────────────────────────────────────────────────────────

    def compute_litany_seal(self) -> int:
        """XOR parity seal across the frame (excluding the seal field)."""
        fields = [
            self.raw_fold,
            self.packed_fold,
            self.pq_ratio_p,
            self.pq_ratio_q,
            self.bfp64_pos,
            self.bfp64_neg,
            self.gate_seal,
        ]
        seal = 0
        for f in fields:
            seal ^= f & MASK64
        return seal & MASK64

    def seal(self) -> "LitanyWireFrameV2":
        """Compute and store the litany_seal checksum."""
        self.litany_seal = self.compute_litany_seal()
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
            self.gate_seal,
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
        return cls(*vals)

    def __repr__(self) -> str:
        return (
            f"LitanyWireFrameV2("
            f"gate=0x{self.gate_seal:02X}, "
            f"pos_r=0x{self.bfp64_pos_r:08X}, pos_i=0x{self.bfp64_pos_i:08X}, "
            f"neg_r=0x{self.bfp64_neg_r:08X}, neg_i=0x{self.bfp64_neg_i:08X}, "
            f"p={self.pq_ratio_p}, q={self.pq_ratio_q}, "
            f"seal=0x{self.litany_seal:016X}, valid={self.verify_parity()})"
        )


__all__ = [
    "SOL8_MAGIC",
    "SOL8_GATE",
    "WIREFRAME_SIZE",
    "WIREFRAME_ALIGN",
    "LitanyWireFrameV2",
]
