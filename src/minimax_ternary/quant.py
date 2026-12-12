"""SPQT Base-243 ternary quantization + LitanyWireFrameV2 parity rails.

SPQT packing: 5 signed trits t0..t4 in {-1,0,+1} -> 1 byte:
    B = sum (t_k + 1) * 3^k,  3^5 = 243 <= 256
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List

import torch

from .device import DEVICE, DTYPE

POW3 = [1, 3, 9, 27, 81]


def trits_to_byte(trits: List[int]) -> int:
    assert all(t in (-1, 0, 1) for t in trits) and len(trits) == 5
    b = 0
    for k, t in enumerate(trits):
        b += (t + 1) * (3 ** k)
    assert 0 <= b <= 242
    return b


def byte_to_trits(b: int) -> List[int]:
    assert 0 <= b <= 242
    return [((b // (3 ** k)) % 3) - 1 for k in range(5)]


def pack_tensor_ternary(w: torch.Tensor) -> torch.ByteTensor:
    """Pack weight tensor (..., 5) trits -> (...,) uint8 Base-243."""
    assert w.shape[-1] == 5
    digits = w.long() + 1
    pow3 = torch.tensor(POW3, device=w.device, dtype=torch.long)
    return ((digits * pow3).sum(dim=-1)).to(torch.uint8)


def unpack_tensor_ternary(b: torch.ByteTensor) -> torch.Tensor:
    b = b.long()
    trits = torch.stack(
        [((b // (3 ** k)) % 3) - 1 for k in range(5)], dim=-1
    )
    return trits.to(torch.int8)


@dataclass
class LitanyWireFrameV2:
    """64-byte, align(64) cache-line rail structure (mirrors Rust crate).

    Bytes 0-7  : bfp64_pos_r (positive real bit-plane)
    Bytes 8-15 : bfp64_pos_i (positive imag bit-plane)
    Bytes 16-23: bfp64_neg_r (negative real bit-plane)
    Bytes 24-31: bfp64_neg_i (negative imag bit-plane)
    Bytes 32-39: spqt_lut_idx (Base-243 lookup index)
    Bytes 40-47: gate (must be 0x62)
    Bytes 48-55: parity_tag (must equal collision mask)
    Bytes 56-63: reserved
    """
    bfp64_pos_r: int = 0
    bfp64_pos_i: int = 0
    bfp64_neg_r: int = 0
    bfp64_neg_i: int = 0
    spqt_lut_idx: int = 0
    gate: int = 0x62
    parity_tag: int = 0
    reserved: int = 0

    @classmethod
    def from_trits(cls, trits: List[int]) -> "LitanyWireFrameV2":
        b = trits_to_byte(trits)
        pos_r = pos_i = neg_r = neg_i = 0
        for bit, t in enumerate(trits):
            m = 1 << bit
            if t == 1:
                pos_r |= m
                pos_i |= m
            elif t == -1:
                neg_r |= m
                neg_i |= m
        parity = (pos_r & neg_r) | (pos_i & neg_i)
        return cls(pos_r, pos_i, neg_r, neg_i, b, 0x62, parity)

    def verify_parity_rail(self) -> bool:
        """(B^{R+} & B^{R-}) | (B^{I+} & B^{I-}) == 0  &&  gate == 0x62"""
        collision = (
            (self.bfp64_pos_r & self.bfp64_neg_r)
            | (self.bfp64_pos_i & self.bfp64_neg_i)
        )
        return (
            self.gate == 0x62
            and collision == 0
            and self.parity_tag == collision
        )

    def is_valid(self) -> bool:
        return self.verify_parity_rail()

    def to_bytes(self) -> bytes:
        return struct.pack(
            "<8Q",
            self.bfp64_pos_r,
            self.bfp64_pos_i,
            self.bfp64_neg_r,
            self.bfp64_neg_i,
            self.spqt_lut_idx,
            self.gate,
            self.parity_tag,
            self.reserved,
        )

    @staticmethod
    def size() -> int:
        return 64


def verify_all_trit_combos() -> bool:
    """Exhaustive parity check over all 3^5 = 243 trit combinations."""
    for t0 in (-1, 0, 1):
        for t1 in (-1, 0, 1):
            for t2 in (-1, 0, 1):
                for t3 in (-1, 0, 1):
                    for t4 in (-1, 0, 1):
                        f = LitanyWireFrameV2.from_trits(
                            [t0, t1, t2, t3, t4]
                        )
                        if not f.verify_parity_rail():
                            return False
    return True


@dataclass
class LitanyWireFrameV3:
    """128-byte, align(128) cache-line rail structure (v3 upgrade).

    Doubles bit-plane resolution for ARM Neon / Apple Silicon AMX coprocessors,
    allowing 128-bit SIMD registers to verify parity across 512 packed trits
    in a single instruction cycle.

    Layout (128 bytes, 16 x u64):
      Bytes  0-7  : bfp64_pos_r (positive real bit-plane)
      Bytes  8-15 : bfp64_pos_i (positive imag bit-plane)
      Bytes 16-23 : bfp64_neg_r (negative real bit-plane)
      Bytes 24-31 : bfp64_neg_i (negative imag bit-plane)
      Bytes 32-39 : spqt_lut_idx (Base-243 lookup index)
      Bytes 40-47 : gate (must be 0x62)
      Bytes 48-55 : parity_tag (must equal collision mask)
      Bytes 56-63 : reserved_v2 (compat with V2)
      Bytes 64-71 : bfp128_pos_r (extended positive real rail)
      Bytes 72-79 : bfp128_pos_i (extended positive imag rail)
      Bytes 80-87 : bfp128_neg_r (extended negative real rail)
      Bytes 88-95 : bfp128_neg_i (extended negative imag rail)
      Bytes 96-103: cordic_p (SO(4) CORDIC p-coordinate, int64)
      Bytes 104-111: cordic_q (SO(4) CORDIC q-coordinate, int64)
      Bytes 112-119: reserved_v3
      Bytes 120-127: checksum (u64, XOR of all preceding 15 u64s)
    """

    bfp64_pos_r: int = 0
    bfp64_pos_i: int = 0
    bfp64_neg_r: int = 0
    bfp64_neg_i: int = 0
    spqt_lut_idx: int = 0
    gate: int = 0x62
    parity_tag: int = 0
    reserved_v2: int = 0
    bfp128_pos_r: int = 0
    bfp128_pos_i: int = 0
    bfp128_neg_r: int = 0
    bfp128_neg_i: int = 0
    cordic_p: int = 0
    cordic_q: int = 0
    reserved_v3: int = 0
    checksum: int = 0

    @classmethod
    def from_trits(cls, trits: List[int]) -> "LitanyWireFrameV3":
        """Build a V3 frame from 5 signed trits with full 128-byte layout."""
        b = trits_to_byte(trits)
        pos_r = pos_i = neg_r = neg_i = 0
        for bit, t in enumerate(trits):
            m = 1 << bit
            if t == 1:
                pos_r |= m
                pos_i |= m
            elif t == -1:
                neg_r |= m
                neg_i |= m
        collision = (pos_r & neg_r) | (pos_i & neg_i)

        # Extended 128-bit rails: mirror across upper 64 bits for AMX
        pos_r_ext = pos_r | (pos_r << 32)
        pos_i_ext = pos_i | (pos_i << 32)
        neg_r_ext = neg_r | (neg_r << 32)
        neg_i_ext = neg_i | (neg_i << 32)

        # CORDIC p,q from trits (pack first two trits as rational pair)
        cordic_p = trits[0] if len(trits) > 0 else 0
        cordic_q = trits[1] if len(trits) > 1 else 0

        # Compute checksum: XOR of all u64 fields except checksum itself
        fields = [
            pos_r, pos_i, neg_r, neg_i, b, 0x62, collision, 0,
            pos_r_ext, pos_i_ext, neg_r_ext, neg_i_ext,
            cordic_p & 0xFFFFFFFF, cordic_q & 0xFFFFFFFF, 0,
        ]
        chk = 0
        for f in fields:
            chk ^= f & 0xFFFFFFFFFFFFFFFF

        return cls(
            bfp64_pos_r=pos_r,
            bfp64_pos_i=pos_i,
            bfp64_neg_r=neg_r,
            bfp64_neg_i=neg_i,
            spqt_lut_idx=b,
            gate=0x62,
            parity_tag=collision,
            reserved_v2=0,
            bfp128_pos_r=pos_r_ext,
            bfp128_pos_i=pos_i_ext,
            bfp128_neg_r=neg_r_ext,
            bfp128_neg_i=neg_i_ext,
            cordic_p=cordic_p,
            cordic_q=cordic_q,
            reserved_v3=0,
            checksum=chk,
        )

    def verify_parity_rail(self) -> bool:
        """V3 parity: gate==0x62, (pos&neg)==0 on both 64-bit and 128-bit rails,
        and checksum validates."""
        collision_64 = (
            (self.bfp64_pos_r & self.bfp64_neg_r)
            | (self.bfp64_pos_i & self.bfp64_neg_i)
        )
        collision_128 = (
            (self.bfp128_pos_r & self.bfp128_neg_r)
            | (self.bfp128_pos_i & self.bfp128_neg_i)
        )

        # Recompute checksum
        fields = [
            self.bfp64_pos_r, self.bfp64_pos_i, self.bfp64_neg_r,
            self.bfp64_neg_i, self.spqt_lut_idx, self.gate,
            self.parity_tag, self.reserved_v2,
            self.bfp128_pos_r, self.bfp128_pos_i, self.bfp128_neg_r,
            self.bfp128_neg_i, self.cordic_p & 0xFFFFFFFF,
            self.cordic_q & 0xFFFFFFFF, self.reserved_v3,
        ]
        chk = 0
        for f in fields:
            chk ^= f & 0xFFFFFFFFFFFFFFFF

        return (
            self.gate == 0x62
            and collision_64 == 0
            and collision_128 == 0
            and self.parity_tag == collision_64
            and self.checksum == chk
        )

    def is_valid(self) -> bool:
        return self.verify_parity_rail()

    def to_bytes(self) -> bytes:
        return struct.pack(
            "<16Q",
            self.bfp64_pos_r,
            self.bfp64_pos_i,
            self.bfp64_neg_r,
            self.bfp64_neg_i,
            self.spqt_lut_idx,
            self.gate,
            self.parity_tag,
            self.reserved_v2,
            self.bfp128_pos_r,
            self.bfp128_pos_i,
            self.bfp128_neg_r,
            self.bfp128_neg_i,
            self.cordic_p & 0xFFFFFFFFFFFFFFFF,
            self.cordic_q & 0xFFFFFFFFFFFFFFFF,
            self.reserved_v3,
            self.checksum,
        )

    @staticmethod
    def size() -> int:
        return 128


@dataclass
class LitanyWireFrameV3Stats:
    """Verification statistics for LitanyWireFrameV3."""
    total_frames: int = 0
    valid_frames: int = 0
    parity_failures: int = 0
    checksum_failures: int = 0
    gate_failures: int = 0


def verify_all_trit_combos_v3() -> bool:
    """Exhaustive V3 parity check over all 3^5 = 243 trit combinations."""
    stats = LitanyWireFrameV3Stats()
    for t0 in (-1, 0, 1):
        for t1 in (-1, 0, 1):
            for t2 in (-1, 0, 1):
                for t3 in (-1, 0, 1):
                    for t4 in (-1, 0, 1):
                        stats.total_frames += 1
                        f = LitanyWireFrameV3.from_trits(
                            [t0, t1, t2, t3, t4]
                        )
                        if f.verify_parity_rail():
                            stats.valid_frames += 1
                        else:
                            if not (
                                (f.bfp64_pos_r & f.bfp64_neg_r)
                                | (f.bfp64_pos_i & f.bfp64_neg_i)
                                == 0
                            ):
                                stats.parity_failures += 1
                            if f.gate != 0x62:
                                stats.gate_failures += 1
                            # checksum recompute
                            fields = [
                                f.bfp64_pos_r, f.bfp64_pos_i,
                                f.bfp64_neg_r, f.bfp64_neg_i,
                                f.spqt_lut_idx, f.gate,
                                f.parity_tag, f.reserved_v2,
                                f.bfp128_pos_r, f.bfp128_pos_i,
                                f.bfp128_neg_r, f.bfp128_neg_i,
                                f.cordic_p & 0xFFFFFFFF,
                                f.cordic_q & 0xFFFFFFFF,
                                f.reserved_v3,
                            ]
                            chk = 0
                            for fld in fields:
                                chk ^= fld & 0xFFFFFFFFFFFFFFFF
                            if f.checksum != chk:
                                stats.checksum_failures += 1
    return stats.valid_frames == stats.total_frames


__all__ = [
    "trits_to_byte",
    "byte_to_trits",
    "pack_tensor_ternary",
    "unpack_tensor_ternary",
    "LitanyWireFrameV2",
    "verify_all_trit_combos",
    "LitanyWireFrameV3",
    "LitanyWireFrameV3Stats",
    "verify_all_trit_combos_v3",
]
