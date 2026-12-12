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


__all__ = [
    "trits_to_byte",
    "byte_to_trits",
    "pack_tensor_ternary",
    "unpack_tensor_ternary",
    "LitanyWireFrameV2",
    "verify_all_trit_combos",
]
