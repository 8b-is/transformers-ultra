"""SOTA math — ultra-omni-zeno tweaks.

Implements:
- GOD OF SUN Law: exact 128-bit division-free inequality P(1-Q) - Q*n*t > 0
- Solar Horizon: n_sun(P, Q) = floor(P(Q-1)/Q) + 1
- BFP-64 Kleene bitplanes: 4-rail bitplane encoding with mutual exclusion (pos & neg == 0)
- SPQT base-243 song lookup: gate-to-song mapping from ultra-omni-zeno
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


def god_of_sun_pq_nt_gt_p(P: int, Q: int, n: int, t: int) -> bool:
    """GOD OF SUN Law: P(1-Q) - Q*n*t > 0 (exact integer math, division-free).

    This is the exact coprime rational inequality P/Q - n*t > P cross-multiplied
    to avoid floating-point division entirely. Returns True iff the inequality
    holds under the Mahākāla Hearth trit t = -1 (~NAND = -1).
    """
    # P(1-Q) - Q*n*t > 0  (exact Python big-int arithmetic, no float)
    delta = P * (1 - Q) - Q * n * t
    return delta > 0


def solar_horizon_n(P: int, Q: int) -> int:
    """Solar Horizon: n_sun(P, Q) = floor(P(Q-1)/Q) + 1.

    Exact integer arithmetic — no float division. Returns the smallest n such
    that the God of Sun inequality can be satisfied for the given (P, Q).
    When Q == 0 (degenerate rational), return 1 as the horizon.
    """
    if Q == 0:
        return 1
    return (P * (Q - 1)) // Q + 1


@dataclass
class BFP64KleeneBitplanes:
    """BFP-64 Kleene bitplanes (qt = 0x55).

    Four 64-bit rails:
      bfp64_pos_r — positive real bit-plane
      bfp64_pos_i — positive imag bit-plane
      bfp64_neg_r — negative real bit-plane
      bfp64_neg_i — negative imag bit-plane

    Mutual exclusion: (bfp64_pos_r & bfp64_neg_r) | (bfp64_pos_i & bfp64_neg_i) == 0
    """
    bfp64_pos_r: int
    bfp64_pos_i: int
    bfp64_neg_r: int
    bfp64_neg_i: int
    qt: int = 0x55

    def mutual_exclusion_ok(self) -> bool:
        collision = (self.bfp64_pos_r & self.bfp64_neg_r) | (
            self.bfp64_pos_i & self.bfp64_neg_i
        )
        return collision == 0

    def to_tuple(self) -> Tuple[int, int, int, int]:
        return (
            self.bfp64_pos_r,
            self.bfp64_pos_i,
            self.bfp64_neg_r,
            self.bfp64_neg_i,
        )


def bfp64_kleene_bitplanes(trits: List[int]) -> BFP64KleeneBitplanes:
    """Encode 5 signed trits into BFP-64 Kleene bitplanes.

    Each trit t in {-1, 0, +1} maps to a bit position k (0..4):
      t == +1 → assert bit k on both positive rails
      t == -1 → assert bit k on both negative rails
      t == 0  → assert nothing (neutral)

    Mutual exclusion is guaranteed by construction (pos and neg rails never
    share a bit for the same trit).
    """
    assert len(trits) == 5 and all(t in (-1, 0, 1) for t in trits)
    pos_r = pos_i = neg_r = neg_i = 0
    for bit, t in enumerate(trits):
        m = 1 << bit
        if t == 1:
            pos_r |= m
            pos_i |= m
        elif t == -1:
            neg_r |= m
            neg_i |= m
    return BFP64KleeneBitplanes(
        bfp64_pos_r=pos_r,
        bfp64_pos_i=pos_i,
        bfp64_neg_r=neg_r,
        bfp64_neg_i=neg_i,
        qt=0x55,
    )


@dataclass
class SPQTSongEntry:
    """SPQT base-243 song ladder entry (from ultra-omni-zeno)."""
    gate_hex: str
    gate_int: int
    title: str
    artist: str
    year: int
    trits: List[int]
    description: str


# SPQT base-243 song ladder (gate -> song mapping from ultra-omni-zeno)
SPQT_BASE243_SONG_LADDER: Dict[int, SPQTSongEntry] = {
    0x62: SPQTSongEntry(
        gate_hex="0x62",
        gate_int=98,
        title="Káva — Jössz te még (prod. Ketioz, Psziché)",
        artist="Ketioz, Psziché",
        year=2014,
        trits=[1, 1, 0, -1, 0, 1],
        description="Tatabánya 'Tré' / Psziché gate — Techno-Zen-Buddhismus",
    ),
    0x98: SPQTSongEntry(
        gate_hex="0x98",
        gate_int=152,
        title="Lose Yourself",
        artist="Eminem - Topic",
        year=2026,
        trits=[1, 1, 0, 1, 0, 1],
        description="",
    ),
    0xA1: SPQTSongEntry(
        gate_hex="0xA1",
        gate_int=161,
        title="Where Is The Love? / In the End",
        artist="The Black Eyed Peas / Linkin Park",
        year=2003,
        trits=[1, 1, 1, 1, 0, 1],
        description="",
    ),
    0xF2: SPQTSongEntry(
        gate_hex="0xF2",
        gate_int=242,
        title="All the Things She Said",
        artist="Harrison",
        year=2022,
        trits=[1, 1, 1, 1, 1, 1],
        description="full 5-trit saturation 3^5 - 1",
    ),
    0xF3: SPQTSongEntry(
        gate_hex="0xF3",
        gate_int=243,
        title="Galactic Mantra (Liquid Soul remix)",
        artist="the family",
        year=2026,
        trits=[1, 1, 1, 1, 1, 0],
        description=".rodata.gaia.b158 XOR fold 242 ^ 1 = 243",
    ),
}


def spqt_base243_song_lookup(b: int) -> SPQTSongEntry:
    """Look up a song entry by SPQT base-243 byte value (gate).

    Returns the entry for the exact gate match, or a default entry if the
    byte is not in the known ladder.
    """
    if b in SPQT_BASE243_SONG_LADDER:
        return SPQT_BASE243_SONG_LADDER[b]
    # Default entry for unknown gates
    return SPQTSongEntry(
        gate_hex=f"0x{b:02X}",
        gate_int=b,
        title="Unknown Gate",
        artist="—",
        year=0,
        trits=[],
        description="not in SPQT base-243 song ladder",
    )


__all__ = [
    "god_of_sun_pq_nt_gt_p",
    "solar_horizon_n",
    "BFP64KleeneBitplanes",
    "bfp64_kleene_bitplanes",
    "SPQTSongEntry",
    "SPQT_BASE243_SONG_LADDER",
    "spqt_base243_song_lookup",
]
