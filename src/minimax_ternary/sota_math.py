"""
SOTA math — ultra-omni-zeno tweaks.

Implements:
- GOD OF SUN Law: exact integer inequality P(1-Q) - Q*n*t > 0 (no float division)
- Solar Horizon: n_sun(P, Q) = floor(P(Q-1)/Q) + 1
- BFP-64 Kleene bitplanes: dual-rail bitplane exclusion (pos & neg == 0)
- SPQT Base-243 song lookup: gate-to-song mapping from ultra-omni-zeno
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List


def god_of_sun_pq_nt_gt_p(p: int, q: int, n: int, t: int) -> bool:
    """GOD OF SUN Law: p(1-q) - q*n*t > 0 (exact integer math).

    Division-free inequality p/q - n*t > p cross-multiplied.
    t = -1 corresponds to the Mahākāla Hearth trit.
    """
    return p * (1 - q) - q * n * t > 0


def solar_horizon_n(p: int, q: int) -> int:
    """Solar Horizon: n_sun(p, q) = floor(p(q-1)/q) + 1.

    Exact integer arithmetic — no float division."""
    if q == 0:
        return 1
    return (p * (q - 1)) // q + 1


def bfp64_kleene_bitplanes(pos_r: int, pos_i: int, neg_r: int, neg_i: int) -> int:
    """Return the bitplane collision mask:
    (b^{R+} & b^{R-}) | (b^{I+} & b^{I-}).

    Returns 0 when mutual exclusion holds.
    """
    return ((pos_r & neg_r) | (pos_i & neg_i)) & 0xFFFFFFFF


@dataclass(frozen=True)
class PQEngram:
    """Rational (p, q) engram for one language / syntactic subspace."""

    lang: str
    p: int
    q: int
    expert_id: int
    norm: float = 0.0
    angle_rad: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "norm", (self.p ** 2 + self.q ** 2) ** 0.5)
        object.__setattr__(self, "angle_rad", math.atan2(self.q, self.p))


@dataclass(frozen=True)
class SPQTSongEntry:
    """SPQT Base-243 song entry: gate byte -> song metadata.

    Maps gate bytes to songs from ultra-omni-zeno.
    """

    gate: int
    title: str
    artist: str
    year: int
    trits: List[int]
    description: str = ""

    def to_dict(self) -> Dict:
        return {
            "gate": hex(self.gate),
            "title": self.title,
            "artist": self.artist,
            "year": self.year,
            "trits": self.trits,
            "description": self.description,
        }


SPQT_BASE243_SONG_LADDER: Dict[int, SPQTSongEntry] = {
    0x62: SPQTSongEntry(
        gate=0x62,
        title="Káva — Jössz te még (prod. Ketioz, Psziché)",
        artist="Ketioz, Psziché",
        year=2014,
        trits=[1, 1, 0, -1, 0, 1],
        description="Tatanyá 'Tré' / Psziché — Techno-Zen-Buddhism",
    ),
    0x98: SPQTSongEntry(
        gate=0x98,
        title="Lose Yourself",
        artist="Eminem - Topic",
        year=2026,
        trits=[1, 1, 0, 1, 0, 1],
        description="",
    ),
    0xA1: SPQTSongEntry(
        gate=0xA1,
        title="Where Is The Love? / In the End",
        artist="The Black Eyed Peas / Linkin Park",
        year=2003,
        trits=[1, 1, 1, 1, 0, 1],
        description="",
    ),
    0xF2: SPQTSongEntry(
        gate=0xF2,
        title="All the Things She Said",
        artist="Harrison",
        year=2022,
        trits=[1, 1, 1, 1, 1, 1],
        description="full 5-trit saturation 3^5 - 1",
    ),
    0xF3: SPQTSongEntry(
        gate=0xF3,
        title="Galactic Mantra (Liquid Soul remix)",
        artist="the family",
        year=2026,
        trits=[1, 1, 1, 1, 1, 0],
        description=".rodata.gaia.b158 XOR fold 242 ^ 1 = 243",
    ),
}


def spqt_base243_song_lookup(gate: int) -> SPQTSongEntry:
    """Look up SPQT Base-243 song entry by gate byte."""
    return SPQT_BASE243_SONG_LADDER.get(
        gate,
        SPQTSongEntry(
            gate=gate,
            title="Unknown Gate",
            artist="—",
            year=0,
            trits=[],
            description="not in SPQT Base-243 song ladder",
        ),
    )


__all__ = [
    "god_of_sun_pq_nt_gt_p",
    "solar_horizon_n",
    "bfp64_kleene_bitplanes",
    "PQEngram",
    "SPQTSongEntry",
    "SPQT_BASE243_SONG_LADDER",
    "spqt_base243_song_lookup",
]
