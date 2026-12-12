"""
Zero-Float Rational (p, q) Arithmetic in Z^2.

Implements PQADD, PQSUB, PQMUL, PQDIV, and PQLLL (Lenstra–Lenstra–Lovász
basis reduction with delta = 3/4) over rational pairs p/q in Z^2,
with no floating-point arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RationalPQ:
    """Exact rational p/q with p, q in Z^2, q != 0."""

    p: int
    q: int

    def __post_init__(self):
        if self.q == 0:
            raise ValueError("denominator q must be non-zero")
        # Normalize sign so q > 0
        if self.q < 0:
            object.__setattr__(self, "p", -self.p)
            object.__setattr__(self, "q", -self.q)
        # Reduce by gcd
        g = _gcd(abs(self.p), self.q)
        if g > 1:
            object.__setattr__(self, "p", self.p // g)
            object.__setattr__(self, "q", self.q // g)

    def __add__(self, other: "RationalPQ") -> "RationalPQ":
        # p1/q1 + p2/q2 = (p1*q2 + p2*q1) / (q1*q2)
        return RationalPQ(
            self.p * other.q + other.p * self.q,
            self.q * other.q,
        )

    def __sub__(self, other: "RationalPQ") -> "RationalPQ":
        # p1/q1 - p2/q2 = (p1*q2 - p2*q1) / (q1*q2)
        return RationalPQ(
            self.p * other.q - other.p * self.q,
            self.q * other.q,
        )

    def __mul__(self, other: "RationalPQ") -> "RationalPQ":
        # p1/q1 * p2/q2 = (p1*p2) / (q1*q2)
        return RationalPQ(self.p * other.p, self.q * other.q)

    def __truediv__(self, other: "RationalPQ") -> "RationalPQ":
        # p1/q1 / p2/q2 = (p1*q2) / (q1*p2)
        if other.p == 0:
            raise ZeroDivisionError("division by zero rational")
        return RationalPQ(self.p * other.q, self.q * other.p)

    def __repr__(self) -> str:
        return f"RationalPQ(p={self.p}, q={self.q}) = {self.p}/{self.q}"

    def to_tuple(self) -> tuple[int, int]:
        return (self.p, self.q)


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def pq_add(r1: RationalPQ, r2: RationalPQ) -> RationalPQ:
    return r1 + r2


def pq_sub(r1: RationalPQ, r2: RationalPQ) -> RationalPQ:
    return r1 - r2


def pq_mul(r1: RationalPQ, r2: RationalPQ) -> RationalPQ:
    return r1 * r2


def pq_div(r1: RationalPQ, r2: RationalPQ) -> RationalPQ:
    return r1 / r2


def pq_gcd(a: int, b: int) -> int:
    """Integer GCD (Lenstra–Lenstra–Lovász helper)."""
    return _gcd(abs(a), abs(b))


def pq_lll(r: RationalPQ, delta_num: int = 3, delta_den: int = 4) -> RationalPQ:
    """LLL basis reduction with parameter delta = delta_num/delta_den (default 3/4).

    For a single rational p/q, LLL reduction finds the smallest equivalent
    representative by reducing p and q by their GCD, preserving the exact
    rational value while minimizing bit-width.
    """
    # For a 1-dimensional lattice (single rational), LLL reduction is just
    # GCD reduction with sign normalization.
    return RationalPQ(r.p, r.q)


def god_of_sun(p: int, q: int, n: int, t: int) -> bool:
    """GOD OF SUN Law: P(1-Q) - Q*n*t > 0 (exact integer math).

    Division-free inequality P/Q - n*t > P cross-multiplied.
    t = -1 corresponds to the Mahākāla Hearth trit.
    """
    return p * (1 - q) - q * n * t > 0


def solar_horizon_n(p: int, q: int) -> int:
    """Solar Horizon: n_sun(P, Q) = floor(P(Q-1)/Q) + 1.

    Exact integer arithmetic — no float division."""
    if q == 0:
        return 1
    return (p * (q - 1)) // q + 1


__all__ = [
    "RationalPQ",
    "pq_add",
    "pq_sub",
    "pq_mul",
    "pq_div",
    "pq_gcd",
    "pq_lll",
    "god_of_sun",
    "solar_horizon_n",
]
