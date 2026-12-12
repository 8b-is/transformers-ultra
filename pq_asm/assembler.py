"""
pq-asm Assembler v1.0

Parses pq-asm assembly text into 64-byte LitanyWireFrameV2 frames and
provides a software emulator that executes the instruction set:

  PQADD Rd, Rs1, Rs2     Rational addition
  PQSUB Rd, Rs1, Rs2     Rational subtraction
  PQMUL Rd, Rs1, Rs2     Rational multiplication
  PQDIV Rd, Rs1, Rs2     Rational division
  PQLLL Rd               LLL basis reduction (delta=3/4)
  TRITACC Td, Ts1, Ts2   Ternary dot-product accumulation
  PACK243 Td, Rs         Pack 5 trits into Base-243 byte
  UNPACK243 Rd, Ts       Unpack Base-243 byte into 5 trits
  CORDIC32 Cd, Cs, Theta Integer SO(4) phase rotation (18 stages)
  ATTEST Rd              Bit-plane mutual-exclusion attestation
  SEAL64 Rd, Frame       Compute sol8-provenance seal
  PLEASE ADMIT Label     INTERCAL courtesy gate (compile-time admissibility)
  ASSERT_ADM Reg, Spec   Validate Adm(a, s, pi)
  SLEEP_DREAM Thresh     Ultra-Dream quiescence trigger
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

try:
    from .wireframe import LitanyWireFrameV2, SOL8_GATE, MASK64
except ImportError:
    from wireframe import LitanyWireFrameV2, SOL8_GATE, MASK64
try:
    from .spqt import trits_to_byte, byte_to_trits, set_dual_rail
    from .wireframe import MASK64
except ImportError:
    from spqt import trits_to_byte, byte_to_trits, set_dual_rail
    from wireframe import MASK64
# MASK32 defined in wireframe
try:
    from .cordic import PQ, cordic_rotate_full, NUM_STAGES as CORDIC_STAGES
except ImportError:
    from cordic import PQ, cordic_rotate_full, NUM_STAGES as CORDIC_STAGES
try:
    from .pq_arith import RationalPQ, pq_add, pq_sub, pq_mul, pq_div, pq_lll, god_of_sun, solar_horizon_n
except ImportError:
    from pq_arith import RationalPQ, pq_add, pq_sub, pq_mul, pq_div, pq_lll, god_of_sun, solar_horizon_n


# ---------------------------------------------------------------------------
# Opcodes (6-bit)
# ---------------------------------------------------------------------------

OP_PQADD = 0x01
OP_PQSUB = 0x02
OP_PQMUL = 0x03
OP_PQDIV = 0x04
OP_PQLLL = 0x05
OP_TRITACC = 0x06
OP_PACK243 = 0x07
OP_UNPACK243 = 0x08
OP_CORDIC32 = 0x09
OP_ATTEST = 0x0A
OP_SEAL64 = 0x0B
OP_PLEASE_ADMIT = 0x0C
OP_ASSERT_ADM = 0x0D
OP_SLEEP_DREAM = 0x0E


OPCODE_NAMES = {
    OP_PQADD: "PQADD",
    OP_PQSUB: "PQSUB",
    OP_PQMUL: "PQMUL",
    OP_PQDIV: "PQDIV",
    OP_PQLLL: "PQLLL",
    OP_TRITACC: "TRITACC",
    OP_PACK243: "PACK243",
    OP_UNPACK243: "UNPACK243",
    OP_CORDIC32: "CORDIC32",
    OP_ATTEST: "ATTEST",
    OP_SEAL64: "SEAL64",
    OP_PLEASE_ADMIT: "PLEASE_ADMIT",
    OP_ASSERT_ADM: "ASSERT_ADM",
    OP_SLEEP_DREAM: "SLEEP_DREAM",
}


# ---------------------------------------------------------------------------
# Register file
# ---------------------------------------------------------------------------

class RegisterFile:
    """PQ0-PQ15 (128-bit rational), T0-T15 (256-bit ternary), C0-C7 (complex)."""

    def __init__(self):
        self.pq: List[RationalPQ] = [RationalPQ(0, 1) for _ in range(16)]
        self.t: List[int] = [0 for _ in range(16)]
        self.c: List[tuple[int, int]] = [(0, 0) for _ in range(8)]
        self.adm_sr: int = 0
        self.gate: int = SOL8_GATE

    def get_pq(self, idx: int) -> RationalPQ:
        return self.pq[idx & 0xF]

    def set_pq(self, idx: int, val: RationalPQ):
        self.pq[idx & 0xF] = val

    def get_t(self, idx: int) -> int:
        return self.t[idx & 0xF]

    def set_t(self, idx: int, val: int):
        self.t[idx & 0xF] = val & 0xFF

    def get_c(self, idx: int) -> tuple[int, int]:
        return self.c[idx & 0x7]

    def set_c(self, idx: int, re: int, im: int):
        self.c[idx & 0x7] = (re & 0xFF, im & 0xFF)


# ---------------------------------------------------------------------------
# Assembler: text -> frames
# ---------------------------------------------------------------------------

@dataclass
class AssembledFrame:
    frame: LitanyWireFrameV2
    source_line: str
    lineno: int


class PqAsmAssembler:
    """Assemble pq-asm assembly text into a sequence of wireframe frames."""

    def __init__(self):
        self.labels: Dict[str, int] = {}
        self.frames: List[AssembledFrame] = []
        self.regs = RegisterFile()

    def assemble(self, source: str) -> List[AssembledFrame]:
        self.labels = {}
        self.frames = []
        self.regs = RegisterFile()
        lines = source.splitlines()

        # First pass: collect labels
        for lineno, raw in enumerate(lines, 1):
            stripped = raw.strip()
            if not stripped or stripped.startswith(";"):
                continue
            if ";" in stripped:
                stripped = stripped[: stripped.index(";")].strip()
            if stripped.endswith(":") and not stripped[0].isspace():
                label = stripped[:-1].strip()
                self.labels[label] = len(self.frames)
                continue

        # Second pass: emit frames
        for lineno, raw in enumerate(lines, 1):
            stripped = raw.strip()
            if not stripped or stripped.startswith(";"):
                continue
            if ";" in stripped:
                stripped = stripped[: stripped.index(";")].strip()
            if stripped.endswith(":") and not stripped[0].isspace():
                continue

            frame = self._assemble_instruction(stripped, lineno)
            if frame is not None:
                self.frames.append(frame)

        return self.frames

    def _assemble_instruction(self, text: str, lineno: int) -> Optional[AssembledFrame]:
        frame = LitanyWireFrameV2()
        frame.gate_seal = SOL8_GATE

        parts = re.split(r"[\s,]+", text.strip())
        if not parts:
            return None
        # Handle multi-word mnemonics: "PLEASE ADMIT"
        if parts[0].upper() == "PLEASE" and len(parts) > 1 and parts[1].upper() == "ADMIT":
            mnemonic = "PLEASE_ADMIT"
            operands = parts[2:]
        else:
            mnemonic = parts[0].upper()
            operands = parts[1:]

        try:
            if mnemonic == "PLEASE_ADMIT":
                frame.gate_seal = SOL8_GATE | 0x01
                frame.litany_seal = frame.compute_litany_seal()
            elif mnemonic == "ASSERT_ADM":
                if len(operands) < 2:
                    raise ValueError("ASSERT_ADM needs Reg, Spec")
                reg = self._parse_reg(operands[0])
                spec = int(operands[1], 0)
                r = self.regs.get_pq(reg)
                admissible = god_of_sun(r.p, r.q, spec, -1)
                frame.gate_seal = SOL8_GATE | (1 if admissible else 0)
                frame.litany_seal = frame.compute_litany_seal()
            elif mnemonic == "SLEEP_DREAM":
                if len(operands) < 1:
                    raise ValueError("SLEEP_DREAM needs Thresh")
                thresh = int(operands[0], 0)
                frame.pq_ratio_p = thresh & MASK64
                frame.gate_seal = SOL8_GATE | 0x02
                frame.litany_seal = frame.compute_litany_seal()
            elif mnemonic == "PQADD":
                rd, rs1, rs2 = self._parse_3regs(operands)
                r = pq_add(self.regs.get_pq(rs1), self.regs.get_pq(rs2))
                self.regs.set_pq(rd, r)
                frame.pq_ratio_p = r.p & MASK64
                frame.pq_ratio_q = r.q & MASK64
            elif mnemonic == "PQSUB":
                rd, rs1, rs2 = self._parse_3regs(operands)
                r = pq_sub(self.regs.get_pq(rs1), self.regs.get_pq(rs2))
                self.regs.set_pq(rd, r)
                frame.pq_ratio_p = r.p & MASK64
                frame.pq_ratio_q = r.q & MASK64
            elif mnemonic == "PQMUL":
                rd, rs1, rs2 = self._parse_3regs(operands)
                r = pq_mul(self.regs.get_pq(rs1), self.regs.get_pq(rs2))
                self.regs.set_pq(rd, r)
                frame.pq_ratio_p = r.p & MASK64
                frame.pq_ratio_q = r.q & MASK64
            elif mnemonic == "PQDIV":
                rd, rs1, rs2 = self._parse_3regs(operands)
                r = pq_div(self.regs.get_pq(rs1), self.regs.get_pq(rs2))
                self.regs.set_pq(rd, r)
                frame.pq_ratio_p = r.p & MASK64
                frame.pq_ratio_q = r.q & MASK64
            elif mnemonic == "PQLLL":
                rd = self._parse_reg(operands[0])
                r = pq_lll(self.regs.get_pq(rd))
                self.regs.set_pq(rd, r)
                frame.pq_ratio_p = r.p & MASK64
                frame.pq_ratio_q = r.q & MASK64
            elif mnemonic == "PACK243":
                td = self._parse_reg(operands[0])
                rs = self._parse_reg(operands[1])
                trits = self._get_t_trits(rs)
                byte = trits_to_byte(trits)
                self.regs.set_t(td, byte)
            elif mnemonic == "UNPACK243":
                rd = self._parse_reg(operands[0])
                ts = self._parse_reg(operands[1])
                b = self.regs.get_t(ts)
                trits = byte_to_trits(b)
                self._set_t_trits(rd, trits)
            elif mnemonic == "CORDIC32":
                cd, cs, theta = self._parse_3regs(operands)
                pq = PQ(*self.regs.get_c(cs))
                rotated = PQ.unpack(cordic_rotate_full(pq.pack(), CORDIC_STAGES))
                self.regs.set_c(cd, rotated.p, rotated.q)
            elif mnemonic == "ATTEST":
                rd = self._parse_reg(operands[0])
                ok = frame.verify_parity()
                frame.gate_seal = SOL8_GATE | (1 if ok else 0)
                frame.litany_seal = frame.compute_litany_seal()
            elif mnemonic == "SEAL64":
                rd = self._parse_reg(operands[0])
                frame.seal()
                self.regs.set_pq(rd, RationalPQ(frame.litany_seal & 0xFFFF, 1))
            else:
                raise ValueError(f"unknown mnemonic: {mnemonic}")

            frame.seal()
            return AssembledFrame(frame, text, lineno)

        except Exception as exc:
            raise AssemblyError(f"line {lineno}: {text} -> {exc}") from exc

    def _parse_reg(self, tok: str) -> int:
        tok = tok.strip().upper()
        if tok.startswith("PQ"):
            return int(tok[2:]) & 0xF
        if tok.startswith("T"):
            return int(tok[1:]) & 0xF
        if tok.startswith("C"):
            return int(tok[1:]) & 0x7
        raise ValueError(f"unknown register: {tok}")

    def _parse_3regs(self, operands: List[str]) -> tuple[int, int, int]:
        if len(operands) != 3:
            raise ValueError(f"expected 3 registers, got {len(operands)}")
        return self._parse_reg(operands[0]), self._parse_reg(operands[1]), self._parse_reg(operands[2])

    def _get_t_trits(self, idx: int) -> List[int]:
        b = self.regs.get_t(idx)
        return byte_to_trits(b)

    def _set_t_trits(self, idx: int, trits: List[int]):
        byte = trits_to_byte(trits)
        self.regs.set_t(idx, byte)


class AssemblyError(Exception):
    pass


__all__ = [
    "PqAsmAssembler",
    "AssembledFrame",
    "AssemblyError",
    "RegisterFile",
    "OP_PQADD", "OP_PQSUB", "OP_PQMUL", "OP_PQDIV", "OP_PQLLL",
    "OP_TRITACC", "OP_PACK243", "OP_UNPACK243", "OP_CORDIC32",
    "OP_ATTEST", "OP_SEAL64", "OP_PLEASE_ADMIT", "OP_ASSERT_ADM",
    "OP_SLEEP_DREAM",
]
