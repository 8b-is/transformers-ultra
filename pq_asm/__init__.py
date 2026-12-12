"""
pq-asm v1.0 — Unified Zero-Float Assembly for Core Ultra 9 285K, RTX 4090, and FPGAs.

Zero-float rational arithmetic (p/q in Z^2), complex ternary lattice
contractions on T_C, 64-byte cache-line aligned wire frames, and
INTERCAL-inspired compile-time admissibility constraints.
"""

__version__ = "1.0.0"

try:
    # When imported as a package (import pq_asm)
    from .wireframe import (
        LitanyWireFrameV2, SOL8_MAGIC, SOL8_GATE,
        WIREFRAME_SIZE, WIREFRAME_ALIGN,
    )
    from .spqt import (
        trits_to_byte, byte_to_trits, pack_tensor_ternary,
        unpack_tensor_ternary, set_dual_rail, rail_collision,
        verify_rail, MASK32,
    )
    from .cordic import (
        PQ, CORDIC_ATAN_TABLE, NUM_STAGES, MASK16, MASK32,
        cordic_so4_rotate_p_q, cordic_rotate_full, rotate_pq,
    )
    from .pq_arith import (
        RationalPQ, pq_add, pq_sub, pq_mul, pq_div,
        pq_gcd, pq_lll, god_of_sun, solar_horizon_n,
    )
    from .assembler import (
        PqAsmAssembler, AssembledFrame, AssemblyError, RegisterFile,
        OP_PQADD, OP_PQSUB, OP_PQMUL, OP_PQDIV, OP_PQLLL,
        OP_TRITACC, OP_PACK243, OP_UNPACK243, OP_CORDIC32,
        OP_ATTEST, OP_SEAL64, OP_PLEASE_ADMIT, OP_ASSERT_ADM,
        OP_SLEEP_DREAM,
    )
except ImportError:
    # When run as standalone directory
    from wireframe import (
        LitanyWireFrameV2, SOL8_MAGIC, SOL8_GATE,
        WIREFRAME_SIZE, WIREFRAME_ALIGN,
    )
    from spqt import (
        trits_to_byte, byte_to_trits, pack_tensor_ternary,
        unpack_tensor_ternary, set_dual_rail, rail_collision,
        verify_rail, MASK32,
    )
    from cordic import (
        PQ, CORDIC_ATAN_TABLE, NUM_STAGES, MASK16, MASK32,
        cordic_so4_rotate_p_q, cordic_rotate_full, rotate_pq,
    )
    from pq_arith import (
        RationalPQ, pq_add, pq_sub, pq_mul, pq_div,
        pq_gcd, pq_lll, god_of_sun, solar_horizon_n,
    )
    from assembler import (
        PqAsmAssembler, AssembledFrame, AssemblyError, RegisterFile,
        OP_PQADD, OP_PQSUB, OP_PQMUL, OP_PQDIV, OP_PQLLL,
        OP_TRITACC, OP_PACK243, OP_UNPACK243, OP_CORDIC32,
        OP_ATTEST, OP_SEAL64, OP_PLEASE_ADMIT, OP_ASSERT_ADM,
        OP_SLEEP_DREAM,
    )

__all__ = [
    # wireframe
    "LitanyWireFrameV2", "SOL8_MAGIC", "SOL8_GATE",
    "WIREFRAME_SIZE", "WIREFRAME_ALIGN",
    # spqt
    "trits_to_byte", "byte_to_trits", "pack_tensor_ternary",
    "unpack_tensor_ternary", "set_dual_rail", "rail_collision",
    "verify_rail", "MASK32",
    # cordic
    "PQ", "CORDIC_ATAN_TABLE", "NUM_STAGES", "MASK16", "MASK32",
    "cordic_so4_rotate_p_q", "cordic_rotate_full", "rotate_pq",
    # pq_arith
    "RationalPQ", "pq_add", "pq_sub", "pq_mul", "pq_div",
    "pq_gcd", "pq_lll", "god_of_sun", "solar_horizon_n",
    # assembler
    "PqAsmAssembler", "AssembledFrame", "AssemblyError", "RegisterFile",
    "OP_PQADD", "OP_PQSUB", "OP_PQMUL", "OP_PQDIV", "OP_PQLLL",
    "OP_TRITACC", "OP_PACK243", "OP_UNPACK243", "OP_CORDIC32",
    "OP_ATTEST", "OP_SEAL64", "OP_PLEASE_ADMIT", "OP_ASSERT_ADM",
    "OP_SLEEP_DREAM",
]
