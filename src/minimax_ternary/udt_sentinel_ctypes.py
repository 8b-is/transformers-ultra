"""
ctypes bindings to udt_sentinel.c (built on the RTX 2060 Omen node).

These bindings are used ONLY if a pre-built libudt_sentinel.so is available
on the M1 host (cross-compiled for aarch64 or copied from the Omen node).
Normally the C audit logic runs on the Omen node and the M1 side speaks the
wire protocol; this module is provided for optional local validation.
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Optional

_LIB_PATH = os.environ.get("UDT_SENTINEL_LIB", "")

_lib: Optional[ctypes.CDLL] = None
if _LIB_PATH and os.path.exists(_LIB_PATH):
    _lib = ctypes.CDLL(_LIB_PATH)


class udt_rail_t(ctypes.Structure):
    _fields_ = [
        ("bfp64_pos_r", ctypes.c_uint64),
        ("bfp64_pos_i", ctypes.c_uint64),
        ("bfp64_neg_r", ctypes.c_uint64),
        ("bfp64_neg_i", ctypes.c_uint64),
    ]


class udt_frame_t(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("frame_len", ctypes.c_uint32),
        ("frame_id", ctypes.c_uint64),
        ("timestamp_ns", ctypes.c_uint64),
        ("actor_id", ctypes.c_uint8 * 8),
        ("gate_byte", ctypes.c_uint8),
        ("payload", ctypes.c_char * 0),  # variable-length
    ]


# Trap codes (must match udt_sentinel.h)
UDT_TRAP_NONE = 0
UDT_TRAP_RAIL_COLLISION = 1
UDT_TRAP_SEU_DETECT = 2
UDT_TRAP_MEM_CORRUPT = 3
UDT_TRAP_ADM_FAIL = 4
UDT_TRAP_GATE_INVALID = 5

SOL8_MAGIC = 0x534F4C38  # "SOL8"
SOL8_GATE = 0x62


def udt_audit_frame(frame, rail):
    """Pure-Python equivalent of the C udt_audit_frame."""
    if frame is None or rail is None:
        return UDT_TRAP_MEM_CORRUPT
    if frame.magic != 0x55445446:  # "UDTF"
        return UDT_TRAP_MEM_CORRUPT
    if frame.gate_byte != SOL8_GATE:
        return UDT_TRAP_GATE_INVALID
    collision = (rail.bfp64_pos_r & rail.bfp64_neg_r) | \
                (rail.bfp64_pos_i & rail.bfp64_neg_i)
    if collision != 0:
        return UDT_TRAP_RAIL_COLLISION
    return UDT_TRAP_NONE


def udt_sol8_seal(payload: bytes, out=None) -> bytes:
    """Build a 64-byte sol8-provenance header."""
    digest = bytearray(32)
    for i, b in enumerate(payload):
        digest[i % 32] ^= b
    hdr = struct_pack("<4sQQQ", b"SOL8", 1, 64, SOL8_GATE)
    hdr += bytes(digest[:32])
    hdr += struct_pack("<I", len(payload) & 0xFFFFFFFF)
    assert len(hdr) == 64
    if out is not None:
        out.write(hdr)
        out.flush()
    return hdr


from struct import pack as struct_pack


def udt_admit_frame(actor: int, state: int, pi: int,
                    frame, rail) -> int:
    """Adm(a, s, pi) -> 0 if admissible, -1 if rejected (trap raised)."""
    if not _cap_granted or not _wasm_ready:
        return -1
    trap = udt_audit_frame(frame, rail)
    if trap != UDT_TRAP_NONE:
        return -1
    return 0


# Capability state (mirrors udt_sentinel.c globals)
_cap_granted = False
_wasm_ready = False


def udt_cap_grant():
    global _cap_granted
    _cap_granted = True


def udt_cap_revoke():
    global _cap_granted
    _cap_granted = False


def udt_wasm_ready():
    global _wasm_ready
    _wasm_ready = True


def udt_wasm_not_ready():
    global _wasm_ready
    _wasm_ready = False


__all__ = [
    "udt_rail_t", "udt_frame_t",
    "udt_audit_frame", "udt_sol8_seal", "udt_admit_frame",
    "udt_cap_grant", "udt_cap_revoke", "udt_wasm_ready", "udt_wasm_not_ready",
    "UDT_TRAP_NONE", "UDT_TRAP_RAIL_COLLISION", "UDT_TRAP_SEU_DETECT",
    "UDT_TRAP_MEM_CORRUPT", "UDT_TRAP_ADM_FAIL", "UDT_TRAP_GATE_INVALID",
    "SOL8_MAGIC", "SOL8_GATE",
    "_cap_granted", "_wasm_ready",
]
