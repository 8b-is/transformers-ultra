"""GGUF export + 64-byte sol8-provenance sealing."""
from __future__ import annotations

import hashlib
import struct
from typing import Dict

import torch

from .quant import pack_tensor_ternary, LitanyWireFrameV2

SOL8_MAGIC = b"SOL8"
SOL8_HEADER = struct.pack("<4sQQQ", SOL8_MAGIC, 1, 64, 0x62)


def sol8_provenance_seal(gguf_bytes: bytes) -> bytes:
    """Prepend 64-byte sol8-provenance header to GGUF payload.

    Header layout (64 bytes):
      [0:4]   magic "SOL8"
      [4:12]  version u64 = 1
      [12:20] header_size u64 = 64
      [20:28] gate_byte u64 = 0x62 (litany)
      [28:60] sha256 of payload (32 bytes, truncated)
      [60:64] payload length u32
    """
    digest = hashlib.sha256(gguf_bytes).digest()
    hdr = bytearray(64)
    struct.pack_into("<4sQQQ", hdr, 0, SOL8_MAGIC, 1, 64, 0x62)
    hdr[28:28 + len(digest)] = digest
    struct.pack_into("<I", hdr, 60, len(gguf_bytes) & 0xFFFFFFFF)
    return bytes(hdr) + gguf_bytes


def export_gguf_ternary(state: Dict[str, torch.Tensor], path: str,
                        meta: Dict) -> Dict:
    """Minimal GGUF-ish ternary export sealed with sol8-provenance header.

    Packs all ternary weights as SPQT Base-243 bytes.
    """
    payload = bytearray()
    payload += struct.pack("<I", 0x47475546)   # "GGUF" magic
    payload += struct.pack("<I", 1)             # version
    payload += struct.pack("<I", len(state))    # tensor count
    for name, w in state.items():
        w = w.detach().cpu()
        trits = torch.sign(w).to(torch.int8)    # ternary {-1,0,+1}
        flat = trits.flatten()
        n = flat.numel()
        pad = (5 - n % 5) % 5
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        b = pack_tensor_ternary(flat.view(-1, 5))
        name_b = name.encode("utf-8")
        payload += struct.pack("<H", len(name_b)) + name_b
        payload += struct.pack("<Q", b.numel())
        payload += b.numpy().tobytes()

    gguf_bytes = bytes(payload)
    sealed = sol8_provenance_seal(gguf_bytes)
    with open(path, "wb") as f:
        f.write(sealed)
    return {
        "path": path,
        "sealed_size": len(sealed),
        "gguf_size": len(gguf_bytes),
        "sha256": hashlib.sha256(sealed).hexdigest()[:16],
    }


def verify_sol8_seal(path: str) -> Dict:
    with open(path, "rb") as f:
        data = f.read()
    hdr = data[:64]
    magic, ver, hsz, gate = struct.unpack_from("<4sQQQ", hdr, 0)
    payload_len = struct.unpack_from("<I", hdr, 60)[0]
    embedded_digest = hdr[28:60]
    actual_digest = hashlib.sha256(data[64:]).digest()
    return {
        "magic": magic,
        "version": ver,
        "header_size": hsz,
        "gate": hex(gate),
        "payload_len": payload_len,
        "actual_payload_len": len(data) - 64,
        "digest_match": embedded_digest == actual_digest,
        "seal_valid": (
            magic == SOL8_MAGIC and ver == 1 and hsz == 64
            and gate == 0x62 and embedded_digest == actual_digest
            and payload_len == len(data) - 64
        ),
    }


__all__ = ["sol8_provenance_seal", "export_gguf_ternary", "verify_sol8_seal",
           "SOL8_HEADER"]
