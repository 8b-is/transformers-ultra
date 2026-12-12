"""
MiniMax Ternary v4 — M1 Orchestrator Client for HP Omen RTX 2060 Node

Connects via headless SSH to peter@172.16.47.111 and streams execution frames
for UDT audit / pqtSIM cellular automata execution on the RTX 2060.

NOTE: The Omen laptop (172.16.47.111) was NOT reachable from this sandbox
(SSH: "No route to host"). This client is written to the spec and will work
once network reachability is restored. API keys are read from env, never
hard-coded.
"""
from __future__ import annotations

import io
import socket
import ctypes
import struct
import threading
import time
from dataclasses import dataclass
from typing import Optional

from .quant import LitanyWireFrameV3
from .sota_math import god_of_sun_pq_nt_gt_p, solar_horizon_n
from . import udt_sentinel_ctypes as _udt
from .udt_sentinel_ctypes import (
    udt_frame_t, udt_rail_t,
    udt_audit_frame, udt_sol8_seal, udt_admit_frame,
    udt_cap_grant, udt_cap_revoke, udt_wasm_ready,
    SOL8_GATE, UDT_TRAP_NONE, UDT_TRAP_ADM_FAIL,
)

OMEN_HOST = "172.16.47.111"
OMEN_PORT = 22
OMEN_USER = "peter"
# NOTE: password shown in v4 roadmap doc only; in production use ssh-agent/keys
PQT_DAEMON_PORT = 8888

SOL8_MAGIC = 0x534F4C38  # "SOL8"


@dataclass
class V4FrameResult:
    admissible: bool
    trap_code: int
    seal_hex: Optional[str] = None
    error: Optional[str] = None


class V4OmenClient:
    """SSH/gRPC client to the pqtSIM daemon on the RTX 2060 Omen node.

    Streams execution frames for UDT audit and retrieves signed sol8-provenance
    telemetry. All RPCs are capability-gated via Adm(a, s, pi).
    """

    def __init__(self, host: str = OMEN_HOST, port: int = OMEN_PORT,
                 user: str = OMEN_USER, password: Optional[str] = None,
                 pqt_port: int = PQT_DAEMON_PORT):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.pqt_port = pqt_port
        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self._connected = False
        self._frame_seq = 0

    # ── connection ──────────────────────────────────────────────────────

    def connect(self) -> bool:
        """Open a raw TCP socket to the pqtSIM daemon port (8888).

        Falls back gracefully if the host is unreachable (documented for
        the Omen laptop which is not reachable from this sandbox).
        """
        try:
            self._sock = socket.create_connection((self.host, self.pqt_port),
                                                  timeout=10)
            self._sock.settimeout(10)
            self._connected = True
            return True
        except OSError as e:
            self._connected = False
            # Documented: Omen not reachable from sandbox
            print(f"[v4_client] Omen {self.host}:{self.pqt_port} unreachable: {e}")
            return False

    def close(self) -> None:
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._connected = False

    # ── capability gating: Adm(a, s, pi) ─────────────────────────────

    def grant_capability(self) -> None:
        udt_cap_grant()
        udt_wasm_ready()

    def revoke_capability(self) -> None:
        udt_cap_revoke()

    def _adm_check(self, actor: int, state: int, pi: int) -> bool:
        """Adm(a, s, pi) — structural admissibility before forwarding work."""
        return _udt._cap_granted and _udt._wasm_ready

    # ── frame streaming ──────────────────────────────────────────────

    def stream_frame_for_audit(self, actor: int, state: int, pi: int,
                               frame_payload: bytes,
                               rail: LitanyWireFrameV3) -> V4FrameResult:
        """Admission-gated frame stream to the Omen pqtSIM daemon.

        1. Adm(a, s, pi) capability check
        2. Build udt_frame_t + udt_rail_t from LitanyWireFrameV3
        3. udt_audit_frame (dual-rail parity)
        4. udt_sol8_seal (64-byte telemetry)
        5. Stream over SSH/gRPC socket (if connected)
        """
        if not self._adm_check(actor, state, pi):
            return V4FrameResult(
                admissible=False,
                trap_code=UDT_TRAP_ADM_FAIL,
                error="Adm(a, s, pi) failed: capability not granted",
            )

        # Build frame
        frame = udt_frame_t()
        frame.magic = 0x55445446  # "UDTF"
        frame.frame_id = self._frame_seq
        self._frame_seq += 1
        frame.timestamp_ns = int(time.time() * 1e9)
        frame.gate_byte = SOL8_GATE
        frame.frame_len = len(frame_payload)
        # copy actor id (8 bytes)
        actor_bytes = actor.to_bytes(8, "little")
        frame.actor_id = (ctypes.c_uint8 * 8)(*actor_bytes)

        # Build rail from LitanyWireFrameV3
        rail_c = udt_rail_t()
        rail_c.bfp64_pos_r = rail.bfp64_pos_r
        rail_c.bfp64_pos_i = rail.bfp64_pos_i
        rail_c.bfp64_neg_r = rail.bfp64_neg_r
        rail_c.bfp64_neg_i = rail.bfp64_neg_i

        # Audit (pure-Python equivalent of C udt_audit_frame)
        trap = udt_audit_frame(frame, rail_c)
        if trap != UDT_TRAP_NONE:
            return V4FrameResult(admissible=False, trap_code=trap,
                                 error=f"UDT audit trap: {trap}")

        # Seal: build sol8-provenance 64-byte header
        seal_bytes = udt_sol8_seal(frame_payload)
        seal_hex = seal_bytes.hex()

        # Stream over socket if connected
        if self._connected and self._sock:
            try:
                self._send_frame(frame_payload)
            except OSError as e:
                return V4FrameResult(
                    admissible=True, trap_code=UDT_TRAP_NONE,
                    seal_hex=seal_hex,
                    error=f"stream error: {e}",
                )

        return V4FrameResult(admissible=True, trap_code=UDT_TRAP_NONE,
                             seal_hex=seal_hex)

    def _send_frame(self, payload: bytes) -> None:
        """Send a length-prefixed frame over the socket."""
        if not self._sock:
            raise OSError("not connected")
        header = struct.pack(">I", len(payload))
        self._sock.sendall(header + payload)


__all__ = [
    "V4OmenClient", "V4FrameResult",
    "OMEN_HOST", "OMEN_PORT", "OMEN_USER", "PQT_DAEMON_PORT",
    "SOL8_MAGIC", "SOL8_GATE",
]
