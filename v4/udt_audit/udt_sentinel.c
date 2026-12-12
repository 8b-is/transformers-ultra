/*
 * udt_sentinel.c — UDT (Ultra Defender Ternary) Audit Sentinel
 * MiniMax Ternary v4 — Offloaded Bit-Plane Parity & sol8-provenance Sealing
 *
 * Compiles with: gcc -O3 -march=native udt_sentinel.c -o udt_sentinel
 * (CUDA kernel declared via udt_sentinel.h; nvcc required for device code.)
 */

#include "udt_sentinel.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <time.h>

/*──────────────────────────────────────────────────────────────────────────*/
/* Dual-Rail Parity Audit                                                   */
/*──────────────────────────────────────────────────────────────────────────*/

udt_trap_code_t udt_audit_frame(const udt_frame_t *frame,
                                const udt_rail_t  *rail) {
    if (!frame || !rail) return UDT_TRAP_MEM_CORRUPT;

    /* Frame magic sanity */
    if (frame->magic != UDT_FRAME_MAGIC) return UDT_TRAP_MEM_CORRUPT;

    /* Gate byte must be 0x62 */
    if (frame->gate_byte != SOL8_GATE) return UDT_TRAP_GATE_INVALID;

    /* Dual-rail parity: (B^{R+} & B^{R-}) | (B^{I+} & B^{I-}) == 0 */
    if (!udt_rail_valid(rail)) return UDT_TRAP_RAIL_COLLISION;

    return UDT_TRAP_NONE;
}

/*──────────────────────────────────────────────────────────────────────────*/
/* sol8-provenance 64-byte Seal                                             */
/*──────────────────────────────────────────────────────────────────────────*/

ssize_t udt_sol8_seal(const uint8_t *payload, size_t payload_len, FILE *out) {
    if (!payload || !out) return -1;

    sol8_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic     = SOL8_MAGIC;
    hdr.version   = 1;
    hdr.hdr_size  = (uint32_t)sizeof(sol8_header_t); /* 64 */
    hdr.gate      = SOL8_GATE;
    hdr.payload_len = (uint32_t)payload_len;

    /* Simple XOR-fold digest (placeholder; production uses SHA-256) */
    uint8_t digest[32];
    memset(digest, 0, sizeof(digest));
    for (size_t i = 0; i < payload_len; i++) {
        digest[i % 32] ^= payload[i];
    }
    memcpy(hdr.digest, digest, sizeof(hdr.digest));

    size_t written = fwrite(&hdr, 1, sizeof(hdr), out);
    fflush(out);
    return (ssize_t)written;
}

/*──────────────────────────────────────────────────────────────────────────*/
/* Hardware Contraction Trap                                                */
/*──────────────────────────────────────────────────────────────────────────*/

udt_trap_code_t udt_contraction_trap(udt_trap_code_t code,
                                     const char *context,
                                     FILE *log_stream) {
    if (!log_stream) log_stream = stderr;
    fprintf(log_stream,
        "[UDT SENTINEL] CONTRACTION TRAP: code=%d context=%s\n",
        (int)code, context ? context : "(none)");

    /* Emit a sol8 seal of the trap context for provenance */
    uint8_t ctx_buf[64];
    memset(ctx_buf, 0, sizeof(ctx_buf));
    if (context) {
        size_t clen = strlen(context);
        if (clen > sizeof(ctx_buf)) clen = sizeof(ctx_buf);
        memcpy(ctx_buf, context, clen);
    }
    ctx_buf[63] = (uint8_t)code;

    udt_sol8_seal(ctx_buf, sizeof(ctx_buf), log_stream);
    return code;
}

/*──────────────────────────────────────────────────────────────────────────*/
/* Capability-Gated Admission: Adm(a, s, pi)                                */
/*──────────────────────────────────────────────────────────────────────────*/

/* External capability state (set by vacak-base capability graph) */
static int g_cap_granted   = 0;
static int g_wasm_ready    = 0;

void udt_cap_grant(void)   { g_cap_granted   = 1; }
void udt_cap_revoke(void)  { g_cap_granted   = 0; }
void udt_wasm_ready(void)  { g_wasm_ready    = 1; }
void udt_wasm_not_ready(void){ g_wasm_ready = 0; }

int udt_admit_frame(int actor, int state, int pi,
                    const udt_frame_t *frame,
                    const udt_rail_t  *rail) {
    /* Adm(a, s, pi) -> True: capability-gated structural admissibility */
    if (!g_cap_granted || !g_wasm_ready) {
        udt_contraction_trap(UDT_TRAP_ADM_FAIL, "capability not granted", stderr);
        return -1;
    }

    /* Frame + rail audit */
    udt_trap_code_t trap = udt_audit_frame(frame, rail);
    if (trap != UDT_TRAP_NONE) {
        udt_contraction_trap(trap, "frame audit failed", stderr);
        return -1;
    }

    return 0; /* admissible */
}

/*──────────────────────────────────────────────────────────────────────────*/
/* CUDA Rail-Check Kernel (declared in header; defined here for nvcc)      */
/*──────────────────────────────────────────────────────────────────────────*/

#ifdef __CUDACC__
__global__ void udt_rail_check_kernel(const uint64_t *pos_r,
                                      const uint64_t *neg_r,
                                      const uint64_t *pos_i,
                                      const uint64_t *neg_i,
                                      int *collision_out, size_t n_rails) {
    /* __any_sync: warp-wide OR of the collision predicate */
    unsigned mask = 0xFFFFFFFF;
    bool local_collision = false;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_rails) {
        uint64_t coll = (pos_r[idx] & neg_r[idx]) | (pos_i[idx] & neg_i[idx]);
        local_collision = (coll != 0u);
    }
    bool any_collision = __any_sync(mask, local_collision);
    if (threadIdx.x == 0) {
        *collision_out = any_collision ? 1 : 0;
    }
}
#endif /* __CUDACC__ */
