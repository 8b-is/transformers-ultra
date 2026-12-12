/*
 * udt_sentinel.h — UDT (Ultra Defender Ternary) Audit Sentinel
 * MiniMax Ternary v4 — Offloaded Bit-Plane Parity & sol8-provenance Sealing
 *
 * Dual-rail parity: (B^{R+} & B^{R-}) | (B^{I+} & B^{I-}) == 0
 * Hardware contraction traps on SEU / memory corruption.
 * sol8-provenance: signed 64-byte telemetry frames.
 */

#ifndef UDT_SENTINEL_H
#define UDT_SENTINEL_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdio.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

/*──────────────────────────────────────────────────────────────────────────*/
/* Execution Frame (streamed from M1 orchestrator over SSH/gRPC)            */
/*──────────────────────────────────────────────────────────────────────────*/

#define UDT_FRAME_MAGIC 0x55445446u /* "UDTF" */

typedef struct {
    uint32_t  magic;       /* "UDTF" */
    uint32_t  frame_len;   /* bytes in payload */
    uint64_t  frame_id;    /* monotonic sequence */
    uint64_t  timestamp_ns;
    uint8_t   actor_id[8]; /* originating M1 node id */
    uint8_t   gate_byte;   /* execution sentinel, must be 0x62 */
    uint8_t   payload[];   /* execution frame bytes */
} __attribute__((packed)) udt_frame_t;

/*──────────────────────────────────────────────────────────────────────────*/
/* Dual-Rail Bit-Plane (matches LitanyWireFrame rails)                      */
/*──────────────────────────────────────────────────────────────────────────*/

typedef struct {
    uint64_t bfp64_pos_r;
    uint64_t bfp64_pos_i;
    uint64_t bfp64_neg_r;
    uint64_t bfp64_neg_i;
} udt_rail_t;

/* Parity: (B^{R+} & B^{R-}) | (B^{I+} & B^{I-}) == 0 */
static inline uint64_t udt_rail_collision(const udt_rail_t *r) {
    return (r->bfp64_pos_r & r->bfp64_neg_r) |
           (r->bfp64_pos_i & r->bfp64_neg_i);
}

static inline bool udt_rail_valid(const udt_rail_t *r) {
    return udt_rail_collision(r) == 0u;
}

/* CUDA warp kernel: __any_sync(mask, collision != 0) */
#ifdef __CUDACC__
__global__ void udt_rail_check_kernel(const uint64_t *pos_r,
                                      const uint64_t *neg_r,
                                      const uint64_t *pos_i,
                                      const uint64_t *neg_i,
                                      int *collision_out, size_t n_rails);
#endif

/*──────────────────────────────────────────────────────────────────────────*/
/* sol8-provenance 64-byte Telemetry Header                                 */
/*──────────────────────────────────────────────────────────────────────────*/

#define SOL8_MAGIC 0x534f4c38u /* "SOL8" */
#define SOL8_GATE  0x62u

typedef struct {
    uint32_t magic;     /* "SOL8" */
    uint32_t version;   /* 1 */
    uint32_t hdr_size;  /* 64 */
    uint32_t gate;      /* 0x62 */
    uint8_t  digest[32];/* SHA-256 of payload (32 bytes) */
    uint32_t payload_len;
} __attribute__((packed)) sol8_header_t; /* exactly 64 bytes */

/*──────────────────────────────────────────────────────────────────────────*/
/* Contraction Trap Codes                                                   */
/*──────────────────────────────────────────────────────────────────────────*/

typedef enum {
    UDT_TRAP_NONE           = 0,
    UDT_TRAP_RAIL_COLLISION = 1,   /* parity violation */
    UDT_TRAP_SEU_DETECT     = 2,   /* single-event upset */
    UDT_TRAP_MEM_CORRUPT    = 3,   /* memory corruption */
    UDT_TRAP_ADM_FAIL       = 4,   /* Adm(a,s,pi) failed */
    UDT_TRAP_GATE_INVALID   = 5,   /* gate != 0x62 */
} udt_trap_code_t;

/*──────────────────────────────────────────────────────────────────────────*/
/* API                                                                      */
/*──────────────────────────────────────────────────────────────────────────*/

/* Audit an incoming execution frame: dual-rail parity + gate check.
 * Returns UDT_TRAP_NONE on success, otherwise a trap code.
 */
udt_trap_code_t udt_audit_frame(const udt_frame_t *frame,
                                const udt_rail_t  *rail);

/* Emit a signed 64-byte sol8-provenance telemetry frame to `out`.
 * Returns bytes written, or -1 on error.
 */
ssize_t udt_sol8_seal(const uint8_t *payload, size_t payload_len,
                      FILE *out);

/* Hardware contraction trap: log + seal + halt flag.
 * Returns the trap code raised.
 */
udt_trap_code_t udt_contraction_trap(udt_trap_code_t code,
                                     const char *context,
                                     FILE *log_stream);

/* Capability-gate wrapper: Adm(a, s, pi) before accepting a frame.
 * Returns 0 if admissible, -1 if rejected (trap raised).
 */
int udt_admit_frame(int actor, int state, int pi,
                    const udt_frame_t *frame,
                    const udt_rail_t  *rail);

#ifdef __cplusplus
}
#endif

#endif /* UDT_SENTINEL_H */
