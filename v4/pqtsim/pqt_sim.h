/*
 * pqt_sim.h — SPQT Base-243 Cellular Ternary Lattice Structures
 * MiniMax Ternary v4 — pqtSIM 3D Cellular Automata Engine
 *
 * SPQT Base-243: 5 signed trits packed per byte (3^5 = 243 <= 256)
 * Cell lattice: 9-state complex ternary (Z[i]/3Z[i])
 * Zero FPU execution — integer bitwise only (LOP3.LUT, POPC, INT8/INT4 SIMT)
 */

#ifndef PQT_SIM_H
#define PQT_SIM_H

#include <stdint.h>
#include <stddef.h>

/*──────────────────────────────────────────────────────────────────────────*/
/* SPQT Base-243 Trit Packing                                               */
/*──────────────────────────────────────────────────────────────────────────*/

/* Pack 5 signed trits t0..t4 in {-1,0,+1} into 1 byte:
 *   B = sum (t_k + 1) * 3^k,  digits in {0,1,2}
 */
static inline uint8_t pqt_pack5(const int8_t trits[5]) {
    uint8_t b = 0;
    uint8_t p3 = 1;
    for (int k = 0; k < 5; k++) {
        /* digit = trit + 1 in {0,1,2} */
        uint8_t digit = (uint8_t)(trits[k] + 1);
        b += digit * p3;
        p3 *= 3;
    }
    return b; /* 0 .. 242 */
}

/* Unpack 1 byte back into 5 signed trits */
static inline void pqt_unpack5(uint8_t b, int8_t trits[5]) {
    for (int k = 0; k < 5; k++) {
        uint8_t digit = (b / (uint8_t)(1u << (k * 0))) ; /* placeholder */
        /* proper: digit = (b / 3^k) % 3 */
        uint8_t pow3 = 1;
        for (int j = 0; j < k; j++) pow3 *= 3;
        digit = (uint8_t)((b / pow3) % 3);
        trits[k] = (int8_t)(digit - 1); /* {0,1,2} -> {-1,0,+1} */
    }
}

/* Popcount of a byte (popc for bitwise ops) */
static inline uint8_t pqt_popcount_byte(uint8_t b) {
    uint8_t c = 0;
    while (b) { c += (uint8_t)(b & 1u); b >>= 1; }
    return c;
}

/*──────────────────────────────────────────────────────────────────────────*/
/* 9-State Complex Ternary Cell (Z[i]/3Z[i])                               */
/*──────────────────────────────────────────────────────────────────────────*/

/* A cell state s in {0..8} encodes complex ternary (a + bi) mod 3:
 *   real = s % 3, imag = s / 3   (both in {0,1,2}, mapped to {-1,0,+1})
 */
typedef uint8_t cell_t;   /* 0..8 */
typedef int8_t  trit_t;   /* -1,0,+1 */

static inline cell_t cell_from_trits(trit_t re, trit_t im) {
    /* map {-1,0,+1} -> {0,1,2} */
    uint8_t re_d = (uint8_t)(re + 1);
    uint8_t im_d = (uint8_t)(im + 1);
    return (cell_t)(re_d + im_d * 3u); /* 0..8 */
}

static inline void cell_to_trits(cell_t s, trit_t *re, trit_t *im) {
    uint8_t re_d = s % 3u;
    uint8_t im_d = s / 3u;
    *re = (trit_t)(re_d - 1);
    *im = (trit_t)(im_d - 1);
}

/*──────────────────────────────────────────────────────────────────────────*/
/* Dual-Rail Bit-Plane (BFP-64 Kleene)                                      */
/*──────────────────────────────────────────────────────────────────────────*/

/* Dual-rail: positive rails {B^{R+}, B^{I+}}, negative rails {B^{R-}, B^{I-}}
 * Mutual exclusion: (B^{R+} & B^{R-}) | (B^{I+} & B^{I-}) == 0
 */
typedef struct {
    uint64_t bfp64_pos_r; /* positive real bit-plane */
    uint64_t bfp64_pos_i; /* positive imag bit-plane */
    uint64_t bfp64_neg_r; /* negative real bit-plane */
    uint64_t bfp64_neg_i; /* negative imag bit-plane */
} bfp64_t;

/* Rail collision mask: nonzero => parity violation */
static inline uint64_t bfp64_collision(const bfp64_t *rail) {
    return (rail->bfp64_pos_r & rail->bfp64_neg_r) |
           (rail->bfp64_pos_i & rail->bfp64_neg_i);
}

static inline int bfp64_valid(const bfp64_t *rail) {
    return bfp64_collision(rail) == 0u;
}

/*──────────────────────────────────────────────────────────────────────────*/
/* Moore Neighborhood (3x3 stencil)                                         */
/*──────────────────────────────────────────────────────────────────────────*/

/* Offsets for 8 neighbors + self in a 3D lattice (flattened index math) */
#define PQT_NBR_COUNT 9
static const int8_t PQT_NBR_DX[PQT_NBR_COUNT] = {-1,-1,-1, 0, 0, 0, 1, 1, 1};
static const int8_t PQT_NBR_DY[PQT_NBR_COUNT] = {-1, 0, 1,-1, 0, 1,-1, 0, 1};
static const int8_t PQT_NBR_DZ[PQT_NBR_COUNT] = {-1,-1,-1,-1,-1,-1,-1,-1,-1}; /* 2D slice, dz=0 */

/*──────────────────────────────────────────────────────────────────────────*/
/* Sol8 Provenance Seal (64-byte)                                           */
/*──────────────────────────────────────────────────────────────────────────*/

#define SOL8_MAGIC 0x534f4c38u /* "SOL8" */
#define SOL8_GATE  0x62u

typedef struct {
    uint32_t magic;   /* "SOL8" */
    uint32_t version; /* 1 */
    uint32_t hdr_size;/* 64 */
    uint32_t gate;    /* 0x62 */
    uint8_t  digest[32]; /* SHA-256 of payload (truncated to 32 bytes) */
    uint32_t payload_len;
} __attribute__((packed)) sol8_header_t; /* 64 bytes */

/*──────────────────────────────────────────────────────────────────────────*/
/* pqtSIM Cell Lattice (GPU-resident)                                       */
/*──────────────────────────────────────────────────────────────────────────*/

/* A slab of cells. In CUDA device code this lives in global memory;
 * stencil updates pull neighbors via shared-memory LUT tiles (256 bytes).
 */
typedef struct {
    cell_t   *cells;      /* [nx * ny * nz] */
    bfp64_t  *rails;      /* per-tile dual-rail bit-planes */
    size_t    nx, ny, nz; /* lattice dimensions */
    size_t    num_cells;  /* nx*ny*nz */
    uint64_t  generation; /* iteration counter */
} pqt_lattice_t;

/*──────────────────────────────────────────────────────────────────────────*/
/* Function Declarations                                                    */
/*──────────────────────────────────────────────────────────────────────────*/

/* CPU-side helpers (compiled with gcc, no CUDA) */
int   pqt_lattice_alloc(pqt_lattice_t *lat, size_t nx, size_t ny, size_t nz);
void  pqt_lattice_free(pqt_lattice_t *lat);
void  pqt_lattice_init_random(pqt_lattice_t *lat, uint64_t seed);
int   pqt_lattice_rail_audit(const pqt_lattice_t *lat, bfp64_t *rail_out);

/* CUDA kernels (declared here, defined in .cu or compiled with nvcc) */
#ifdef __CUDACC__
__global__ void pqt_stencil_kernel(cell_t *dst, const cell_t *src,
                                   size_t nx, size_t ny, size_t nz);
__global__ void pqt_rail_check_kernel(const uint64_t *pos_r,
                                      const uint64_t *neg_r,
                                      const uint64_t *pos_i,
                                      const uint64_t *neg_i,
                                      int *collision_out, size_t n_rails);
#endif /* __CUDACC__ */

#endif /* PQT_SIM_H */
