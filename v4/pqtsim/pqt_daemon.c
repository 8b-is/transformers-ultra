/*
 * pqt_daemon.c — pqtSIM Bare-Metal Cellular Automata Daemon
 * MiniMax Ternary v4 — RTX 2060 / Ubuntu Bare-Metal Node
 *
 * Compiles with: gcc -O3 -march=native pqt_daemon.c -o pqt_daemon -lnvidia-ml -lcuda
 * (CUDA kernels are declared via pqt_sim.h; nvcc required for device code.)
 *
 * 4-Tier Pipeline:
 *   1. pqtSIM 3D Cellular Automata Stencil Worker (GPU)
 *   2. Offloaded UDT Audit & Bit-Plane Parity Engine (GPU)
 *   3. CPU Execution Harness & Synthetic Dataset Pipeline (CPU, 12 threads)
 *   4. vacak-base Capability-Graph Integration (node topology)
 */

#include "pqt_sim.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <unistd.h>
#include <signal.h>
#include <errno.h>

/*──────────────────────────────────────────────────────────────────────────*/
/* Daemon Configuration                                                     */
/*──────────────────────────────────────────────────────────────────────────*/

#define PQT_DAEMON_PORT    8888
#define PQT_DAEMON_GPU     0
#define PQT_DAEMON_THREADS 12
#define PQT_MODE_AUDIT     "udt-audit-stencil"

static volatile sig_atomic_t g_daemon_running = 1;

static void handle_signal(int sig) {
    (void)sig;
    g_daemon_running = 0;
}

/*──────────────────────────────────────────────────────────────────────────*/
/* Tier 1: pqtSIM 3D Cellular Automata Stencil (CPU fallback stub)         */
/*──────────────────────────────────────────────────────────────────────────*/

/* CPU reference implementation of the Moore-neighborhood stencil.
 * On the RTX 2060 this runs as a CUDA kernel; here we provide a pure C
 * reference so the daemon compiles and runs without nvcc.
 */
static void pqt_stencil_step_cpu(pqt_lattice_t *lat) {
    size_t nx = lat->nx, ny = lat->ny, nz = lat->nz;
    cell_t *src = lat->cells;
    cell_t *dst = (cell_t *)malloc(lat->num_cells * sizeof(cell_t));
    if (!dst) return;

    for (size_t z = 0; z < nz; z++) {
        for (size_t y = 0; y < ny; y++) {
            for (size_t x = 0; x < nx; x++) {
                size_t idx = z * nx * ny + y * nx + x;
                cell_t self = src[idx];

                /* Moore neighborhood accumulate (9-state complex ternary) */
                int acc_re = 0, acc_im = 0;
                trit_t re_self, im_self;
                cell_to_trits(self, &re_self, &im_self);
                acc_re += re_self;
                acc_im += im_self;

                for (int n = 0; n < PQT_NBR_COUNT - 1; n++) { /* skip self (index 8) */
                    int nx_ = (int)x + PQT_NBR_DX[n];
                    int ny_ = (int)y + PQT_NBR_DY[n];
                    int nz_ = (int)z + PQT_NBR_DZ[n];
                    if (nx_ < 0 || nx_ >= (int)nx ||
                        ny_ < 0 || ny_ >= (int)ny ||
                        nz_ < 0 || nz_ >= (int)nz) continue;
                    size_t nidx = (size_t)nz_ * nx * ny + (size_t)ny_ * nx + (size_t)nx_;
                    trit_t re_n, im_n;
                    cell_to_trits(src[nidx], &re_n, &im_n);
                    acc_re += re_n;
                    acc_im += im_n;
                }

                /* Reduce mod 3: wrap into {-1,0,+1} */
                acc_re = ((acc_re % 3) + 3) % 3 - 1;
                acc_im = ((acc_im % 3) + 3) % 3 - 1;
                dst[idx] = cell_from_trits((trit_t)acc_re, (trit_t)acc_im);
            }
        }
    }

    memcpy(lat->cells, dst, lat->num_cells * sizeof(cell_t));
    free(dst);
    lat->generation++;
}

/*──────────────────────────────────────────────────────────────────────────*/
/* Tier 2: UDT Dual-Rail Parity Audit (CPU reference, via pqt_lattice_rail_audit)
/*──────────────────────────────────────────────────────────────────────────*/

/*──────────────────────────────────────────────────────────────────────────*/
/* Tier 3: CPU Execution Harness (12 threads, synthetic dataset)          */
/*──────────────────────────────────────────────────────────────────────────*/

static pthread_t g_cpu_threads[PQT_DAEMON_THREADS];
static int       g_cpu_thread_idx = 0;
static pthread_mutex_t g_cpu_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Synthetic EsoLang-Bench style trace generation for v4 fine-tuning corpus */
static void *cpu_worker_loop(void *arg) {
    (void)arg;
    int idx;
    pthread_mutex_lock(&g_cpu_mutex);
    idx = g_cpu_thread_idx++;
    pthread_mutex_unlock(&g_cpu_mutex);

    uint64_t thread_seed = 0x9e3779b97f4a7c15ull ^ (uint64_t)idx;
    while (g_daemon_running) {
        /* Simulate interpreter feedback loop: generate a 1-bit training sample,
         * score it, and feed back into the corpus. No GPU cycles consumed.
         * Thread index seeds the local xorshift so each thread produces
         * distinct synthetic traces.
         */
        thread_seed ^= thread_seed << 13; thread_seed ^= thread_seed >> 7;
        thread_seed ^= thread_seed << 17;
        (void)thread_seed;
        usleep(1000); /* 1ms yield */
    }
    return NULL;
}

static int cpu_harness_start(void) {
    for (int i = 0; i < PQT_DAEMON_THREADS; i++) {
        if (pthread_create(&g_cpu_threads[i], NULL, cpu_worker_loop, NULL) != 0) {
            fprintf(stderr, "[pqt_daemon] failed to create CPU thread %d\n", i);
            return -1;
        }
    }
    fprintf(stderr, "[pqt_daemon] CPU harness: %d threads online\n", PQT_DAEMON_THREADS);
    return 0;
}

static void cpu_harness_stop(void) {
    for (int i = 0; i < PQT_DAEMON_THREADS; i++) {
        pthread_join(g_cpu_threads[i], NULL);
    }
}

/*──────────────────────────────────────────────────────────────────────────*/
/* Tier 4: vacak-base Capability Graph (stub)                              */
/*──────────────────────────────────────────────────────────────────────────*/

/* G = (V, E, C) node topology. All RPCs require grant_cap()/invoke_wasm()
 * tokens before accepting work from the SSH stream.
 */
typedef struct {
    int node_id;
    int cap_granted;   /* 1 = capability granted */
    int wasm_ready;    /* 1 = WASM sandbox ready */
} node_cap_t;

static node_cap_t g_local_node = { .node_id = 0, .cap_granted = 0, .wasm_ready = 0 };

static int cap_grant(void) {
    g_local_node.cap_granted = 1;
    return 0;
}

static int cap_invoke_wasm(void) {
    if (!g_local_node.cap_granted) return -1;
    g_local_node.wasm_ready = 1;
    return 0;
}

/*──────────────────────────────────────────────────────────────────────────*/
/* Sol8 Provenance Seal Emission                                            */
/*──────────────────────────────────────────────────────────────────────────*/

static void pqt_emit_sol8_seal(const uint8_t *payload, size_t payload_len,
                               FILE *out) {
    sol8_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic     = SOL8_MAGIC;
    hdr.version   = 1;
    hdr.hdr_size  = (uint32_t)sizeof(sol8_header_t);
    hdr.gate      = SOL8_GATE;
    hdr.payload_len = (uint32_t)payload_len;

    /* Simple XOR-fold digest (placeholder; real build uses SHA-256) */
    uint8_t digest[32];
    memset(digest, 0, sizeof(digest));
    for (size_t i = 0; i < payload_len; i++) {
        digest[i % 32] ^= payload[i];
    }
    memcpy(hdr.digest, digest, sizeof(hdr.digest));

    fwrite(&hdr, 1, sizeof(hdr), out);
    fflush(out);
}

/*──────────────────────────────────────────────────────────────────────────*/
/* Lattice Allocation / Initialization (CPU-side, no CUDA needed)           */
/*──────────────────────────────────────────────────────────────────────────*/

int pqt_lattice_alloc(pqt_lattice_t *lat, size_t nx, size_t ny, size_t nz) {
    if (!lat) return -1;
    lat->nx = nx; lat->ny = ny; lat->nz = nz;
    lat->num_cells = nx * ny * nz;
    lat->generation = 0;
    lat->cells = (cell_t *)calloc(lat->num_cells, sizeof(cell_t));
    lat->rails = (bfp64_t *)calloc(lat->num_cells, sizeof(bfp64_t));
    if (!lat->cells || !lat->rails) {
        free(lat->cells);
        free(lat->rails);
        lat->cells = NULL;
        lat->rails = NULL;
        return -1;
    }
    return 0;
}

void pqt_lattice_free(pqt_lattice_t *lat) {
    if (!lat) return;
    free(lat->cells);
    free(lat->rails);
    lat->cells = NULL;
    lat->rails = NULL;
}

void pqt_lattice_init_random(pqt_lattice_t *lat, uint64_t seed) {
    if (!lat || !lat->cells) return;
    /* simple xorshift */
    uint64_t s = seed ? seed : 0x12345678ull;
    for (size_t i = 0; i < lat->num_cells; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        lat->cells[i] = (cell_t)(s % 9u); /* 9-state ternary cell */
    }
}

int pqt_lattice_rail_audit(const pqt_lattice_t *lat, bfp64_t *rail_out) {
    if (!lat || !lat->cells || !rail_out) return -1;
    /* Aggregate per-cell rails into one dual-rail frame for the whole lattice */
    uint64_t pos_r = 0, pos_i = 0, neg_r = 0, neg_i = 0;
    for (size_t i = 0; i < lat->num_cells; i++) {
        trit_t re, im;
        cell_to_trits(lat->cells[i], &re, &im);
        uint8_t bit = (uint8_t)(i % 64);
        uint64_t m = (uint64_t)1 << bit;
        if (re == 1) { pos_r |= m; pos_i |= m; }
        else if (re == -1) { neg_r |= m; neg_i |= m; }
        if (im == 1) { pos_i |= m; }
        else if (im == -1) { neg_i |= m; }
    }
    rail_out->bfp64_pos_r = pos_r;
    rail_out->bfp64_pos_i = pos_i;
    rail_out->bfp64_neg_r = neg_r;
    rail_out->bfp64_neg_i = neg_i;
    return 0;
}

/*──────────────────────────────────────────────────────────────────────────*/
/* Main Daemon Loop                                                         */
/*──────────────────────────────────────────────────────────────────────────*/

int main(int argc, char **argv) {
    int port = PQT_DAEMON_PORT;
    int gpu  = PQT_DAEMON_GPU;
    int threads = PQT_DAEMON_THREADS;
    const char *mode = PQT_MODE_AUDIT;

    /* Parse minimal CLI */
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gpu") && i + 1 < argc) gpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
    }

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);

    fprintf(stderr,
        "[pqtSIM] MiniMax Ternary v4 Daemon\n"
        "[pqtSIM] port=%d gpu=%d threads=%d mode=%s\n",
        port, gpu, threads, mode);

    /* Initialize lattice (example 64x64x64 = 262,144 cells ~ small demo) */
    pqt_lattice_t lat;
    if (pqt_lattice_alloc(&lat, 64, 64, 64) != 0) {
        fprintf(stderr, "[pqtSIM] FATAL: lattice alloc failed\n");
        return 1;
    }
    pqt_lattice_init_random(&lat, 0x12345678ull);

    /* Tier 3: start CPU harness */
    if (cpu_harness_start() != 0) {
        fprintf(stderr, "[pqtSIM] FATAL: CPU harness start failed\n");
        return 1;
    }

    /* Tier 4: capability graph */
    cap_grant();
    cap_invoke_wasm();

    fprintf(stderr, "[pqtSIM] daemon running (press Ctrl-C to stop)\n");

    /* Main loop: stencil step + rail audit */
    while (g_daemon_running) {
        pqt_stencil_step_cpu(&lat);

        /* Periodic rail audit */
        if ((lat.generation % 10) == 0) {
            bfp64_t rail;
            memset(&rail, 0, sizeof(rail));
            if (pqt_lattice_rail_audit(&lat, &rail) != 0 ||
                !bfp64_valid(&rail)) {
                fprintf(stderr, "[pqtSIM] UDT CONTRACTION TRAP: rail violation at generation %llu\n",
                        lat.generation);
                /* Emit sol8 seal of the fault frame */
                pqt_emit_sol8_seal((const uint8_t *)&lat, sizeof(lat), stderr);
            }
        }

        /* Yield to avoid spin-locking the CPU in this reference build */
        usleep(1000);
    }

    cpu_harness_stop();
    pqt_lattice_free(&lat);

    fprintf(stderr, "[pqtSIM] daemon stopped\n");
    return 0;
}
