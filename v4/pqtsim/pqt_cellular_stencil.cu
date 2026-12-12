/*
 * pqt_cellular_stencil.cu — pqtSIM Bare-Metal 3D Cellular Automata Engine
 * MiniMax Ternary v4 — NVIDIA RTX 2060 / Turing CC 7.5
 *
 * SPQT Base-243 ternary packing, dual-rail BFP-64 Kleene bit-plane parity,
 * 64-byte LitanyWireFrame cache lines, 3D Moore neighborhood CORDIC weight
 * programming, zero floating-point ALU operations.
 *
 * Compile: nvcc -O3 -arch=sm_75 pqt_cellular_stencil.cu -o pqt_cellular_stencil
 * Run:     ./pqt_cellular_stencil
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <chrono>

// ─────────────────────────────────────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────────────────────────────────────

static constexpr int    CELL_DIM = 128;          // 128³ grid
static constexpr int    CELL_TOTAL = CELL_DIM * CELL_DIM * CELL_DIM;  // 2,097,152
static constexpr int    TRITS_PER_BYTE = 5;      // Base-243: 3^5 = 243 <= 256
static constexpr uint8_t GATE_BYTE = 0x62;       // LitanyWireFrame gate sentinel
static constexpr int    CORDIC_STAGES = 18;      // Integer SO(4) rotation stages
static constexpr int    BLOCK_DIM_X = 8;
static constexpr int    BLOCK_DIM_Y = 8;
static constexpr int    BLOCK_DIM_Z = 8;         // 512 threads/block

// ─────────────────────────────────────────────────────────────────────────────
// 64-Byte LitanyWireFrameV2 (align(64))
// ─────────────────────────────────────────────────────────────────────────────

struct __align__(64) LitanyWireFrameV2 {
    uint64_t raw_fold;          // 0x00
    uint64_t packed_fold;       // 0x08
    int64_t  pq_ratio_p;        // 0x10
    int64_t  pq_ratio_q;        // 0x18
    uint64_t bfp64_pos;         // 0x20  (lo32=B^{R+}, hi32=B^{I+})
    uint64_t bfp64_neg;         // 0x28  (lo32=B^{R-}, hi32=B^{I-})
    uint64_t gate_seal;         // 0x30  (gate=0x62)
    uint64_t litany_seal;       // 0x38  (XOR parity checksum)
};

// ─────────────────────────────────────────────────────────────────────────────
// SPQT Base-243 Trit Packing / Unpacking
// ─────────────────────────────────────────────────────────────────────────────

__device__ __forceinline__ uint8_t pqt_pack5(const int8_t trits[5]) {
    uint8_t b = 0;
    uint8_t p3 = 1;
    #pragma unroll
    for (int k = 0; k < 5; k++) {
        uint8_t digit = static_cast<uint8_t>(trits[k] + 1);  // {-1,0,+1} -> {0,1,2}
        b += digit * p3;
        p3 *= 3;
    }
    return b;  // 0 .. 242
}

__device__ __forceinline__ void pqt_unpack5(uint8_t b, int8_t trits[5]) {
    #pragma unroll
    for (int k = 0; k < 5; k++) {
        uint8_t pow3 = 1;
        for (int j = 0; j < k; j++) pow3 *= 3;
        uint8_t digit = (b / pow3) % 3;
        trits[k] = static_cast<int8_t>(digit) - 1;  // {0,1,2} -> {-1,0,+1}
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Dual-Rail Bit-Plane Parity Audit
// ─────────────────────────────────────────────────────────────────────────────

__device__ __forceinline__ bool rail_parity_ok(uint64_t bfp64_pos, uint64_t bfp64_neg, uint8_t gate) {
    // (B^{R+} & B^{R-}) | (B^{I+} & B^{I-}) == 0  &&  gate == 0x62
    uint64_t collision = (bfp64_pos & bfp64_neg);
    return (gate == GATE_BYTE) && (collision == 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// Integer SO(4) CORDIC Phase Rotation (18 stages, shift-add only)
// ─────────────────────────────────────────────────────────────────────────────

static constexpr int16_t CORDIC_ATAN_TABLE[18] = {
    0x4000, 0x25C5, 0x13F6, 0x0A22, 0x0516, 0x028C, 0x0146, 0x00A3,
    0x0051, 0x0028, 0x0014, 0x000A, 0x0005, 0x0002, 0x0001, 0x0000,
    0x0000, 0x0000
};

__device__ __forceinline__ int16_t s16(int16_t x) { return x; }  // identity for int16

__device__ __forceinline__ void cordic_so4_rotate(int16_t &p, int16_t &q, int stage) {
    int16_t dir = (p > 0) ? 1 : -1;
    int16_t np = static_cast<int16_t>(p - (dir * (q >> stage)));
    int16_t nq = static_cast<int16_t>(q + (dir * (p >> stage)));
    p = np;
    q = nq;
}

// ─────────────────────────────────────────────────────────────────────────────
// Kernel: Ternary Cellular Automata Flash Step
// ─────────────────────────────────────────────────────────────────────────────

__global__ void pqt_cellular_stencil_kernel(
    LitanyWireFrameV2 *frame_grid,      // [CELL_DIM * CELL_DIM * CELL_DIM]
    LitanyWireFrameV2 *next_grid,
    int dim_x, int dim_y, int dim_z,
    unsigned long long *rail_collisions,  // atomic counter
    unsigned long long *cells_processed
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dim_x || y >= dim_y || z >= dim_z) return;

    size_t idx = z * dim_x * dim_y + y * dim_x + x;
    LitanyWireFrameV2 cell = frame_grid[idx];

    // 1. Rail parity audit (hardware contraction trap)
    if (!rail_parity_ok(cell.bfp64_pos, cell.bfp64_neg, static_cast<uint8_t>(cell.gate_seal))) {
        atomicAdd(rail_collisions, 1);
        // Gate collision cell to zero state (quiescent)
        cell.bfp64_pos = 0;
        cell.bfp64_neg = 0;
        cell.gate_seal = GATE_BYTE;
        cell.litany_seal = cell.compute_litany_seal();
        next_grid[idx] = cell;
        return;
    }

    // 2. Unpack 5 trits from packed_fold byte
    int8_t trits[5];
    pqt_unpack5(static_cast<uint8_t>(cell.packed_fold & 0xFF), trits);

    // 3. Convert trits to complex ternary coordinates
    int16_t p = static_cast<int16_t>(trits[0]);  // real
    int16_t q = static_cast<int16_t>(trits[1]);  // imag

    // 4. CORDIC phase rotation (18 stages, integer shift-add)
    for (int s = 0; s < CORDIC_STAGES; s++) {
        cordic_so4_rotate(p, q, s);
    }

    // 5. Moore neighborhood wave coupling (sum neighbors' p/q)
    int32_t acc_p = p;
    int32_t acc_q = q;
    int neighbor_count = 0;

    #pragma unroll
    for (int dz = -1; dz <= 1; dz++) {
        #pragma unroll
        for (int dy = -1; dy <= 1; dy++) {
            #pragma unroll
            for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0 && dz == 0) continue;  // skip self
                int nx = x + dx, ny = y + dy, nz = z + dz;
                if (nx >= 0 && nx < dim_x && ny >= 0 && ny < dim_y && nz >= 0 && nz < dim_z) {
                    size_t nidx = nz * dim_x * dim_y + ny * dim_x + nx;
                    LitanyWireFrameV2 nb = frame_grid[nidx];
                    int8_t nb_trits[5];
                    pqt_unpack5(static_cast<uint8_t>(nb.packed_fold & 0xFF), nb_trits);
                    acc_p += nb_trits[0];
                    acc_q += nb_trits[1];
                    neighbor_count++;
                }
            }
        }
    }

    // 6. Reduce mod 3 to keep in {-1, 0, +1}
    acc_p = ((acc_p % 3) + 3) % 3 - 1;
    acc_q = ((acc_q % 3) + 3) % 3 - 1;

    // 7. Repack into Base-243 byte
    int8_t new_trits[5] = {static_cast<int8_t>(acc_p), static_cast<int8_t>(acc_q), 0, 0, 0};
    uint8_t new_byte = pqt_pack5(new_trits);

    // 8. Update cell
    cell.packed_fold = new_byte;
    cell.pq_ratio_p = p;
    cell.pq_ratio_q = q;
    cell.gate_seal = GATE_BYTE;
    cell.litany_seal = cell.compute_litany_seal();

    next_grid[idx] = cell;
    atomicAdd(cells_processed, 1);
}

// ─────────────────────────────────────────────────────────────────────────────
// Host: host-side utilities
// ─────────────────────────────────────────────────────────────────────────────

__device__ __forceinline__ uint64_t LitanyWireFrameV2::compute_litany_seal() {
    uint64_t seal = 0;
    seal ^= raw_fold;
    seal ^= packed_fold;
    seal ^= static_cast<uint64_t>(pq_ratio_p);
    seal ^= static_cast<uint64_t>(pq_ratio_q);
    seal ^= bfp64_pos;
    seal ^= bfp64_neg;
    seal ^= gate_seal;
    return seal;
}

// ─────────────────────────────────────────────────────────────────────────────
// Host main: benchmark driver
// ─────────────────────────────────────────────────────────────────────────────

int main() {
    const size_t num_cells = CELL_TOTAL;
    const size_t frame_bytes = num_cells * sizeof(LitanyWireFrameV2);

    printf("=====================================================================\n");
    printf("  pqtSIM Bare-Metal 3D Cellular Automata Engine (RTX 2060 / Turing)\n");
    printf("  Grid: %d x %d x %d = %d cells\n", CELL_DIM, CELL_DIM, CELL_DIM, CELL_TOTAL);
    printf("  Frame size: %zu bytes (%zu MB)\n", frame_bytes, frame_bytes / (1024*1024));
    printf("=====================================================================\n\n");

    // Host-side init: random trits
    std::vector<LitanyWireFrameV2> h_cells(num_cells);
    for (size_t i = 0; i < num_cells; i++) {
        LitanyWireFrameV2 &c = h_cells[i];
        // Random trits
        int8_t trits[5];
        for (int k = 0; k < 5; k++) trits[k] = static_cast<int8_t>((rand() % 3) - 1);
        c.packed_fold = pqt_pack5(trits);  // host-side helper
        c.pq_ratio_p = trits[0];
        c.pq_ratio_q = trits[1];
        c.bfp64_pos = 0;
        c.bfp64_neg = 0;
        set_dual_rail_host(c, trits);
        c.gate_seal = GATE_BYTE;
        c.litany_seal = c.compute_litany_seal();
    }

    // Device allocation
    LitanyWireFrameV2 *d_cells, *d_next;
    unsigned long long *d_collisions, *d_processed;
    cudaMalloc(&d_cells, frame_bytes);
    cudaMalloc(&d_next, frame_bytes);
    cudaMalloc(&d_collisions, sizeof(unsigned long long));
    cudaMalloc(&d_processed, sizeof(unsigned long long));

    cudaMemcpy(d_cells, h_cells.data(), frame_bytes, cudaMemcpyHostToDevice);
    cudaMemset(d_collisions, 0, sizeof(unsigned long long));
    cudaMemset(d_processed, 0, sizeof(unsigned long long));

    dim3 block(BLOCK_DIM_X, BLOCK_DIM_Y, BLOCK_DIM_Z);
    dim3 grid((CELL_DIM + BLOCK_DIM_X - 1) / BLOCK_DIM_X,
              (CELL_DIM + BLOCK_DIM_Y - 1) / BLOCK_DIM_Y,
              (CELL_DIM + BLOCK_DIM_Z - 1) / BLOCK_DIM_Z);

    printf("Grid: %d x %d x %d blocks (%d total)\n",
           grid.x, grid.y, grid.z, grid.x * grid.y * grid.z);
    printf("Block: %d x %d x %d = %d threads\n",
           block.x, block.y, block.z, block.x * block.y * block.z);
    printf("\nRunning benchmark...\n\n");

    // Warmup
    pqt_cellular_stencil_kernel<<<grid, block>>>(d_cells, d_next,
        CELL_DIM, CELL_DIM, CELL_DIM, d_collisions, d_processed);
    cudaDeviceSynchronize();

    // Benchmark: 10 iterations
    const int N_ITER = 10;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < N_ITER; i++) {
        pqt_cellular_stencil_kernel<<<grid, block>>>(d_cells, d_next,
            CELL_DIM, CELL_DIM, CELL_DIM, d_collisions, d_processed);
        std::swap(d_cells, d_next);  // ping-pong
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    float ms_per_iter = ms / N_ITER;

    // Copy results back
    unsigned long long collisions = 0, processed = 0;
    cudaMemcpy(&collisions, d_collisions, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(&processed, d_processed, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    // Throughput: trits per second
    double trits_per_iter = static_cast<double>(processed) * 5.0;
    double gtrits_per_sec = (trits_per_iter / (ms_per_iter / 1000.0)) / 1e9;

    printf("\n=====================================================================\n");
    printf("  BENCHMARK RESULTS\n");
    printf("=====================================================================\n");
    printf("  Iterations:       %d\n", N_ITER);
    printf("  Time/iter:        %.3f ms\n", ms_per_iter);
    printf("  Cells/iter:       %llu\n", processed);
    printf("  Trits/iter:       %.0f\n", trits_per_iter);
    printf("  Throughput:       %.3f GTrits/s\n", gtrits_per_sec);
    printf("  Rail collisions:  %llu\n", collisions);
    printf("  VRAM usage:       %.2f MB (cells) x2 = %.2f MB total\n",
           frame_bytes / (1024.0*1024.0), 2.0 * frame_bytes / (1024.0*1024.0));
    printf("=====================================================================\n");

    cudaFree(d_cells);
    cudaFree(d_next);
    cudaFree(d_collisions);
    cudaFree(d_processed);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}

// Host-side SPQT pack (used for initialization)
__host__ __device__ uint8_t pqt_pack5(const int8_t trits[5]) {
    uint8_t b = 0;
    uint8_t p3 = 1;
    for (int k = 0; k < 5; k++) {
        uint8_t digit = static_cast<uint8_t>(trits[k] + 1);
        b += digit * p3;
        p3 *= 3;
    }
    return b;
}

// Host-side dual-rail set
__host__ void set_dual_rail_host(LitanyWireFrameV2 &f, const int8_t trits[5]) {
    uint16_t pos_r = 0, pos_i = 0, neg_r = 0, neg_i = 0;
    for (int bit = 0; bit < 5; bit++) {
        uint16_t m = 1 << bit;
        if (trits[bit] == 1) { pos_r |= m; pos_i |= m; }
        else if (trits[bit] == -1) { neg_r |= m; neg_i |= m; }
    }
    f.bfp64_pos = (static_cast<uint64_t>(pos_i) << 32) | pos_r;
    f.bfp64_neg = (static_cast<uint64_t>(neg_i) << 32) | neg_r;
}
