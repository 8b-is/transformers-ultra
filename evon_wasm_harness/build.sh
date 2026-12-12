#!/usr/bin/env bash
set -euo pipefail

echo "=== ÉV-ÖN C11 / WebAssembly Parser Harness Build ==="

# 1. Native C11 build (for testing on host)
echo "[1/2] Building native C11 binary..."
clang -std=c11 -O2 -Wall -Wextra evon_wasm_harness.c -o evon_wasm_harness
echo "    -> evon_wasm_harness (native)"

# 2. Verify 64-byte alignment
echo "[2/2] Verifying 64-byte cache line alignment..."
cat > /tmp/verify_align.c <<'EOF'
#include <stdint.h>
#include <stdio.h>
typedef struct __attribute__((aligned(64))) {
    uint8_t raw_fold[8];
    uint8_t packed_fold[8];
    uint8_t lengths[8];
    uint8_t gate;
    uint8_t seal6[7];
    uint64_t bfp64_pos;
    uint64_t bfp64_neg;
    int16_t ratio_p[2];
    int16_t ratio_q[2];
    uint8_t spqt[3];
    uint8_t qt_tag;
    uint8_t seal16[4];
} litany_wire_frame_v2_t;
int main(void) {
    printf("sizeof = %zu, alignof = %zu\n", sizeof(litany_wire_frame_v2_t), _Alignof(litany_wire_frame_v2_t));
    if (sizeof(litany_wire_frame_v2_t) == 64 && _Alignof(litany_wire_frame_v2_t) == 64) {
        printf("[OK] Exactly 64 bytes, align(64)\n");
        return 0;
    }
    printf("[FAIL] Size/align mismatch\n");
    return 1;
}
EOF
clang -std=c11 -O2 /tmp/verify_align.c -o /tmp/verify_align && /tmp/verify_align
rm -f /tmp/verify_align.c /tmp/verify_align

echo ""
echo "=== Build complete ==="
echo "To compile to WebAssembly with Emscripten:"
echo "  emcc evon_wasm_harness.c -O3 \\"
echo "    -s WASM=1 \\"
echo "    -s EXPORTED_FUNCTIONS='[\"_lower_evon_to_wireframe\",\"_verify_litany_parity\",\"_main\"]' \\"
echo "    -s EXPORTED_RUNTIME_METHODS='[\"ccall\",\"cwrap\",\"getValue\",\"setValue\"]' \\"
echo "    -o evon_wasm_harness.js"
