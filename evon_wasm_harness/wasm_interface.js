// ============================================================================
// ÉV-ÖN WebAssembly Runtime Parser Harness
// JavaScript Interface for evon_wasm_harness.wasm
// ============================================================================

/**
 * WasmHarness - wraps the ÉV-ÖN C11 parser compiled to WebAssembly.
 *
 * Provides:
 *   init()             - Load and instantiate the Wasm module
 *   parseAndLower(str) - Parse ÉV-ÖN syntax into a 64-byte wireframe
 *   verifyParity(ptr)  - Check bit-plane mutual exclusion at a Wasm pointer
 */
class WasmHarness {
    constructor() {
        this.module = null;
        this.lowerEvon = null;
        this.verifyParity = null;
        this._malloc = null;
        this._free = null;
    }

    async init(wasmPath = 'evon_wasm_harness.wasm') {
        console.log('[ÉV-ÖN Wasm] Initializing WebAssembly Runtime...');

        // Load the Wasm module
        const response = await fetch(wasmPath);
        if (!response.ok) {
            throw new Error(`[ÉV-ÖN Wasm] Failed to fetch ${wasmPath}: ${response.status}`);
        }
        const bytes = await response.arrayBuffer();

        // Instantiate with Emscripten globals
        this.module = await WebAssembly.instantiate(bytes, {
            env: {
                memory: new WebAssembly.Memory({ initial: 256, maximum: 256, shared: true }),
                table: new WebAssembly.Table({ initial: 0, maximum: 0, element: 'anyfunc' }),
                __memory_base: 0,
                __table_base: 0,
                abort: () => { throw new Error('[ÉV-ÖN Wasm] aborted'); },
                trace: (addr) => { /* noop */ },
            },
        });

        const instance = this.module.instance;
        const exports = instance.exports;

        // Bind exported functions via cwrap-style access
        this._malloc = exports._malloc;
        this._free = exports._free;
        this.lowerEvon = exports._lower_evon_to_wireframe;
        this.verifyParity = exports._verify_litany_parity;

        if (!this.lowerEvon || !this.verifyParity || !this._malloc || !this._free) {
            throw new Error('[ÉV-ÖN Wasm] Missing required exports');
        }

        console.log('[ÉV-ÖN Wasm] Runtime initialized');
    }

    /**
     * Parse ÉV-ÖN source into a 64-byte LitanyWireFrameV2 cache line.
     *
     * @param {string} evonSyntax - ÉV-ÖN source text
     * @returns {Object} { status, tokens, parity, framePtr, frameBytes }
     */
    parseAndLower(evonSyntax) {
        if (!this.module) {
            throw new Error('[ÉV-ÖN Wasm] Not initialized. Call init() first.');
        }

        // Allocate 64-byte buffer in Wasm linear memory
        const framePtr = this._malloc(64);
        if (framePtr === 0) {
            throw new Error('[ÉV-ÖN Wasm] Failed to allocate frame buffer');
        }

        try {
            // Copy the source string into Wasm memory (null-terminated)
            const encoder = new TextEncoder();
            const bytes = encoder.encode(evonSyntax);
            const srcPtr = this._malloc(bytes.length + 1);
            if (srcPtr === 0) {
                this._free(framePtr);
                throw new Error('[ÉV-ÖN Wasm] Failed to allocate source buffer');
            }

            const mem = new Uint8Array(this.module.memory.buffer);
            mem.set(bytes, srcPtr);
            mem[srcPtr + bytes.length] = 0; // null terminator

            // Call the C parser
            const tokenCount = this.lowerEvon(srcPtr, framePtr);

            this._free(srcPtr);

            if (tokenCount > 0) {
                const isParityValid = this.verifyParity(framePtr);

                // Read back the 64-byte frame
                const mem = new Uint8Array(this.module.memory.buffer);
                const frameBytes = Array.from(mem.subarray(framePtr, framePtr + 64));

                return {
                    status: 'SUCCESS',
                    tokens: tokenCount,
                    parity: Boolean(isParityValid),
                    framePtr,
                    frameBytes,
                };
            } else {
                this._free(framePtr);
                return {
                    status: 'CONTRACTION_FAULT',
                    error: tokenCount,
                    framePtr,
                };
            }
        } catch (err) {
            // Ensure cleanup on error
            try { this._free(framePtr); } catch (_) {}
            throw err;
        }
    }

    /**
     * Manually free a frame pointer in Wasm memory.
     */
    freeFrame(framePtr) {
        if (this._malloc && this._free && framePtr) {
            this._free(framePtr);
        }
    }
}

// Export for CommonJS / module environments
if (typeof module !== 'undefined' && module.exports) {
    module.exports = { WasmHarness };
}
