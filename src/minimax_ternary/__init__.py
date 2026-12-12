"""
MiniMax GGUF 1.58-bit Ternary MoE QAT — v4 Core Package.

Architecture:
- SPQT Base-243 ternary packing (5 trits/byte)
- LitanyWireFrameV2 — 64-byte cache-line rail structure
- STE ternary QAT (FP32 master weights on host CPU, ternary forward on MPS)
- ÉV-ÖN 8-expert ternary MoE router with admissibility gating
- P/Q multi-lingual engram + SO(4) integer CORDIC weight programming
- sol8-provenance GGUF sealing
- ÉV-ÖN C11/WebAssembly parser harness
- pq-asm v1.0 assembler (zero-float p/q arithmetic)

Version: 4.0.0
"""

__version__ = "4.0.0"

# Device & guardrails
from .device import (
    DEVICE, DTYPE, MASTER, MPS_HEAP_LIMIT_GB,
    METAL_HEAP_GB, L1L2_PINNED_GB, HOST_HEADROOM_GB,
    pick_device, probe_mps, sanitize_env,
)

# Quantization (SPQT Base-243 + LitanyWireFrameV2)
from .quant import (
    LitanyWireFrameV2,
    trits_to_byte, byte_to_trits,
    pack_tensor_ternary, unpack_tensor_ternary,
    verify_all_trit_combos,
)

# P/Q multi-lingual engram + SO(4) CORDIC
from .pq import (
    PQEngram, MULTI_LANG_ENGRAMS,
    engram_to_pq_packed,
    cordic_so4_rotate_p_q, cordic_rotate_full, engram_rotation_score,
    CORDIC_ATAN_TABLE,
)

# SOTA math (GOD OF SUN, etc.)
from .sota_math import (
    god_of_sun_pq_nt_gt_p, solar_horizon_n,
    bfp64_kleene_bitplanes, spqt_base243_song_lookup,
)

# Model components
from .model import (
    TernaryLinearSTE, TernaryLinearSTEFunc,
    EVONTernaryMoERouter, TernaryMoEBlock,
    MiniMaxTernaryBlock, MiniMaxTernaryBlockV3,
    master_parameters, master_parameters_v3,
    compute_aux_load_balancing_loss,
)

# Export (GGUF + sol8-provenance)
from .export import (
    sol8_provenance_seal, export_gguf_ternary,
    verify_sol8_seal, SOL8_HEADER,
)

# Collectors & monitoring
from .collectors import (
    RunReport, StepSample, LiveMonitor,
    rail_snapshot, guardrail_snapshot,
    mps_allocated_gb, mps_driver_allocated_gb,
)

# Logging (persistent JSONL)
from .logging import RunLogger, default_log_dir

# Datasets
from .datasets import (
    DEFAULT_SFT_DATASETS, SYNTHETIC_FALLBACK,
    load_sft_datasets,
    V3_DATASET_CATEGORIES, V3_DATASET_MIXTURE,
    generate_synthetic_cot_traces,
    generate_admissibility_traces,
    load_v3_datasets,
)

# Orchestrator client
from .orchestrator_client import (
    EndpointHealth, test_unsloth_health,
    test_nvidia_nim_health, test_amd_lab_health,
    test_orchestrator_endpoints, run_orchestrator_cli,
)

# v4_client (MPS→Omen bridge)
from .v4_client import (
    V4OmenClient, V4FrameResult,
    OMEN_HOST, OMEN_PORT, OMEN_USER, PQT_DAEMON_PORT,
    SOL8_MAGIC, SOL8_GATE,
)

# UDT sentinel ctypes
from .udt_sentinel_ctypes import (
    udt_frame_t, udt_rail_t,
    udt_audit_frame, udt_sol8_seal,
    udt_admit_frame,
    udt_cap_grant, udt_cap_revoke,
    udt_wasm_ready, udt_wasm_not_ready,
    UDT_TRAP_NONE, UDT_TRAP_RAIL_COLLISION,
    UDT_TRAP_SEU_DETECT, UDT_TRAP_MEM_CORRUPT,
    UDT_TRAP_ADM_FAIL, UDT_TRAP_GATE_INVALID,
)

__all__ = [
    # Version
    "__version__",
    # Device
    "DEVICE", "DTYPE", "MASTER", "MPS_HEAP_LIMIT_GB",
    "METAL_HEAP_GB", "L1L2_PINNED_GB", "HOST_HEADROOM_GB",
    "pick_device", "probe_mps", "sanitize_env",
    # Quant
    "LitanyWireFrameV2",
    "trits_to_byte", "byte_to_trits",
    "pack_tensor_ternary", "unpack_tensor_ternary",
    "verify_all_trit_combos",
    # P/Q
    "PQEngram", "MULTI_LANG_ENGRAMS",
    "engram_to_pq_packed",
    "cordic_so4_rotate_p_q", "cordic_rotate_full",
    "engram_rotation_score", "CORDIC_ATAN_TABLE",
    # SOTA math
    "god_of_sun_pq_nt_gt_p", "solar_horizon_n",
    "bfp64_kleene_bitplanes", "spqt_base243_song_lookup",
    # Model
    "TernaryLinearSTE", "TernaryLinearSTEFunc",
    "EVONTernaryMoERouter", "TernaryMoEBlock",
    "MiniMaxTernaryBlock", MiniMaxTernaryBlockV3,
    "master_parameters", "master_parameters_v3",
    "compute_aux_load_balancing_loss",
    # Export
    "sol8_provenance_seal", "export_gguf_ternary",
    "verify_sol8_seal", "SOL8_HEADER",
    # Collectors
    "RunReport", "StepSample", "LiveMonitor",
    "rail_snapshot", "guardrail_snapshot",
    "mps_allocated_gb", "mps_driver_allocated_gb",
    # Logging
    "RunLogger", "default_log_dir",
    # Datasets
    "DEFAULT_SFT_DATASETS", "SYNTHETIC_FALLBACK",
    "load_sft_datasets",
    "V3_DATASET_CATEGORIES", "V3_DATASET_MIXTURE",
    "generate_synthetic_cot_traces",
    "generate_admissibility_traces",
    "load_v3_datasets",
    # Orchestrator
    "EndpointHealth", "test_unsloth_health",
    "test_nvidia_nim_health", "test_amd_lab_health",
    "test_orchestrator_endpoints", "run_orchestrator_cli",
    # v4_client
    "V4OmenClient", "V4FrameResult",
    "OMEN_HOST", "OMEN_PORT", "OMEN_USER", "PQT_DAEMON_PORT",
    "SOL8_MAGIC", "SOL8_GATE",
    # UDT
    "udt_frame_t", "udt_rail_t",
    "udt_audit_frame", "udt_sol8_seal",
    "udt_admit_frame",
    "udt_cap_grant", "udt_cap_revoke",
    "udt_wasm_ready", "udt_wasm_not_ready",
    "UDT_TRAP_NONE", "UDT_TRAP_RAIL_COLLISION",
    "UDT_TRAP_SEU_DETECT", "UDT_TRAP_MEM_CORRUPT",
    "UDT_TRAP_ADM_FAIL", "UDT_TRAP_GATE_INVALID",
]
