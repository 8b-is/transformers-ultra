from .device import DEVICE, DTYPE, MASTER, pick_device, probe_mps, sanitize_env
from .quant import (
    LitanyWireFrameV2, LitanyWireFrameV3,
    trits_to_byte, byte_to_trits,
    pack_tensor_ternary, unpack_tensor_ternary,
    verify_all_trit_combos, verify_all_trit_combos_v3,
)
from .pq import (
    PQEngram, MULTI_LANG_ENGRAMS, engram_to_pq_packed,
    cordic_so4_rotate_p_q, cordic_rotate_full, engram_rotation_score,
    CORDIC_ATAN_TABLE,
)
from .model import (
    TernaryLinearSTE, TernaryLinearSTEFunc,
    compute_aux_load_balancing_loss,
    TernaryLinearSTEFuncV3, TernaryLinearSTEV3,
    EVONTernaryMoERouter, EVONTernaryMoERouterV3,
    TernaryMoEBlock, TernaryMoEBlockV3,
    MiniMaxTernaryBlock, MiniMaxTernaryBlockV3,
    master_parameters, master_parameters_v3,
)
from .export import sol8_provenance_seal, export_gguf_ternary, verify_sol8_seal, SOL8_HEADER
from .collectors import (
    RunReport, StepSample, LiveMonitor, rail_snapshot, guardrail_snapshot,
    mps_allocated_gb, mps_driver_allocated_gb,
)
from .logging import RunLogger, default_log_dir
from .sota_math import (
    god_of_sun_pq_nt_gt_p, solar_horizon_n,
    bfp64_kleene_bitplanes, spqt_base243_song_lookup,
)
from .benchmarks import run_all, BenchResult
from .datasets import (
    DEFAULT_SFT_DATASETS, SYNTHETIC_FALLBACK, load_sft_datasets,
    V3_DATASET_CATEGORIES, V3_DATASET_MIXTURE,
    generate_synthetic_cot_traces, generate_admissibility_traces,
    load_v3_datasets,
)
from .orchestrator_client import (
    EndpointHealth, test_unsloth_health, test_nvidia_nim_health,
    test_amd_lab_health, test_orchestrator_endpoints, run_orchestrator_cli,
)

__all__ = [
    "DEVICE", "DTYPE", "MASTER", "pick_device", "probe_mps", "sanitize_env",
    "LitanyWireFrameV2", "LitanyWireFrameV3",
    "trits_to_byte", "byte_to_trits",
    "pack_tensor_ternary", "unpack_tensor_ternary",
    "verify_all_trit_combos", "verify_all_trit_combos_v3",
    "PQEngram", "MULTI_LANG_ENGRAMS", "engram_to_pq_packed",
    "cordic_so4_rotate_p_q", "cordic_rotate_full", "engram_rotation_score",
    "CORDIC_ATAN_TABLE",
    "TernaryLinearSTE", "TernaryLinearSTEFunc",
    "compute_aux_load_balancing_loss",
    "TernaryLinearSTEFuncV3", "TernaryLinearSTEV3",
    "EVONTernaryMoERouter", "EVONTernaryMoERouterV3",
    "TernaryMoEBlock", "TernaryMoEBlockV3",
    "MiniMaxTernaryBlock", "MiniMaxTernaryBlockV3",
    "master_parameters", "master_parameters_v3",
    "sol8_provenance_seal", "export_gguf_ternary", "verify_sol8_seal", "SOL8_HEADER",
    "RunReport", "StepSample", "LiveMonitor", "rail_snapshot", "guardrail_snapshot",
    "mps_allocated_gb", "mps_driver_allocated_gb",
    "RunLogger", "default_log_dir",
    "god_of_sun_pq_nt_gt_p", "solar_horizon_n",
    "bfp64_kleene_bitplanes", "spqt_base243_song_lookup",
    "run_all", "BenchResult",
    "DEFAULT_SFT_DATASETS", "SYNTHETIC_FALLBACK", "load_sft_datasets",
    "V3_DATASET_CATEGORIES", "V3_DATASET_MIXTURE",
    "generate_synthetic_cot_traces", "generate_admissibility_traces",
    "load_v3_datasets",
    "EndpointHealth", "test_unsloth_health", "test_nvidia_nim_health",
    "test_amd_lab_health", "test_orchestrator_endpoints", "run_orchestrator_cli",
]

# v4 (MiniMax Ternary v4 — pqtSIM + UDT Audit Sentinel on RTX 2060)
from .v4_client import V4OmenClient, V4FrameResult, OMEN_HOST, OMEN_PORT, OMEN_USER, PQT_DAEMON_PORT, SOL8_MAGIC, SOL8_GATE
from .udt_sentinel_ctypes import (
    udt_rail_t, udt_frame_t,
    udt_audit_frame, udt_sol8_seal, udt_admit_frame,
    udt_cap_grant, udt_cap_revoke, udt_wasm_ready, udt_wasm_not_ready,
    UDT_TRAP_NONE, UDT_TRAP_RAIL_COLLISION, UDT_TRAP_SEU_DETECT,
    UDT_TRAP_MEM_CORRUPT, UDT_TRAP_ADM_FAIL, UDT_TRAP_GATE_INVALID,
)

__all__ += [
    "V4OmenClient", "V4FrameResult",
    "OMEN_HOST", "OMEN_PORT", "OMEN_USER", "PQT_DAEMON_PORT",
    "SOL8_MAGIC", "SOL8_GATE",
    "udt_rail_t", "udt_frame_t",
    "udt_audit_frame", "udt_sol8_seal", "udt_admit_frame",
    "udt_cap_grant", "udt_cap_revoke", "udt_wasm_ready", "udt_wasm_not_ready",
    "UDT_TRAP_NONE", "UDT_TRAP_RAIL_COLLISION", "UDT_TRAP_SEU_DETECT",
    "UDT_TRAP_MEM_CORRUPT", "UDT_TRAP_ADM_FAIL", "UDT_TRAP_GATE_INVALID",
]
