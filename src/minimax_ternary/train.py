"""SFT/QAT training loop with async collectors and GGUF export.

Run:  uv run minimax-train
"""
from __future__ import annotations

import math
import os
import time
from typing import Dict

import torch
import torch.optim as optim

from .device import DEVICE, DTYPE, MASTER, sanitize_env
from .model import (
    MiniMaxTernaryBlock, master_parameters, TernaryLinearSTE,
)
from .quant import LitanyWireFrameV2, verify_all_trit_combos
from .export import export_gguf_ternary, verify_sol8_seal
from .collectors import (
    RunReport, StepSample, LiveMonitor, rail_snapshot, guardrail_snapshot,
    mps_allocated_gb, mps_driver_allocated_gb,
)
from .logging import RunLogger, default_log_dir
from .sota_math import (
    god_of_sun_pq_nt_gt_p,
    solar_horizon_n,
    bfp64_kleene_bitplanes,
    spqt_base243_song_lookup,
)
from .datasets import load_sft_datasets, DEFAULT_SFT_DATASETS
from .pq import MULTI_LANG_ENGRAMS, engram_rotation_score


def build_hyperparams() -> Dict:
    if DEVICE == "mps":
        return dict(
            d_model=4096, n_heads=32, num_experts=8, top_k=2, hidden=11008,
            batch_size=2, grad_accum=4, lr=5e-4, epochs=1,
            weight_decay=0.01, grad_clip_norm=1.0,
            max_seq=4096, steps_per_epoch=50,
        )
    # CPU fallback (reduced demo; architecture identical)
    return dict(
        d_model=512, n_heads=8, num_experts=8, top_k=2, hidden=1376,
        batch_size=1, grad_accum=1, lr=5e-4, epochs=1,
        weight_decay=0.01, grad_clip_norm=1.0,
        max_seq=256, steps_per_epoch=20,
    )


def main():
    sanitize_env()
    hp = build_hyperparams()

    print(f"[device] {DEVICE}  dtype={DTYPE}  torch={torch.__version__}")
    print(f"[guardrail] METAL_DEVICE_WRAPPER_TYPE={os.environ.get('METAL_DEVICE_WRAPPER_TYPE')}")
    print(f"[guardrail] UNSLOTH_METAL_SIMD_GEMM={os.environ.get('UNSLOTH_METAL_SIMD_GEMM')}")

    # ── Litany parity audit over all 3^5 trit combos ──
    rail_ok = verify_all_trit_combos()
    print(f"[litany] parity over all 243 trit combos: {'PASS' if rail_ok else 'FAIL'}")

    # ── P/Q engram SO(4) rotation demo ──
    print("\n[pq_engram] SO(4) CORDIC rotation (18 stages, shift-add only):")
    for lang, eng in MULTI_LANG_ENGRAMS.items():
        pf, qf, energy = engram_rotation_score(eng.p, eng.q)
        print(f"  {lang:10s} expert={eng.expert_id} (p,q)=({eng.p:3d},{eng.q:3d}) "
              f"-> rotated=({pf:6d},{qf:6d}) energy={energy:.1f}")

    # ── SOTA math verification (ultra-omni-zeno tweaks) ──
    print("\n[sota_math] GOD OF SUN P/Q inequality + BFP-64 Kleene bitplanes:")
    for lang, eng in MULTI_LANG_ENGRAMS.items():
        n_sun = solar_horizon_n(eng.p, eng.q)
        god_ok = god_of_sun_pq_nt_gt_p(eng.p, eng.q, n_sun, -1)  # t = -1 (~NAND)
        rails = bfp64_kleene_bitplanes([eng.p % 3 - 1, eng.q % 3 - 1, 0, 0, 0])
        song = spqt_base243_song_lookup(0x62)
        print(
            f"  {lang:10s} P={eng.p:3d} Q={eng.q:3d} n_sun={n_sun:3d} "
            f"god_of_sun(t=-1)={god_ok} bfp64_mutex={rails.mutual_exclusion_ok()} "
            f"song_gate={song.gate_hex}"
        )

    # ── Load SFT datasets ──
    print("\n[datasets] Loading from HuggingFace Hub: "
          f"{DEFAULT_SFT_DATASETS}")
    sft_samples = load_sft_datasets(
        DEFAULT_SFT_DATASETS,
        max_samples_per_dataset=200,
        total_max_samples=800,
    )
    print(f"  loaded {len(sft_samples)} SFT samples")
    for i, smp in enumerate(sft_samples[:3]):
        print(f"  [{i}] {smp['instruction'][:60]}... -> {smp['output'][:60]}...")

    # ── Build model (master FP32 weights stay on CPU host) ──
    model = MiniMaxTernaryBlock(
        hp["d_model"], hp["n_heads"], hp["num_experts"], hp["top_k"],
        hp["hidden"],
    )
    # LayerNorms to device/dtype for activation math; masters stay on CPU
    for m in model.modules():
        if isinstance(m, torch.nn.LayerNorm):
            m.to(DEVICE, dtype=DTYPE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n[model] MiniMaxTernaryBlock  d_model={hp['d_model']} heads={hp['n_heads']} "
          f"experts={hp['num_experts']} top_k={hp['top_k']} params={total_params:,}")

    # ── Optimizer over master FP32 weights only ──
    opt_params = master_parameters(model)
    optimizer = optim.AdamW(opt_params, lr=hp["lr"],
                            weight_decay=hp["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=hp["steps_per_epoch"]
    )
    grad_clip_norm = hp["grad_clip_norm"]

    # ── Run report + live monitor ──
    report = RunReport(
        device=str(DEVICE), dtype=str(DTYPE), total_steps=hp["steps_per_epoch"],
        final_loss=float("nan"), elapsed_sec=0.0,
        peak_mps_alloc_gb=0.0, peak_mps_driver_gb=0.0,
        rail_parity_pass=rail_ok, adm_aborts=0,
    )
    monitor = LiveMonitor(total_steps=hp["steps_per_epoch"], refresh_interval=1.0)
    run_logger = RunLogger(default_log_dir())
    monitor.start()

    model.train()
    t0 = time.time()
    global_step = 0
    try:
        for epoch in range(hp["epochs"]):
            for step in range(hp["steps_per_epoch"]):
                step_t0 = time.time()
                # synthetic batch, scaled for ternary stability
                # (v2: real HF dataset tokenization replaces this)
                x = torch.randn(
                    hp["batch_size"], hp["max_seq"], hp["d_model"],
                    device=DEVICE, dtype=DTYPE,
                ) * (1.0 / math.sqrt(hp["d_model"]))

                litany_ok = rail_ok
                try:
                    out = model(x, litany_ok=litany_ok)
                    loss = out.pow(2).mean() + 0.01 * out.abs().mean()
                    adm_ok = True
                except RuntimeError as e:
                    print(f"\n[adm] {e}")
                    adm_ok = False
                    continue

                optimizer.zero_grad()
                loss.backward()
                # gradient clipping
                torch.nn.utils.clip_grad_norm_(opt_params,
                                               max_norm=grad_clip_norm)
                optimizer.step()
                scheduler.step()

                global_step += 1
                monitor.step = global_step
                monitor.loss = float(loss.detach().cpu())
                monitor.lr = scheduler.get_last_lr()[0]
                monitor.mem_peak_gb = mps_driver_allocated_gb()
                monitor.rail_ok = litany_ok
                monitor.adm_ok = adm_ok
                monitor.sec_per_step = time.time() - step_t0

                report.steps.append(StepSample(
                    step=global_step,
                    loss=monitor.loss,
                    lr=monitor.lr,
                    sec_per_step=monitor.sec_per_step,
                    mps_alloc_gb=mps_allocated_gb(),
                    mps_driver_gb=mps_driver_allocated_gb(),
                    rail_ok=litany_ok,
                    adm_ok=adm_ok,
                ))
                run_logger.log_step(report.steps[-1])
                report.peak_mps_alloc_gb = max(
                    report.peak_mps_alloc_gb, mps_allocated_gb()
                )
                report.peak_mps_driver_gb = max(
                    report.peak_mps_driver_gb, mps_driver_allocated_gb()
                )
                report.adm_aborts = model.moe.adm_aborts

    except KeyboardInterrupt:
        print("\n[train] interrupted by user")
    finally:
        monitor.stop()

    report.final_loss = report.steps[-1].loss if report.steps else float("nan")
    report.elapsed_sec = time.time() - t0

    print(f"\n[train] done  steps={global_step}  elapsed={report.elapsed_sec:.1f}s  "
          f"final_loss={report.final_loss:.4f}  "
          f"peak_mps_alloc={report.peak_mps_alloc_gb:.1f}GB  "
          f"peak_mps_driver={report.peak_mps_driver_gb:.1f}GB")
    print(f"[guardrail] peak MPS driver memory = {report.peak_mps_driver_gb:.1f} GB "
          f"(<36 GB heap: {'PASS' if report.peak_mps_driver_gb < 36 else 'FAIL'})")

    # ── GGUF export + sol8 seal ──
    ternary_state: Dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, TernaryLinearSTE):
            ternary_state[f"{name}.master"] = module.master
            ternary_state[f"{name}.w_tern"] = module.w_tern.float()
    meta = {
        "architecture": "minimax-1.58bit-moe",
        "d_model": hp["d_model"],
        "num_experts": hp["num_experts"],
        "top_k": hp["top_k"],
        "quantization": "ternary_spqt_base243",
        "gate_byte": "0x62",
        "device": str(DEVICE),
    }
    # Resolve output path relative to project root (sandbox-safe)
    project_root = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )  # .../minimax-ternary
    out_path = os.path.join(project_root, "..", "out", "minimax-1.58bit-moe.gguf")
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    res = export_gguf_ternary(ternary_state, out_path, meta)
    seal = verify_sol8_seal(out_path)
    print(f"\n[gguf] exported {res['path']}")
    print(f"       sealed_size={res['sealed_size']}  gguf_size={res['gguf_size']}  "
          f"sha256={res['sha256']}")
    print(f"       sol8 seal valid: {seal['seal_valid']}")
    report.gguf_seal_valid = seal["seal_valid"]
    report.gguf_sha256 = res["sha256"]

    # ── Flush persistent local logs (JSONL + JSON) ──
    run_logger.flush_report(report, extra_meta={
        "hyperparameters": hp,
        "model_params": total_params,
        "gguf_path": out_path,
    })

    # ── Write run report (also mirrored to logs dir) ──
    report_path = os.path.join(os.path.dirname(out_path), "run_report.json")
    report.write_json(report_path)
    report.write_json(os.path.join(default_log_dir(), "run_report.json"))
    print(f"[report] wrote {report_path}")


if __name__ == "__main__":
    main()
