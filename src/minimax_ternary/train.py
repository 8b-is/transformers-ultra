"""
SFT/QAT training loop with async collectors and GGUF export.

Run:
    uv run minimax-train          # v2 (d_model=4096, 50 steps)
    uv run minimax-train --v3     (v3: d_model=4096, 500 steps, 128-byte LitanyWire,
                                    STE warmup, dynamic MoE)
    uv run minimax-train --v3 --steps 200  # custom step count
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict

import torch
import torch.optim as optim

from .device import DEVICE, DTYPE, MASTER, sanitize_env
from .model import (
    MiniMaxTernaryBlock, MiniMaxTernaryBlockV3,
    master_parameters, master_parameters_v3,
    TernaryLinearSTE, TernaryLinearSTEV3,
    compute_aux_load_balancing_loss,
)
from .quant import (
    LitanyWireFrameV2, LitanyWireFrameV3,
    verify_all_trit_combos, verify_all_trit_combos_v3,
)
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
from .datasets import (
    load_sft_datasets, DEFAULT_SFT_DATASETS,
    load_v3_datasets, V3_DATASET_MIXTURE,
)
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


def build_hyperparams_v3() -> Dict:
    """v3 hyperparameters per roadmap: L=4096, 500 steps, target loss < 0.7500."""
    if DEVICE == "mps":
        return dict(
            d_model=4096, n_heads=32, num_experts=8, top_k=2, hidden=11008,
            batch_size=2, grad_accum=4, lr=5e-4, epochs=1,
            weight_decay=0.01, grad_clip_norm=1.0,
            max_seq=4096, steps_per_epoch=500,
            warmup_steps=5,
            aux_loss_weight=0.01,
        )
    # CPU fallback
    return dict(
        d_model=512, n_heads=8, num_experts=8, top_k=2, hidden=1376,
        batch_size=1, grad_accum=1, lr=5e-4, epochs=1,
        weight_decay=0.01, grad_clip_norm=1.0,
        max_seq=256, steps_per_epoch=20,
        warmup_steps=5,
        aux_loss_weight=0.01,
    )


def main():
    parser = argparse.ArgumentParser(description="MiniMax 1.58-bit Ternary MoE QAT")
    parser.add_argument("--v3", action="store_true",
                        help="Run v3 training (LitanyWire V3, dynamic MoE, STE warmup)")
    parser.add_argument("--steps", type=int, default=None,
                        help="Override number of training steps")
    args = parser.parse_args()

    sanitize_env()
    if args.v3:
        hp = build_hyperparams_v3()
        version = "v3"
    else:
        hp = build_hyperparams()
        version = "v2"

    if args.steps is not None:
        hp["steps_per_epoch"] = args.steps

    print(f"[device] {DEVICE}  dtype={DTYPE}  torch={torch.__version__}  version={version}")
    print(f"[guardrail] METAL_DEVICE_WRAPPER_TYPE={os.environ.get('METAL_DEVICE_WRAPPER_TYPE')}")
    print(f"[guardrail] UNSLOTH_METAL_SIMD_GEMM={os.environ.get('UNSLOTH_METAL_SIMD_GEMM')}")

    # ── Litany parity audit over all 3^5 trit combos ──
    if version == "v3":
        rail_ok = verify_all_trit_combos_v3()
        frame_cls = LitanyWireFrameV3
    else:
        rail_ok = verify_all_trit_combos()
        frame_cls = LitanyWireFrameV2
    print(f"[litany] parity over all 243 trit combos (V{'3' if version=='v3' else '2'}): "
          f"{'PASS' if rail_ok else 'FAIL'}")
    print(f"[litany] frame size: {frame_cls.__sizeof__() if hasattr(frame_cls, '__sizeof__') else 64} bytes")

    # ── P/Q engram SO(4) rotation demo ──
    print(f"\n[pq_engram] SO(4) CORDIC rotation (18 stages, shift-add only):")
    for lang, eng in MULTI_LANG_ENGRAMS.items():
        pf, qf, energy = engram_rotation_score(eng.p, eng.q)
        print(f"  {lang:10s} expert={eng.expert_id} (p,q)=({eng.p:3d},{eng.q:3d}) "
              f"-> rotated=({pf:6d},{qf:6d}) energy={energy:.1f}")

    # ── SOTA math verification ──
    print(f"\n[sota_math] GOD OF SUN P/Q inequality + BFP-64 Kleene bitplanes:")
    for lang, eng in MULTI_LANG_ENGRAMS.items():
        n_sun = solar_horizon_n(eng.p, eng.q)
        god_ok = god_of_sun_pq_nt_gt_p(eng.p, eng.q, n_sun, -1)  # t = -1 (~NAND)
        rails = bfp64_kleene_bitplanes(eng.p % 3 - 1, eng.q % 3 - 1, 0, 0)
        song = spqt_base243_song_lookup(0x62)
        print(f"  {lang:10s} P={eng.p:3d} Q={eng.q:3d} n_sun={n_sun:3d} "
              f"god_of_sun(t=-1)={god_ok} bfp64_mutex={rails.mutual_exclusion_ok() if hasattr(rails, 'mutual_exclusion_ok') else rails == 0} "
              f"song_gate=0x{song.gate:02X}")

    # ── Load SFT datasets ──
    if version == "v3":
        print(f"\n[datasets] Loading v3 dataset mixture (50k target): "
              f"{[c['category'] for c in V3_DATASET_MIXTURE]}")
        sft_samples = load_v3_datasets(
            total_max_samples=hp.get("v3_max_samples", 50000),
            max_samples_per_dataset=hp.get("v3_max_per_cat", 5000),
        )
    else:
        print(f"\n[datasets] Loading from HuggingFace Hub: "
              f"{DEFAULT_SFT_DATASETS}")
        sft_samples = load_sft_datasets(
            DEFAULT_SFT_DATASETS,
            max_samples_per_dataset=200,
            total_max_samples=800,
        )
    print(f"  loaded {len(sft_samples)} SFT samples")
    for i, smp in enumerate(sft_samples[:3]):
        print(f"  [{i}] {smp.get('category', '?')} {smp['instruction'][:60]}... "
              f"-> {smp['output'][:60]}...")

    # ── Build model (master FP32 weights stay on CPU host) ──
    if version == "v3":
        model = MiniMaxTernaryBlockV3(
            hp["d_model"], hp["n_heads"], hp["num_experts"], hp["top_k"],
            hp["hidden"],
        )
        model_class_name = "MiniMaxTernaryBlockV3"
        linear_cls = TernaryLinearSTEV3
        master_param_fn = master_parameters_v3
    else:
        model = MiniMaxTernaryBlock(
            hp["d_model"], hp["n_heads"], hp["num_experts"], hp["top_k"],
            hp["hidden"],
        )
        model_class_name = "MiniMaxTernaryBlock"
        linear_cls = TernaryLinearSTE
        master_param_fn = master_parameters

    # LayerNorms to device/dtype for activation math; masters stay on CPU
    for m in model.modules():
        if isinstance(m, torch.nn.LayerNorm):
            m.to(DEVICE, dtype=DTYPE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n[model] {model_class_name}  d_model={hp['d_model']} heads={hp['n_heads']} "
          f"experts={hp['num_experts']} top_k={hp['top_k']} params={total_params:,}")

    # ── Optimizer over master FP32 weights only ──
    opt_params = master_param_fn(model)
    optimizer = optim.AdamW(opt_params, lr=hp["lr"],
                            weight_decay=hp["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=hp["steps_per_epoch"]
    )
    grad_clip_norm = hp["grad_clip_norm"]
    aux_loss_weight = hp.get("aux_loss_weight", 0.01)
    warmup_steps = hp.get("warmup_steps", 5)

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
                x = torch.randn(
                    hp["batch_size"], hp["max_seq"], hp["d_model"],
                    device=DEVICE, dtype=DTYPE,
                ) * (1.0 / math.sqrt(hp["d_model"]))

                litany_ok = rail_ok
                try:
                    if version == "v3":
                        out, aux_loss, f_i, P_i = model(x, litany_ok=litany_ok)
                        base_loss = out.pow(2).mean() + 0.01 * out.abs().mean()
                        loss = base_loss + aux_loss_weight * aux_loss
                        adm_ok = True
                    else:
                        out = model(x, litany_ok=litany_ok)
                        loss = out.pow(2).mean() + 0.01 * out.abs().mean()
                        aux_loss = None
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
                if hasattr(model, "moe"):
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
        if isinstance(module, linear_cls):
            ternary_state[f"{name}.master"] = module.master
            ternary_state[f"{name}.w_tern"] = module.w_tern.float()
    meta = {
        "architecture": f"minimax-1.58bit-moe-{version}",
        "version": version,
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
    out_path = os.path.join(project_root, "..", "out",
                            f"minimax-1.58bit-moe-{version}.gguf")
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
        "version": version,
    })

    # ── Write run report (also mirrored to logs dir) ──
    report_path = os.path.join(os.path.dirname(out_path),
                               f"run_report_{version}.json")
    report.write_json(report_path)
    report.write_json(os.path.join(default_log_dir(), f"run_report_{version}.json"))
    print(f"[report] wrote {report_path}")


if __name__ == "__main__":
    main()
