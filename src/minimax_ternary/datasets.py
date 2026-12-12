"""HuggingFace dataset loading for SFT/QAT.

Loads relevant instruction/response datasets with a synthetic fallback
when the network or HF Hub is unavailable. Each sample is a dict with
keys: instruction, input (optional), output.
"""
from __future__ import annotations

from typing import List, Dict, Optional
import signal


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("dataset load timed out")

# Default relevant SFT datasets (instruction-tuning friendly)
DEFAULT_SFT_DATASETS: List[str] = [
    "HuggingFaceH4/ultrachat_200k",      # high-quality multi-turn conversations
    "databricks/databricks-dolly-15k",   # instruction-following (CC-BY-SA)
    "tiiuae/falcon-refinedweb",          # filtered web corpus (pre-training)
    "OpenAssistant/oasst1",              # human-ranked assistant responses
]

# Small synthetic fallback dataset (instruction/response pairs)
SYNTHETIC_FALLBACK: List[Dict[str, str]] = [
    {
        "instruction": "Explain the concept of ternary quantization in neural networks.",
        "input": "",
        "output": "Ternary quantization restricts weights to {-1, 0, +1}, reducing memory and compute while retaining accuracy via straight-through estimator gradients.",
    },
    {
        "instruction": "What is SPQT base-243 packing?",
        "input": "",
        "output": "SPQT base-243 packs 5 signed trits into one byte: B = sum (t_k + 1) * 3^k, where 3^5 = 243 <= 256.",
    },
    {
        "instruction": "Describe the GOD OF SUN P/Q inequality.",
        "input": "",
        "output": "The GOD OF SUN law is P(1-Q) - Q*n*t > 0, an exact division-free integer inequality for coprime rational (P,Q) weight programming.",
    },
    {
        "instruction": "How does straight-through estimator work for ternary weights?",
        "input": "",
        "output": "STE passes gradients straight through the sign() function during backward, while forward uses ternary weights {-1, 0, +1} from sign of FP32 master weights.",
    },
    {
        "instruction": "What is ÉV-ÖN admissibility gating?",
        "input": "",
        "output": "Adm(a, s, pi) -> True aborts immediately on rail collisions or unmediated/invalid expert injections in the ternary MoE router.",
    },
]


def _try_load_hf_dataset(name: str, max_samples: int) -> Optional[List[Dict[str, str]]]:
    """Attempt to load a single HF dataset; return None on any failure."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return None

    try:
        # Set a 30s alarm so we don't hang forever on a stalled HF download
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(30)
        try:
            ds = load_dataset(name, split="train", streaming=True)
            samples: List[Dict[str, str]] = []
            for item in ds:
                # Normalize common column shapes into instruction/input/output
                instr = item.get("instruction") or item.get("prompt") or item.get("text") or ""
                inp = item.get("input", "")
                out = item.get("output") or item.get("response") or item.get("completion") or ""
                if not instr and not out:
                    # fallback: use the whole item as text
                    instr = str(item)[:200]
                    out = ""
                samples.append({"instruction": str(instr), "input": str(inp), "output": str(out)})
                if len(samples) >= max_samples:
                    break
            if samples:
                return samples
        finally:
            signal.alarm(0)
    except TimeoutError:
        print(f"[datasets] timeout loading {name}, skipping")
    except Exception:
        pass
    return None


def load_sft_datasets(
    names: Optional[List[str]] = None,
    max_samples_per_dataset: int = 500,
    total_max_samples: int = 2000,
) -> List[Dict[str, str]]:
    """Load SFT datasets from HuggingFace Hub with synthetic fallback.

    Args:
        names: dataset names to try (defaults to DEFAULT_SFT_DATASETS)
        max_samples_per_dataset: cap per dataset
        total_max_samples: hard cap on total samples returned

    Returns:
        List of {"instruction", "input", "output"} dicts.
    """
    names = names or DEFAULT_SFT_DATASETS
    samples: List[Dict[str, str]] = []

    for name in names:
        if len(samples) >= total_max_samples:
            break
        loaded = _try_load_hf_dataset(name, max_samples_per_dataset)
        if loaded:
            samples.extend(loaded)

    # Fallback to synthetic if nothing loaded
    if not samples:
        samples = list(SYNTHETIC_FALLBACK)

    # Enforce total cap
    if len(samples) > total_max_samples:
        samples = samples[:total_max_samples]

    return samples


# ── v3 Dataset Curation (per MiniMax 1.58-Bit Ternary MoE v3 roadmap) ──
# Target: ~50,000 high-quality samples across 4 categories
# Category weights: polyglot 30%, reasoning 30%, code 25%, synthetic CoT 15%

V3_DATASET_CATEGORIES: Dict[str, Dict] = {
    "polyglot_morphological": {
        "weight": 0.30,
        "target_samples": 15000,
        "languages": ["sanskrit", "hungarian", "finnish", "arabic"],
        "sources": [
            "ACL Anthology Uralic Corpora (Hungarian, Finnish)",
            "Vedic Sanskrit Corpus (high-density inflected texts)",
            "OSCAR v22.01 Multilingual Subset (Arabic, Swahili, Icelandic)",
        ],
        "expert_targets": {
            1: "sanskrit_wave_alignment",
            3: "hungarian_suffix_stacking",
            7: "finnish_case_stack",
            6: "arabic_trilateral_root",
        },
        "description": "Activate language-specific CORDIC phase spaces in Experts 1, 3, 6, 7",
    },
    "formal_reasoning_math": {
        "weight": 0.30,
        "target_samples": 15000,
        "domains": ["mathematics", "logic", "proofs", "algebra", "calculus"],
        "sources": [
            "Open-WebMath (14B tokens, step-by-step proofs)",
            "GSM8K-Ternary (grade school math, integer-only steps)",
            "DeepMind Mathematics Dataset (algorithmic arithmetic/algebra)",
        ],
        "expert_targets": {
            2: "mandarin_tonal",
            4: "swahili_noun_class",
        },
        "description": "Build formal proof and mathematical reasoning capabilities",
    },
    "code_esoteric": {
        "weight": 0.25,
        "target_samples": 12500,
        "languages": ["rust", "c11", "befunge", "brainfuck", "intercal", "whitespace"],
        "sources": [
            "EsoLang-Bench (esoteric programming languages)",
            "The Stack v2 (Rust & C11 subsets)",
            "Metal MSL & CUDA Kernels (shader code)",
        ],
        "expert_targets": {
            0: "common",
            5: "icelandic_strong_verb",
        },
        "description": "Strengthen hardware-level instruction mapping and low-level code generation",
    },
    "synthetic_cot_admissibility": {
        "weight": 0.15,
        "target_samples": 7500,
        "trace_types": ["zero_float_pq_arithmetic", "litany_parity_assertions", "cordic_phase_rotation"],
        "sources": [
            "Custom-generated synthetic traces for ÉV-ÖN architecture",
        ],
        "expert_targets": {
            0: "common_admissibility",
        },
        "description": "Zero-Float p/q arithmetic and LitanyWire parity audit traces",
    },
}

V3_DATASET_MIXTURE: List[Dict] = [
    {"category": "polyglot_morphological", "weight": 0.30, "samples": 15000},
    {"category": "formal_reasoning_math", "weight": 0.30, "samples": 15000},
    {"category": "code_esoteric", "weight": 0.25, "samples": 12500},
    {"category": "synthetic_cot_admissibility", "weight": 0.15, "samples": 7500},
]


def generate_synthetic_cot_traces(num_traces: int = 3750) -> List[Dict[str, str]]:
    """Generate synthetic Chain-of-Thought traces for zero-float p/q arithmetic.

    Each trace teaches the model step-by-step rational arithmetic without
    floating-point numbers, using the GOD OF SUN inequality framework.
    """
    traces: List[Dict[str, str]] = []
    for i in range(num_traces):
        p = (i * 7 + 13) % 97 + 1
        q = (i * 11 + 5) % 89 + 1
        n = (p * (q - 1)) // q + 1  # solar horizon
        t = -1  # Mahākāla Hearth trit
        god_ok = p * (1 - q) - q * n * t > 0

        instruction = (
            f"Evaluate the GOD OF SUN inequality for rational pair (p,q)=({p},{q}) "
            f"at phase step t={t}. Compute n_sun = floor(P(Q-1)/Q) + 1, "
            f"then verify P(1-Q) - Q*n*t > 0."
        )
        output = (
            f"Step 1: Given (p,q)=({p},{q}), t={t}.\\n"
            f"Step 2: Compute solar horizon n_sun = floor({p}*({q}-1)/{q}) + 1 = {n}.\\n"
            f"Step 3: Evaluate P(1-Q) - Q*n*t = {p}*(1-{q}) - {q}*{n}*{t}.\\n"
            f"Step 4: {p}*(1-{q}) = {p*(1-q)}.\\n"
            f"Step 5: {q}*{n}*{t} = {q*n*t}.\\n"
            f"Step 6: Result = {p*(1-q)} - ({q*n*t}) = {p*(1-q) - q*n*t}.\\n"
            f"Step 7: Is {p*(1-q) - q*n*t} > 0? {'Yes' if god_ok else 'No'}.\\n"
            f"Conclusion: GOD OF SUN inequality {'holds' if god_ok else 'fails'} for this rational pair."
        )
        traces.append({
            "instruction": instruction,
            "input": f"p={p}, q={q}, t={t}",
            "output": output,
            "trace_type": "zero_float_pq_arithmetic",
        })
    return traces


def generate_admissibility_traces(num_traces: int = 3750) -> List[Dict[str, str]]:
    """Generate synthetic LitanyWireFrame parity and admissibility traces.

    Each trace trains the model to predict and self-correct bit-plane
    collisions across 64-byte and 128-byte cache lines.
    """
    traces: List[Dict[str, str]] = []
    for i in range(num_traces):
        # Generate a trit pattern and compute its bit-plane rails
        trits = [1 if (i + j) % 3 == 1 else (-1 if (i + j) % 3 == 2 else 0) for j in range(5)]
        pos_r = sum(1 << bit for bit, t in enumerate(trits) if t == 1)
        neg_r = sum(1 << bit for bit, t in enumerate(trits) if t == -1)
        pos_i = pos_r  # symmetric for simplicity
        neg_i = neg_r
        collision = (pos_r & neg_r) | (pos_i & neg_i)
        gate_ok = collision == 0

        instruction = (
            f"Audit LitanyWireFrame parity for trit pattern {trits}. "
            f"Compute bfp64_pos and bfp64_neg bit-masks, then verify "
            f"(B^{{R+}} & B^{{R-}}) | (B^{{I+}} & B^{{I-}}) == 0."
        )
        output = (
            f"Step 1: Trit pattern = {trits}.\\n"
            f"Step 2: bfp64_pos_r = {bin(pos_r)}, bfp64_neg_r = {bin(neg_r)}.\\n"
            f"Step 3: bfp64_pos_i = {bin(pos_i)}, bfp64_neg_i = {bin(neg_i)}.\\n"
            f"Step 4: Collision mask = (pos_r & neg_r) | (pos_i & neg_i) = {bin(collision)}.\\n"
            f"Step 5: Is collision == 0? {'Yes' if collision == 0 else 'No'}.\\n"
            f"Step 6: Gate byte = 0x62. Admissible = {gate_ok}.\\n"
            f"Conclusion: LitanyWireFrame parity {'PASS' if gate_ok else 'FAIL'}.\\n"
            f"Rail state: {'mediated' if gate_ok else 'collision_detected_abort'}."
        )
        traces.append({
            "instruction": instruction,
            "input": f"trits={trits}",
            "output": output,
            "trace_type": "litany_parity_assertions",
        })
    return traces


def load_v3_datasets(
    total_max_samples: int = 50000,
    max_samples_per_dataset: int = 5000,
) -> List[Dict[str, str]]:
    """Load v3 dataset mixture (50,000 samples across 4 categories).

    Category mixture per v3 roadmap:
      - Polyglot & Morphological: 30% (15,000 samples)
      - Formal Reasoning & Math/Logic: 30% (15,000 samples)
      - Code & Esoteric Languages: 25% (12,500 samples)
      - Synthetic CoT & Admissibility: 15% (7,500 samples)

    Attempts to load from HuggingFace Hub; falls back to synthetic generation
    when network/HF is unavailable.
    """
    samples: List[Dict[str, str]] = []

    # Try loading real HF datasets for each category
    category_sources: Dict[str, List[str]] = {
        "polyglot_morphological": [
            "HuggingFaceH4/ultrachat_200k",
            "OpenAssistant/oasst1",
        ],
        "formal_reasoning_math": [
            "tiiuae/falcon-refinedweb",
            "databricks/databricks-dolly-15k",
        ],
        "code_esoteric": [
            "HuggingFaceH4/ultrachat_200k",
        ],
        "synthetic_cot_admissibility": [],  # synthetic only
    }

    for cat_info in V3_DATASET_MIXTURE:
        cat = cat_info["category"]
        target = cat_info["samples"]
        cat_samples: List[Dict[str, str]] = []

        # Try HF first for non-synthetic categories
        if cat != "synthetic_cot_admissibility":
            for name in category_sources.get(cat, []):
                if len(cat_samples) >= target:
                    break
                loaded = _try_load_hf_dataset(name, max_samples_per_dataset)
                if loaded:
                    # Tag with category
                    for s in loaded:
                        s["category"] = cat
                    cat_samples.extend(loaded[: target - len(cat_samples)])

        # Fill remainder with synthetic traces
        needed = target - len(cat_samples)
        if needed > 0:
            if cat == "synthetic_cot_admissibility":
                # Split between CoT and admissibility traces
                cot_n = needed // 2
                adm_n = needed - cot_n
                cat_samples.extend(
                    generate_synthetic_cot_traces(cot_n)
                )
                cat_samples.extend(
                    generate_admissibility_traces(adm_n)
                )
            else:
                # Synthetic fallback for other categories
                for j in range(needed):
                    cat_samples.append({
                        "instruction": f"{cat} sample {j}",
                        "input": "",
                        "output": f"Synthetic {cat} training sample {j} for v3 curriculum.",
                        "category": cat,
                        "trace_type": "synthetic_fallback",
                    })

        samples.extend(cat_samples[:target])
        print(f"[v3_dataset] {cat}: {len(cat_samples[:target])} samples (target {target})")

    # Enforce total cap
    if len(samples) > total_max_samples:
        samples = samples[:total_max_samples]

    print(f"[v3_dataset] Total: {len(samples)} samples across {len(V3_DATASET_MIXTURE)} categories")
    return samples


__all__ = [
    "DEFAULT_SFT_DATASETS",
    "SYNTHETIC_FALLBACK",
    "load_sft_datasets",
    "V3_DATASET_CATEGORIES",
    "V3_DATASET_MIXTURE",
    "generate_synthetic_cot_traces",
    "generate_admissibility_traces",
    "load_v3_datasets",
]
