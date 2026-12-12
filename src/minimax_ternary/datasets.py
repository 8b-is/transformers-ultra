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


__all__ = [
    "DEFAULT_SFT_DATASETS",
    "SYNTHETIC_FALLBACK",
    "load_sft_datasets",
]
