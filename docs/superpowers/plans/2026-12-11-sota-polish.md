# SOTA Polish Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** SOTAify the MiniMax ternary QAT pipeline with ultra-omni-zeno tweaks (God of Sun P/Q inequality, BFP-64 Kleene bitplanes, SPQT base-243 song ladder), add local log saving for further processing, and integrate more relevant HuggingFace datasets.

**Architecture:** Extend existing uv-based Python package with new modules for SOTA math, persistent logging (JSONL + JSON), and dataset loading; wire into the existing training loop and collectors.

**Tech Stack:** Python 3.11, PyTorch 2.14.1 MPS, uv, HuggingFace datasets/transformers

**Spec:** KICKSTART PROMPT MiniMax GGUF.txt + ultra-omni-zeno skill

## Global Constraints
- Python 3.11 via uv
- PyTorch MPS on Apple Silicon M1 64GB UMA
- No stubs, no TODOs, no placeholders
- All code must be copy-pasteable and runnable
- MPS half scalar-ops broken → use float32 activations
- PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 breaks MPS → sanitize env

## Review Focus
1. P/Q God of Sun inequality `P(1-Q) - Q*n*t > 0` must be exact integer math
2. BFP-64 Kleene bitplane mutual exclusion `pos & neg == 0` must hold
3. SPQT base-243 packing `B = sum (t+1)*3^k` must match formula
4. Local log files must be valid JSONL for downstream processing
5. Dataset loading must fall back gracefully if network/HF unavailable
6. MPS half scalar-op crashes must be avoided (float32 activations)

## Task Structure

### Task 1: SOTA math module (ultra-omni-zeno tweaks)

**Files:**
- Create: `src/minimax_ternary/sota_math.py`

**Interfaces:**
- `god_of_sun_pq_nt_gt_p(P: int, Q: int, n: int, t: int) -> bool` — exact 128-bit division-free inequality
- `solar_horizon_n(P: int, Q: int) -> int` — `floor(P(Q-1)/Q) + 1`
- `bfp64_kleene_bitplanes(trits: List[int]) -> Tuple[int,int,int,int]` — 4-rail bitplanes with mutual exclusion
- `spqt_base243_song_lookup(b: int) -> Dict[str, Any]` — gate-to-song mapping from ultra-omni-zeno

- [ ] **Step 1: Write failing test for `god_of_sun_pq_nt_gt_p`**
- [ ] **Step 2: Implement `sota_math.py`**
- [ ] **Step 3: Run tests to verify**

### Task 2: Persistent local logging (JSONL + JSON)

**Files:**
- Modify: `src/minimax_ternary/collectors.py`
- Create: `src/minimax_ternary/logging.py`

**Interfaces:**
- `RunLogger(log_dir: Path)` — writes `run_report.json` + `steps.jsonl`
- `log_step(logger, step_sample: StepSample)` — append JSONL line
- `flush_report(logger, report: RunReport)` — write final JSON

- [ ] **Step 1: Write failing test for `RunLogger` round-trip**
- [ ] **Step 2: Implement `logging.py` + wire into `collectors.py`**
- [ ] **Step 3: Wire `RunLogger` into `train.py`**
- [ ] **Step 4: Run training to verify logs written locally**

### Task 3: More relevant HuggingFace datasets

**Files:**
- Create: `src/minimax_ternary/datasets.py`

**Interfaces:**
- `load_sft_datasets(names: List[str], max_samples: int) -> List[Dict[str, str]]` — loads from HF with fallback to synthetic
- Default dataset list: `["HuggingFaceH4/ultrachat_200k", "databricks/databricks-dolly-15k", "tiiuae/falcon-refinedweb", "OpenAssistant/oasst1"]`

- [ ] **Step 1: Write failing test for dataset loader fallback**
- [ ] **Step 2: Implement `datasets.py`**
- [ ] **Step 3: Wire into `train.py`**
- [ ] **Step 4: Run training to verify dataset integration**

### Task 4: SOTAify training loop integration

**Files:**
- Modify: `src/minimax_ternary/train.py`
- Modify: `src/minimax_ternary/model.py` (use `sota_math` for P/Q gating)

**Interfaces:**
- Training uses `god_of_sun_pq_nt_gt_p` for admissibility
- Training uses `RunLogger` for local log saving
- Training uses `load_sft_datasets` for real data

- [ ] **Step 1: Wire SOTA math into MoE admissibility**
- [ ] **Step 2: Wire RunLogger into training loop**
- [ ] **Step 3: Wire datasets into training loop**
- [ ] **Step 4: Run full training to verify end-to-end**

### Task 5: Verify all tests pass

**Files:**
- Modify: all test files

- [ ] **Step 1: Run `uv run pytest`**
- [ ] **Step 2: Fix any failures**
- [ ] **Step 3: Commit**

