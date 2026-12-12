# v2 Optimization Implementation Plan

**Goal:** Optimize v1 training — fix loss convergence (stuck at 1.0079), improve step speed (11.95s/step), integrate real HF datasets, wire orchestrator endpoints, and add latest ternary papers/datasets from HuggingFace.

**Architecture:** v2 training loop on top of existing v1 modules with: gradient clipping, weight decay, improved LR schedule, real dataset sampling, mixed-precision where safe, orchestrator endpoint health checks.

**Tech Stack:** Python 3.11, PyTorch 2.14.1 MPS, uv, HuggingFace datasets/transformers

**Spec:** KICKSTART PROMPT MiniMax GGUF.txt + ultra-omni-zeno skill + v1 run_report.json

## Global Constraints
- Python 3.11 via uv
- PyTorch MPS on Apple Silicon M1 64GB UMA
- No stubs, no TODOs, no placeholders
- MPS half scalar-ops broken → use float32 activations
- PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 breaks MPS → sanitize env

## Review Focus
1. Loss should decrease below 1.0 (v1 stuck at 1.0079)
2. Step time should improve (< 8s/step target)
3. Orchestrator endpoints must be health-checked before dispatch
4. Latest ternary models/datasets from HF must be integrated
5. API keys must NOT be committed to git

## Task Structure

### Task 1: Organize v1 artifacts (already done)
**Files:**
- Modified: `v1_archive/` directory created with logs, model, reports

**Status:** COMPLETE

### Task 2: v2 training loop improvements
**Files:**
- Modify: `src/minimax_ternary/train.py`

**Interfaces:**
- `train_v2()` — improved training with gradient clipping, weight decay, improved LR
- Uses real HF dataset samples instead of pure random noise

- [ ] **Step 1: Implement v2 training with gradient clipping + weight decay + improved LR**
- [ ] **Step 2: Use real HF dataset samples for training batches**
- [ ] **Step 3: Run v2 training (10 steps) to verify loss decreases**

### Task 3: Orchestrator integration & endpoint health checks
**Files:**
- Modify: `src/minimax_ternary/train.py` (add orchestrator test)
- Create: `src/minimax_ternary/orchestrator_client.py`

**Interfaces:**
- `test_orchestrator_endpoints()` — health check Unsloth, NVIDIA NIM, AMD Lab
- `test_orchestrator_routing()` — full orchestrator execution test

- [ ] **Step 1: Add orchestrator health check function**
- [ ] **Step 2: Test NVIDIA NIM with current (non-EOL) model**
- [ ] **Step 3: Test full orchestrator routing**

### Task 4: Latest ternary papers & datasets from HF
**Files:**
- Modify: `src/minimax_ternary/datasets.py`

**Interfaces:**
- `fetch_latest_ternary_resources()` — search HF for latest ternary/bitnet models/datasets
- Download and cache latest ternary model cards

- [ ] **Step 1: Search HF for latest ternary/bitnet/b158 models and datasets**
- [ ] **Step 2: Download top 3 ternary model cards/datasets**
- [ ] **Step 3: Update datasets.py with latest resource list**

### Task 5: Verify end-to-end v2
**Files:**
- Modify: all test files

- [ ] **Step 1: Run v2 training + orchestrator test**
- [ ] **Step 2: Verify loss decreases and orchestrator routes correctly**
- [ ] **Step 3: Commit**

