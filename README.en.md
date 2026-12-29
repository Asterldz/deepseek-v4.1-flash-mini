# DeepSeek-V4.1-Flash-Mini

[![CPU tests](https://github.com/Asterldz/deepseek-v4.1-flash-mini/actions/workflows/tests.yml/badge.svg)](https://github.com/Asterldz/deepseek-v4.1-flash-mini/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[简体中文](README.md) · [MIT License](LICENSE)

A standalone, pure-PyTorch text-only reference implementation inspired by DeepSeek-V4.1-Flash. The default compact backbone has **501,539,072 total parameters** (**102,514,368 active matrix parameters excluding lookup tables, 20.4% active**), shipped alongside **172M / 0.5B / 1B** configs, a ZeRO-1–compatible hybrid optimizer, bit-exact BF16 distributed resume, and **87 automated tests**.

> Unofficial and unaffiliated with DeepSeek-AI. This repository provides source code, training/verification pipelines, and tests; pretrained weights are not included.

---

## Architecture overview

```mermaid
flowchart LR
    A[Token Embedding] --> B[4-Stream mHC]
    B --> C["12 Causal Encoder Blocks<br/>(SWA + CSA2 2× Compress + Engram)"]
    C --> D["12 Causal Decoder Blocks<br/>(SWA + CSA2 Full/Reindex/Reuse + Top-4 MoE)"]
    D --> E[Collapse + RMSNorm]
    E --> F[LM Head]
    D -. "Layers 21-23 (detached)" .-> G["Optional 3-Layer DSpark<br/>(Markov + Confidence Head)"]
```

### Multi-scale parameter & active-matrix ledger (meta tensors)

| Config | CED Split | Dim | MoE Experts (Routed+Shared) | Total Params | Active Matrix Params | Active % | Engram Tables | Optional DSpark |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| [`v41_text_mini_172m.json`](configs/v41_text_mini_172m.json) | 12+12 | 512 | 16+1 (Top-4) | 171,511,120 | 63,335,184 | 36.9% | 6,464,064 | 21,132,602 |
| [`v41_text_mini_500m.json`](configs/v41_text_mini_500m.json) | 12+12 | 640 | 32+1 (Top-4) | **501,539,072** | **102,514,368** | **20.4%** | 6,464,064 | 61,708,832 |
| [`v41_text_mini.proposal.json`](configs/v41_text_mini.proposal.json) | 20+20 | 1024 | 16+1 (Top-2) | 1,006,125,424 | 261,295,472 | 26.0% | 50,672,640 | 77,457,874 |

Across the 24 blocks of the default 0.5B model, CSA2 assigns **2 SWA + 4 Full + 4 Reindex + 14 Reuse** layers so most blocks reuse upstream global KV tensors and/or sparse index selections.

---

## Core mechanisms & systems design

### 1. Backbone modules (`v41_mini/model.py`, `attention.py`, `experts.py`, `ops.py`, `engram.py`)
- **CED causal encoder–decoder split**: 12+12 (or 20+20) causal stages with an optional `bounded_replay` approximate prefill path that runs the full prompt through the encoder, builds boundary KV, and decodes only the trailing `swa_window`.
- **CSA2 compressed sparse attention & sharing**: Joint softmax over local SWA keys, sparsely selected global KV, and a learned zero-value sink; 2× gated token compression in the encoder, 1× in the decoder, partitioned into `Full / Reindex / Reuse` layers.
- **Fine-grained MoE**: 32 routed + 1 shared top-4 experts with `sqrt(softplus)` routing, auxiliary-loss-free load-balancing bias, and clamped SwiGLU. Training visits all experts to keep DDP autograd graphs uniform across ranks; inference/no-grad skips unselected experts in ascending order (**bit-exact `0.0` diff**).
- **Single-Pass mHC**: 4 residual streams mixed through 20 Sinkhorn iterations to approximate doubly stochastic matrices around both attention and MoE sublayers.
- **Engram memory & DSpark drafter**: Deterministic 2/3/4-gram multi-head prime-bucket hash lookup with NFKC/NFD canonical token-map SHA-256 binding; optional 3-layer DSpark drafter sharing detached backbone embeddings/head with Markov correction and acceptance-confidence training.

### 2. Hybrid optimizer & BF16 numerical fidelity (`v41_mini/optim.py`, `experts.py`, `train.py`)
- **ZeRO-1–compatible `HybridOptimizer`**: Routes parameters by role (0.5B breakdown):
  - **Muon (90.3% / 453.1M)**: 5-step Newton-Schulz orthogonalized updates on 2D weights, including per-head orthogonalization for `attention.q_up` and `indexer.query`;
  - **Sinkhorn (9.7% / 48.4M)**: 11-step alternating row/column normalization on embeddings, LM head, DSpark Markov tables, and Engram tables (with independent `engram_lr_scale`);
  - **AdamW (0.01% / 48.8K)**: 1D parameters, RMSNorm weights, and Engram gate vectors.
- **FP32 control-state protection**: Overrides `MoE._apply` to keep `routing_bias` in FP32 across `.bfloat16()` casts so sub-BF16-ULP bias updates (`0.001`) are never rounded away; overrides `HybridOptimizer.load_state_dict` to preserve FP32 master weights and optimizer states.
- **Bit-exact BF16 + ZeRO-1 resume**: Atomic checkpoint publishing, per-rank RNG restoration, and SHA-256 dataset/tokenizer verification; validated to **zero difference (`rtol=0, atol=0`)** vs. uninterrupted 2-rank runs in `tests/test_distributed_resume.py`.

### 3. Sparse indexer training & incremental cache equivalence (`v41_mini/attention.py`, `model.py`)
- **Sampled main-attention KL distillation**: Project-specific sampled teacher distribution from head-averaged main attention supervising the discrete sparse indexer.
- **Stable tie-breaking against causal leakage**: Uses `argsort(..., stable=True)` so exact ReLU score ties cannot drift when masked future keys are appended.
- **Exact streaming cache state machine**: Tracks 2× compression `Pending` tails, bounded SWA `LocalState`, and 3-token rolling Engram hash history; verified equivalent to full-sequence forward across odd/even lengths and hierarchical candidate pruning.

---

## Reproducible verification & test suite

Run `python -m v41_mini.verify --markdown` to reproduce the full audit locally in seconds:

| Verification Check | Measured Result |
| --- | --- |
| Future-token causality `max_abs_diff` | `3.58e-07` |
| Prefill + Decode vs full forward `max_abs_diff` | `5.96e-07` |
| Hierarchical-index Prefill + Decode `max_abs_diff` | `4.17e-07` |
| `bounded_replay` decoder tokens skipped (`seq=24, window=8`) | `66.7%` (`8/24`) |
| mHC 20-step Sinkhorn row / col max residual | `1.42e-04` / `1.07e-06` |
| `routing_bias` after `.bfloat16()` (dtype / conv err / 0.001 step err) | `torch.float32` / `0.0e+00` / `0.0e+00` |
| Sparse-eval MoE vs dense loop `max_abs_diff` (32+1 top-4) | `0.0e+00` (`~1.88×` faster 1-token CPU) |

### Test coverage (87 tests run in CI)

| Suite | Coverage |
| --- | --- |
| `tests/test_model.py` | Causality, odd/even cached decode equivalence, `bounded_replay`, packed document isolation, checkpointing, mHC & incremental Engram |
| `tests/test_compact.py` | 0.5B topology remapping, active-parameter ledger, top-4 routing normalization & zero unselected-expert grads |
| `tests/test_optim.py`, `test_precision.py` | Muon/Sinkhorn/AdamW updates, FP32 `routing_bias` survival & BF16 convergence |
| `tests/test_distributed_resume.py` | 2-rank BF16 + DDP + ZeRO-1 + gradient checkpointing **bit-exact resume** |
| `tests/test_dspark.py` | DSpark shapes, frozen backbone grads & no teacher-forcing future leakage |
| `tests/test_verify.py` | Multi-config ledger, sparse-eval MoE bit-exact match & `v41_mini.verify` invariants |
| `tests/test_data_guards.py`, `test_tokenizer.py`, `test_training.py` | SHA-256 data/tokenizer binding, Engram normalization & end-to-end training checks |

---

## Quick start

Python 3.12 is recommended. Install a platform-appropriate [PyTorch build](https://pytorch.org/get-started/locally/):

```bash
git clone https://github.com/Asterldz/deepseek-v4.1-flash-mini.git
cd deepseek-v4.1-flash-mini
python -m pip install -e '.[dev,data]'

# Inspect the 0.5B parameter & optimizer-group ledger (meta tensors, zero weight allocation)
python -m v41_mini.inspect --config configs/v41_text_mini_500m.json

# Run architecture & numerical verification report
python -m v41_mini.verify --markdown

# Run all 87 tests (including 2-rank BF16 + ZeRO-1 resume)
V41_RUN_DISTRIBUTED_TESTS=1 python -m pytest -q
```

Use `python -m v41_mini.train --help` for training options. Data preparation and multi-GPU launchers are in [`scripts/`](scripts/).

## References and license

Inspired by the [DeepSeek-V4.1-Flash technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf). Implementing these mechanisms does not claim official-model capability or performance parity. Project code is [MIT-licensed](LICENSE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party notices.
