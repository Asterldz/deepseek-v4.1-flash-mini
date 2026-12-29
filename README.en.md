# DeepSeek-V4.1-Flash-Mini

[![CPU tests](https://github.com/Asterldz/deepseek-v4.1-flash-mini/actions/workflows/tests.yml/badge.svg)](https://github.com/Asterldz/deepseek-v4.1-flash-mini/actions/workflows/tests.yml)

[简体中文](README.md) · [MIT License](LICENSE)

A small-scale, text-only PyTorch implementation inspired by DeepSeek-V4.1-Flash, with a default **501,539,072-parameter** backbone (~102.5M active matrix parameters excluding lookup tables) for architecture study and training experiments.

Unofficial and unaffiliated with DeepSeek-AI. This repository provides model, optimizer, training, and verification source code; pretrained weights are not included.

## Architecture notes

The core mechanisms follow DeepSeek-V4.1-Flash. This project focuses on small-scale adaptation, integration, and numerical verification.

```mermaid
flowchart LR
    A[Token Embedding] --> B[4 mHC Streams]
    B --> C[12 Causal Encoder Blocks]
    C --> D[12 Causal Decoder Blocks]
    D --> E[Collapse + RMSNorm]
    E --> F[LM Head]
```

### 1. CED: staged context computation

The backbone uses **24 blocks in a 12+12 causal encoder–decoder split**, with hidden width 640. The encoder organizes compressed memory; the decoder retrieves and reuses shared global KV. Both stages remain causal.

The standard path processes every token through all 24 blocks. An optional `bounded_replay` prefill path encodes the full prompt, builds boundary KV, and runs only the tail window through the decoder. This approximate path is disabled by default; subsequent decode tokens still traverse every block.

### 2. CSA2: compression, sparse retrieval, and cross-layer sharing

Attention combines a **local SWA window and sparsely selected global KV under a joint softmax** with a learned zero-value sink. Global memory uses 2× gated compression in the encoder and 1× in the decoder, partitioned across layers:

| Layer mode | Responsibility |
|---|---|
| Full | Build global KV and index keys, then select visible entries |
| Reindex | Reuse global KV and recompute entry selection |
| Reuse | Reuse both global KV and selection |

The 24-block 0.5B config uses 2 SWA, 4 Full, 4 Reindex, and 14 Reuse layers. During training, the sparse indexer uses a sampled main-attention KL target and `argsort(..., stable=True)` tie-breaking so masked future keys cannot shift earlier selections on tied ReLU scores. Cached decoding tracks 2× compression `Pending` tails, local SWA state, and Engram hash history so incremental decode matches full-sequence forward across odd and even lengths.

### 3. MoE: separate expert capacity from per-token activation

Each block has **32 routed experts plus one shared expert**, with top-4 routing, `sqrt(softplus)` scores, load-correcting biases, and clamped SwiGLU.

Training visits all experts to keep DDP autograd graphs consistent across ranks; inference (`eval` / `no_grad`) skips unselected experts while preserving exact numerical parity with the dense loop. Dispatch uses reference PyTorch operators and should be replaced with grouped GEMM before long GPU runs.

### 4. Single-Pass mHC: multiple residual streams

Residual representations expand into **four streams** with learned read, mixing, and write mappings. **Twenty Sinkhorn iterations** approximately normalize the mixing matrix to be doubly stochastic around both attention and MoE sublayers.

### 5. Engram: discrete-pattern memory path

Two Engram modules hash **2/3/4-grams** into prime-sized buckets and inject gated lookups into the residual streams. Token maps are normalized with NFKC/NFD and bound via SHA-256 across tokenizer, dataset, and checkpoint. Hash addressing is project-defined and not checkpoint-compatible with official weights.

## Configurations

| Config | CED Split | Dim | Experts | Total Params | Active Matrix Params | Engram Tables | Optional DSpark |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [`v41_text_mini_172m.json`](configs/v41_text_mini_172m.json) | 12+12 | 512 | 16+1 (Top-4) | 171,511,120 | 63,335,184 | 6,464,064 | 21,132,602 |
| [`v41_text_mini_500m.json`](configs/v41_text_mini_500m.json) | 12+12 | 640 | 32+1 (Top-4) | 501,539,072 | 102,514,368 | 6,464,064 | 61,708,832 |
| [`v41_text_mini.proposal.json`](configs/v41_text_mini.proposal.json) | 20+20 | 1024 | 16+1 (Top-2) | 1,006,125,424 | 261,295,472 | 50,672,640 | 77,457,874 |

An optional three-layer **DSpark** module consumes detached backbone features and shares embedding/output weights, exposing Markov correction and confidence training interfaces; speculative decoding is not wired into the generation CLI yet.

## Optimizer and training checks

- **Hybrid optimizer (`v41_mini/optim.py`)**: Works with `ZeroRedundancyOptimizer` (ZeRO-1) whole-parameter sharding. Routes 2D matrices to Muon (5-step Newton-Schulz, per-head for `q_up` and `indexer.query`; 453.1M in 0.5B), embedding/head/Engram/Markov tables to Sinkhorn (11-step normalization; 48.4M), and 1D/norm/gate weights to AdamW (48.8K).
- **BF16 state preservation (`v41_mini/experts.py`, `optim.py`)**: `MoE._apply` keeps `routing_bias` in FP32 across `.bfloat16()` conversion so small load-balancing steps are not rounded out; `HybridOptimizer.load_state_dict` preserves FP32 master weights and states.
- **Distributed resume (`v41_mini/train.py`, `tests/test_distributed_resume.py`)**: Enforces SHA-256 dataset/tokenizer checks, per-rank RNG restore, and atomic checkpoints. Two-rank BF16 + DDP + ZeRO-1 + gradient-checkpointing resume is verified to match uninterrupted runs with zero error.

The test suite contains **87 tests** (run in CI with `V41_RUN_DISTRIBUTED_TESTS=1`), covering causality, cached decode parity, `bounded_replay`, packed document isolation, hybrid optimization, BF16 precision, DSpark detachment, and distributed resume.

## Quick start

Python 3.12 is recommended. Install a platform-appropriate [PyTorch build](https://pytorch.org/get-started/locally/):

```bash
git clone https://github.com/Asterldz/deepseek-v4.1-flash-mini.git
cd deepseek-v4.1-flash-mini
python -m pip install -e '.[dev,data]'

# Inspect parameter counts and optimizer groups using meta tensors (no weight allocation)
python -m v41_mini.inspect --config configs/v41_text_mini_500m.json

# Run causality, cached decode, and BF16 numerical checks
python -m v41_mini.verify --markdown

# Run all tests (including 2-rank BF16 + ZeRO-1 resume)
V41_RUN_DISTRIBUTED_TESTS=1 python -m pytest -q
```

Use `python -m v41_mini.train --help` for training options. Data utilities and launchers live in [`scripts/`](scripts/). Implementing these mechanisms does not establish official-model capability or performance parity.

## References and license

Inspired by the [DeepSeek-V4.1-Flash technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf). Project code is [MIT-licensed](LICENSE); external materials and dependencies retain their own terms. See [third-party notices](THIRD_PARTY_NOTICES.md).
