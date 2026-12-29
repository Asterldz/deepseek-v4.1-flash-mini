# DeepSeek-V4.1-Flash-Mini

[![CPU tests](https://github.com/Asterldz/deepseek-v4.1-flash-mini/actions/workflows/tests.yml/badge.svg)](https://github.com/Asterldz/deepseek-v4.1-flash-mini/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.en.md) · [MIT License](LICENSE)

基于 DeepSeek-V4.1-Flash 架构设计的纯 PyTorch 稀疏混合文本模型参考实现，默认主干约 **0.5B（501,539,072 总参 / 102,514,368 激活矩阵参数，激活比 20.4%）**，配套 **172M / 0.5B / 1B** 三档配置、三路混合优化器、BF16+ZeRO-1 零误差续训链路与 **87 项自动化验证测试**。

> 非官方实现，与 DeepSeek-AI 无隶属关系。本仓库提供完整模型、优化器、分布式训练与数值核验代码，不包含预训练权重。

---

## 架构总览

```mermaid
flowchart LR
    A[Token Embedding] --> B[4-Stream mHC]
    B --> C["12 Causal Encoder Blocks<br/>(SWA + CSA2 2× Compress + Engram)"]
    C --> D["12 Causal Decoder Blocks<br/>(SWA + CSA2 Full/Reindex/Reuse + Top-4 MoE)"]
    D --> E[Collapse + RMSNorm]
    E --> F[LM Head]
    D -. "Layers 21-23 (detached)" .-> G["Optional 3-Layer DSpark<br/>(Markov + Confidence Head)"]
```

### 多规格参数与激活账本（Meta Tensor 实测）

| 配置 | CED 分段层数 | 隐藏维度 | MoE 专家（路由+共享） | 总参数量 | 激活矩阵参数（不含查表） | 激活占比 | Engram 词表参数 | 可选 DSpark |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| [`v41_text_mini_172m.json`](configs/v41_text_mini_172m.json) | 12+12 | 512 | 16+1 (Top-4) | 171,511,120 | 63,335,184 | 36.9% | 6,464,064 | 21,132,602 |
| [`v41_text_mini_500m.json`](configs/v41_text_mini_500m.json) | 12+12 | 640 | 32+1 (Top-4) | **501,539,072** | **102,514,368** | **20.4%** | 6,464,064 | 61,708,832 |
| [`v41_text_mini.proposal.json`](configs/v41_text_mini.proposal.json) | 20+20 | 1024 | 16+1 (Top-2) | 1,006,125,424 | 261,295,472 | 26.0% | 50,672,640 | 77,457,874 |

默认 0.5B 配置的 24 层中，CSA2 跨层职责分布为 **2 层 SWA + 4 层 Full + 4 层 Reindex + 14 层 Reuse**，其余层直接复用上游全局 KV 或稀疏索引选择结果。

---

## 核心机制与工程实现

### 1. 模型主干组件（`v41_mini/model.py`、`attention.py`、`experts.py`、`ops.py`、`engram.py`）
- **CED 分段因果编解码**：12+12（或 20+20）两段均严格保持因果约束；支持标准全量路径及可选 `bounded_replay` 近似长文 Prefill（全量序列过编码器并构建边界全局 KV，仅尾部 `swa_window` 送入解码器）。
- **CSA2 压缩稀疏注意力与跨层共享**：局部 SWA 窗口与稀疏全局 KV 在同一带可学习 Zero-Value Sink 的 Softmax 中联合计算；编码器侧采用 2× 门控软压缩，解码器侧为 1×，按 `Full / Reindex / Reuse` 拆分构建与索引职责。
- **MoE 细粒度稀疏专家**：32 路由 + 1 共享 Top-4 MoE，`sqrt(softplus)` 路由评分、无辅助损失主干负载校正偏置与限幅 SwiGLU；训练期保留稳定 DDP 梯度图，推理期自动按唯一命中专家跳过空计算（与稠密遍历 **0 误差一致**）。
- **Single-Pass mHC 多流残差**：4 流残差通过 20 步 Sinkhorn 迭代近似投影至双随机混合矩阵，分别包裹 Attention 与 MoE 子层。
- **Engram 离散记忆与 DSpark 草稿头**：2/3/4-gram 确定性多头素数桶哈希查表 + 上下文门控残差注入（带 NFKC/NFD 词表规范化与 SHA-256 指纹绑定）；可选 3 层 DSpark 共享主干词嵌入/输出头并显式截断主干梯度，提供 Markov 修正与接受置信度训练接口。

### 2. 三路混合优化器与 BF16 数值稳定（`v41_mini/optim.py`、`experts.py`、`train.py`）
- **兼容 ZeRO-1 的 `HybridOptimizer`**：按参数物理角色自动分组（0.5B 配置分布如下）：
  - **Muon（90.3% / 453.1M）**：2D 矩阵权重使用 5 步 Newton-Schulz 正交更新，并对 `attention.q_up` 与 `indexer.query` 按多头维度独立展开正交化；
  - **Sinkhorn（9.7% / 48.4M）**：Embedding、LM Head、DSpark Markov 与 Engram 查表权重采用 11 步行列归一化更新，支持独立 `engram_lr_scale`；
  - **AdamW（0.01% / 48.8K）**：1D 参数、RMSNorm 与 Engram 门控向量。
- **敏感状态 FP32 锁定**：重写 `MoE._apply` 强制将 `routing_bias` 保持在 FP32，防止微小负载均衡步长（如 `0.001`）在 BF16 ULP 精度下归零；重写 `HybridOptimizer.load_state_dict` 保留 FP32 Master Weight 与动量状态。
- **双进程 BF16 + ZeRO-1 零误差续训**：结合每卡 RNG 恢复、原子 `latest.pt` 发布与数据集 SHA-256 校验，通过 `test_distributed_resume.py` 验证中断续训与连续训练模型权重、优化器状态 **逐比特 0 误差对齐（`rtol=0, atol=0`）**。

### 3. 稀疏索引训练与增量缓存一致性（`v41_mini/attention.py`、`model.py`）
- **采样主注意力 KL 蒸馏**：针对稀疏 Indexer 离散 Top-K 不可微问题，设计项目自研的采样主注意力多头平均分布 KL 蒸馏目标驱动索引器学习。
- **Stable Tie-Breaking 防因果泄露**：使用 `argsort(..., stable=True)` 确定性破平局，消除 ReLU 索引同分时追加被掩码未来键引发的早期查询漂移。
- **流式增量状态机等价校验**：联合维护 2× 压缩 `Pending` 尾缓冲、SWA 局部窗口与 Engram 3-token 滚动哈希历史，在奇偶长度切分、窗口回绕及分层候选剪枝（`hierarchical_index`）下均与全序列前向严格等价。

---

## 一键核验与自动化测试

运行 `python -m v41_mini.verify --markdown` 可直接复现下列数值核验结果（CPU 约数秒完成）：

| 核验项目 | 实测结果 |
| --- | --- |
| 未来 Token 扰动因果隔离 `max_abs_diff` | `3.58e-07` |
| 标准 Prefill + 逐 Token Decode vs 全序列前向 `max_abs_diff` | `5.96e-07` |
| 分层索引（`hierarchical_index`）Prefill + Decode `max_abs_diff` | `4.17e-07` |
| `bounded_replay` 解码层跳过比例（`seq=24, swa_window=8`） | `66.7%`（`8/24`） |
| mHC 20 步 Sinkhorn 双随机行 / 列最大残差 | `1.42e-04` / `1.07e-06` |
| `.bfloat16()` 后 `routing_bias` 类型 / 转换误差 / `0.001` 步长误差 | `torch.float32` / `0.0e+00` / `0.0e+00` |
| 推理期 MoE 稀疏跳过 vs 稠密遍历 `max_abs_diff`（32+1 Top-4） | `0.0e+00`（单 Token CPU 提速约 `1.88×`） |

### 测试套件覆盖（87 项单测，CI 全量运行）

| 测试文件 | 验证重点 |
| --- | --- |
| `tests/test_model.py` | 因果隔离、奇偶压缩 Prefill/Decode 等价、`bounded_replay`、Packed 文档边界隔离、梯度检查点、mHC 与 Engram 增量寻址 |
| `tests/test_compact.py` | 0.5B 拓扑重映射、激活参数账本、Top-4 路由归一化与未选中专家零梯度 |
| `tests/test_optim.py` / `test_precision.py` | Muon/Sinkhorn/AdamW 更新规则、`routing_bias` FP32 保持与 BF16 训练收敛 |
| `tests/test_distributed_resume.py` | 2 进程 BF16 + DDP + ZeRO-1 + 梯度检查点断点续训 **0 误差一致** |
| `tests/test_dspark.py` | DSpark 参数量、主干梯度零泄露与教师强制无未来泄露 |
| `tests/test_verify.py` | 全规格账本、稀疏推理等价性与 `v41_mini.verify` 数值不变量 |
| `tests/test_data_guards.py` / `test_tokenizer.py` / `test_training.py` | SHA-256 绑定校验、Engram 规范化映射与端到端训练链路 |

---

## 快速开始

推荐 Python 3.12，先安装适合当前平台的 [PyTorch](https://pytorch.org/get-started/locally/)：

```bash
git clone https://github.com/Asterldz/deepseek-v4.1-flash-mini.git
cd deepseek-v4.1-flash-mini
python -m pip install -e '.[dev,data]'

# 查看 0.5B 完整参数与优化器分组账本（meta tensor，不占用显存/内存）
python -m v41_mini.inspect --config configs/v41_text_mini_500m.json

# 一键运行架构与数值核验报告
python -m v41_mini.verify --markdown

# 运行全部 87 项测试（含 2 进程 BF16 + ZeRO-1 断点续训校验）
V41_RUN_DISTRIBUTED_TESTS=1 python -m pytest -q
```

训练入口为 `python -m v41_mini.train --help`，语料准备与多卡启动脚本位于 [`scripts/`](scripts/)。

## 参考与许可

参考 [DeepSeek-V4.1-Flash 技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)。本项目为独立实现的教学与研究参考代码，不代表已验证官方级别模型能力。代码采用 [MIT License](LICENSE)，第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
