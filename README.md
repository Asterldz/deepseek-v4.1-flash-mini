# DeepSeek-V4.1-Flash-Mini

[![CPU tests](https://github.com/Asterldz/deepseek-v4.1-flash-mini/actions/workflows/tests.yml/badge.svg)](https://github.com/Asterldz/deepseek-v4.1-flash-mini/actions/workflows/tests.yml)

[English](README.en.md) · [MIT License](LICENSE)

基于 DeepSeek-V4.1-Flash 架构设计的小参数文本模型 PyTorch 实现，默认主干约 **0.5B（501,539,072 参数，激活矩阵参数约 102.5M）**，用于架构研究与训练实验。

非官方实现，与 DeepSeek-AI 无隶属关系。当前提供模型、优化器、训练与验证代码，不包含预训练权重。

## 架构说明

核心机制参考 DeepSeek-V4.1-Flash，本项目重点在于这些机制的小参数适配、组合实现与数值验证。

```mermaid
flowchart LR
    A[Token Embedding] --> B[4 mHC Streams]
    B --> C[12 Causal Encoder Blocks]
    C --> D[12 Causal Decoder Blocks]
    D --> E[Collapse + RMSNorm]
    E --> F[LM Head]
```

### 1. CED：分段组织上下文计算

24 层采用 **12+12 因果编码器—解码器分段**，隐藏维度 640。前半段组织压缩记忆，后半段围绕共享的全局 KV 进行检索与复用；两段均保持因果约束。

标准路径让每个 token 经过全部 24 层。另实现可选 `bounded_replay`：全量输入经过编码器并构建边界 KV，仅将尾部窗口送入解码器。这是一条默认关闭的近似 prefill 路径，新增 token 的 decode 仍经过全部层。

### 2. CSA2：压缩、稀疏检索与跨层共享

注意力同时使用**局部 SWA 窗口＋稀疏选择的全局 KV**，并在同一带可学习 sink 的 softmax 中计算权重。全局记忆在编码器侧采用 2 倍门控压缩，解码器侧倍率为 1；跨层职责拆分为：

| 层类型 | 工作 |
|---|---|
| Full | 构建全局 KV 与索引键，并选择可见条目 |
| Reindex | 共享已有 KV，重新计算条目选择 |
| Reuse | 共享已有 KV 和选择结果 |

默认 0.5B 配置的 24 层包含 2 层 SWA、4 层 Full、4 层 Reindex 和 14 层 Reuse。稀疏索引器在训练阶段采用采样主注意力多头平均分布的 KL 损失，并使用 `argsort(..., stable=True)` 避免 ReLU 同分导致未来键影响早期查询。推理缓存同时维护 2 倍压缩的 `Pending` 尾缓冲、SWA 局部窗口与 Engram 历史，保证奇偶长度下增量 decode 与全序列前向一致。

### 3. MoE：专家容量与每 token 激活量分离

每层包含 **32 个路由专家＋1 个共享专家**，每 token 激活 Top-4 路由专家，共享专家始终参与计算。路由采用 `sqrt(softplus)` 评分、选中权重归一化与负载校正偏置，专家内部使用限幅 SwiGLU。

训练阶段遍历所有专家以保持 DDP 梯度图一致；推理阶段（`eval` / `no_grad`）仅计算被选中的专家，与全遍历结果完全一致。当前仍为 PyTorch 参考实现，长周期 GPU 训练前需替换为 Grouped GEMM。

### 4. Single-Pass mHC：多流残差连接

将残差表示扩展为 **4 条流**，通过可学习映射完成流间读取、混合与写入。混合矩阵使用 **20 次 Sinkhorn 迭代**近似归一化为双随机矩阵，注意力和 MoE 子层分别接入该机制。

### 5. Engram：离散模式记忆通路

两个 Engram 模块对 **2/3/4-gram** 做确定性多头素数桶哈希查表，再通过上下文门控将检索值注入残差流。词表映射按 NFKC/NFD 规范化，并以 SHA-256 指纹与分词器和数据集绑定。哈希寻址由本项目自行定义，不与官方权重兼容。

## 规格与小参数适配

| 配置 | 分段层数 | 维度 | 专家 | 总参数量 | 激活矩阵参数（不含查表） | Engram 查表 | 可选 DSpark |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [`v41_text_mini_172m.json`](configs/v41_text_mini_172m.json) | 12+12 | 512 | 16+1 (Top-4) | 171,511,120 | 63,335,184 | 6,464,064 | 21,132,602 |
| [`v41_text_mini_500m.json`](configs/v41_text_mini_500m.json) | 12+12 | 640 | 32+1 (Top-4) | 501,539,072 | 102,514,368 | 6,464,064 | 61,708,832 |
| [`v41_text_mini.proposal.json`](configs/v41_text_mini.proposal.json) | 20+20 | 1024 | 16+1 (Top-2) | 1,006,125,424 | 261,295,472 | 50,672,640 | 77,457,874 |

可选三层 **DSpark** 复用主干词嵌入与输出头（显式截断主干梯度），提供草稿预测、Markov 修正与接受置信度训练接口；完整推测解码尚未接入生成 CLI。

## 优化器与训练验证

- **混合优化器（`v41_mini/optim.py`）**：兼容 `ZeroRedundancyOptimizer`（ZeRO-1）整参数分片。按参数角色分组：2D 权重走 Muon（5 步 Newton-Schulz，`q_up` 与 `indexer.query` 按头展开正交化，0.5B 下占 453.1M）；Embedding、LM Head、Engram 与 Markov 表走 Sinkhorn（11 步行列归一化，占 48.4M）；1D 参数与门控走 AdamW（占 48.8K）。
- **BF16 精度保护（`v41_mini/experts.py`、`optim.py`）**：重写 `MoE._apply` 将 `routing_bias` 固定在 FP32，避免小步长负载均衡更新在 BF16 精度下丢失；重写优化器反序列化以保留 FP32 master 权重与动量状态。
- **分布式断点续训（`v41_mini/train.py`、`tests/test_distributed_resume.py`）**：包含数据 SHA-256 校验、每卡 RNG 恢复与原子检查点替换。双进程 BF16 + DDP + ZeRO-1 + 梯度检查点续训测试验证中断前后权重与优化器状态误差为 0。

测试套共 **87 项**（CI 中开启 `V41_RUN_DISTRIBUTED_TESTS=1` 全量运行），覆盖因果性、奇偶压缩增量 decode、`bounded_replay`、packed 文档隔离、混合优化器、BF16 精度保护、DSpark 梯度截断与双进程续训。

## 快速开始

建议 Python 3.12，先安装适合运行平台的 [PyTorch](https://pytorch.org/get-started/locally/)：

```bash
git clone https://github.com/Asterldz/deepseek-v4.1-flash-mini.git
cd deepseek-v4.1-flash-mini
python -m pip install -e '.[dev,data]'

# 使用 meta tensor 检查完整结构、参数量与优化器分组（不分配权重）
python -m v41_mini.inspect --config configs/v41_text_mini_500m.json

# 运行因果性、增量缓存等价与 BF16 数值核验
python -m v41_mini.verify --markdown

# 运行全部测试（含双进程 BF16 + ZeRO-1 断点续训）
V41_RUN_DISTRIBUTED_TESTS=1 python -m pytest -q
```

训练入口为 `python -m v41_mini.train --help`，数据处理与启动脚本位于 [`scripts/`](scripts/)。这些实现不代表已验证官方级别的模型能力或性能。

## 参考与许可

参考 [DeepSeek-V4.1-Flash 技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)。项目采用 [MIT License](LICENSE)，第三方材料与依赖遵循各自许可，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
