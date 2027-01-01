# 实验详细步骤（Phase 1：SFT + LoRA）

本文档按顺序说明 Phase 1 的数据下载、数据构造、mask 校验、LoRA SFT、adapter 合并和 holdout 评测。

> 适用范围：`ToolAgent-RL` 中 `ToolAgent-SFT → ToolAgent-RL` 的 SFT 阶段。  
> 所有 `/path/to/Qwen3.5-4B` 都要替换成本机或共享存储里的真实 Qwen3.5-4B 目录。  
> 命令按 Linux/Bash 写；Windows PowerShell 的环境变量写法见各节注释。  
> 公开仓库不包含模型权重、原始 `outputs/`、`logs/` 和 processed data；运行本文命令会在本地生成。

## 0. 环境

```text
Python 3.11.18
torch==2.5.1+cu121
transformers==5.14.1
peft==0.20.0
accelerate==1.15.0
```

安装依赖：

```bash
pip install -r requirements.txt
```

注意：新版 `accelerate` 要求 `torch>=2.6`，pip 可能为了满足依赖尝试升级 torch；本项目把直接依赖 pin 在已验证版本，避免破坏 `torch 2.5.1+cu121`。

## 1. 下载原始 xLAM 数据

```bash
HF_ENDPOINT=https://hf-mirror.com \
  hf download lockon/xlam-function-calling-60k xlam_function_calling_60k.json \
  --repo-type dataset --local-dir data/raw
```

- `HF_ENDPOINT`：使用 Hugging Face 镜像；
- `lockon/xlam-function-calling-60k`：公开镜像；
- `--repo-type dataset`：数据集仓库；
- `--local-dir data/raw`：下载到 `data/raw/xlam_function_calling_60k.json`；
- 原版 `Salesforce/xlam-function-calling-60k` 是 gated 的；镜像不需要申请权限，但数据仍按 CC-BY-4.0 使用并保留 APIGen 引用。

PowerShell：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
hf download lockon/xlam-function-calling-60k xlam_function_calling_60k.json `
  --repo-type dataset --local-dir data/raw
```

## 2. 构造 SFT 数据

```bash
python scripts/prepare_data.py \
  --raw data/raw/xlam_function_calling_60k.json \
  --tokenizer /path/to/Qwen3.5-4B \
  --out-dir data/processed --num-samples 1000 --val-size 100 \
  --max-seq-len 2048 --seed 42
```

| 参数 | 含义 |
|---|---|
| `--raw` | 上一步下载的原始 JSON；必须是 list |
| `--tokenizer` | **本地 tokenizer 目录**，不是模型权重；脚本设置了 `local_files_only=True` |
| `--out-dir` | 输出 `train.jsonl`、`val.jsonl`、`manifest.json` |
| `--num-samples 1000` | 目标接受 1000 条；会先 shuffle，跳过构建/模板/超长/mask 错误 |
| `--val-size 100` | 100 条 val，剩余 900 条 train |
| `--max-seq-len 2048` | 超长样本会被**跳过**，不是截断 |
| `--seed 42` | 采样 shuffle 的 seed；切分使用 `seed+1` |

产物：

```text
data/processed/train.jsonl   # 900 行
data/processed/val.jsonl     # 100 行
data/processed/manifest.json
```

说明：`prepare_data.py` 会逐条调用 `tokenize_conversation()`，在构造过程中捕获 mask 错误；正式的独立 mask 审计在下一步。

## 3. 校验 assistant-only mask

```bash
python scripts/check_mask.py \
  --tokenizer /path/to/Qwen3.5-4B \
  --train data/processed/train.jsonl --val data/processed/val.jsonl \
  --max-seq-len 2048 --out logs/mask_check.json
```

该脚本检查：

- `train_on=true` 的 span 必须是 assistant，且 label 全非 `IGNORE_INDEX`；
- `train_on=false` 的 span 不能是 assistant，且 label 全为 `IGNORE_INDEX`；
- 每条样本至少有一个 supervised token。

预期输出（本项目参考值）：

```text
train: 900 rows, assistant_spans=900, context_spans=900,
       total_tokens=629,737, supervised_tokens=71,780,
       failures=0, passed=true

val:   100 rows, assistant_spans=100, context_spans=100,
       total_tokens=69,353, supervised_tokens=7,913,
       failures=0, passed=true
```

- `assistant_spans` / `context_spans` 是 **span 数**，不是 token 数；
- `total_tokens` 是 tokenize 后所有输入 token 的总数；
- `supervised_tokens` 是 label 非 `IGNORE_INDEX`、真正参与 loss 的 token；
- `failures=0`、`passed=true` 表示这次 mask 校验通过；脚本返回码 0 表示通过，1 表示失败。

## 4. 单卡 LoRA SFT

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TOKENIZERS_PARALLELISM=false \
python scripts/train_sft.py \
  --model-path /path/to/Qwen3.5-4B \
  --train-file data/processed/train.jsonl --val-file data/processed/val.jsonl \
  --output-dir outputs/lora_qwen3_5_4b \
  --max-seq-len 2048 --max-steps 50 --gradient-accumulation-steps 8 \
  --learning-rate 2e-4 --warmup-steps 10 \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --eval-every 50 --save-steps 50 --seed 42
```

| 参数 | 含义 |
|---|---|
| `--model-path` | 本地 Qwen3.5-4B 权重目录 |
| `--train-file` / `--val-file` | 900/100 条 JSONL |
| `--output-dir` | 输出 adapter、训练日志和 summary |
| `--max-seq-len 2048` | 与构造数据一致 |
| `--max-steps 50` | 50 个 optimizer steps |
| `--gradient-accumulation-steps 8` | 梯度累积 8 步；DataLoader batch size=1，所以 effective batch=8 |
| `--learning-rate 2e-4` | AdamW 学习率 |
| `--warmup-steps 10` | 前 10 步 warmup |
| `--lora-r 16` | LoRA rank |
| `--lora-alpha 32` | LoRA alpha |
| `--lora-dropout 0.05` | LoRA dropout |
| `--eval-every 50` | 第 50 步 eval val loss |
| `--save-steps 50` | 第 50 步保存 `checkpoint-50` |
| `--seed 42` | 随机种子 |

训练只对 Qwen3.5 language_model 中的 248 个 linear projection 加 LoRA；视觉编码器冻结。trainable params 约 **32,464,896 / 4,571,730,432（0.71%）**。

原始真实 run 以 `--max-steps 100` 启动，在 checkpoint-50 后提前停止；上面的 50 步命令可复现选中的 `checkpoint-50`，但不会产生原始 run 的 51–52 步记录（完整记录在 `train_log_full.jsonl`）。

PowerShell 环境变量：

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:TOKENIZERS_PARALLELISM = "false"
```

## 5. 合并 LoRA adapter

```bash
python scripts/merge_adapter.py \
  --base-model /path/to/Qwen3.5-4B \
  --adapter outputs/lora_qwen3_5_4b/checkpoint-50 \
  --output-dir outputs/merged_qwen3_5_4b
```

### 5.1 命令做什么

1. 加载 Qwen3.5-4B 基座；
2. 用 `PeftModel.from_pretrained()` 加载 LoRA adapter；
3. 调用 `merge_and_unload()` 将 LoRA 权重合并进基座；
4. 以 `bfloat16` 保存完整模型（`safe_serialization=True`）；
5. 保存 tokenizer；
6. 写入 `merge_manifest.json`。

输出目录包含合并后的完整模型、tokenizer 和 `merge_manifest.json`。**这条命令本身不做 holdout 评测**，评测是下一步。

### 5.2 LoRA 合并到底合并了什么

LoRA 不是“给模型加了一层”，而是给多个被 target 的线性层各加一个**并行低秩分支**：

```text
              ┌─ W x ─────────────┐
x ────────────┤                  ├─→ y
              └─ LoRA(x) ────────┘
```

对一个线性层，原始权重是 `W`，LoRA 学习两个小矩阵：

```text
A: r × k
B: d × r
```

前向变为：

```text
y = W x + (alpha / r) * B A x
```

其中本项目 `r=16`、`alpha=32`，所以缩放系数为 `alpha/r = 2`。`lora_dropout` 只在训练时使用；`bias="none"`，没有额外 bias 要合并。

合并时，对**每个被 target 的线性层**做：

```text
W_i' = W_i + (alpha / r) * B_i A_i
```

注意：

- 不是只改最后一层；
- 不是只改 `lm_head`；
- 是 248 个 language_model linear projection 各自把 `B_i A_i` 加回自己的 `W_i`；
- 视觉塔没有 LoRA，权重不变；
- 合并后模型层数不变，不增加顺序层；
- 合并后不再需要 PEFT adapter，普通 `AutoModel` / vLLM 可以直接加载；
- 数学上等价于 base + adapter；bf16 合并会有少量数值舍入误差。

## 6. 评测 base 与 SFT

### 6.1 评 base

```bash
python scripts/evaluate.py \
  --model-path /path/to/Qwen3.5-4B \
  --data data/processed/val.jsonl \
  --output outputs/eval/base_metrics.json \
  --predictions outputs/eval/base_predictions.jsonl \
  --max-new-tokens 256 --batch-size 4
```

- `--model-path`：基座模型，不是 merged；
- `--data`：100 条 val；
- `--output`：汇总指标；
- `--predictions`：逐样本预测；
- `--max-new-tokens 256`：最多生成 256 个新 token；
- `--batch-size 4`：单卡 24GB 评测；
- `--tokenizer` 不传时默认使用 `--model-path` 下的 tokenizer；
- 使用 transformers 的 **greedy decoding**（每步选择概率最高的 token，不做随机采样），不是 vLLM。

### 6.2 评 SFT（合并后的模型）

```bash
python scripts/evaluate.py \
  --model-path outputs/merged_qwen3_5_4b \
  --data data/processed/val.jsonl \
  --output outputs/eval/sft_metrics.json \
  --predictions outputs/eval/sft_predictions.jsonl \
  --max-new-tokens 256 --batch-size 4
```

merged 目录保存了 tokenizer；如果目录里没有 tokenizer，再加：

```bash
--tokenizer /path/to/Qwen3.5-4B
```

## 7. 产物检查

```text
data/raw/xlam_function_calling_60k.json
data/processed/train.jsonl
data/processed/val.jsonl
data/processed/manifest.json
logs/mask_check.json
outputs/lora_qwen3_5_4b/checkpoint-50/
outputs/lora_qwen3_5_4b/train_log.jsonl
outputs/lora_qwen3_5_4b/training_summary.json
outputs/merged_qwen3_5_4b/
outputs/eval/base_metrics.json
outputs/eval/base_predictions.jsonl
outputs/eval/sft_metrics.json
outputs/eval/sft_predictions.jsonl
```

## 8. 常见坑

- `--tokenizer` / `--model-path` 是本地目录，不是 `/path/to/...` 占位符；两个脚本都使用 `local_files_only=True`。
- `--max-seq-len` 必须在 prepare、check_mask、train、eval 之间保持一致。
- `--max-steps 50` 是复现 checkpoint-50 的命令；原始 run 是 100 步早停，日志口径要区分。
- `merge_adapter.py` 只合并，不评测；不要看到命令注释里的“holdout 评测”就以为已经评了。
- 合并后模型比 LoRA adapter 大很多；它不增加层数，只是把每个 target linear 的 `B A` 加回 `W`。
- 没有安装 Qwen3.5 fast path（`flash-linear-attention` / `causal-conv1d`）时会回退 torch 实现，速度不是最优。
- 公开仓库不包含模型权重、outputs、logs 和 processed data；不要把“代码归档”当成“运行产物归档”。

## 相关文档

- [PHASE1_SFT.md](PHASE1_SFT.md)
- [REPORT.md](../REPORT.md)
- [TERMS_NOTES.md](../TERMS_NOTES.md)
