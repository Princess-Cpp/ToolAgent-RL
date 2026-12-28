# ToolAgent-SFT（Phase 1）

> 这是两阶段项目 **ToolAgent-SFT → ToolAgent-RL** 的 Phase 1 报告，原始项目名为 ToolAgent-SFT。Phase 2（RFT/DPO/GRPO、RL-val、ToolShift 与 0.8B 实验）见 [../README.md](../README.md) 和 [../REPORT.md](../REPORT.md)。本仓库的代码是 Phase 1 的超集；原独立目录归档在 `archive/ToolAgent-SFT`。

公开数据工具调用 **SFT** 与部署复现：xLAM 60k 抽样 1k → Qwen3.5-4B LoRA → 合并模型 → holdout 格式/合法率评测。

这是 Phase 1 的个人项目，目标是补上「公开数据、可复现训练、真实评测数字」的 SFT 证据；Phase 2 的 RL/GRPO 见同仓库的 ToolAgent-RL 报告。OpenCSR 是另一个独立开源项目，只作为 Agentic RL 系统阅读/Issue 贡献。

## 1. 数据

- 原数据集：[Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)（当前为 gated，需要登录接受协议）。
- 本次实际使用的公开镜像：[lockon/xlam-function-calling-60k](https://huggingface.co/datasets/lockon/xlam-function-calling-60k)，`gated=false`，文件 `xlam_function_calling_60k.json`，60,000 条，license **CC-BY-4.0**。
- 数据来源论文/管线：APIGen（Liu et al., arXiv:2406.18518）。使用时保留以上引用。
- 每条原始数据字段：`id / query / tools / answers`；`tools`、`answers` 是 JSON 字符串。`tools[].parameters` 是“参数名 → {type, description, required?, default?}”的扁平映射，需要转换成 OpenAI/Qwen 风格 JSON Schema。
- 一条样本转换为：

```text
system: You are a helpful assistant. Use the provided functions ...
user:   <query>
assistant: tool_calls=[{name, arguments}, ...]
tools: [{"type":"function","function":{name,description,parameters:{type:object,properties,required}}}]
```

- 本次配置：seed=42，先打乱 60k，再按 token 长度过滤，取 **1000** 条（900 train / 100 val），`max_sequence_length=2048`。实际扫描了前 1000 条，**全部 ≤ 2048**，`skipped={}`；token 长度 min/median/p95/max = **350 / 657 / 1174 / 1978**。过滤逻辑保留在 `prepare_data.py`，换 seed 或扩大样本时会剔除超长样本。
- 监督 token 数 min/median/p95/max = **23 / 72 / 140 / 1080**；multi-call 样本 **546 / 1000**；每条样本工具数 min/median/max = **1 / 3 / 8**。
- **assistant-only mask 校验**（`scripts/check_mask.py`）：验证非 assistant 的 system/user 区间全为 `-100`、assistant 区间全有 label、每个样本至少有一个被监督 token，且 Qwen 前缀渲染稳定。
  - train：900 行，assistant spans=900，context spans=900，总 token=623,286，被监督 token=71,780，failures=0，passed=true
  - val：100 行，assistant spans=100，context spans=100，总 token=68,529，被监督 token=7,913，failures=0，passed=true
- Qwen3.5 的模板会把工具说明放在 system，把 assistant 的 tool_calls 渲染成 `<tool_call>\n<function=...>\n<parameter=...>value</parameter>...`；训练目标就是这套 XML 格式。

## 2. 环境与模型

- GPU：RTX 4090 1×24GB（容器 `opencsr-rl-24g`，Paratera 并行智算云，西北三区）。
- 环境：Python 3.11.18；`torch 2.5.1+cu121`（CUDA available）；`transformers 5.14.1`；`peft 0.20.0`；`accelerate 1.15.0`。
- `accelerate` 必须固定在 1.15.0：新版 `accelerate` 要求 `torch>=2.6`，pip 可能为了满足依赖尝试升级 torch，导致与项目的 torch 2.5.1 环境不匹配；`peft` 固定 0.20.0。
- 基座模型：[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)，Apache-2.0，4B 语言模型 + 视觉编码器（多模态）；本项目只用文本工具调用数据。
- 本次模型资产：HF 仓库的 `config.json`/tokenizer/`model.safetensors.index.json`，与 ModelScope 的同版本两个 safetensors（ModelScope 下载速度更快）。两个权重文件的 SHA256 已核对：
  - `model.safetensors-00001-of-00002.safetensors`: `26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61`
  - `model.safetensors-00002-of-00002.safetensors`: `cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188`
- 容器里没有安装 Qwen3.5 的可选 fast path（`flash-linear-attention` / `causal-conv1d`），transformers 自动回退到 torch 实现；训练/生成可用，但速度不是最优。这一点在结果里作为真实环境记录。

## 3. 方法

- **数据**：`scripts/prepare_data.py` 做 xLAM → messages+tools 转换、长度过滤、固定 seed 切分、prefix-stable assistant mask 验证，并写 `data/processed/{train,val}.jsonl` 与 `manifest.json`。
- **训练**：`scripts/train_sft.py` 单卡 LoRA，`r=16, alpha=32, dropout=0.05`，`max_seq_len=2048`，**本次选定 50 个 optimizer steps**（原始 run 上限设为 100，在 checkpoint-50 后提前停止），`gradient_accumulation_steps=8`，有效 batch=8，学习率 `2e-4`，warmup=10。只更新 Qwen3.5 language_model 的 248 个 linear projection，视觉塔冻结，trainable params = **32,464,896 / 4,571,730,432 (0.7101%)**。
- **SFT loss**：仅 assistant token 计算 loss；利用 Qwen3.5 的 `logits_to_keep` 只对“被监督 label 的前一位”算 logits，避免在 248,320 词表上 materialize 全位置 logits。
- **保存 adapter**：本次选中 `outputs/lora_qwen3_5_4b/checkpoint-50`（第 50 步保存的 PEFT adapter）；原始 run 的 save 配置为 50/100 步，但在 50 步后提前停止。完整日志中 51–52 步保存在 `train_log_full.jsonl` 备查，选中的 `train_log.jsonl` / summary 只保留到第 50 步。
- **合并与部署**：`scripts/merge_adapter.py` 用 `PeftModel.merge_and_unload()` 合并 LoRA，保存 bf16 合并模型；`scripts/evaluate.py` 用 transformers 生成，**greedy decoding**，`max_new_tokens=256`。本环境没有启动 vLLM 服务；合并后的 HF 权重可供 vLLM 加载。
- **评测集**：100 条 val holdout（训练时从未参与更新），与训练使用同一套工具 schema。
- **指标定义**：
  - `format_pass_rate`：输出至少有一个合法的 `<tool_call>...</tool_call>` 块，且 `<tool_call>` 开标签数量 = 成功解析的块数（所有块 well-formed）。
  - `legal_rate`：format pass 且至少有一个预测调用；每个调用的 function name 都在当前题工具列表中、必要参数齐全、无未知参数、参数值可被转换成 schema 类型（optional 参数可以省略）。由于 xLAM 工具卡会把数值字段标成 `int` 但 gold/default 是 float，integer/number 在 legality 中兼容处理。
  - `call_legal_rate`：所有预测调用中合法的比例。
  - `tool_name_exact_rate`：预测的 function name 多重集 == gold 的 function name 多重集。
  - `tool_call_exact_rate`：最严格的 schema-typed exact：所有调用合法，且 (name + 按工具 schema 类型化的 arguments) 多重集 == gold；要求可选的 gold 参数也全部正确。
  - `tool_call_exact_semantic_rate`：语义 exact：按 gold/API 类型归一化后再比较（例如 gold 为 bool 时接受 `True`/`False`，gold 为 float 时接受 `65`/`65.0` 数值相等，嵌套 list/dict 递归比较）。它用于处理 xLAM 工具卡类型标注噪声；strict 指标仍保留作对照。

## 4. 复现

```bash
# 数据（原版 gated，用公开镜像）
HF_ENDPOINT=https://hf-mirror.com \
  hf download lockon/xlam-function-calling-60k xlam_function_calling_60k.json \
  --repo-type dataset --local-dir data/raw

# 构造数据 + mask 校验
python scripts/prepare_data.py \
  --raw data/raw/xlam_function_calling_60k.json \
  --tokenizer /path/to/Qwen3.5-4B \
  --out-dir data/processed --num-samples 1000 --val-size 100 \
  --max-seq-len 2048 --seed 42

python scripts/check_mask.py \
  --tokenizer /path/to/Qwen3.5-4B \
  --train data/processed/train.jsonl --val data/processed/val.jsonl \
  --max-seq-len 2048 --out logs/mask_check.json

# 单卡 LoRA SFT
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
# 本次真实 run 以 --max-steps 100 启动，在 checkpoint-50 后提前停止；
# 上面 50 步命令可复现所选模型（原始 run 的完整记录见 train_log_full.jsonl）。

# 合并 adapter + holdout 评测
python scripts/merge_adapter.py \
  --base-model /path/to/Qwen3.5-4B \
  --adapter outputs/lora_qwen3_5_4b/checkpoint-50 \
  --output-dir outputs/merged_qwen3_5_4b

python scripts/evaluate.py \
  --model-path /path/to/Qwen3.5-4B \
  --data data/processed/val.jsonl \
  --output outputs/eval/base_metrics.json \
  --predictions outputs/eval/base_predictions.jsonl \
  --max-new-tokens 256 --batch-size 4

python scripts/evaluate.py \
  --model-path outputs/merged_qwen3_5_4b \
  --data data/processed/val.jsonl \
  --output outputs/eval/sft_metrics.json \
  --predictions outputs/eval/sft_predictions.jsonl \
  --tokenizer /path/to/Qwen3.5-4B \
  --max-new-tokens 256 --batch-size 4
```

依赖见 `requirements.txt`；测试见 `tests/test_core.py`（6 项单测，覆盖 schema 转换、XML 解析、合法性、strict/semantic exact 指标和 xLAM 类型噪声场景）。

## 5. 实跑结果

> 以下为容器 `opencsr-rl-24g` 上选定 checkpoint-50 的真实结果；原始日志在 `logs/train_sft.log`、`outputs/lora_qwen3_5_4b/train_log.jsonl`、`outputs/lora_qwen3_5_4b/training_summary.json`，评测在 `outputs/eval/`。

- 训练：**50 optimizer steps**，effective batch 8；trainable params 32,464,896 / 4,571,730,432 (0.7101%)；最后 10 步平均 train loss **0.0124**；step 50 的 val loss **0.0110**；峰值显存 allocated/reserved **10.61 / 10.69 GB**；平均每步 **18.93s**；训练+验证共 **982.7s（约 16.4 分钟）**；GPU RTX 4090 24GB。原始 run 以 `--max-steps 100` 启动，在 checkpoint-50 后提前停止。
- 合并：`PeftModel.merge_and_unload()`，合并模型保存到 `outputs/merged_qwen3_5_4b`，合并耗时约 70s；base 与 merged 均可在 24GB 卡上加载。
- 评测：**100 条 holdout**，greedy 解码，`max_new_tokens=256`，batch=4，同一套 prompt/tools：

| metric | base | SFT (merged) | delta |
|---|---:|---:|---:|
| format_pass_rate | 1.000 | 1.000 | 0 |
| legal_rate | 1.000 | 1.000 | 0 |
| call_legal_rate | 1.000 | 1.000 | 0 |
| tool_name_exact_rate | 0.990 | 1.000 | +0.010 |
| tool_call_exact_rate (strict schema-typed) | 0.600 | 0.670 | +0.070 |
| tool_call_exact_semantic_rate (语义归一化) | 0.750 | 0.850 | +0.100 |
| mean_predicted_calls | 1.71 | 1.72 | +0.01 |
| mean_gold_calls | 1.72 | 1.72 | 0 |

- 单元测试：`tests/test_core.py` 6 passed。
- 观察：base Qwen3.5-4B 本身 format/legal 已 100%，SFT 的增益主要在 **tool name exact（+1pp）和完整 tool-call/参数 exact（strict +7pp，semantic +10pp）**；SFT 没有在 format/legal 上“提升”，因为已经饱和。100 条 holdout 的 7–10pp 差值还需要多 seed/更大评测集验证，不能外推成通用结论。
- xLAM 工具卡存在类型噪声（`timezone.lng` 标 integer 但 gold 是 float；`generate_random_string.uppercase` 标 string 但 gold 是 bool）。因此 legality 对 integer/number 做兼容，exact 同时报告 strict schema-typed 与 semantic（按 gold/API 类型归一化）两种口径。

## 6. 局限

- 只用了 xLAM 的 1k 子集、1 个 seed、100 条 holdout、50 步；不是 BFCL 级别的系统评测，也不是多 seed/置信区间实验；没有 vLLM 吞吐对比（当前评测走 transformers，合并后的 HF 权重可供 vLLM 加载，但本环境没有起 vLLM 服务）。
- 只做单轮 tool-call 预测；没有 tool response 回灌、多轮/多 Agent、过程奖励或 RL。它证明的是 SFT 数据构造、assistant mask、LoRA 训练、adapter 合并、部署与可复现指标这条链路；RL/GRPO 由 Phase 2 的 ToolAgent-RL 承担，OpenCSR 只作为源码分析与 Issue/fork 修复的补充。
- 数据为合成 function-calling 数据；原始数据 license 为 CC-BY-4.0，原始仓库 gated，本次使用公开镜像，需保留 APIGen 引用。
- transformers 回退 torch 实现，训练速度与显存不是最优；未安装 Qwen3.5 fast path（`flash-linear-attention` / `causal-conv1d`）。
- 基座 Qwen3.5-4B 本身工具调用能力较强，format/legal 在 100 条 holdout 上已经饱和；SFT 的增益主要体现在完整参数 exact。100 条 holdout 样本量小，SFT 指标提升应视为初步信号。
- xLAM 的 `tools[].parameters[].type` 存在与 default/gold 不一致的情况；严格按 declared schema 合法率会误伤正确预测，因此项目明确区分 strict/semantic exact，并在 README 中记录该数据质量问题。

## 7. 踩坑与证据支撑

本页把 SFT 阶段的坑分成“代码可验证”“文档有记录”“原始产物缺失”三档，避免把历史记录说成可复现证据。

| 坑 / 结论 | 代码或文档支撑 | 当前证据状态 |
|---|---|---|
| `accelerate` 最新版要求 torch>=2.6，会破坏 torch 2.5.1 环境 | `requirements.txt` 固定 `torch==2.5.1+cu121`、`accelerate==1.15.0`、`peft==0.20.0`；本节第 2 节有记录 | 版本 pin 可查；原始安装报错日志未归档 |
| 未安装 Qwen3.5 fast path，transformers 回退 torch 实现 | 本节第 2、6 节 | 无原始训练日志 |
| 只监督 assistant span，前缀必须稳定 | `toolagent/data.py` 的 `tokenize_conversation()`；`scripts/check_mask.py`；`tests/test_core.py` | 代码和校验规则可运行；原始 `mask_check.json` 未归档 |
| `logits_to_keep` 只计算被监督位置前一位的 logits | `toolagent/training.py` 的 `assistant_only_sparse_loss()` | 代码可查 |
| LoRA 只加在 language_model，视觉塔冻结 | `toolagent/training.py` 的 `discover_lora_target_modules()`；`scripts/train_sft.py` | 代码可查；模型权重不可公开分发 |
| xLAM 工具卡有 int/float/bool 类型噪声 | `toolagent/schema.py` 的 `_coerce_scalar()`；本文档第 5 节 | 代码与测试可查 |
| 提前停在 checkpoint-50，日志/summary 需对齐到 50 | 本文档第 3、4、5 节；`train_log_full.jsonl` 的说明 | 原始 logs 未归档 |
| SFT 指标与 4B 汇总结果 | 本文档第 5 节；`README.md` / `REPORT` | 原始 `outputs/eval` 未随本地归档；完整产物在共享存储/需要复跑 |

**证据强度**

- **强**：代码、单测、`check_mask.py` 的规则、XML parser；可以直接在 GitHub 上读。
- **中**：本页记录、`README.md`、`REPORT` 的历史 run 记录；说明当时如何做，但不是独立复现。
- **弱/缺失**：原始训练日志、`outputs`、`logs`、`mask_check.json`、安装日志。原容器已释放；如果共享存储里没有保留，这些只能重跑。

**可复现路径**：按第 4 节重新生成 `data/processed` 和 `logs/mask_check.json`，再跑 50-step SFT 与 `merge_adapter`；数据、模型和输出目录不在公开仓库中。
