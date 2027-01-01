# ToolAgent-SFT（Phase 1）

> 这是两阶段项目 **ToolAgent-SFT → ToolAgent-RL** 的 Phase 1 报告，原始项目名为 ToolAgent-SFT。Phase 2（RFT/DPO/GRPO、RL-val、ToolShift 与 0.8B 实验）见 [../README.md](../README.md) 和 [../REPORT.md](../REPORT.md)。本仓库的代码是 Phase 1 的超集；原独立目录归档在 `archive/ToolAgent-SFT`。
>
> **修订说明（2027-01-01）：** 4B SFT 已用修复后的 xLAM schema 转换器重跑。旧的 base 75 / SFT 85（xLAM semantic）已被 **base 78 / SFT 84** 取代；旧的 75→85 提升幅度不能继续引用。仓库的 Phase 1 数据与训练入口仍可用，但公开结果以本表为准。

公开数据工具调用 **SFT** 与部署复现：xLAM 60k 抽样 1k → Qwen3.5-4B LoRA → 合并模型 → holdout 格式/合法率评测。

这是 Phase 1 的个人项目，目标是补上「公开数据、可复现训练、真实评测数字」的 SFT 证据；Phase 2 的 RL/GRPO 见同仓库的 ToolAgent-RL 报告。OpenCSR 是另一个独立开源项目，只作为 Agentic RL 系统阅读/Issue 贡献。

## 1. 数据

- 原数据集：[Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)（当前为 gated，需要登录接受协议）。
- 本次实际使用的公开镜像：[lockon/xlam-function-calling-60k](https://huggingface.co/datasets/lockon/xlam-function-calling-60k)，`gated=false`，文件 `xlam_function_calling_60k.json`，60,000 条，license **CC-BY-4.0**。
- 数据来源论文/管线：APIGen（Liu et al., arXiv:2406.18518）。使用时保留以上引用。
- 每条原始数据字段：`id / query / tools / answers`；`tools`、`answers` 是 JSON 字符串。`tools[].parameters` 是“参数名 → {type, description, required?, default?}”的扁平映射，需要转换成 OpenAI/Qwen 风格 JSON Schema。
- 官方 gated 文件与公开镜像核对：官方 `xlam_function_calling_60k.json`（60,000 条，96,116,570 字节）的 SHA256 为 `4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6`，与 `lockon` 镜像文件元数据中的 LFS SHA256 一致，说明两份原始数据内容相同。
- 原始 `tools[].parameters` 不能直接当作 JSON Schema 使用：像 `type`、`format` 这样的真实参数名会与 JSON Schema 关键字冲突。官方 Discussion #11 中的 5,395 条 JSON Schema 报错属于这类格式兼容问题；正确转换时应把参数放进 `properties`，不能重命名真实 API 参数名。该问题与本项目的 `type/default/gold` 类型不一致不是同一件事。
- 官方 60k 的 `parameters` 实际只有 `description / type / default`，并不含数据集卡所描述的 `required` 字段。当前转换器的推断规则是：显式 `required` 优先；否则没有 `default`、且 `type` 中不含 `optional` 或 `default` 限定词的参数视为 required。按官方 60k 全量统计，这条推断使 92,168 / 362,482 个参数（25.43%）成为 required；因此它会改变 legality 与训练输入。
- xLAM 不包含零工具调用（relevance / 拒答）样本；维护者建议单独构造。当前项目未训练或评测拒答能力。
- 一条样本转换为：

```text
system: You are a helpful assistant. Use the provided functions ...
user:   <query>
assistant: tool_calls=[{name, arguments}, ...]
tools: [{"type":"function","function":{name,description,parameters:{type:object,properties,required}}}]
```

- 本次配置：seed=42，先打乱 60k，再按 token 长度过滤，取 **1000** 条（900 train / 100 val），`max_sequence_length=2048`。修复后数据实际扫描前 1000 条，**全部 ≤ 2048**，`skipped={}`；token 长度 min/median/p95/max = **352 / 664 / 1175 / 1978**。过滤逻辑保留在 `prepare_data.py`，换 seed 或扩大样本时会剔除超长样本。
- 监督 token 数 min/median/p95/max = **23 / 72 / 140 / 1080**；multi-call 样本 **546 / 1000**；每条样本工具数 min/median/max = **1 / 3 / 8**。
- **assistant-only mask 校验**（`scripts/check_mask.py`）：验证非 assistant 的 system/user 区间全为 `-100`、assistant 区间全有 label、每个样本至少有一个被监督 token，且 Qwen 前缀渲染稳定。
  - train：900 行，assistant spans=900，context spans=900，总 token=629,737，被监督 token=71,780，failures=0，passed=true
  - val：100 行，assistant spans=100，context spans=100，总 token=69,353，被监督 token=7,913，failures=0，passed=true
- Qwen3.5 的模板会把工具说明放在 system，把 assistant 的 tool_calls 渲染成 `<tool_call>\n<function=...>\n<parameter=...>value</parameter>...`；训练目标就是这套 XML 格式。

## 2. 环境与模型

- GPU：原始 Phase 1 使用 RTX 4090 1×24GB（容器 `opencsr-rl-24g`，Paratera 并行智算云，西北三区）；2027-01-01 修复后的 4B SFT 重跑在 RTX 3090 1×24GB 上完成。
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
  - `legal_rate`：format pass 且至少有一个预测调用；每个调用的 function name 都在当前题工具列表中、必要参数齐全、无未知参数、参数值可被转换成 schema 类型。required 字段来自显式字段，若缺失则按“无 default 且无 optional/default 限定词”推断；`optional` 参数可以省略。由于 xLAM 工具卡中存在 `int` 字段的 gold 为 float（如 `timezone.lat/lng`）、default 为数字字符串的情况，integer/number 在 legality 中兼容处理。
  - `call_legal_rate`：所有预测调用中合法的比例。
  - `tool_name_exact_rate`：预测的 function name 多重集 == gold 的 function name 多重集。
  - `tool_call_exact_rate`：最严格的 schema-typed exact：所有调用合法，且 (name + 按工具 schema 类型化的 arguments) 多重集 == gold；要求可选的 gold 参数也全部正确。
  - `tool_call_exact_semantic_rate`：语义 exact：按 gold/API 类型归一化后再比较（例如 gold 为 bool 时接受 `True`/`False`，gold 为 float 时接受 `65`/`65.0` 数值相等，嵌套 list/dict 递归比较）。它用于处理 xLAM 工具卡类型标注噪声；strict 指标仍保留作对照。

## 4. 复现

> 逐条命令和参数解释见 [EXPERIMENT_STEPS.md](EXPERIMENT_STEPS.md)。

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

依赖见 `requirements.txt`；测试见 `tests/test_core.py`（9 项单测，覆盖 schema 转换、XML 解析、合法性、strict/semantic exact 指标和 xLAM 类型噪声场景）。

## 5. 实跑结果

> 以下为 2027-01-01 用修复后的 xLAM 转换器重跑后的 4B 结果；旧 4090 训练日志和旧评测保留在旧 `outputs/` 作为审计，不用于当前数字。

- 训练：修复后的 900/100 SFT 数据，**50 optimizer steps**，LoRA r=16/alpha=32，effective batch 8；step 50 的 val loss **0.01175**；训练+验证共 **941.3s**（RTX 3090 24GB）。旧的 50 步、4090、16.4 分钟记录对应 pre-fix 数据，不能与新结果混用。
- 合并/评测：修复后 `checkpoint-50`；base 与 SFT 均在同一套修复后 prompt/tools 上评测；**100 条 holdout**，greedy decoding，`max_new_tokens=256`，batch=4。

| metric | base | SFT | delta |
|---|---:|---:|---:|
| format_pass_rate | 1.000 | 1.000 | 0 |
| legal_rate | 1.000 | 0.990 | −0.010 |
| call_legal_rate | 1.000 | 0.994 | −0.006 |
| tool_name_exact_rate | 0.990 | 1.000 | +0.010 |
| tool_call_exact_rate (strict schema-typed) | 0.740 | 0.800 | +0.060 |
| tool_call_exact_semantic_rate (语义归一化) | 0.780 | 0.840 | +0.060 |
| mean_predicted_calls | 1.71 | 1.72 | +0.01 |
| mean_gold_calls | 1.72 | 1.72 | 0 |

- 单元测试：`tests/test_core.py` 9 passed。
- 观察：修复后 base Qwen3.5-4B 的 format 仍为 100%，SFT 的增益主要在 **tool-name exact（+1pp）以及完整 tool-call/参数 exact（strict +6pp，semantic +6pp）**；SFT 有 1 条 legality 失败，不能再说 legal 完全饱和。修复前旧口径是 base 75 / SFT 85（semantic），已被 **base 78 / SFT 84** 取代；旧的“+10pp”不能继续引用。100 条 holdout 的 +6pp 仍需多 seed/更大评测集验证，不能外推成通用结论。
- 对官方文件独立审计（`scripts/audit_xlam_types.py`）确认 xLAM 存在类型噪声：`timezone.lat/lng` 声明为 `int`，但 gold 中存在大量 float；`generate_random_string.length` 声明为 `int`，但 default 为 `true`（397 条）；`routing.voice_instructions` 声明为 `str, optional`，但 gold 为 `true`；`reversegeocoding.addressdetails` 也有类似情况。因此 legality 对 integer/number 做兼容，exact 同时报告 strict schema-typed 与 semantic（按 gold/API 类型归一化）两种口径。
- 需要区分原始声明和转换后的 schema：`generate_random_string.uppercase` 的官方原始声明是 `bool, optional`，gold 也是 bool；若转换后变成 `string`，是旧 `TYPE_MAP` 未解析 `optional` 后缀造成的，不应记作 xLAM 原始类型声明错误。当前转换器已能剥离 `optional/default` 后缀、识别 `List[int]`、`Tuple[...]`、`Dict` 等容器基础类型，并为 `List[...]` / `Tuple[...]` / `Union[...]` 推断 `items`（`Dict[K, V]` 推断 `additionalProperties`）。官方 60k 的 26,447 个数组参数中，22,196 个会得到推断的 `items`。同时新增 required 推断，并补了 `test_xlam_annotation_variants_are_normalized`、`test_xlam_required_is_inferred_when_released_data_has_no_required_key` 单测。按官方 60k 全量统计，类型修复改变 66,430 / 362,482 个参数（18.33%）的转换后类型；required 推断又使 92,168 / 362,482 个参数（25.43%）从原来的“全部可选”变为 required。修复后的 Phase 2 ToolShift 结果为 base 84 / SFT 90.5。

## 6. 局限

- 只用了 xLAM 的 1k 子集、1 个 seed、100 条 holdout、50 步；不是 BFCL 级别的系统评测，也不是多 seed/置信区间实验；没有 vLLM 吞吐对比（当前评测走 transformers，合并后的 HF 权重可供 vLLM 加载，但本环境没有起 vLLM 服务）。
- 只做单轮 tool-call 预测；没有 tool response 回灌、多轮/多 Agent、过程奖励或 RL。它证明的是 SFT 数据构造、assistant mask、LoRA 训练、adapter 合并、部署与可复现指标这条链路；RL/GRPO 由 Phase 2 的 ToolAgent-RL 承担，OpenCSR 只作为源码分析与 Issue/fork 修复的补充。
- 数据为合成 function-calling 数据；原始数据 license 为 CC-BY-4.0，原始仓库 gated，本次使用公开镜像，需保留 APIGen 引用。
- transformers 回退 torch 实现，训练速度与显存不是最优；未安装 Qwen3.5 fast path（`flash-linear-attention` / `causal-conv1d`）。
- 基座 Qwen3.5-4B 本身工具调用能力较强，format/legal 在 100 条 holdout 上已经饱和；SFT 的增益主要体现在完整参数 exact。100 条 holdout 样本量小，SFT 指标提升应视为初步信号。
- xLAM 的 `tools[].parameters[].type` 存在与 default/gold 不一致的情况；严格按 declared schema 合法率会误伤正确预测，因此项目明确区分 strict/semantic exact。该问题已在官方文件中直接核对，并在本报告记录。
- 公开仓库不包含模型权重、原始 `outputs/`、`logs/` 与 processed data；按第 4 节重新生成数据后再运行。


