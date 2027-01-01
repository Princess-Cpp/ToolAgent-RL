# ToolAgent-RL：修复 xLAM 工具 schema 后的后训练结果

**修订日期：** 2027-01-01  
**范围：** 单卡 24GB 上的工具调用后训练（Qwen3.5-0.8B/2B/4B）  
**重要说明：** 本报告取代 2026-12-27 的旧结果。下面所有数字都是在修复工具 schema 转换器后，重建数据并重新训练/评测得到的。

**schema 组件更正（2027-01-01）：** 双 seed 受控 2×2 消融显示 type/items 解析在 0.8B ToolShift 上 seed 42 贡献 +2.5 个百分点、seed 43 为 0.0（均值 +1.25），required 推断没有可测效应。原始 74 checkpoint 无法由新的 legacy-schema 重训复现（84.5/85.0）。因此下面第 6.1 节和附录 A 中把 74→86 归因于 schema 的结论已被取代；见 [`PUBLIC_TECHNICAL_REPORT.zh-CN.md`](docs/arxiv/PUBLIC_TECHNICAL_REPORT.zh-CN.md)。

## 摘要

本报告研究工具调用语言模型的后训练：SFT、verifier 过滤的自训练（RFT）、DPO 和 GRPO。旧版本使用的转换器会误读 xLAM 的类型标注，并且错误推断 required 字段。修复类型解析、数组 `items` 和 required 推断后，重建了 SFT/RL 数据，并在 0.8B/2B/4B 上重跑了全部 SFT、RFT、DPO 和 GRPO。

修复后的结果改变了旧报告的核心结论：

1. **SFT 在三个规模上都提升了 ToolShift-200**，包括 0.8B。0.8B 上 SFT 将 ToolShift 从 80.5% 提升到 86%（配对差异 +5.5pp，95% CI [1.5, 10.0]，McNemar p≈0.019）。旧的“0.8B SFT 负迁移”结论撤回。
2. 2B 上，**SFT-extra**（同一 SFT 模型额外用 500 条 RL prompt 的 gold 答案训练）是三个评估集都最强的单一方法（xLAM 83 / RL-val 83 / ToolShift 90.5）。RFT 和 DPO 提升 ToolShift，但没有超过 SFT-extra。
3. **GRPO 不是稳定提升。** 2B GRPO 没有 held-out 增益（9/30 可用组）；0.8B GRPO 对 seed 高度敏感：seed 42 ToolShift 89，seed 43 降到 80.5，两个 seed 均值 84.75 低于 SFT 的 86。
4. 没有单一 RL 方法稳定占优；修正后的表述是：**SFT-extra 在 2B 上占优，RL 的收益依赖方法和 seed。**

## 1. 研究问题

1. SFT 之后，在线 RL（GRPO）能否提升工具调用准确率，还是 verifier 过滤的自训练（RFT）已经足够？
2. 答案是否取决于基座规模（0.8B/2B/4B）、数据分布或组内奖励方差？
3. xLAM 同分布验证集的收益能否迁移到训练中未见过的新工具 schema（ToolShift-200）？

## 2. 数据与转换器修复

### 2.1 xLAM 数据

使用官方 `Salesforce/xlam-function-calling-60k` 文件（96,116,570 字节，SHA256
`4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6`），也可从 `lockon/xlam-function-calling-60k` 镜像获取。数据为 CC-BY-4.0，应引用 APIGen（arXiv:2406.18518）。

公开 xLAM 文件没有数据卡里描述的 `required` 字段；其 Python 风格类型注解经常包含 `optional`、默认值和容器类型。修复后的转换器会：

- 解析 `int, optional`、`List[int]`、`Tuple[float, float]`、`Dict[str, Any]`、`Union[...]` 等注解；
- 推断数组 `items` 和对象 `additionalProperties`；
- 在显式 `required` 缺失时，根据是否存在 `default`/`optional` 推断 required。

在 60k 样本上的影响：

| 项目 | 变化数 / 总数 | 比例 |
|---|---:|---:|
| 参数类型转换 | 66,430 / 362,482 | 18.33% |
| 参数变为 required | 92,168 / 362,482 | 25.43% |
| 数组获得推断 items | 22,196 / 26,447 | — |

### 2.2 数据划分

- **SFT**：900 train / 100 val；总 token 629,737 / 69,353；被监督 token 71,780 / 7,913；mask 校验通过（两个 split 均 `failures=[]`）。
- **RL prompt**：500 条（seed 43），与 1,000 条 SFT raw id 全部不相交。
- **RL-val**：100 条（seed 44），与 SFT 和 500 条 RL prompt 均不相交。
- **ToolShift-200**：5 个领域、20 个新 API 的 200 条提示；160 条单调用 + 40 条双调用；每条 6 个候选工具；不参与训练。

旧 `data/processed/` 与 `outputs/` 仍保留在私有存储中作为 pre-fix 审计材料；修复后产物在 `data/fixed/` 与 `outputs/fixed_*`。

## 3. 方法

全部模型使用 Qwen3.5 基座；SFT/adapter 使用 LoRA（r=16，alpha=32）。确定性 verifier 奖励格式、合法性、工具名 F1、参数字段准确率和语义完全匹配；格式是硬门控。GRPO 使用组内归一化 advantage、on-policy rollout、KL(k3) 到 SFT 参考和 PPO clipping。

| 方法 | 初始化 | 训练信号 |
|---|---|---|
| base | Qwen3.5-0.8B / 2B / 4B | 无 |
| SFT | base + LoRA | 900 条 xLAM gold 对话 |
| SFT-extra（gold-data continuation） | SFT + 新 LoRA | 500 条 RL prompt 的 gold 答案 |
| RFT | SFT + 新 LoRA | G=4 采样，保留 verifier-exact 生成并微调 |
| DPO | SFT + 新 LoRA | verifier 偏好对，参考 = SFT |
| GRPO | SFT + 新 LoRA | on-policy G 样本组；组内归一化 reward；KL + clip |

**SFT-extra 是项目内部的数据基线名称，不是标准方法名。** 它指在 SFT 模型上、用同一批 500 条 RL prompt 的 gold 答案继续做第二阶段 SFT；不是额外多训几轮 SFT，也不是 RL 方法。

参考模型通过 `model.disable_adapter()` 复用同一份 SFT 权重，不需要第二份 4B 参考模型。rollout 使用 HF 生成；报告中的单卡结果不需要 vLLM。另有一个 base/SFT-LoRA 的 vLLM 0.36 工程检查，见 [`docs/VLLM_BENCHMARK.md`](docs/VLLM_BENCHMARK.md)。

## 4. 评测协议

Greedy decoding，`max_new_tokens=256`，修复后的评测统一 batch size 4。主指标是语义完全匹配（semantic exact），同时报告 strict schema-typed exact、格式、合法性、工具名 exact/F1 和参数字段准确率。`xLAM-val` 是 SFT validation split（用于 val-loss 监控）；RL-val 和 ToolShift-200 是 held-out test sets。

统计比较使用同一 prompt id 上的配对 bootstrap（10,000 次，seed 42）和 exact McNemar；单比例区间使用 Wilson。

## 5. 结果

### 5.1 规模与 SFT（语义完全匹配）

| 模型 | base xLAM-val | SFT xLAM-val | base ToolShift | SFT ToolShift |
|---|---:|---:|---:|---:|
| 0.8B | 68 | 72 | 80.5 | **86** |
| 2B | 77 | 81 | 80 | 88 |
| 4B | 78 | 84 | 84 | 90.5 |

SFT 在三个规模上都提升 ToolShift。0.8B 上：

```text
SFT−base on ToolShift = +5.5pp
95% paired-bootstrap CI = [1.5, 10.0] pp
McNemar p ≈ 0.019
```

旧 0.8B SFT checkpoint 用修复后的 schema 和 ToolShift 数据重新评测仍为 74%；新 0.8B SFT 为 86%。因此变化来自用修复后的数据重新训练，而不是仅重新打分。

### 5.2 2B 后训练方法网格（语义完全匹配）

| 方法 | xLAM-val | RL-val | ToolShift |
|---|---:|---:|---:|
| SFT | 81 | 81 | 88 |
| SFT-extra | **83** | **83** | **90.5** |
| RFT | 81 | 82 | 90.5 |
| DPO | 80 | 80 | 90.5 |
| GRPO（G=8，30 步） | 80 | 81 | 88 |

- SFT-extra 是 2B 上三个评估集都最强的单一方法。
- RFT/DPO 相比 SFT 提升 ToolShift，但没有超过 SFT-extra；RFT 的 xLAM 与 SFT 持平（81 vs 81），DPO 降至 80。
- 2B GRPO 只有 9/30 可用组（mean reward 0.8904），没有 held-out 增益。
- RFT 使用 814 条过滤轨迹；DPO 使用 90 对。

### 5.3 0.8B GRPO：seed 依赖

| 0.8B（语义完全匹配） | RL-val | xLAM-val | ToolShift |
|---|---:|---:|---:|
| base | 71 | 68 | 80.5 |
| SFT | 75 | 72 | 86 |
| GRPO seed 42（G=16，50 步） | 75 | 68 | 89 |
| GRPO seed 43（G=16，50 步） | 75 | 71 | 80.5 |
| GRPO 均值 | 75 | 69.5 | 84.75 |

ToolShift 配对比较：

| 比较 | 差异 | 95% CI | p |
|---|---:|---:|---:|
| seed42 − SFT | +3.0pp | [1.0, 5.5] | 0.031 |
| seed43 − SFT | −5.5pp | [−10.5, −0.5] | 0.052 |
| seed42 − base | +8.5pp | [5.0, 12.5] | 1.5e-5 |
| seed43 − base | 0.0pp | [−6.5, 6.5] | 1.0 |

两个 seed 差异明显；均值在 ToolShift 上低于 SFT，RL-val/xLAM 也没有超过 SFT。

## 6. 分析

### 6.1 旧的负迁移结果及其有限的 schema 归因

旧报告声称 SFT 在 0.8B 把 ToolShift 从 80.5 降到 74，而 2B/4B 提升。旧 0.8B SFT checkpoint 在修复后评测下仍为 74，而新的 SFT 在 legacy schema 下为 84.5/85.0、fixed schema 下为 87/85（两个 seed）。因此旧的规模反转结论作为一般结果撤回，但旧 checkpoint 无法由新的 legacy 重训复现。双 seed 受控 2×2 消融发现 type/items 效应 seed 42 为 +2.5 个百分点、seed 43 为 0.0（均值 +1.25），required 推断 0.0/+0.5（均值 +0.25）；74→86 的差距不能只归因于 schema。

### 6.2 数据基线很强

2B 上 SFT-extra（同一批 RL prompt 的 gold 答案）在三个评估集上都优于所有 RL 方法。这与 phase 1 的观察一致：工具/agent 数据质量影响很大——如果已有 gold 答案，把它当监督数据通常比从采样奖励中学习策略更强。

### 6.3 RL 并不总是更好

- 2B GRPO 的组内奖励稀疏：只有 9/30 步有可用组，且 held-out 指标没有提升。
- RFT/DPO 可以改善 ToolShift，但没有超过 SFT-extra；RFT 的 xLAM 与 SFT 持平（81 vs 81），DPO 略降至 80。
- 0.8B GRPO 依赖 seed（ToolShift 89 对 80.5），均值低于 SFT。这更像高方差证据，而不是稳定的 RL 优势。

## 7. 局限

- 2B 方法网格和 4B 都是单 seed；0.8B GRPO 有两个 seed，但其他方法缺少多 seed CI。
- 单轮工具调用；无真实工具执行、无多轮 credit assignment、无过程奖励。
- xLAM 是公开合成数据，无法排除污染；ToolShift-200 只是缓解，不是证明。
- 模型规模小、评测集小（100/200）；SFT 预算不完全一致（0.8B/4B 50 步，2B 100 步）。
- 修正后的结论依赖修复后的转换器；旧 pre-fix 数字和旧简历/旧报告不能与新数字混用。

## 8. 复现与产物

- `data/fixed/`：修复后的 SFT/RL/ToolShift 划分与 manifest。
- `outputs/fixed_sft_*`、`outputs/fixed_rft_2b`、`outputs/fixed_dpo_2b`、`outputs/fixed_sft_extra_2b`、`outputs/fixed_grpo_*`：新 adapter 与日志。
- `outputs/fixed_eval/`：修复后的 base/SFT/RL 预测与指标。
- `docs/RERUN_STATUS.md`：重跑状态和证据。
- `docs/EXPERIMENT_STEPS.md`：逐命令的数据/SFT 指南。
- 旧 `data/processed/` 和 `outputs/` 保留作 pre-fix 审计。

## 参考文献

1. Liu et al. APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets. arXiv:2406.18518, 2024.
2. Rafailov et al. Direct Preference Optimization. NeurIPS 2023.
3. Shao et al. DeepSeekMath / GRPO. 2024.
4. Qwen Team. Qwen3.5 model cards (Qwen3.5-0.8B/2B/4B).

## 附录 A：修复前后对照

本附录是修订的审计记录。pre-fix 数字只用于解释旧结论为什么变化，不能与新结果混用。

### A.1 原始数据、转换器和 SFT 目标

原始 xLAM 文件没有被修改；修复后的流水线只改变了工具定义到 JSON Schema 的转换方式：

| 项目 | 对修复后数据的影响 |
|---|---:|
| 转换后类型发生变化的参数 | 66,430 / 362,482（18.33%） |
| 按推断规则变成 required 的参数 | 92,168 / 362,482（25.43%） |
| 获得推断 items 的数组参数 | 22,196 / 26,447 |
| SFT train 总 token | 623,286 → 629,737 |
| SFT val 总 token | 68,529 → 69,353 |
| SFT 被监督 token，train / val | 71,780 / 7,913（不变） |

“被监督 token 不变”很重要：assistant 答案和 SFT 目标没有改；变化的是 prompt 里的 schema 以及 legality/reward 使用的 schema。

`required` 不是官方文件里的 ground-truth 标签。修复后的规则是“显式 required 缺失、无 default、且类型中无 optional/default 限定词 ⇒ required”；这是协议选择，不是恢复了隐藏标注。

### A.2 关键指标前后对比

语义完全匹配；xLAM-val 100 条，ToolShift-200 200 条。旧、新使用同一数据集，但旧的是 pre-fix 转换器，新的是修复后转换器。

| 指标 | pre-fix | 修复后 |
|---|---:|---:|
| 0.8B base xLAM-val | 64 | 68 |
| 0.8B SFT xLAM-val | 76 | 72 |
| 0.8B SFT RL-val | 77 | 75 |
| 0.8B SFT ToolShift | 74 | **86** |
| 0.8B GRPO seed42 / seed43 ToolShift | 82.5 / 78.5 | **89 / 80.5** |
| 2B base / SFT xLAM-val | 74 / 83 | 77 / 81 |
| 4B base / SFT xLAM-val | 75 / 85 | 78 / 84 |
| 0.8B / 2B / 4B base ToolShift | 80.5 / 80 / 84 | 80.5 / 80 / 84 |
| 2B / 4B SFT ToolShift | 88 / 90.5 | 88 / 90.5 |

修复后的 0.8B SFT−base ToolShift 配对差异为 +5.5pp，95% CI [1.5,10.0]，McNemar p≈0.019。旧的“80.5→74、CI 含 0、p=0.072”结论撤回。

### A.3 对照：旧模型用修复后评测

为区分“重新评测”与“重新训练”，旧 0.8B SFT checkpoint（`outputs/sft_08b_merged`）在修复后的 ToolShift 数据和 schema 下重新评测，仍是 **74%**；新的 legacy-schema 重训为 **84.5/85.0%**，fixed-schema SFT 为 **87/85%**（两个 seed）。因此历史 74→86 比较混合了旧 checkpoint 和新训练 run，不能读成 schema-only 效应。

### A.4 能归因和不能归因的部分

- **明确修好**：`int, optional`、`List[...]`、`Tuple[...]`、`Dict[...]` 的解析，以及 required/items 的转换；10 项单测通过。
- **随修复协议改变**：prompt 的工具 schema、legality/reward、训练输入，以及因此训练出的模型。
- **双 seed 受控 2×2 消融**：ToolShift 上 type/items 效应 seed 42 为 +2.5pp、seed 43 为 0.0（均值 +1.25）；required 推断 +0.0/+0.5（均值 +0.25）；fixed 等于 types。旧 74 checkpoint 无法由新的 legacy 重训复现（84.5/85.0）；历史 74→86 不是单纯的 schema 效应。
- **没有修**：xLAM 本身的 declared type 与 gold type 不一致；仍然分别报告 strict 和 semantic exact。
- **没有改**：raw query/tool/answer 标签；被监督 token 数不变。


