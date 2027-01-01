# Schema 审计与数据基线：工具调用语言模型 verifier-based 后训练没有稳定 RL 增益

**技术报告 · 2027-01-01**  
**胡雪艳，复旦大学，上海，中国**  
*预印本风格技术报告；未经同行评审。*

## 摘要

本报告呈现一项面向可复现性的研究：工具调用语言模型的 verifier-based 后训练。最初的单卡对比包括 SFT、SFT-extra（gold-data continuation SFT）、verifier 过滤的自训练（RFT）、DPO 和 GRPO，数据来自公开 xLAM。研究中发现，公开 xLAM 60k 文件没有数据卡所说的 `required` 字段，并使用了 Python 风格的类型注解（`int, optional`、`List[...]`、`Tuple[...]`、`Dict[...]`）。原始转换器错误解析了这些注解，并把几乎所有参数都当成可选。修复转换器后，18.33% 的参数类型发生变化；按推断规则，25.43% 的参数变成 required；22,196 / 26,447 个数组参数获得推断的 `items`。所有 SFT 和 RL 实验都重建并重跑。

在修复后的协议下，SFT 在三个规模上都提升了 ToolShift-200：0.8B 从 80.5 到 86，2B 从 80 到 88，4B 从 84 到 90.5（语义完全匹配）。0.8B 上，SFT−base 的配对差异为 +5.5 个百分点（95% CI [1.5, 10.0]，McNemar p≈0.019）。旧模型在修复后的评测下仍为 74，但两个 seed 的新训练 legacy SFT 为 84.5/85.0、fixed SFT 为 87/85；因此历史 74→86 的差距不能只归因于 schema 修复。

2B 上，三个评估集都最好的单一方法是 SFT-extra（gold-data continuation SFT），它在 500 条 RL prompt 的 gold 答案上继续训练：xLAM-val / RL-val / ToolShift 为 83 / 83 / 90.5。RFT（81 / 82 / 90.5）和 DPO（80 / 80 / 90.5）提升了 ToolShift，但没有超过 SFT-extra；2B GRPO 没有 held-out 增益（9/30 可用组）。0.8B 上，GRPO 对 seed 很敏感：两个 seed 的 ToolShift 分别为 89 和 80.5，均值 84.75，低于 SFT 的 86。0.8B 上的双 seed 2×2 schema 消融把 type/items 解析和 required 推断分开：seed 42 上，修复 type/items 相对 legacy 为 +2.5 个百分点（87.0 对 84.5，95% CI [0.5, 5.0]，exact McNemar p≈0.0625）；seed 43 上为 0.0 个百分点（85.0 对 85.0，95% CI [−1.5, 1.5]，p=1.0）；两 seed 平均差异为 +1.25 个百分点。required 推断单独为 84.5/85.5（均值 +0.25 个百分点），加在 type/items 修复上也没有变化。因此 type 效应对 seed 敏感、不稳定。xLAM-val 的两个 seed 均值没有相应增益（legacy/types/required/fixed 为 73.0/73.5/73.0/72.5）。这些结果仍与**没有稳定 RL 增益**一致：在这个单轮、小规模设置中，数据基线和 schema 审计比选择哪一种 RL 方法更重要。本报告记录了修复后的数字、pre-fix/corrected 对照、双 seed 组件消融以及限制；它不是方法论文，也不声称 RL 能普遍提升工具调用。

**关键词：** 工具调用；verifier-based RL；GRPO；DPO；数据质量；schema 审计；可复现性；无稳定 RL 增益

## 1. 引言

工具调用语言模型必须选择函数、填写有类型的参数，有时还要发出多个调用。BFCL 和 τ-bench 等公开评测显示了工具选择、参数完整性和状态维护方面的失败 [1,2]。一个自然的问题是：SFT 之后的后训练能否改善这些行为。使用确定性 verifier 时，工具调用提供了廉价 reward；这把工具调用放进了更广泛的 verifier-based 或 RLVR 风格后训练家族。

本技术报告**不**引入新的 RL 算法；它问一个更窄、更偏工程的问题：

> 在强 SFT 基线之后，RFT、DPO、GRPO 是否可靠地改善 held-out 工具调用行为？一个声称的 OOD 效应是否对数据转换管线稳健？

最初的运行产生了一个醒目的规模相关结果：SFT 在 2B 和 4B 上提升了 ToolShift-200，但在 0.8B 上看起来下降了（80.5→74）。在提交之前，对 xLAM 工具 schema 转换进行了审计。检查发现，原始管线没有正确解析公开数据的非标准类型注解，把几乎所有参数都推断为可选，并且遗漏了数组 `items`。修复并重跑后，旧 0.8B checkpoint 在修复后的评测下仍为 74，但两个 seed 的新训练 SFT 在 legacy schema 下为 84.5/85.0、在 fixed schema 下为 87/85；原始的“小模型负迁移”不再作为一般结论成立。同时，旧 74 checkpoint 无法由新的 legacy 重训复现，因此 74→86 的差距不能只归因于 schema 修复。

本报告有三项贡献：

1. **一个范围有限、对 seed 敏感的 schema 审计发现。** 转换器影响了 18.33% 的参数类型和 25.43% 的 required 标记，并改变了 prompt 和 verifier。双 seed 2×2 消融显示，type/items 修复在 0.8B ToolShift 上的效应为 seed 42 的 +2.5 个百分点、seed 43 的 0.0 个百分点（均值 +1.25），required 推断没有可测效应；历史 74→86 的差距无法由新的 legacy 重训复现。
2. **一个修复后的受控对比。** 本报告给出 0.8B/2B/4B 的 SFT 配对统计、包含 SFT-extra/RFT/DPO/GRPO 的 2B 方法网格、0.8B GRPO 的两个 seed，以及双 seed 0.8B schema 组件消融。
3. **没有稳定 RL 增益，表述保持克制。** 在修复后的数据上，gold 数据的 SFT-extra 是 2B 最强基线；2B GRPO 没有 held-out 增益；0.8B GRPO 对 seed 敏感。本报告不声称 RL 无用，也不声称 SFT 普遍更好。

## 2. 相关工作

**工具调用基准与数据。** BFCL 和 τ-bench 评估函数选择、参数填写和带状态的交互 [1,2]。APIGen 生成了 xLAM 风格的可验证函数调用数据 [3]。xLAM 数据集以 CC-BY-4.0 公开发布，但其元数据不符合严格的 JSON-Schema 表示：类型是 Python 风格字符串，且公开文件不含 `required`。

**偏好和 verifier 后训练。** DPO 用偏好对优化策略，不显式学习 reward model [4]；PPO 使用 clipped on-policy 更新 [5]；GRPO 用组内归一化 reward 基线替代学习到的 value function [6]。确定性 verifier 已成为推理和工具使用 RL 的常见奖励来源，但数据和 reward 管线可能主导测得的效应。

**负结果与可复现性。** 只有协议可审计时，负结果才有信息量。这里的贡献不只是报告若干方法没有提升；还包括指出早期“负迁移”结论来自数据转换 bug，并记录修复后的协议及其剩余限制。

## 3. 数据与 schema 审计

### 3.1 公开 xLAM 文件

本研究使用官方 `Salesforce/xlam-function-calling-60k` 文件（96,116,570 字节；SHA256 `4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6`），也可从 `lockon/xlam-function-calling-60k` 镜像获取。文件包含 60,000 条样本；每条包含 query、工具定义和 answers。

公开文件没有 `required` 字段。类型是字符串，例如 `int, optional`、`List[int]`、`Tuple[float, float]`、`Dict[str, Any]`。这些不是直接合法的 JSON Schema。修复后的转换器：

- 去掉 `optional`/default 限定词；
- 把 Python 注解映射为 JSON Schema 类型；
- 为数组推断 `items`，为对象推断 `additionalProperties`；
- 当显式 `required` 缺失、无 default 且限定词不是 optional 时，推断 `required`。

最后一条规则是**启发式**，不是恢复出的 ground-truth 标签。这是修复后结果的核心局限。

### 3.2 量化影响

| 项目 | 对修复后数据的影响 |
|---|---:|
| 转换后类型变化的参数 | 66,430 / 362,482（18.33%） |
| 按推断规则变成 `required` 的参数 | 92,168 / 362,482（25.43%） |
| 获得推断 `items` 的数组参数 | 22,196 / 26,447 |
| SFT train 总 token | 623,286 → 629,737 |
| SFT val 总 token | 68,529 → 69,353 |
| SFT 被监督 token，train / val | 71,780 / 7,913（不变） |

被监督 token 数不变很重要：assistant 目标没有变；改变的是展示给模型的 schema，以及 legality/reward 使用的 schema。没有改写 xLAM 的答案。这些数字量化的是转换变化，不是性能影响；受控消融见第 6.4 节。

### 3.3 数据划分

- **xLAM-val（validation split）**：SFT 划分中的 100 条验证样本；训练时作为 `--val-file` 计算 val_loss。它们不更新模型权重，但也不是从未参与任何模型选择过程的最终测试集。
- **SFT**：900 train / 100 validation；assistant-only mask。
- **RL prompt**：500 条（seed 43），与 1,000 条 SFT raw id 不相交。
- **RL-val**：100 条 held-out 测试 prompt（seed 44），与 SFT 和 500 条 RL prompt 均不相交；用于检验未用于 SFT/RL 训练的同分布 prompt 泛化。
- **ToolShift-200**：200 条 held-out 测试提示，覆盖 5 个领域的 20 个新 API（160 条单调用，40 条双调用；每条 6 个候选工具）。从未用于训练。

RL-val 和 ToolShift-200 是 held-out test sets；xLAM-val 是 SFT validation split，不被当作 untouched test set。

修复后的划分和旧的 pre-fix 产物都保留在私有存储中用于审计。公开仓库包含数据生成脚本和 manifest，但不包含完整 processed 数据。

## 4. 方法

全部实验使用 Qwen3.5 基座 0.8B、2B、4B 和 LoRA adapter（r=16，alpha=32，dropout=0.05）。Verifier 是确定性的：

```text
reward = 0.10*legal + 0.20*name_f1 + 0.50*arg_field_acc + 0.20*semantic_exact
```

格式是硬门控。strict schema-typed exact 和 semantic exact 分开报告；semantic exact 会归一化到 gold/API 类型，以规避 xLAM 的声明类型与 gold 类型噪声。

| 方法 | 初始化 | 训练信号 |
|---|---|---|
| base | Qwen3.5-0.8B / 2B / 4B | 无 |
| SFT | base + LoRA | 900 条 xLAM gold 对话 |
| SFT-extra（gold-data continuation） | SFT + 新 LoRA | 500 条 RL prompt 的 gold 答案 |
| RFT | SFT + 新 LoRA | G=4 采样；保留 verifier-exact 轨迹；微调 |
| DPO | SFT + 新 LoRA | verifier 偏好对；参考 = SFT |
| GRPO | SFT + 新 LoRA | on-policy 组；组内归一化 advantage；KL(k3)；PPO clip 0.2 |

**SFT-extra 是项目内部的数据基线名称，不是标准方法名。** 它指在 SFT 模型上、用同一批 500 条 RL prompt 的 gold 答案继续做第二阶段 SFT；不是额外多训几轮 SFT，也不是 RL 方法。

RFT 使用 814 条过滤轨迹；DPO 使用 90 对。GRPO 通过 `model.disable_adapter()` 复用同一份 SFT 权重作为参考，避免第二份模型副本。Rollout 使用 Hugging Face 生成；报告中的实验未使用 vLLM。另有一个 base/SFT-LoRA 模型的 vLLM 0.36 工程检查，单独记录在仓库中，不计入报告数字。

**预算。** SFT：0.8B/4B 50 步，2B 100 步。SFT-extra/RFT：50 步。DPO：20 步。GRPO：2B 为 G=8、30 步；0.8B 为 G=16、50 步，seed 42 和 43。全部训练和评测使用单卡 24GB。

**验证/测试角色。** xLAM-val 是 validation split：SFT 在它上面计算 validation loss；当前训练代码不按它选择最佳 checkpoint，报告中的 SFT 使用固定步数。因此 xLAM-val 只作为验证指标报告，不是 untouched test set。RL-val 和 ToolShift-200 是 held-out test sets；如果其中任何一个也被用于 checkpoint、超参数或 seed 选择，它同样应按 validation 处理。

## 5. 评测协议

Greedy decoding，`max_new_tokens=256`，修复后的运行 batch size 4。"semantic exact" 是既有的 `tool_call_exact_semantic` 指标，不是新指标；"held-out semantic exact" 指在未参与训练的评估集上计算的同一指标：xLAM-val 是 SFT validation split，RL-val 和 ToolShift-200 是 held-out test sets。xLAM-val 的数字是验证指标，不是 untouched test 结果。同时报告 format、legality、tool-name exact/F1、参数字段准确率、组内 reward 方差和可用组比例。

配对比较使用 10,000 次 prompt id bootstrap（seed 42）和 exact McNemar。单比例区间使用 Wilson。主要比较基于同一批 prompt id；两个独立二项分布区间不作为配对检验。

## 6. 结果

### 6.1 三个规模的 SFT

| 模型 | base xLAM-val | SFT xLAM-val | base ToolShift | SFT ToolShift |
|---|---:|---:|---:|---:|
| 0.8B | 68 | 72 | 80.5 | **86** |
| 2B | 77 | 81 | 80 | 88 |
| 4B | 78 | 84 | 84 | 90.5 |

SFT 在三个规模上都提升了 ToolShift。0.8B SFT−base 的 ToolShift 配对差异为 **+5.5 个百分点**，95% CI **[1.5, 10.0]**，McNemar **p≈0.019**。旧 0.8B SFT checkpoint 在修复后的 schema 和 ToolShift 数据上重新评测仍为 74；新训练的 fixed-schema SFT 为 86，消融中的两个 seed 为 87/85（均值 86）；新的 legacy-schema 重训为 84.5/85.0（均值 84.75，第 6.4 节）。因此历史 74→86 的差距包含很大的 run 特定成分，不能只归因于 schema 修复。

### 6.2 2B 后训练网格

| 方法 | xLAM-val | RL-val | ToolShift |
|---|---:|---:|---:|
| SFT | 81 | 81 | 88 |
| SFT-extra（gold continuation） | **83** | **83** | **90.5** |
| RFT | 81 | 82 | 90.5 |
| DPO | 80 | 80 | 90.5 |
| GRPO（G=8，30 步） | 80 | 81 | 88 |

SFT-extra 是 2B 上三个评估集都最强的单一方法。RFT 和 DPO 相比 SFT 提升了 ToolShift，但没有超过 SFT-extra；RFT 的 xLAM 与 SFT 持平（81 vs 81），DPO 略降至 80。2B GRPO 有 9/30 可用组，没有 held-out 增益。这些观察与数据基线解释一致：当 RL prompt 的 gold 答案可得时，把这些数据作为监督数据比从采样 reward 中学习更强。

### 6.3 0.8B GRPO：seed 敏感性

| 0.8B（语义完全匹配） | xLAM-val | RL-val | ToolShift |
|---|---:|---:|---:|
| base | 68 | 71 | 80.5 |
| SFT | 72 | 75 | 86 |
| GRPO seed 42（G=16，50 步） | 68 | 75 | 89 |
| GRPO seed 43（G=16，50 步） | 71 | 75 | 80.5 |
| GRPO 均值 | 69.5 | 75 | 84.75 |

ToolShift 配对比较：

| 比较 | 差异 | 95% CI | p |
|---|---:|---:|---:|
| seed42 − SFT | +3.0pp | [1.0, 5.5] | 0.031 |
| seed43 − SFT | −5.5pp | [−10.5, −0.5] | 0.052 |
| seed42 − base | +8.5pp | [5.0, 12.5] | 1.5e-5 |
| seed43 − base | 0.0pp | [−6.5, 6.5] | 1.0 |

两个 seed 差异明显。均值在 ToolShift 上低于 SFT，RL-val/xLAM 也没有超过 SFT。组统计为 16/50（32%）和 22/50（44%）可用组，平均 reward 0.8722 和 0.8666。

### 6.4 0.8B schema 组件消融

为了区分转换器的两类变化，从同一 base 训练了四个 0.8B SFT 模型；数据行、50 步和学习率 2e-5（与报告中的固定 0.8B SFT 相同）均一致，分别在 seed 42 和 seed 43 上运行，只有工具转换不同：

| 条件 | type/items | required | ToolShift seed42 | ToolShift seed43 | 均值 | xLAM 均值 |
|---|---|---|---:|---:|---:|---:|
| legacy | 旧 | 旧 | 84.5 | 85.0 | 84.75 | 73.0 |
| types | 修复 | 旧 | **87.0** | 85.0 | 86.0 | 73.5 |
| required | 旧 | 修复 | 84.5 | 85.5 | 85.0 | 73.0 |
| fixed | 修复 | 修复 | **87.0** | 85.0 | 86.0 | 72.5 |

seed 42 上，`types` 减 `legacy` 为 **+2.5 个百分点**（95% CI [0.5, 5.0]，exact McNemar p≈0.0625）；seed 43 上为 0.0（95% CI [−1.5, 1.5]，p=1.0）。两 seed 平均差异为 **+1.25 个百分点**。`required` 减 `legacy` 在 seed 42 为 0.0、seed 43 为 +0.5（均值 +0.25）；`fixed` 减 `types` 在两个 seed 上均为 0.0。因此 type/items 效应**对 seed 敏感，不稳定**，required 推断没有可测效应。xLAM 均值没有相应增益（73.0/73.5/73.0/72.5）。fixed 均值 86.0，与报告的 0.8B SFT 分数一致；原始 74 checkpoint 无法由任一新的 legacy seed 复现，见第 7.1 节。

## 7. 分析

### 7.1 旧的负迁移结论及其归因边界

pre-fix 报告声称 SFT 在 0.8B 降低了 ToolShift，而 2B/4B 提升。旧 0.8B SFT checkpoint 在修复后的评测下仍为 74，但新训练的 SFT 在 legacy schema 下为 84.5/85.0、fixed schema 下为 87/85（两个 seed）。因此旧 checkpoint 是当前训练管线中的低值离群点。由于旧数据与新的 legacy 运行使用相同的 900 条数据（messages、tools、gold calls 均一致），74→84.5 的差距不能由 schema 变化解释；它可能来自训练 run/seed 或历史环境，本报告没有解决这一点。

第 6.4 节的双 seed 2×2 消融给出了小型、对 seed 敏感的 schema 效应：ToolShift 上 type/items 在 seed 42 为 +2.5 个百分点、seed 43 为 0.0（均值 +1.25），required 推断为 +0.0/+0.5（均值 +0.25）。因此 74→86 的比较高估了 schema 贡献。schema 审计在方法学上仍重要，但它应被描述为改变了 prompt 和 verifier，而不是十二点摆幅的唯一原因。一个负迁移判断需要 schema/数据审计和同协议重训对照，而不仅是对旧 checkpoint 重新打分。

### 7.2 数据基线很强

2B 上，SFT-extra 在三个评估集上都优于所有 RL 方法。如果同一批 prompt 的 gold 答案可用，把它们作为监督数据比采样 reward 更强。这并不证明 RL 普遍无用，但设置了一个 RL 必须超过的高基线。

### 7.3 为什么本报告不声称稳定 RL 增益

- 2B GRPO 只有 9/30 可用组，没有 held-out 增益。
- RFT/DPO 提升了 ToolShift，但没有超过 SFT-extra；xLAM 持平或下降。
- 0.8B GRPO 依赖 seed（ToolShift 89 对 80.5）；两个 seed 均值低于 SFT。
- 2B 和 0.8B 的 G、步数、模型规模和硬件不同；数据不支持干净的规模因果结论。
- 修复后的协议仍使用启发式 required 推断。2×2 消融发现 type/items 效应很小、required 无可测效应；旧 74 checkpoint 无法由新的 legacy 重训复现。

## 8. 局限

1. **没有执行级验证。** Verifier 检查 schema 和参数匹配，不检查真实工具执行或最终状态；没有多轮 observation、工具失败或过程奖励。
2. **证据基础小。** 100/200 条评测 prompt、500 条 RL prompt、小模型。2B 方法网格是单 seed；4B 没有 RL；只有 0.8B GRPO 有两个 seed。
3. **RL 预算不匹配。** 2B GRPO 为 G=8/30 步，0.8B 为 G=16/50 步；SFT/DPO/RFT 步数也不同。这不是干净的 compute-matched 对比。
4. **启发式 required 推断。** 官方 xLAM 文件没有 ground-truth required 字段。这里使用的规则是协议选择。2×2 消融发现 required 推断在这些终点上没有可测效应。
5. **单一数据集。** ToolShift 是合成的；只用了 xLAM。不能排除污染。
6. **没有 learned reward model 基线。** 这是确定性 verifier 研究，不是 verifier 与 learned RM 的对比。
7. **旧 checkpoint 异常。** 原始 0.8B SFT checkpoint 仍为 74，而新的 legacy 重训在两个 seed 下为 84.5/85.0。原因尚未解决；训练 run/seed 或历史环境效应是可能的。
8. **消融范围。** 双 seed 组件消融仅限 0.8B，且 type 效应在 seed 42 为 +2.5、seed 43 为 0.0（均值 +1.25），并不稳健。它使用固定 0.8B SFT 的学习率 2e-5；2e-4 的探索性运行未显示变体差异。该消融不能证明跨规模的一般性。
9. **Artefact 范围。** 公开仓库包含代码、文档和小型 ToolShift 划分；完整数据、权重和日志在私有存储。完整独立复现需要访问这些产物。
10. **xLAM-val 的验证角色。** xLAM-val 是 SFT validation split，用于 val-loss 监控；它的分数是验证指标，不是干净的最终测试结果。最终测试结论使用 RL-val 和 ToolShift-200；如果它们也被用于模型选择，就同样应按 validation 处理。

## 9. 复现与产物

- 公开代码：https://github.com/Princess-Cpp/ToolAgent-RL
- 公开仓库包含数据生成脚本、manifest 和单元测试。
- 完整 processed 划分、adapter、checkpoint、日志和修复后评测输出在私有存储中，可供评审向作者索取；本公开版不包含它们。
- 旧 pre-fix 产物保留在私有存储中用于审计。
- 本公开版有意省略本地文件系统和私有 artifact 路径。

## 10. 结论

本报告记录了一次修复后的工具调用语言模型 verifier-based 后训练对比，以及一个范围有限的负向发现：正确修复 xLAM schema 后，SFT 在三个规模上都提升了 ToolShift，SFT-extra 是 2B 最强基线，2B GRPO 没有 held-out 增益，0.8B GRPO 对 seed 敏感。双 seed 组件消融进一步收紧了 schema 教训：type/items 修复在 0.8B ToolShift 上的效应为 seed 42 的 +2.5 个百分点、seed 43 的 0.0 个百分点（均值 +1.25），required 推断没有可测效应，原始 74 checkpoint 无法由新的 legacy 重训复现。最重要的方法学教训是：schema 转换变化必须配合受控重训对比，而不仅是对旧 checkpoint 重新打分。Gold 数据基线也可能强于正在比较的 RL 方法。因此本工作定位为技术报告和审计，而不是“RL 提升工具调用”的证据。

## 参考文献

1. Patil et al. The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models. ICML 2025.
2. Yao et al. τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains. 2024.
3. Liu et al. APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets. arXiv:2406.18518, 2024.
4. Rafailov et al. Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023.
5. Schulman et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.
6. Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. 2024.
7. Qwen Team. Qwen3.5 model cards (Qwen3.5-0.8B/2B/4B).

## 附录 A：pre-fix 与修复后结果

pre-fix 数字只用于解释修订，不能与修复后结果混用。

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

修复后的 0.8B SFT−base ToolShift 比较为 +5.5 个百分点，95% CI [1.5, 10.0]，McNemar p≈0.019。旧的“80.5→74、CI 含 0、p=0.072”结论撤回。

**旧模型对照。** 旧 0.8B SFT checkpoint 在修复后的 ToolShift 数据和 schema 下重新评测，仍为 74%。新训练的 fixed-schema SFT 为 86（消融两个 seed 为 87/85，均值 86），而新的 legacy-schema 重训为 84.5/85.0（均值 84.75）。因此 74→86 的比较混合了旧 checkpoint 和新训练 run，不能读成 schema-only 效应。

**组件消融。** 第 6.4 节的双 seed 2×2 消融给出，ToolShift 上 legacy 84.5/85.0、types 87.0/85.0、required 84.5/85.5、fixed 87.0/85.0（seed 42/43）。type/items 修复在 seed 42 为 +2.5 个百分点、seed 43 为 0.0（均值 +1.25）；required 推断没有可测效应。原始 query/tool/answer 标签和被监督 token 数没有改变。旧 74 checkpoint 无法由新的 legacy 重训复现，原因仍未解决。

## 附录 B：指标定义

- **xLAM-val（validation split）**：SFT 划分中的 100 条验证样本；训练时用于 val_loss 监控；不是 untouched final test set。
- **RL-val**：100 条 held-out 测试 prompt，与 SFT 和 500 条 RL 训练 prompt 均不相交；用于检验未用于训练的同分布 prompt 泛化。
- **format**：assistant 是否输出可解析的 tool-call XML。
- **legal**：每个预测调用是否符合 schema 和 required 字段。
- **tool-name exact / F1**：预测工具名是否匹配 gold 调用。
- **strict exact**：预测调用是否与声明的 schema-typed gold 调用完全一致。
- **semantic exact**：按 gold/API 类型归一化后，预测调用是否匹配；用于处理 xLAM 的声明类型与 gold 类型噪声。这是既有的 `tool_call_exact_semantic` 指标，不是新指标。
- **held-out semantic exact**：在未参与训练的评估集上计算的 semantic exact；xLAM-val 是 validation split，RL-val 和 ToolShift-200 是 held-out test sets。不是新指标。
- **SFT-extra（gold-data continuation SFT）**：在 SFT 模型上，用同一批 500 条 RL prompt 的 gold 答案继续做第二阶段 SFT；是项目内部的数据基线，不是标准 RL 方法。
- **usable group（GRPO）**：reward 方差不全为零、因而组内归一化 advantage 不为零的 prompt 组。
