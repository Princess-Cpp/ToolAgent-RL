# ToolAgent-RL：在可验证工具调用中，后训练何时能胜过 SFT？

> 本报告是 **ToolAgent-SFT → ToolAgent-RL** 两阶段项目的 Phase 2；Phase 1 的 SFT 报告见 [`docs/PHASE1_SFT.md`](docs/PHASE1_SFT.md)。

## 摘要

我们研究在奖励由确定性验证器给出、而非由学习得到的奖励模型给出时，工具调用大语言模型的后训练。我们从 Qwen3.5 基座模型（0.8B/2B/4B）出发，在公开 xLAM 数据上比较监督微调（SFT）、验证器过滤的自训练（RFT）、直接偏好优化（DPO）和组相对策略优化（GRPO）。评估使用分布内 xLAM 留出集、留出的 RL-val 划分（100 条提示，与 SFT 和 RL 训练均不重叠），以及 ToolShift-200——包含 200 条提示、覆盖 20 种训练中从未使用过的新工具 schema 的评测集。核心发现是：后训练效果具有**分布依赖性和规模依赖性**：SFT 在所有规模上都提升了 xLAM 语义完全匹配率，但在未见过的工具上，它提升了 2B/4B（80→88，84→90.5），而 0.8B 的点估计下降（80.5→74；95% CI 含 0，McNemar p=0.072）。RFT 提升了留出的 RL-val 划分（81→87），但未提升 OOD；DPO 与 SFT-extra 提升了 ToolShift（88→90/90.5），同时略微降低了 xLAM；在 2B 上，GRPO 在 G=4 时仅有 21.6% 的可用组，G=8 时为 26.7%，未产生可测量的留出集收益；在 0.8B 上，两个 G=16 GRPO seed 的 ToolShift 为 82.5/78.5，均高于 SFT（两侧 CI 不含 0），但两 seed 均值 80.5 只回到 base，RL-val 为 77/79。没有哪一种方法能全面胜出：本文的贡献是一张受控地刻画各后训练方法适用边界的图谱，以及一套可复现的单 GPU 流程。

## 1. 研究问题

1. 在强指令微调基座上完成 SFT 后，与经过验证器过滤的自训练基线（RFT）相比，在策略 GRPO 是否能提升由验证器判定的工具调用？
2. 基座规模、分布偏移、奖励密度和组内奖励方差如何改变这一答案？
3. 在 xLAM 上的收益能否迁移到未见过的工具 schema（ToolShift-200）？

## 2. 相关工作

- **SFT/RLHF。** 指令微调与 RLHF（Ouyang 等，2022）确立了 SFT → 偏好/RL 的流水线。PPO（Schulman 等，2017）和 DPO（Rafailov 等，2023）分别是经典的在线与离线偏好目标。
- **组相对 RL。** GRPO 去掉了 critic，并在采样的组内对序列奖励做归一化（Shao 等，2024）；DeepSeek-R1（2025）推广了基于验证器的推理 RL。DAPO/GSPO 及相关工作研究裁剪/比率与组级方差；我们关注的是在小规模单 GPU 预算下，经验上的提升空间问题。
- **自训练 / 拒绝采样。** STaR（Zelikman 等，2022）和 ReST（Singh 等，2023）迭代执行“采样→过滤→SFT”。对于可验证奖励，RFT 是一个强且 rollout 开销低的基线。
- **工具调用。** APIGen/xLAM（Liu 等，2024）生成函数调用数据；BFCL 是公开的工具调用基准；ReAct（Yao 等，2022）、WebGPT（Nakano 等，2021）和 Voyager（Wang 等，2023）推动了以智能体方式使用工具的策略研究。ToolShift-200 是一个小型合成 OOD 检查集，并非排行榜。

## 3. 数据与确定性验证器

### 3.1 xLAM 划分

官方 `Salesforce/xlam-function-calling-60k` 数据集受访问限制；我们使用公开的 `lockon/xlam-function-calling-60k` 镜像（CC-BY-4.0；请引用 APIGen）。

- **SFT：** 900 条训练 / 100 条验证，随机种子 42，最大序列长度 2048；仅对助手回复计算标签（system/user/tool token 被掩码）。
- **RL 提示：** 500 条提示，随机种子 43，排除了全部 1,000 个 SFT 原始 ID。该划分与 SFT 训练集和 SFT 验证集都不重叠。最大提示长度 1,912；其中 259/500 条为多调用。
- **ToolShift-200：** 200 条提示，覆盖五个领域（诊所、车队、账本、云服务、校园）的 20 个新 API；每条提示暴露六个工具；包含 160 条单调用和 40 条双调用样例。没有用任何 ToolShift 提示进行训练。

### 3.2 验证器奖励

`toolagent/reward.py` 计算一个标量奖励，并将格式作为硬性门槛：

```
r = 0.10 * legal
  + 0.20 * name_f1
  + 0.50 * argument_field_accuracy
  + 0.20 * semantic_exact
```

`legal` 要求至少有一个可解析的调用、工具名称已知、所有必需参数都存在、没有未知参数，且参数值可转换为 schema 类型。`name_f1` 是工具名称多重集合的 F1。`argument_field_accuracy` 是每个金标准调用中，在强制转换为金标准/API 类型后语义匹配的参数键比例的平均值。`semantic_exact` 要求完整的（名称+参数）多重集合匹配。我们也报告严格的 schema 类型完全匹配指标；语义版本能够容忍 xLAM 已知的类型声明噪声（例如某个整数字段的默认值是浮点数）。

## 4. 方法

所有方法都在 Qwen3.5 语言模型上使用 LoRA（r=16，alpha=32；RL 的 dropout 为 0.0，SFT 的 dropout 为 0.05）；视觉塔保持冻结。SFT 基座只合并一次；RL 适配器在此合并后的基座上评估。

- **SFT：** 在 xLAM 金标准对话上使用仅助手回复的交叉熵。
- **SFT-extra：** 从 SFT 模型出发，在 500 条 RL 提示的金标准答案上继续做 SFT；这是对“更多 SFT 数据”的数据匹配对照。它**不是** RL 方法；它把数据效应与策略优化效应区分开来。
- **RFT / 迭代自训练：** 从 SFT 模型为每条 RL 提示采样 G=4 个补全，保留验证器判定完全正确的补全（每条提示至多两个），再从 SFT 模型进行微调。
- **DPO：** 从相同的 G=4 rollout 中，在奖励差距至少为 0.1 时，选取奖励最高的合法补全和奖励最低的合法补全；使用 beta=0.1，并以 SFT 模型作为参考模型进行训练。
- **GRPO：** 从 SFT 模型进行在策略 rollout（提升空间探测中 G=4；2B 在探测显示可用组仅占 21.6% 后采用 G=8、30 步；0.8B 采用 G=16、50 步，seed 42/43）；使用组归一化优势；PPO 裁剪系数 0.2；相对于 SFT 参考模型的 KL(k3) 系数为 0.001。参考模型通过禁用 RL 适配器（`model.disable_adapter()`）得到相同权重，因此无需存储第二个基座模型。

SFT/RFT 使用 `train_sft.py`；DPO 和 GRPO 使用自定义单 GPU 训练器（`train_dpo.py`、`train_grpo.py`）。所有方法都使用 HuggingFace 生成；本研究不要求使用 vLLM。

## 5. 实验配置

- **模型：** Qwen3.5-0.8B、-2B、-4B；三个规模均包含基座和 SFT 模型。
- **完整方法比较：** 2B：基座/SFT/SFT-extra/RFT/DPO/GRPO；0.8B：基座/SFT/GRPO；4B：基座/SFT 作为规模对照。
- **单 GPU：** 2B/4B 和 0.8B SFT 使用 RTX 3090 24GB；0.8B GRPO seed 42 使用 RTX 4090 24GB（当时 3090 售罄），seed 43 使用 3090。SFT：有效批大小 8，2B 训练 100 步（0.8B/4B 为 50 步）；RFT/SFT-extra：50 步；DPO：20 步（95 对）；GRPO：2B 30 步（G=8），0.8B 50 步（G=16，seed 42/43）。
- **评估：** 贪心解码，生成 256 个新 token；xLAM 验证集（100）、留出的 RL-val（100）和 ToolShift-200（200）；报告格式/合法/工具名/严格完全匹配/语义完全匹配。

## 6. 结果

### 6.1 规模与 SFT 饱和（xLAM 验证集，100 条提示）

| 模型 | 基座格式 | 基座合法 | 基座工具名 | 基座语义 | SFT 语义 |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | 97 | 97 | 94 | 64 | 76 |
| Qwen3.5-2B | 99 | 99 | 98 | 74 | 83 |
| Qwen3.5-4B | 100 | 100 | 99 | 75 | 85 |

SFT 提高了语义完全匹配率，并修复了大多数格式/合法性失败，但最受关注的格式/合法性指标很早就已饱和；2B 的 SFT 模型已经接近 4B 的 SFT 模型（83 对 85）。

### 6.2 ToolShift-200（未见过的工具）

| 模型 | 基座工具名 | 基座语义 | SFT 语义 |
|---|---:|---:|---:|
| 0.8B | 89 | 80.5 | 74 |
| 2B | 89.5 | 80 | 88 |
| 4B | 95.5 | 84 | 90.5 |

SFT 在未见过的工具上的效果存在规模依赖：它提升了 2B（80→88）和 4B（84→90.5），而 0.8B 的点估计下降（80.5→74；95% CI 含 0，p=0.072），尽管 0.8B 的分布内语义完全匹配率有所提高（64→76）。2B 的改进还修复了多调用低估问题（平均预测调用数 1.095→1.2，金标准为 1.2）。这表明低容量 SFT 可能过拟合 xLAM 的工具分布，但 0.8B 的负迁移本身不是统计显著的结论。

### 6.3 RL 提示的提升空间（2B SFT，全部 500 条提示）

在完整的 500 条提示、与训练不重叠的 RL 划分上（2,000 个样本，G=4），SFT 模型的语义完全匹配率为 76.5%，pass@4 为 83.8%，平均奖励为 0.9036，但仅有 **21.6% 的可用组**（组内奖励标准差 > 1e-6）。格式/合法性分别为 99.25%/99.1%，因此剩余错误集中在参数/多调用行为上。这正是 GRPO 必须面对的情形：大多数组产生的优势为零。留出集 RL-val/xLAM/ToolShift 上的 RL 方法结果见 6.4–6.5 节。

### 6.4 2B 规模下的后训练方法（留出集语义完全匹配率）

| 方法 | RL-val | xLAM 验证集 | ToolShift |
|---|---:|---:|---:|
| SFT | 81 | 83 | 88 |
| SFT-extra（RL 提示金标准答案） | 81 | 80 | 90.5 |
| RFT（验证器过滤的自训练） | 87 | 81 | 88 |
| DPO（验证器偏好） | 81 | 82 | 90 |
| GRPO（G=8，30 步） | 81 | 81 | 88 |

数据匹配对照 SFT-extra 在 RL-val 上并未优于 SFT（81 对 81），而 RFT 将其提升了 6 个点（81→87），但未提升 xLAM/ToolShift。DPO 和 SFT-extra 以小幅降低 xLAM 为代价提升了 ToolShift（88→90/90.5）。2B GRPO 有 8/30 个可用组（26.7%），KL 约为 1e-5，未产生可测量的留出集收益。没有哪种方法在三个评估上都占优。

### 6.5 0.8B GRPO：相对 SFT 的 OOD 修复，但 seed 方差明显

| 0.8B | RL-val | xLAM 验证集 | ToolShift |
|---|---:|---:|---:|
| 基座 | 64 | 64 | 80.5 |
| SFT | 77 | 76 | 74 |
| GRPO seed 42（G=16，50 步） | 77 | 77 | **82.5** |
| GRPO seed 43（G=16，50 步） | 79 | 78 | 78.5 |
| GRPO 均值 | 78 | 77.5 | 80.5 |

配对 bootstrap/McNemar（10,000 次重采样）显示：SFT−base 为 −6.5pp，95% CI [−13.0, 0.0]，p=0.072，0.8B 的 SFT OOD 下降只是点估计，未达到 0.05 显著。相对 SFT，seed 42 为 +8.5pp（[3.0, 14.0]，p=0.0046），seed 43 为 +4.5pp（[1.0, 8.5]，p=0.035），两个 seed 都高于 SFT；相对 base，seed 42 为 +2.0pp（[−3.0, 6.5]，p=0.541），seed 43 为 −2.0pp（[−7.5, 3.5]，p=0.608），两个 seed 的均值 80.5 只回到 base。RL-val（77/79）和 xLAM（77/78）差异较小，CI 含 0。seed 42 使用 19/50 可用组（38%）、mean reward 0.8504、KL 约 2.9e-4、峰值 11.75GB，4090 上约 13.5 分钟；seed 43 使用 26/50（52%）、mean reward 0.8352、KL 约 1.3e-4、峰值 11.9GB，3090 上约 17.3 分钟；两者均 G=16、50 步。因此这是**相对 SFT 的 OOD 修复**，但两个 seed 的均值只与 base 持平，且 seed 方差明显。

评测 batch 说明：0.8B ToolShift 的 base/SFT 预测使用 batch 4，GRPO 使用 batch 8；一次误操作的 batch-8 base 重跑使 base 从 80.5 变为 81.5（2/200），本节的 CI 使用原始 batch-4 预测。

## 7. 分析

- **饱和是指标相关的。** 对强指令微调基座而言，格式和合法性很容易达到；语义完全匹配与多调用行为才是有用的提升空间。
- **效应具有分布特异性。** 同一个 2B SFT 模型在 xLAM 验证集上得分为 83%，在与训练不重叠的 RL 提示划分上为 76.5%；RL-val 划分为 81%。因此，在 RL 提示上训练衡量的分布不同于 xLAM/ToolShift。RFT 提升了 RL-val（81→87），但未提升 OOD 集合；DPO 和 SFT-extra 提升了 ToolShift，但未提升 RL-val/xLAM。提升空间、方法选择和评估分布必须一起报告。
- **规模相关的 OOD 效应。** SFT 在 2B/4B 上提升了 ToolShift，而 0.8B 的点估计下降（80.5→74）；该下降的 95% CI 含 0（p=0.072），因此负迁移只是提示性结论。0.8B 两个 G=16 GRPO seed 的 ToolShift 为 82.5/78.5，均值 80.5，仅与 base 持平。
- **GRPO 的瓶颈是组内方差，而不是 rollout 数量。** 在 G=4 时，500 条 RL 提示只产生 21.6% 的可用组；2B 训练中 G=8、运行 30 步时为 26.7% 的可用组，八个可用组和约 1e-5 的 KL 不足以改变留出集指标。0.8B 的两个 G=16 seed 可用组为 38%/52%，都高于 SFT，但均值仅回到 base、RL-val 差异很小；这更像 regime 和 seed 相关的效应，而不是“GRPO 一律有效/无效”。
- **RL 与更多 SFT 的对比。** 数据匹配的 SFT-extra 对照没有复现 RFT 在 RL-val 上的收益，暗示这是一种自训练/过滤效应，而非单纯的额外监督。2B 上 GRPO 不优于任一基线；0.8B 上两个 seed 都高于 SFT，但均值仅 80.5（base），RL-val 未稳定提升。诚实的结论是：后训练的效果取决于分布、规模、seed 和预算，并非一律优于 SFT。

## 8. 局限性

- 2B 方法网格和 4B 只使用一个随机种子；0.8B GRPO 有 seed 42/43 两个种子，但其他方法没有多种子 CI。
- 仅单轮工具调用；不涉及工具执行，也不涉及多轮信用分配。
- xLAM 是合成/公开数据；Qwen3.5 可能见过相关的公开工具调用数据。ToolShift 是一种缓解措施，并非数据污染证明。
- 使用 0.8B/2B/4B 小规模模型和 1k SFT + 500 条 RL 提示；这些结果是关于提升空间和方法行为的证据，并非达到 BFCL 水平的结论。
- 0.8B 的 SFT 有意在 checkpoint-50 停止（以释放 GPU 资源给 2B 的 RL）；0.8B/4B 的 SFT 步数预算与 2B 的 100 步不同。DPO 使用 20 步/95 对；2B GRPO 使用 30 步/G=8；0.8B GRPO 使用 50 步/G=16（seed 42/43）；这些预算都较小。RL-val 有 100 条提示，用作留出集检查，而非排行榜。
- 不同规模的步数预算以及各方法的步数并不一致（SFT 2B=100，0.8B/4B=50；SFT-extra/RFT=50；DPO=20；2B GRPO=30；0.8B GRPO=50），且 0.8B GRPO seed 42 用 4090、seed 43 用 3090，因此 0.8B 与 2B 的 GRPO 比较不是预算/硬件对齐的；方法比较是一个初步的受控实验网格，而不是计算量对齐后的最终答案。
- batch 敏感度：0.8B ToolShift 的 base/SFT 预测用 batch 4，GRPO 用 batch 8；一次误操作的 batch-8 base 重跑使 base 从 80.5 变为 81.5（2/200），因此 CI 使用原始 batch-4 预测，最终协议应固定 batch。

## 9. 贡献与可复现性

1. 在确定性验证器下，对 SFT、RFT、DPO 和 GRPO 进行可复现的单 GPU 比较，包括数据匹配的 SFT-extra 对照和留出的 RL-val 划分。
2. 一项具有分布特异性和规模依赖性的发现：RFT 提升了 RL-val 但未提升 OOD；DPO/SFT-extra 提升了 ToolShift 但未提升 RL-val/xLAM；SFT 提升了 2B/4B 的 ToolShift，而 0.8B 点估计下降（CI 含 0）；0.8B 的两个 G=16 GRPO seed 高于 SFT（82.5/78.5 对 74），但均值 80.5 仅回到 base；2B 的 G=8 GRPO 未产生可测量的留出集收益。
3. ToolShift-200，一个小型未见工具评测集，以及一个能揭示而非掩盖饱和现象的稠密验证器奖励。
4. 开放代码、数据清单、日志，以及一份明确列出局限性的诚实报告——既包含负结果，也包含正结果。

公开仓库包含代码、报告、文档和一个小型 ToolShift 划分；大型 adapter、checkpoint、训练日志和完整评估文件位于 `/root/shared-nvme/ToolAgent-RL`。完整实验矩阵可通过 `README.md` 中的命令复现。

## 参考文献

1. Ouyang et al. Training language models to follow instructions with human feedback. 2022. arXiv:2203.02155.
2. Schulman et al. Proximal Policy Optimization Algorithms. 2017. arXiv:1707.06347.
3. Rafailov et al. Direct Preference Optimization. 2023. arXiv:2305.18290.
4. Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. 2024. arXiv:2402.03300.
5. DeepSeek-AI. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. 2025. arXiv:2501.12948.
6. Zelikman et al. STaR: Bootstrapping Reasoning With Reasoning. 2022. arXiv:2203.14465.
7. Singh et al. ReST: Reinforced Self-Training. 2023. arXiv:2308.08998.
8. Liu et al. APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets. 2024. arXiv:2406.18518.
9. Yao et al. ReAct: Synergizing Reasoning and Acting in Language Models. 2022. arXiv:2210.03629.
10. Nakano et al. WebGPT. 2021. arXiv:2112.09332.
11. Wang et al. Voyager: An Open-Ended Embodied Agent. 2023. arXiv:2305.16291.
