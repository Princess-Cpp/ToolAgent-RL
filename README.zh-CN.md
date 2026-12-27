# ToolAgent-RL

> 本文档为 [README.md](README.md) 的中文译本。

**面向工具调用 LLM 的可验证奖励后训练：受控单 GPU 预算下的 SFT、RFT、DPO 与 GRPO。**

本项目是两阶段项目 **ToolAgent-SFT → ToolAgent-RL** 的 Phase 2；Phase 1 报告见 [docs/PHASE1_SFT.md](docs/PHASE1_SFT.md)，其代码已包含在本仓库中，SFT baseline 在所有对照中复用。Phase 1 表明，在强基座上，格式/合法性指标会饱和，因此真正有趣的问题不是“能否微调”，而是**后训练何时能胜过强 SFT 基线，以及增益来自哪里？**

> 第一次看？先读 [`docs/READING_GUIDE.md`](docs/READING_GUIDE.md)，里面是 10/30/90 分钟的阅读路线。

## 研究问题

1. 在 SFT 之后，在策略 RL（GRPO）能否提升工具调用准确率，还是验证器过滤的自训练基线（RFT）就足够？
2. 答案是否取决于基座模型规模（Qwen3.5-0.8B/2B/4B）、数据分布或 GRPO 组内奖励方差？
3. 在 xLAM 分布内留出集上的收益，能否迁移到一个由全新工具 schema 构成的留出集？这些工具 schema 在训练中从未出现过。

## 数据

- **xLAM 公开镜像**（`lockon/xlam-function-calling-60k`，CC-BY-4.0，引用 APIGen arXiv:2406.18518）：
  - SFT：900 条训练 / 100 条验证，token 长度 350/657/1174/1978（最小值/中位数/P95/最大值），仅助手回复掩码检查通过。
  - **RL 提示划分**：500 条提示，使用 seed 43 生成，排除全部 1,000 个 SFT 原始 ID（900 条训练 + 100 条验证）。最大提示长度 1,912；其中 259/500 为多调用。该划分与 SFT 不重叠；RFT/DPO/GRPO 在这些提示上训练。
  - **RL-val**：100 条提示，使用 seed 44 生成，排除 SFT 训练/验证集和 500 条 RL 提示；其中 53/100 为多调用。这是后训练方法的留出检查集。
- **ToolShift-200**：200 条留出提示，覆盖 5 个领域（`clinic_`、`fleet_`、`ledger_`、`cloud_`、`campus_`）的 20 个新 API；每条提示暴露 6 个工具；包含 160 条单调用和 40 条双调用样例。这些提示从未用于训练。生成器：`scripts/generate_newtool_eval.py`。

## 方法（单张 24GB GPU；3090/4090）

| 方法 | 初始化 | 训练信号 |
|---|---|---|
| base | Qwen3.5-0.8B / 2B / 4B | 无 |
| SFT | 基座 + LoRA | 900 条 xLAM 金标准对话 |
| SFT-extra | SFT + 新 LoRA | 500 条 RL 提示的金标准答案 |
| RFT / 自训练 | SFT + 新 LoRA | 采样 G=4，保留验证器判定完全正确的生成，然后微调 |
| DPO | SFT + 新 LoRA | 验证器偏好对（G=4 样本中的 chosen 与 rejected）；参考模型 = SFT |
| GRPO | SFT + 新 LoRA | 在策略 rollout（G=4 探测；2B 使用 G=8/30 步；0.8B 使用 G=16/50 步，seed 42/43）；稠密验证器奖励；组归一化优势；KL(k3) 到 SFT；PPO 裁剪 0.2 |

验证器是确定性的：格式作为硬性门槛，评分包含合法性、工具名 F1、参数字段准确率和语义完全匹配。GRPO 通过调用 `model.disable_adapter()` 使用与参考模型相同的 SFT 权重，因此不需要第二份 4B 副本。rollout 使用 HuggingFace 生成；本研究有意不要求 vLLM，以保持单 GPU 实验的简洁。

## 评估

- **RL-val**：来自 RL 提示分布的 100 条留出提示。
- **xLAM 验证集**：100 条分布内提示。
- **ToolShift-200**：200 条新工具提示。
- 采用贪心解码，生成 256 个新 token；报告格式/合法/工具名/语义完全匹配、参数字段准确率、组奖励方差和可用组率。
- 保存的适配器通过 `scripts/evaluate.py --adapter ...` 评测；不需要为每种方法合并模型（只需合并 SFT 基座）。

## 结果

### 规模与 SFT（语义完全匹配）

| 模型 | 基座 xLAM | SFT xLAM | 基座 ToolShift | SFT ToolShift |
|---|---:|---:|---:|---:|
| 0.8B | 64 | 76 | 80.5 | **74** |
| 2B | 74 | 83 | 80 | 88 |
| 4B | 75 | 85 | 84 | 90.5 |

SFT 在所有规模上都提高了分布内指标，但在未见工具上的效果在点估计上具有**规模依赖性**：2B/4B 在 ToolShift 上提升，而 0.8B 下降（80.5 → 74；95% CI 含 0，p=0.072）。0.8B 的 SFT 在 checkpoint-50 处停止（50 步），以释放 GPU；4B SFT 也使用 50 步，2B 为 100 步。

### 2B 后训练方法网格（留出集语义完全匹配）

| 方法 | RL-val | xLAM 验证集 | ToolShift |
|---|---:|---:|---:|
| SFT | 81 | 83 | 88 |
| SFT-extra（RL 提示金标准答案） | 81 | 80 | 90.5 |
| RFT（验证器过滤的自训练） | **87** | 81 | 88 |
| DPO（验证器偏好） | 81 | 82 | 90 |
| GRPO（G=8，30 步） | 81 | 81 | 88 |

- RFT 提升了留出的 RL 分布（81 → 87），但未提升 OOD；SFT-extra 没有复现这一收益，暗示这更可能是自训练/过滤效应，而非单纯的额外监督。
- DPO 与 SFT-extra 提升了 ToolShift（88 → 90/90.5），但略微降低了 xLAM；没有方法在三个评估上全面占优。
- 2B GRPO 在 G=4 时可用组占 21.6%，G=8 时为 26.7%（8/30 步）；KL 约为 1e-5，未产生可测量的留出集收益。
- 在 RL 提示划分上，2B SFT 的语义完全匹配率为 76.5%、pass@4 为 83.8%、平均 reward 为 0.9036；格式/合法性分别为 99.25%/99.1%。

### 0.8B 后训练：GRPO 相对 SFT 的 OOD 修复，但 seed 方差明显

| 0.8B（语义完全匹配） | RL-val | xLAM 验证集 | ToolShift |
|---|---:|---:|---:|
| base | 64 | 64 | 80.5 |
| SFT | 77 | 76 | 74 |
| GRPO seed 42（G=16，50 步） | 77 | 77 | **82.5** |
| GRPO seed 43（G=16，50 步） | 79 | 78 | 78.5 |
| GRPO 均值 | 78 | 77.5 | **80.5** |

SFT 的 OOD 下降只是点估计（80.5→74；95% CI 含 0，McNemar p=0.072）。两个 G=16 seed 都高于 SFT：seed 42 +8.5pp（[3.0, 14.0]，p=0.0046），seed 43 +4.5pp（[1.0, 8.5]，p=0.035）；两 seed 均值 80.5 只回到 base。RL-val（77/79）和 xLAM（77/78）差异较小，CI 含 0。seed 42：19/50 可用组（38%）、平均 reward 0.8504、KL 约 2.9e-4、4090 上约 13.5 分钟；seed 43：26/50（52%）、平均 reward 0.8352、KL 约 1.3e-4、3090 上约 17.3 分钟。两者均 G=16、50 步。

评测 batch 说明：0.8B ToolShift 的 base/SFT 预测使用 batch 4，GRPO 使用 batch 8；一次误操作的 batch-8 base 重跑使 base 从 80.5 变为 81.5（2/200），CI 使用原始 batch-4 预测。

## 输出

- `REPORT.md` / `REPORT.zh-CN.md`：研究问题、相关工作、方法、实验设置、结果/消融和局限性。
- `README.md` / `README.zh-CN.md`：项目概览与命令。
- `docs/PHASE1_SFT.md`：Phase 1（ToolAgent-SFT）报告；Phase 1 的代码和 SFT baseline 结果包含在本仓库。
- `outputs/eval/` 的指标、预测和逐样本记录保留在私有共享存储；本仓库包含报告以及 `data/processed/` 下的小型 ToolShift 划分。
- 大型 adapter、checkpoint、完整训练日志和 outputs 不提交，保留在 `/root/shared-nvme/ToolAgent-RL`。
- 个人面试笔记和内部研究方向笔记不进入公开仓库。

## 局限性

- 2B 方法网格和 4B 基本使用一个随机种子；0.8B GRPO 有 seed 42/43 两个种子，但其他方法没有多种子 CI。
- 仅单轮工具调用；没有真实工具执行，也没有多轮信用分配。
- xLAM 是合成且公开的数据；Qwen3.5 可能见过相关的公开函数调用数据。ToolShift-200 是一种缓解措施，但不能证明没有数据污染。
- 使用 0.8B/2B/4B 小规模模型和有限的步数预算：2B SFT 100 步，0.8B/4B SFT 50 步，SFT-extra/RFT 50 步，DPO 20 步（95 对），2B GRPO 30 步（G=8），0.8B GRPO 50 步（G=16，seed 42/43）。seed42 使用 4090、seed43 使用 3090；方法网格是一个初步的受控比较，而不是计算量/硬件对齐后的最终答案。
- batch 敏感度：0.8B ToolShift 的 base/SFT 预测用 batch 4，GRPO 用 batch 8；一次误操作的 batch-8 base 重跑使 base 从 80.5 变为 81.5（2/200）；CI 使用原始 batch-4 预测。
- RL-val 有 100 条提示，用于留出检查，而不是排行榜。
