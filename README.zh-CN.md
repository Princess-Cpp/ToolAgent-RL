# ToolAgent-RL

**可验证奖励下的工具调用后训练：SFT、RFT、DPO、GRPO 的单卡受控对比。**

> **修订说明（2027-01-01）：** 本仓库的结果在审计 xLAM 工具 schema 转换器（类型解析、required 推断、数组 `items`）后重新生成。SFT 在三个规模上都提升了 ToolShift。原始 0.8B checkpoint 仍为 74，但两个 seed 的 legacy-schema 重训为 84.5/85.0、fixed SFT 为 87/85；受控 2×2 消融发现 type/items 效应在 seed 42 为 +2.5 个百分点、seed 43 为 0.0（均值 +1.25），required 推断没有可测效应。type 效应对 seed 敏感；历史 74→86 的差距不能只归因于 schema。审计、消融和归因局限见公开技术报告。

这是两阶段项目的 Phase 2；Phase 1 是 `ToolAgent-SFT`（报告：
[`docs/PHASE1_SFT.md`](docs/PHASE1_SFT.md)）。Phase 1 代码已包含在本仓库，SFT baseline 在每组对比中复用。

> 新读者可以从 [`docs/READING_GUIDE.md`](docs/READING_GUIDE.md) 开始；重跑细节见 [`docs/RERUN_STATUS.md`](docs/RERUN_STATUS.md)。

## 修复后变化

官方 60k xLAM 文件并没有数据卡里描述的 `required` 字段。修复后的转换器现在会：

- 解析 `int, optional`、`List[int]`、`Tuple[float, float]`、`Dict[str, Any]` 等注解；
- 推断数组 `items` 和对象 `additionalProperties`；
- 在显式字段缺失时，根据是否存在 `default`/`optional` 推断 `required`（与常见上游兼容实现一致）。

对 60k 原始数据的统计：

| 项目 | 数量 | 比例 |
|---|---:|---:|
| 类型转换发生变化的参数 | 66,430 / 362,482 | 18.33% |
| 变为 `required` 的参数 | 92,168 / 362,482 | 25.43% |
| 获得推断 `items` 的数组参数 | 22,196 / 26,447 | — |

受控 0.8B 消融发现 type/items 效应在 seed 42 为 +2.5pp、seed 43 为 0.0（均值 +1.25），required 推断没有可测效应；这些转换统计不是性能效应。所有训练、reward 和评测都已使用修复后的数据重跑；旧 `outputs/` 仍保存在私有存储中作为审计材料，不用于下面的数字。

## 研究问题

1. SFT 之后，在线 RL（GRPO）能否提升工具调用准确率，还是 verifier 过滤的自训练（RFT）已经足够？
2. 答案是否取决于基座规模（0.8B/2B/4B）、数据分布或 GRPO 组内奖励方差？
3. xLAM 同分布验证集上的收益是否能迁移到训练中从未出现过的新工具 schema（ToolShift-200）？

## 数据

- **xLAM 公开镜像**（`lockon/xlam-function-calling-60k`，CC-BY-4.0，引用 APIGen arXiv:2406.18518），用修复后的转换器重新处理：
  - SFT：900 train / 100 val；总 token 629,737 / 69,353；被监督 token 71,780 / 7,913；mask 校验通过。
  - **RL prompt**：500 条（seed 43），与 1,000 条 SFT raw id 不相交。
  - **RL-val**：100 条（seed 44），与 SFT 和 RL prompt 均不相交。
- **ToolShift-200**：5 个领域、20 个新 API、200 条提示；每条暴露 6 个工具；160 条单调用 + 40 条双调用；不参与训练。

## 方法（单卡 24GB；3090/4090）

| 方法 | 初始化 | 训练信号 |
|---|---|---|
| base | Qwen3.5-0.8B / 2B / 4B | 无 |
| SFT | base + LoRA | 900 条 xLAM gold 对话 |
| SFT-extra（gold-data continuation） | SFT + 新 LoRA | 500 条 RL prompt 的 gold 答案 |
| RFT | SFT + 新 LoRA | 采样 G=4，保留 verifier-exact 生成并微调 |
| DPO | SFT + 新 LoRA | verifier 偏好对，参考模型 = SFT |
| GRPO | SFT + 新 LoRA | on-policy rollout；密集 verifier reward；组内归一化 advantage；KL(k3) 到 SFT；PPO clip 0.2 |

**SFT-extra 是项目内部的数据基线名称，不是标准方法名。** 它指在 SFT 模型上、用同一批 500 条 RL prompt 的 gold 答案继续做第二阶段 SFT；不是额外多训几轮 SFT，也不是 RL 方法。

Verifier 是确定性的：格式硬门控、合法性、工具名 F1、参数字段准确率和语义完全匹配。GRPO 通过 `model.disable_adapter()` 复用 SFT 权重作为参考，不需要第二份 4B 权重。rollout 用 HF 生成；报告中的单卡结果不要求 vLLM。另外做了一次 base/SFT-LoRA Qwen3.5-0.8B 的 vLLM 0.36 工程检查，见 [`docs/VLLM_BENCHMARK.md`](docs/VLLM_BENCHMARK.md)。

## 评测

- **xLAM-val**：100 条 SFT validation 提示；训练时监控 val loss，因此不是 untouched final test；
- **RL-val**：100 条 RL 分布 held-out test 提示；
- **ToolShift-200**：200 条未见工具的 held-out test 提示；
- greedy decoding、256 新 token；修复后统一 batch size 4；
- 指标：格式、合法性、tool-name exact/F1、strict/semantic exact、参数字段准确率、组内 reward 方差、可用组比例。
- vLLM 引擎检查：Qwen3.5-0.8B / ToolShift-200 上，vLLM 0.36.0 的 semantic exact 为 base 81.5%、SFT-LoRA 87.0%（HF 81.5% / 86.5%）；200 条分别 4.4s / 9.3s，缓存加载约 26s。单卡，未做 TP/rollout。设置与限制见 [`docs/VLLM_BENCHMARK.md`](docs/VLLM_BENCHMARK.md)。

## 结果

### 规模与 SFT（语义完全匹配）

| 模型 | base xLAM-val | SFT xLAM-val | base ToolShift | SFT ToolShift |
|---|---:|---:|---:|---:|
| 0.8B | 68 | 72 | 80.5 | **86** |
| 2B | 77 | 81 | 80 | 88 |
| 4B | 78 | 84 | 84 | 90.5 |

SFT 在**三个规模上都提升了 ToolShift**。0.8B 上，SFT−base 的 ToolShift 配对差异为 **+5.5pp，95% CI [1.5, 10.0]，McNemar p≈0.019**。旧 0.8B SFT 模型在修复后评测下仍是 74；两个 seed 的 legacy-schema 重训为 84.5/85.0、fixed-schema SFT 为 87/85。受控 2×2 消融发现 type/items 效应在 seed 42 为 +2.5pp、seed 43 为 0.0（均值 +1.25），required 推断无可测效应；type 效应对 seed 敏感，历史 74→86 的差距不是单纯的 schema 效应。

### 2B 后训练方法网格（语义完全匹配）

| 方法 | xLAM-val | RL-val | ToolShift |
|---|---:|---:|---:|
| SFT | 81 | 81 | 88 |
| SFT-extra（RL prompt 的 gold 答案） | **83** | **83** | **90.5** |
| RFT | 81 | 82 | 90.5 |
| DPO | 80 | 80 | 90.5 |
| GRPO（G=8，30 步） | 80 | 81 | 88 |

- **SFT-extra 是 2B 上三个评估集都最强的单一方法。**
- RFT/DPO 相比 SFT 提升了 ToolShift，但没有超过 SFT-extra；RFT 的 xLAM 与 SFT 持平（81 vs 81），DPO 略降至 80。
- 2B GRPO 没有 held-out 增益（9/30 可用组；mean reward 0.8904）。
- RFT 使用 814 条过滤轨迹；DPO 使用 90 对。

### 0.8B 后训练：SFT 很强，GRPO 依赖 seed

| 0.8B（语义完全匹配） | RL-val | xLAM-val | ToolShift |
|---|---:|---:|---:|
| base | 71 | 68 | 80.5 |
| SFT | 75 | 72 | **86** |
| GRPO seed 42（G=16，50 步） | 75 | 68 | 89 |
| GRPO seed 43（G=16，50 步） | 75 | 71 | 80.5 |
| GRPO 均值 | 75 | 69.5 | 84.75 |

- seed 42 相对 SFT：**+3.0pp**，95% CI [1.0, 5.5]，p≈0.031；相对 base：**+8.5pp**，p≈1.5e-5。
- seed 43 相对 SFT：**−5.5pp**，95% CI [−10.5, −0.5]，p≈0.052；相对 base：0.0pp，p=1。
- 两个 seed 均值在 ToolShift 上低于 SFT（84.75 对 86），RL-val/xLAM 也没有超过 SFT；可用组分别为 16/50 和 22/50。

## 主要结论

1. **旧 0.8B SFT 负迁移没有被新的同协议重训复现。** 原始 checkpoint 仍为 74，但两个 seed 的 legacy 重训为 84.5/85.0、fixed SFT 为 87/85；SFT 在 0.8B/2B/4B 上都提升 ToolShift。2×2 消融显示 type/items 效应 seed 42 为 +2.5pp、seed 43 为 0.0（均值 +1.25），required 推断无效应，74→86 不能只归因于 schema。
2. **SFT-extra 是 2B 最强基线**；RFT/DPO 在部分 OOD 指标上有效，但没有超过它。
3. **RL 不能稳定替代 SFT/数据。** 2B GRPO 没有 held-out 收益；0.8B GRPO 高度依赖 seed（ToolShift 89 对 80.5），均值低于 SFT。
4. **没有单一 RL 方法稳定占优。** 修正后的表述是：SFT-extra 在 2B 上占优，RL 的收益依赖方法和 seed，不能概括成“RL 优于 SFT”。

## 产物

- `REPORT.zh-CN.md`：修正后的中文报告。
- `docs/TECHNICAL_REPORT.md` / `docs/TECHNICAL_REPORT.pdf`：独立技术报告（arXiv 风格），定位为 schema 审计 + verifier-based post-training 的“没有稳定 RL 增益”与数据基线研究；附录含 pre-fix/corrected 对照。
- `docs/arxiv/`：arXiv 提交外层材料（摘要、metadata、comments、分类建议、作者信息板式、去本地路径的公开版 PDF）。
- `docs/PHASE1_SFT.md`：更新后的 Phase 1 SFT 报告。
- `docs/RERUN_STATUS.md`：重跑与证据记录。
- `docs/VLLM_BENCHMARK.md`：base/SFT-LoRA 0.8B 的 vLLM 0.36 工程检查与限制。
- `docs/EXPERIMENT_STEPS.md`：逐命令 SFT 指南。
- 新产物：`data/fixed/`、`outputs/fixed_*`、`outputs/fixed_eval/`（私有共享存储）。
- 旧 `data/processed/` 和 `outputs/` 保留作审计，不用于当前数字。
- 大模型权重、adapter、checkpoint 和原始日志不进入公开仓库。

## 局限

- 2B 方法网格和 4B 单 seed；0.8B GRPO 有两个 seed，但其他方法没有多 seed CI；
- 单轮工具调用，无真实工具执行、无多轮 credit assignment；
- xLAM 是公开合成数据，Qwen3.5 可能见过相关公开数据；ToolShift-200 是缓解措施，不是污染证明；
- 0.8B/2B/4B 规模较小；SFT 预算不同（0.8B/4B 50 步，2B 100 步）；
- 修复后的结果依赖转换器；旧报告和旧简历数字不能与新数字混用。
