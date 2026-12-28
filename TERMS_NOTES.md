# ToolAgent-RL 术语与概念说明

本文档整理与 [REPORT.zh-CN.md](REPORT.zh-CN.md) 相关的基础术语，供后续研究、写作、汇报和答辩参考。

表里的“英文全称”列给出缩写展开；专有名称/记号没有通用全称时用 `—` 表示。

| 术语 | 英文全称 | 中文 | 含义 / 本报告中的用法 |
|---|---|---|---|
| holdout | — | 留出集 / 保留集 | 不参与训练、用于评估的数据 |
| OOD | Out-of-Distribution | 分布外 | 评测分布与训练分布不同 |
| point estimate | — | 点估计 | 用一个具体数值估计指标 |
| confidence interval | — | 置信区间 | 表示点估计的不确定性范围 |
| z | z-score | 标准正态分位数 | 95% 双侧置信水平用 z=1.96 |
| coverage | coverage probability | 覆盖率 | 重复抽样下，区间覆盖真实参数的比例 |
| credible interval | credible interval | 可信区间 | 贝叶斯框架下给定数据的后验区间，解释不同于置信区间 |
| bootstrap | bootstrap | 自助法 | 有放回重采样，估计统计量的抽样分布 |
| paired bootstrap | paired bootstrap | 配对 bootstrap | 对同一批样本的两种结果配对重采样，估计差异的置信区间 |
| percentile bootstrap | percentile bootstrap | 百分位 bootstrap | 用 bootstrap 分布的分位数构造置信区间 |
| ToolShift-200 | — | — | 本项目自建的新工具 OOD 测试集 |
| BFCL | Berkeley Function Calling Leaderboard | 伯克利函数调用排行榜 | 公开的工具调用 benchmark |
| UC Berkeley | University of California, Berkeley | 加州大学伯克利分校 | BFCL 的推出机构 |
| τ-bench | — | — | 多轮工具调用 Agent 基准 |
| pass@k | — | — | k 次中至少一次成功 |
| pass^k | — | — | k 次全部成功 |
| greedy decoding | — | 贪心解码 | 每步取当前概率最高的 token；不做采样 |
| P95 | 95th percentile | 第 95 百分位数 | 衡量数据长尾的统计量 |
| p-value | probability value | P 值 | 原假设成立时观察到当前或更极端结果的概率 |
| null hypothesis | — | 原假设 | 统计检验中先假定成立的命题 |
| McNemar test | — | McNemar 检验 | 配对二分类数据的显著性检验 |
| discordant pair | — | 不一致样本对 | 两种方法一个成功、一个失败的配对样本 |
| binomial | binomial distribution | 二项分布 | n 次独立二元试验中的成功次数分布 |
| assistant-only mask | assistant-only label mask | 仅监督 assistant 的标签掩码 | 只对 assistant token 计算 loss，system/user/tool 上下文被忽略 |
| assistant span | — | assistant 片段 | `train_on=true` 的 span；必须是 assistant 且 label 非 IGNORE |
| context span | — | 上下文片段 | `train_on=false` 的 span；label 必须全部是 IGNORE |
| label contract | — | 标签契约 | 数据/标签必须满足的接口约定，由 `check_mask.py` 校验 |
| supervised token | — | 被监督 token | label 不为 IGNORE_INDEX、参与 loss 的 token |
| XML tool call | Extensible Markup Language (XML) tool call | XML 工具调用 | Qwen3.5 用 `<tool_call><function=...><parameter=...>` 表示工具调用 |
| PEFT | Parameter-Efficient Fine-Tuning | 参数高效微调库 | Hugging Face 的 PEFT 库；本项目用它实现 LoRA adapter |
| LoRA | Low-Rank Adaptation | 低秩适配 | 冻结基座，只训练低秩矩阵；本项目 r=16、alpha=32 |
| cu121 | CUDA 12.1 (Compute Unified Device Architecture) | CUDA 12.1 构建 | PyTorch wheel 的 CUDA 构建标签，不是 CUDA Toolkit 版本 |
| transformers | Hugging Face Transformers | Transformers 库 | 加载模型、tokenizer、chat template 的库 |
| Qwen3.5-4B | — | 基座模型 | 4B 级语言模型 + 视觉编码器（多模态），本项目只用文本工具调用数据 |
| Apache-2.0 | Apache License 2.0 | 模型许可证 | Qwen/Qwen3.5-4B 的许可证；不要与 xLAM 数据的 CC-BY-4.0 混淆 |

### 常用缩写（正文中使用）

| 缩写 | 英文全称 | 中文 |
|---|---|---|
| SFT | Supervised Fine-Tuning | 监督微调 |
| RLHF | Reinforcement Learning from Human Feedback | 基于人类反馈的强化学习 |
| PPO | Proximal Policy Optimization | 近端策略优化 |
| DPO | Direct Preference Optimization | 直接偏好优化 |
| GRPO | Group Relative Policy Optimization | 组相对策略优化 |
| GAE | Generalized Advantage Estimation | 广义优势估计 |
| KL | Kullback–Leibler divergence | KL 散度 |
| RFT | Rejection Fine-Tuning / rejection-sampling fine-tuning | 拒绝采样微调；本项目实现为 verifier-filtered self-training |
| RLVR | Reinforcement Learning with Verifiable Rewards | 可验证奖励强化学习 |
| CI | confidence interval | 置信区间 |
| FSDP2 | Fully Sharded Data Parallel 2 | 全分片数据并行 2 |
| MHA | Multi-Head Attention | 多头注意力 |
| GQA | Grouped-Query Attention | 分组查询注意力 |
| RoPE | Rotary Position Embedding | 旋转位置编码 |
| RMSNorm | Root Mean Square Layer Normalization | 均方根层归一化 |
| SwiGLU | Swish-Gated Linear Unit | Swish 门控线性单元 |
| KV Cache | Key-Value Cache | 键值缓存 |

## 1. Holdout

**holdout** 通常译为“留出集”或“保留集”，指特意从训练过程中保留、不让模型见到的数据，用来评估模型对未见数据的泛化能力。

例如有 1000 条数据，可划分为 900 条训练数据、100 条留出数据；训练时只用 900 条，最后用另外 100 条进行评估。

严格来说，要区分两种用途：

- 如果留出数据**只在训练完成后用于最终评估**，它就是 **test set（测试集）**。
- 如果留出数据被用来**选择 checkpoint（训练检查点）、调整超参数或早停**，它则是 **validation set（验证集）**，不能算完全独立的最终测试集。

报告中相关表述：

- **xLAM holdout**：xLAM 中未参与 SFT 训练的 100 条验证样本。
- **held-out RL-val**：100 条用于评估的 RL 提示；报告称其与 SFT 和 RL 训练均不重叠，用于检验模型在未用于训练的同分布提示上是否提升。
- **held-out semantic exact**：在这些未参与训练的评估集上的“语义完全匹配率”，不是新指标。

注意：holdout **不一定是 OOD**。holdout 通常只是“同分布但训练时没见过”；ToolShift-200 使用训练中从未出现过的新工具 schema，因此它既是 holdout，也是 OOD 测试集。

## 2. OOD

**OOD = Out-of-Distribution**，即“分布外”。

它指模型评测时遇到的数据分布与训练数据分布不同。例如：

- **分布内（in-distribution）**：训练中见过的同类工具、同类任务，如 xLAM 留出集；
- **分布外（OOD）**：训练中未见过的新工具 schema、新领域或新调用模式，如 ToolShift-200。

OOD 不等于 holdout：

> holdout 强调“训练没见过”，通常仍是同分布；
> OOD 强调“分布变了”，例如新工具、新领域、新调用方式。

报告中的典型现象：0.8B 模型经 SFT 后，xLAM 同分布语义完全匹配率从 64% 提升到 76%，但在 ToolShift-200 新工具 OOD 上从 80.5% 降到 74%。这提示 SFT 的收益可能具有分布特异性，即只在部分分布上有效；但具体机制仍需更多实验确认。

## 3. 点估计（Point Estimate）

**点估计**是根据当前样本计算出的一个具体数值，用来作为对未知真实值的估计。

例如，0.8B SFT 模型在 ToolShift-200 的 200 条样本上有 148 条语义完全匹配：

```
p_hat = 148 / 200 = 74%
```

74% 就是该准确率的点估计。base 的 80.5% 是点估计，80.5 → 74 的“下降 6.5 个百分点”也是差异的点估计。

但点估计不等于真实值：真实准确率未知，可能存在抽样波动，因此需要置信区间表示不确定性。

- 80.5 → 74：绝对下降 **6.5 个百分点**；
- 相对下降约为 **8.1%**；
- 在 200 条样本上，6.5 个百分点约相当于 13 条样本的差异。

## 4. 置信区间（Confidence Interval, CI）

置信区间用于表示点估计的不确定范围。例如，0.8B SFT 模型在 ToolShift-200 上的点估计是 74%，95% 置信区间约为 [67.5%, 79.6%]。

频率学派的正确解释是：如果重复抽样并重复构建区间，约 95% 的区间会覆盖真实值；它不表示真实值有 95% 的概率落在某一个具体区间内。

### 4.1 95% 置信水平与 z=1.96

`z` 是**标准正态分布的分位数**，不是“伪代码”或“置信区间宽度”。

95% 双侧置信水平意味着：

- 置信水平 = 0.95；
- 显著性水平 α = 0.05；
- 两侧各留 α/2 = 0.025；
- 标准正态分布中间 95% 面积对应：
  ```text
  P(-1.96 < Z < 1.96) = 0.95
  P(Z < 1.96) = 0.975
  ```

所以常用：

| 置信水平 | 双侧 α | z |
|---:|---:|---:|
| 90% | 0.10 | 1.645 |
| 95% | 0.05 | 1.96 |
| 99% | 0.01 | 2.576 |
| 99.9% | 0.001 | 3.29 |

代码里会使用更精确的 `1.9599639845`，写出来通常四舍五入为 `1.96`。

### 4.2 Wilson 区间公式

单模型的比例（如 base 的 161/200）使用 **Wilson score interval**，不是简单地把两个区间相减：

```text
p = k / n
center = (p + z²/(2n)) / (1 + z²/n)
half   = z * sqrt(p(1-p)/n + z²/(4n²)) / (1 + z²/n)

CI = center ± half
```

对 0.8B base（161/200）：

```text
p = 0.805, n = 200, z = 1.96
95% CI ≈ [74.46%, 85.39%]
```

对 0.8B SFT（148/200）：

```text
p = 0.74, n = 200, z = 1.96
95% CI ≈ [67.51%, 79.59%]
```

**不要混淆**：base 和 SFT 的单个 Wilson 区间有重叠，只能说明各自的抽样不确定性；SFT−base 的差异区间来自**配对 bootstrap**（10,000 次，seed=42），不是两个 Wilson 区间相减。代码见 [scripts/analyze_08b_ci.py](scripts/analyze_08b_ci.py)；SFT−base 的 `[-13.0, 0.0] pp`、`p=0.072` 以及 McNemar 检验都在那里。

按报告中的样本量粗略计算：

| 模型 | 点估计 | 95% Wilson CI |
|---|---:|---:|
| 0.8B base | 80.5% | 约 [74.5%, 85.4%] |
| 0.8B SFT | 74.0% | 约 [67.5%, 79.6%] |

两个区间明显重叠，因此不能仅凭 6.5 个百分点的点估计就断言下降稳定。若把两组当作独立样本粗略计算，差异的 95% CI 约为 [-1.7, +14.7] 个百分点，包含 0。但 base 和 SFT 实际使用同一批 200 条测试样本，应采用**配对检验**，例如对每条样本做 McNemar 检验，或按提示做 paired bootstrap。是否显著取决于“base 对、SFT 错”和“base 错、SFT 对”的具体样本数。

xLAM 的 64% → 76% 也有类似问题：n=100，两个 95% CI 分别约为 [54.2%, 72.7%] 和 [66.8%, 83.3%]；粗略的差异 CI 也包含 0。

后续报告建议：

- 关键指标除点估计外，给出 **95% CI**；比例指标可使用 Wilson 区间。
- 比较不同方法时，使用 **paired bootstrap** 或 **McNemar**，不要只根据两个边际置信区间是否重叠下结论。
- 多跑几个随机种子，区分测试集抽样不确定性和训练随机性不确定性。
- 单种子、100/200 条样本的结果应表述为初步证据，不应直接当作已确立的定论。

### 4.3 重复抽样与覆盖率：一个例子

假设真实成功率固定为 **50%**，每次随机抽 200 条，按 95% Wilson 方法构造区间，重复 100 次：

- 长期来看，约 **95%** 的区间会覆盖真实的 50%；
- 约 **5%** 的区间不会覆盖 50%；
- 100 次里实际可能得到 93、94、95、96 个覆盖，不一定恰好是 95 个。

举一个“没覆盖”的例子：

```text
样本：115 / 200 = 57.5%
95% Wilson CI ≈ [50.57%, 64.15%]
真实值：50%
```

这个区间不包含 50%；它属于那约 5% 未覆盖的情况。这里的 `115/200` 只是为了说明“某一次抽样可能错过”，不是在说真实成功率就是 57.5%。

再比如某次 100/200：

```text
样本：100 / 200 = 50%
95% Wilson CI ≈ [43.2%, 56.8%]
```

这个区间包含 50%，属于覆盖的情况。

关键点：

- 真实的 50% 是固定的；每次变化的是抽样得到的区间；
- 区间算出来后，它要么覆盖真实值、要么不覆盖，不存在“这个具体区间有 95% 概率覆盖真实值”；
- 95% 描述的是**区间构造方法在重复抽样下的覆盖率**；
- “某个具体区间有 95% 概率包含真实值”是贝叶斯可信区间的语言，不是频率学派置信区间的语言。

### 4.4 配对 bootstrap（paired bootstrap）

`paired bootstrap` 用来估计**同一批样本上两种方法之差**的置信区间。以 0.8B base/SFT 在 ToolShift-200 为例：

- 200 条 prompt；
- 每条 prompt 同时有 `base_i` 和 `sft_i` 两个 0/1 结果；
- 配对差定义为：
  ```text
  diff_i = sft_i - base_i
  ```
- 点估计：
  ```text
  (148 - 161) / 200 = -6.5pp
  ```

重采样时**不能把 base 和 SFT 分开抽**，必须抽同一条 prompt 的配对：

```python
for _ in range(10000):
    delta = 0
    for _ in range(200):
        i = rng.randrange(200)       # 有放回抽一条样本
        delta += sft[i] - base[i]    # 同时取 base 和 SFT，保留配对
    diffs.append(100 * delta / 200)
```

步骤：

1. 从 200 条 prompt 中有放回地抽取 200 条；
2. 每次同时保留该 prompt 的 base 和 SFT 结果；
3. 计算该次重采样的 `SFT−base` 成功率差；
4. 重复 10,000 次，得到一个差值分布；
5. 取 2.5% / 97.5% 分位数，得到：
   ```text
   SFT−base = -6.5pp
   95% paired bootstrap CI = [-13.0pp, 0.0pp]
   ```

`seed=42` 用于固定重采样的随机数序列，使结果可复现。代码见 [scripts/analyze_08b_ci.py](scripts/analyze_08b_ci.py)。

关键点：

- 这是**对已有 200 条预测做计算重采样**，不是重新训练 10,000 次，也不是重新评测 10,000 个新模型；
- 不是两个独立 Wilson 区间相减；
- 不是把 base 和 SFT 当两组独立样本；
- bootstrap 用来给出**差异的置信区间**；McNemar 用来给出**配对二分类检验的 p 值**，两者配合使用；
- 本项目的结果：SFT−base = `-6.5pp`，95% CI `[-13.0, 0.0]`，McNemar `p=0.072`，因此按 0.05 水平不显著；
- 这里的“95%”仍是区间构造方法的长期覆盖率，不是“这个具体区间有 95% 概率包含真实差异”。

### 4.5 百分位法（percentile bootstrap）

配对 bootstrap 的 10,000 个差值组成一个分布。取这个分布的**第 2.5% 和第 97.5% 分位数**作为 95% 置信区间的上下界，叫做 percentile bootstrap。

计算逻辑（对应 `scripts/analyze_08b_ci.py`）：

```python
diffs = []
for _ in range(10000):
    delta = 0
    for _ in range(200):
        i = rng.randrange(200)       # 有放回抽一条 prompt
        delta += sft[i] - base[i]    # 同一 prompt 的配对差
    diffs.append(100 * delta / 200)

diffs.sort()
lo = diffs[int(0.025 * (10000 - 1))]   # 第 2.5% 分位数附近
hi = diffs[int(0.975 * (10000 - 1))]   # 第 97.5% 分位数附近
```

这里要注意：

- 10,000 次是**计算重采样**，不是训练 10,000 个模型；
- 每次重采样都抽 200 条，且保留同一条 prompt 的 base/SFT 配对；
- 分位数是在“10,000 个差值”上取，不是在原始 200 条样本上取；
- 不是 `均值 ± 1.96 * SE` 的正态近似，因此不要求差值分布严格正态；
- 得到的区间是 `[-13.0pp, 0.0pp]`；它包含 0，因此按 0.05 水平不显著；
- 这里的 95% 仍是构造方法的长期覆盖率，不是“这个具体区间有 95% 概率包含真实差异”。

## 5. ToolShift-200

ToolShift-200 是报告中自建的小型 **OOD 工具调用测试集**，具体设置如下：

- 共 **200 条提示**；
- 覆盖 **5 个领域**：诊所、车队、账本、云服务、校园；
- 涉及 **20 个新 API / 工具 schema**，均为训练中从未出现过的对象；
- 每条提示暴露 **6 个候选工具**；
- 包含 **160 条单调用**和 **40 条双调用**样例；
- 没有任何 ToolShift 提示参与训练。

其主要作用是检验模型在训练中未见过的工具 schema 上的零样本泛化能力，关注指标为语义完全匹配率。

报告中的语义完全匹配结果如下：

| 模型 | base 语义完全匹配 | SFT 语义完全匹配 |
|---|---:|---:|
| 0.8B | 80.5% | 74% |
| 2B | 80% | 88% |
| 4B | 84% | 90.5% |

需要注意，ToolShift-200 是自建的小规模合成评测集，并非 BFCL 这类公开标准 benchmark。它适合用来诊断“SFT 是否伤害 OOD 泛化”这类问题，但 200 条样本仍容易受到抽样波动影响，结论应结合置信区间看待。

## 6. BFCL

**BFCL = Berkeley Function Calling Leaderboard**，即“伯克利函数调用排行榜”。

它是 UC Berkeley 推出的公开评测基准，用于评估大模型的函数调用 / 工具调用能力，主要考察：

- 是否需要调用工具，以及应选择哪个工具；
- 工具名称和参数是否正确，是否遗漏必填项或加入多余参数；
- 是否支持并行调用、多工具调用；
- 模型是否会拒绝无关请求，以及多轮工具调用等场景。

注意拼写：正确缩写是 **BFCL**，不是 BCFL。

与 ToolShift-200 的区别：

> BFCL 是公开、通用的工具调用 benchmark；
> ToolShift-200 是为检验“未见过的工具 schema”而自建的小型 OOD 测试集。

报告中引用 BFCL 主要是说明工具调用评测的公开基准背景；报告也明确表示自身**不是 BFCL 级别的结论**，因为实验规模、数据规模和评测范围都更小。

## 7. UC 与 UC Berkeley

**UC** 在这里指 **University of California（加州大学）**，即美国加利福尼亚州的公立大学系统。

**UC Berkeley** 是 **University of California, Berkeley**，中文通常称为“加州大学伯克利分校”。BFCL 即由加州大学伯克利分校的研究团队推出。

## 8. τ-bench

**τ-bench**（读作 tau-bench）是一个面向工具调用 Agent 的交互式基准，全称为：

> **τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains**

该基准由 Sierra 团队提出，发表于 ICLR 2025。原始版本包含两个客服场景：

- **retail（零售）**；
- **airline（航空）**。

与只判断单次函数调用是否正确的 benchmark 不同，τ-bench 评测的是完整的多轮任务：

1. Agent 与一个**模拟用户**进行多轮对话；
2. 必须遵守给定的业务规则（policy）；
3. 通过 API 工具查询、修改数据库；
4. 最终检查**数据库状态**是否与任务目标一致；
5. 使用 **pass^k** 等指标衡量多次尝试中一致成功的程度。

因此，τ-bench 关注的是 Agent 能否在多轮交互中真正完成任务，涉及用户澄清、状态维护、规则约束和工具执行结果等现实问题。

扩展版本 **τ²-bench** 进一步加入了电信等场景，以及更复杂的双端控制或多领域任务；相关实现可在 [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench) 查看。

与报告中其他评测的关系如下：

| 项目 | 性质 | 主要评测 |
|---|---|---|
| **ToolShift-200** | 自建、单轮、合成 OOD | 新工具 schema 上的语义匹配 |
| **BFCL** | 公开函数调用 benchmark | 工具选择、参数、并行/多调用等 |
| **τ-bench** | 公开多轮 Agent benchmark | 模拟用户交互、规则遵守、数据库最终状态 |

报告当前只做了单轮工具调用，没有真正执行工具，也没有多轮交互；因此 τ-bench 适合作为后续升级到执行级验证和多轮 Agent 设置时的参考基准。

## 9. pass@k 与 pass^k

这两个指标只差一个符号，但含义不同：

- **pass@k**：同一个任务尝试 k 次，**至少一次**成功；
- **pass^k**：同一个任务尝试 k 次，**k 次全部**成功。

pass@k 衡量能力上限或覆盖范围；pass^k 衡量一致性、可靠性。τ-bench 使用 pass^k 来强调 Agent 不应只是“偶尔做对一次”。

如果某个任务单次成功率为 p，且各次尝试近似独立，则：

```
pass@k = 1 - (1 - p)^k
pass^k  = p^k
```

例如 p = 0.8：

| 指标 | 3 次 | 4 次 |
|---|---:|---:|
| pass@k：至少一次成功 | 99.2% | 99.84% |
| pass^k：全部成功 | 51.2% | 40.96% |

如果不同任务的单次成功率 `p_i` 不同，应逐任务计算后取平均：

```
pass@k = (1 / T) * sum_i [1 - (1 - p_i)^k]
pass^k  = (1 / T) * sum_i p_i^k
```

不要直接把整体平均成功率 `p_bar` 代入 `1 - (1 - p_bar)^k`，那只是近似，通常还会高估真实 pass@k。

如果每个任务采样 `n` 次、其中 `c_i` 次成功，pass@k 的常用无偏估计为：

```
pass@k_hat = (1 / T) * sum_i (1 - C(n - c_i, k) / C(n, k))
```

其中 `pass@k_hat` 表示对 pass@k 的估计，`C(a, b)` 为组合数。当 `n = k = 4` 时，它就是“4 次中至少一次成功”。

注意报告中的 **83.8% pass@4** 表示“4 次采样中至少一次语义完全正确”的比例，是能力空间探测，**不是 pass^4 的稳定成功率**，两者不能混用。公式中的独立性假设在实际采样中可能不完全成立，因此结果应结合报告方式解释。

## 10. P95（第 95 百分位数）

**P95** 是第 95 百分位数：把数据从小到大排序后，约有 95% 的样本不超过这个值，最高的约 5% 样本大于这个值。

在 README 中：

> token 长度 350 / 657 / 1174 / 1978（min / median / P95 / max）

表示：

- 最短约 350 个 token；
- 中位数约 657；
- **95% 的样本不超过 1174 个 token**；
- 最长约 1978；
- 只有约 5% 的样本超过 1174，属于长尾部分。

### 为什么报告 P95

P95 的意义是：**用一个较稳健的上界描述数据长尾，同时避免被极端值或平均值误导。**

在 token 长度统计中：

- `min`：最短样本有多短；
- `median`：一半样本的长度；
- `P95`：95% 的样本长度不超过它，是长尾部分的参考边界；
- `max`：最长样本有多长。

只看中位数会忽略长尾；只看最大值又可能被单个极端样本影响。P95 的价值在于说明“绝大多数样本的风险边界在哪里”。

在本项目中，它主要用于设置**最大序列长度**、估算显存和训练成本：

- 如果把最大长度设为 1174，会截断约 5% 的样本；
- 当前样本最大长度为 1978，配置最大序列长度为 2048，基本覆盖全部样本；
- 如果未来数据更多或长文本占比变化，P95 和 max 都需要重新统计。

因此，P95 用于**数据分布和工程预算分析**，不是模型准确率，也不是统计显著性的 p 值。它回答的问题是：

> **要覆盖绝大多数样本，需要准备多长的输入？**

因此 P95 描述的是**数据分布的长尾程度**，不是平均值，不是准确率，也不是 p 值。它和 p 值的区别是：

> **P95：数据本身的分位数。**
> **p 值：某个统计假设下的概率。**

## 11. p 值（p-value）与原假设

**原假设（null hypothesis，H0）** 是统计检验中先假定成立的命题。例如：

> H0：base 和 SFT 在 ToolShift-200 上的真实性能相同。

**p 值**表示：在原假设成立的前提下，观察到当前结果或更极端结果的概率：

```
p = P(观察到当前或更极端结果 | H0 为真)
```

例如，如果 H0 是“base 和 SFT 没有差异”，p = 0.03 表示：如果两者真的没有差异，仅靠抽样波动出现当前这么大或更大差异的概率约为 3%。

常见阈值是：

- `p < 0.05`：数据与原假设不一致，通常称为“统计显著”；
- `p >= 0.05`：现有证据不足以拒绝原假设，但不等于证明原假设成立。

常见错误理解：

- 错误：`p < 0.05` 表示“有 95% 概率方法更好”。
- 错误：`p = 0.03` 表示“原假设有 3% 概率成立”。
- 错误：p 值越小，效果一定越大。

更准确的理解是：p 值只衡量**数据与原假设的冲突程度**，不衡量差异的实际大小。一个很小的提升在样本量很大时也可能显著；一个很大的提升在样本量很小时也可能不显著。

其他注意事项：

- 单侧和双侧检验的 p 值不同，应事先决定；
- 同时比较多个方法、多个指标时，应做多重比较校正，或事先指定主要指标；
- p 值应与效应大小、置信区间和样本量一起报告；
- 不显著不等于“没有差异”，只表示“证据不足”。

## 12. McNemar 检验

**McNemar 检验**用于**配对二分类数据**。典型场景是同一批样本用两种方法评估，例如 0.8B base 和 0.8B SFT 都在 ToolShift-200 的同一批 200 条提示上各判断一次对错。

结果可以整理成：

| | 方法 B 正确 | 方法 B 错误 |
|---|---:|---:|
| **方法 A 正确** | a | b |
| **方法 A 错误** | c | d |

其中：

- `b`：方法 A 正确、方法 B 错误；
- `c`：方法 A 错误、方法 B 正确；
- `a`、`d`：两者都正确或都错误，属于一致样本。

McNemar 检验的原假设是：

```
H0: b = c
```

即两种方法在“一个对一个错”的样本上没有系统性偏向。检验只使用**不一致样本对**（discordant pairs）：`b` 和 `c`，不看 `a`、`d`。

### 精确形式

给定不一致样本数 `n = b + c`，在原假设下：

```
b ~ Binomial(b + c, 0.5)
```

双侧精确 p 值为：

```
p = min(1, 2 * P(X <= min(b, c)))
X ~ Binomial(b + c, 0.5)
```

如果 `b + c = 0`，定义 `p = 1`；如果 `b = c`，两侧尾部之和可能超过 1，因此要封顶为 1。

例如假设 `b = 13，c = 0`，则：

```
n = 13
b ~ Binomial(13, 0.5)
p = 2 * (C(13, 13) / 2^13)
  = 2 / 8192
  = 0.000244140625
```

约等于 `0.000244`。

### 大样本近似

当 `b + c` 较大时，可以使用带连续性校正的卡方近似：

```
chi2 = (|b - c| - 1)^2 / (b + c)
p = P(Chi-Square(1) >= chi2)
```

### 与普通卡方检验的区别

不要使用“独立样本卡方检验”或“两比例 z 检验”，因为 base 和 SFT 使用的是**同一批提示**，两个结果相互配对。独立样本检验会丢失配对信息，不适用于这个场景。

### 报告时需要注意

- 只报告成功率 `161/200` 和 `148/200`，只能得到 `b - c = 13`；
- 无法仅凭两个边缘成功率得到 `b` 和 `c`，因此无法计算唯一的 McNemar p 值；
- 需要逐样本预测，按提示 ID 对齐后统计 `b`、`c`；
- 建议同时报告 `b`、`c`、p 值、成功率差异和配对置信区间；
- 方向判断看 `b` 与 `c`：`b > c` 表示方法 A 在更多不一致样本上更好，`c > b` 表示方法 B 更好；
- 0.8B base/SFT 在 ToolShift-200 的逐样本预测已经核对过；配对 bootstrap 与 McNemar 结果保存在 `outputs/eval/ci_08b_grpo.json`，使用原始 batch-4 预测。SFT−base 的差异为 −6.5 个百分点，95% CI [−13.0, 0.0]，p=0.072，置信区间含 0。

## 13. 二项分布（Binomial）

**二项分布**记为：

```
X ~ Binomial(n, p)
```

它表示：进行 `n` 次相互独立的二元试验，每次成功的概率为 `p`，`X` 是成功总次数。

概率质量函数：

```
P(X = k) = C(n, k) * p^k * (1 - p)^(n - k)
```

其中：

- `n`：试验次数；
- `p`：每次成功的概率；
- `k`：成功次数，取 `0` 到 `n`；
- `C(n, k)`：组合数，表示从 `n` 次中选出 `k` 次成功的方式数。

均值和方差：

```
E[X] = n * p
Var(X) = n * p * (1 - p)
```

成立条件：

1. 试验次数固定为 `n`；
2. 每次只有两种结果，通常记作成功或失败；
3. 每次试验相互独立；
4. 每次成功的概率 `p` 相同。

在 McNemar 检验中：

```
b ~ Binomial(b + c, 0.5)
```

这里的 `n = b + c` 是**不一致样本数**，不是总样本数。原假设下两类不一致样本各占一半，所以“方法 A 正确、方法 B 错误”的数量 `b` 的条件分布是 `Binomial(b + c, 0.5)`。McNemar 的精确 p 值就是基于这个二项分布计算的尾部概率。

注意：`Binomial` 是分布名称；`binomial test` 则是利用二项分布做假设检验的方法，二者不要混淆。

## 14. assistant-only label contract 与 mask 校验

### 14.1 这里的 contract 是什么

`contract` 不是法律意义上的合同，而是**数据构造与训练标签之间的接口约定**。本项目要求：

1. 每条样本按消息/角色切成若干 span，每个 span 有 `role` 和 `train_on`；
2. `train_on=true` 的 span 必须是 assistant，且其中每个 token 的 label 都不是 `IGNORE_INDEX`；
3. `train_on=false` 的 span 不能是 assistant，且 label 必须全部是 `IGNORE_INDEX`；
4. 每条样本至少有一个 supervised token。

`scripts/check_mask.py` 就是在做这项检查；它属于**数据/标签校验**，不代表模型效果。

### 14.2 `check_mask.py` 输出字段

| 字段 | train | val | 含义 |
|---|---:|---:|---|
| `rows` | 900 | 100 | 样本条数 |
| `assistant_spans` | 900 | 100 | `train_on=true` 的 assistant 片段数 |
| `context_spans` | 900 | 100 | `train_on=false` 的上下文片段数（system/user/tool 等） |
| `total_tokens` | 623,286 | 68,529 | tokenize 后所有输入 token 的总数，按当前 max sequence length 截断后统计 |
| `supervised_tokens` | 71,780 | 7,913 | label 不为 `IGNORE_INDEX`、真正参与 loss 的 token 数 |
| `failures` | 0 | 0 | 违反 mask contract 的数量 |
| `passed` | true | true | 是否全部通过 |

这组数字怎么读：

- `assistant_spans`/`context_spans` 是**span 数，不是 token 数**；900 行对应 900 个 assistant span，说明每条样本只有一个 assistant 目标，属于单轮监督设置。
- `total_tokens` 是每条输入序列长度求和，不是 batch padding 后的显存统计；平均每条约 692 token（train）和 685 token（val）。
- `supervised_tokens` 平均每条约 80 个 token；train 占比约 11.5%，val 约 11.5%，说明 system/user/tool 上下文都不参与 loss。
- `failures=0`、`passed=true` 表示没有出现 assistant span 混入 context、context 被误算 loss、assistant 被错误忽略或整条样本没有可监督 token；总 `passed` 是 train 与 val 两者的与运算。

对应实现见 [scripts/check_mask.py](scripts/check_mask.py)。

## 15. Qwen3.5 XML 工具调用格式

本项目数据内部用 OpenAI 风格的 `tool_calls` JSON 保存，但 Qwen3.5 的 chat template 会把 assistant 的工具调用渲染成 XML，模型实际生成的目标也是 XML。

一个调用示例：

```xml
<tool_call>
<function=clinic_find_doctor>
<parameter=specialty>
cardiology
</parameter>
<parameter=clinic>
Riverside Clinic
</parameter>
<parameter=available_date>
2026-03-02
</parameter>
</function>
</tool_call>
```

规则：

- 每个工具调用是一个 `<tool_call>...</tool_call>` 块；
- 工具名写成 `<function=工具名>`，不是 `<function>工具名</function>`；
- 参数写成 `<parameter=参数名>值</parameter>`；
- 值可以是多行；`array/object` 通常写成 JSON 字符串，布尔值写成 `true/false`；
- 一个 assistant 回复可以包含多个并列的 `<tool_call>` 块。

数据流：

1. JSON 里的 assistant 消息带有 `tool_calls`；
2. Qwen3.5 chat template / 训练目标渲染成上面的 XML；
3. 模型生成 XML；
4. `toolagent/schema.py` 的 `parse_generated_tool_calls()` 用正则解析 `<tool_call>` 和 `<parameter=...>`；
5. `validate_and_coerce_call()` 再按工具 schema 做类型转换、required 校验和合法性判断。

解析器代码位置：见 [toolagent/schema.py](toolagent/schema.py)；XML 渲染器见 [scripts/generate_newtool_eval.py](scripts/generate_newtool_eval.py) 的 `calls_to_xml()`；示例测试见 [tests/test_core.py](tests/test_core.py)。

注意：XML 工具调用格式是“模型输出/解析协议”，assistant-only label contract 是“哪些 token 计算 loss”的训练数据约定，两者不是同一个层面的东西。

## 16. 训练依赖与版本口径（torch / transformers / peft）

本项目依赖集中在 `requirements.txt`；容易混淆的几个包和版本说明如下。

| 依赖 | 版本 | 是什么 | 不是什么 |
|---|---|---|---|
| `torch` | `2.5.1+cu121` | PyTorch；`+cu121` 表示 CUDA 12.1 构建 | 不是 CUDA Toolkit 安装器；`cu121` 不是机器上唯一 CUDA 版本 |
| `transformers` | `5.14.1` | Hugging Face 的模型/tokenizer/chat template 库 | 不是 CUDA 构建，也不是模型权重本身 |
| `peft` | `0.20.0` | Hugging Face 的 Parameter-Efficient Fine-Tuning 库 | 不是具体算法；LoRA 是它支持的一种方法 |
| `tokenizers` | `0.22.2` | tokenizer 后端 | 不是模型 |
| `accelerate` | `1.15.0` | 设备、混合精度、offload 等辅助库 | 不是分布式训练框架本身 |
| `safetensors` | `0.8.0` | 安全权重序列化格式/库 | 不是训练算法 |
| `huggingface-hub` | `1.33.0` | 模型/数据仓库客户端 | 不是训练框架 |

### 16.1 `torch + cu121`

`torch==2.5.1+cu121` 表示 PyTorch 2.5.1 的 CUDA 12.1 wheel：

```text
torch 2.5.1 + CUDA 12.1 build
```

它需要兼容的 NVIDIA 驱动；但 `+cu121` 是 PyTorch wheel 的编译目标，不等于系统里一定安装了完整 CUDA Toolkit。检查：

```python
import torch
print(torch.__version__)      # 2.5.1+cu121
print(torch.version.cuda)     # 12.1
print(torch.cuda.is_available())
```

### 16.2 `transformers`

Transformers 负责：

- `AutoTokenizer` / `AutoModelForCausalLM` 加载 Qwen；
- chat template 与工具调用文本格式；
- 生成、tokenize、模型配置等接口；
- 与 PyTorch 后端配合运行。

它本身不是 CUDA 版本；CUDA 支持来自 `torch` 的构建。Qwen3.5 的模型结构、chat template 或 tool-call 格式对 Transformers 版本可能敏感，所以这里锁到 `5.14.1`。

### 16.3 `peft` 和 LoRA

- **PEFT** 是 Parameter-Efficient Fine-Tuning 的方法/库统称；
- **LoRA** 是 PEFT 里的具体方法：冻结基座，训练低秩矩阵；
- 项目中 PEFT 主要用于 LoRA adapter，配置为 `r=16, alpha=32`。

代码对象：

- `LoraConfig`：LoRA 的 rank、alpha、target modules 等；
- `get_peft_model` / `PeftModel`：给基座挂 adapter；
- `merge_and_unload`：把 adapter 合并回基座用于评测；
- `disable_adapter`：临时关闭 adapter，本项目用它让同一份 SFT 权重充当参考模型，避免再保存一份 base。

### 16.4 Hugging Face 这个说法要不要写进技术栈

严格说，**Hugging Face 是生态/公司**；技术栈应该写具体的 `Transformers`、`PEFT`、`safetensors` 等库。项目技术栈因此写：

```text
Python、PyTorch、Transformers、PEFT（LoRA）、pytest
```

而不是把 `Hugging Face` 单独列成技术。

## 17. 基座模型与许可证（Qwen/Qwen3.5-4B）

| 项目 | 内容 |
|---|---|
| 基座模型 | `Qwen/Qwen3.5-4B` |
| 许可证 | Apache-2.0 |
| 架构 | 4B 级语言模型 + 视觉编码器（多模态） |
| 本项目用法 | 只用文本工具调用数据；不使用图像输入，也不训练视觉编码器 |
| 使用方式 | 冻结基座、LoRA 微调语言模型；视觉塔保持冻结 |
| 权重分发 | 公开仓库不包含模型权重；权重路径在自己环境/共享存储 |

### 17.1 为什么“多模态模型”可以拿来做纯文本项目

Qwen3.5-4B 是包含视觉编码器的多模态模型，但本项目的数据、训练目标、评估全部是**文本工具调用**：

- xLAM 的输入只有 system/user/tool schema 和 assistant 的 XML 工具调用；
- ToolShift-200 也是纯文本的 20 个新 API 调用；
- 训练只更新 language_model 上的 LoRA adapter，视觉塔不参与训练；
- 项目不声称做过图像/多模态评测。

因此准确的表述是：

> 基座模型是 Qwen/Qwen3.5-4B（4B 级语言模型 + 视觉编码器，多模态）；本项目只使用文本工具调用数据，视觉编码器不参与训练。

### 17.2 两种 license 不要混

- **Qwen/Qwen3.5-4B 模型**：Apache-2.0；
- **xLAM 数据**：CC-BY-4.0，需要保留 APIGen 引用；
- 本项目的代码/报告有自己的仓库；模型权重和完整 outputs 不随公开仓库分发。

模型许可证 != 数据许可证 != 代码仓库许可证。引用/分发模型或数据时，按各自许可证处理。

### 17.3 为什么不是纯文本 4B

Qwen3.5-4B 的多模态结构是模型本身的一部分，不是本项目的输入扩展。把它称为“4B 文本模型”会漏掉视觉编码器；把它称为“4B 多模态项目”又会夸大本项目的实验范围。面试时按上面的准确表述说即可。

## 18. Greedy 解码（Greedy Decoding）

**greedy decoding** 指每一步都选择当前概率最高的 token，不做随机采样：

```python
next_token = argmax(model_logits)
```

生成时重复：

1. 输入 prompt；
2. 模型输出下一步的词表概率；
3. 取概率最大的 token；
4. 把它接回输入，继续生成；
5. 直到遇到 EOS 或达到 `max_new_tokens`。

### 18.1 与采样、beam search 的区别

| 方法 | 怎么选 token | 特点 |
|---|---|---|
| greedy decoding | 每步 argmax | 确定性、简单、快；容易局部最优 |
| sampling | 按概率随机抽 | 需要 `temperature` / `top-k` / `top-p`；结果随机 |
| beam search | 保留多个候选序列 | 更全局，但更贵、也更复杂 |

greedy 不使用 `temperature`、`top-k`、`top-p`；这些参数只在 sampling 时有意义。`do_sample=False` 时，transformers 走 greedy（或配置的 beam search）。

### 18.2 本项目怎么用

`scripts/evaluate.py` 固定使用 greedy decoding：

```text
max_new_tokens = 256
batch_size = 4
decoding = "greedy"
```

原因：

- 去掉采样随机性，使 base 和 SFT 的对比更可复现；
- 固定 `max_new_tokens`、batch size、评测数据和 prompt/tools；
- 让差异更多来自模型权重，而不是采样运气。

代价：

- greedy 是逐步局部最优，可能错过全局更好的序列；
- 工具调用中，如果前面选错参数，后面可能继续沿着错误路径生成；
- 因此还要配合多 seed 训练、更大的 eval 集和配对统计，不能只看单次 greedy 分数。

**注意**：这里的 greedy 是“每步取最大概率 token”的解码策略，不是图算法里的 greedy 算法；也不是“加码”。

## 相关文档

研究方向、真实需求评估与后续实验建议见内部研究方向笔记（本地保留，不进入公开仓库）。本文档只负责术语与概念解释。

数据校验与 XML 解析相关代码：

- [scripts/check_mask.py](scripts/check_mask.py)
- [toolagent/schema.py](toolagent/schema.py)
- [scripts/generate_newtool_eval.py](scripts/generate_newtool_eval.py)
- [tests/test_core.py](tests/test_core.py)
