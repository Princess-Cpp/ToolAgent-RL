# 阅读指南（ToolAgent-SFT → ToolAgent-RL）

这份指南按“先结论、再证据、最后代码”的顺序组织。项目是 **两阶段 ToolAgent 项目**（Phase 1 SFT → Phase 2 RL），不是两个独立项目。

## 10 分钟：先建立总体印象

1. [README.md](../README.md) / [README.zh-CN.md](../README.zh-CN.md)：
   - Project history：SFT → RL 两阶段；
   - 三个评测集：RL-val、xLAM、ToolShift；
   - 0.8B 的两个 seed、CI 和“均值只回到 base”的结论；
   - Limitations。
2. [REPORT.zh-CN.md](../REPORT.zh-CN.md)（或英文版）：
   - **6.5**：0.8B GRPO 的两个 seed 和 CI；
   - **6.4**：2B 上 SFT / RFT / DPO / GRPO；
   - **8**：局限。

先不要从 `scripts/` 开始读；先把研究问题和结论记住。

## 30 分钟：把证据读明白

按这个顺序读报告：

1. 摘要与研究问题；
2. 数据与确定性 verifier（3.1–3.2）；
3. 方法（第 4 节）；
4. 结果（6.1–6.5）；
5. 分析（第 7 节）；
6. 局限与贡献（8–9）。

然后读 [PHASE1_SFT.md](PHASE1_SFT.md)，弄明白 Phase 1 的 SFT baseline。Phase 1 只做 SFT，Phase 2 在它的模型上继续做 RFT / DPO / GRPO。

## 关键数字（semantic exact）

0.8B：

| 方法 | RL-val | xLAM | ToolShift |
|---|---:|---:|---:|
| base | 71 | 68 | 80.5 |
| SFT | 75 | 72 | 86 |
| GRPO seed 42 | 75 | 68 | 89 |
| GRPO seed 43 | 75 | 71 | 80.5 |
| GRPO 均值 | 75 | 69.5 | 84.75 |

配对 bootstrap / McNemar（10,000 次重采样）：

- SFT − base：**+5.5pp，95% CI [1.5, 10.0]，p=0.019**；0.8B 上 SFT 的 ToolShift 提升是显著的，旧的“下降”结论已撤回。
- seed 42 − SFT：+3.0pp，[1.0, 5.5]，p=0.031；seed 43 − SFT：−5.5pp，[−10.5, −0.5]，p=0.052。
- seed 42 − base：+8.5pp，[5.0, 12.5]，p=1.5e-5；seed 43 − base：0.0pp，[−6.5, 6.5]，p=1.0；**两个 seed 的均值 84.75，低于 SFT 的 86**。
- 0.8B 训练：seed 42 为 16/50 usable（32%）、mean reward 0.8722；seed 43 为 22/50（44%）、mean reward 0.8666。两者都是 G=16、50 步。

2B：

- xLAM / RL-val / ToolShift：SFT 81/81/88；RFT 81/82/90.5；DPO 80/80/90.5；SFT-extra **83/83/90.5**；GRPO 80/81/88。
- 2B GRPO 是 G=8、30 步，9/30 usable（30%），没有 held-out 增益。
- 2B RL prompt（G=4）上 SFT 的 exact 为 76.8%；RFT 使用 814 条过滤轨迹，DPO 使用 90 对。

## 90 分钟：读代码

按依赖顺序读：

1. `toolagent/reward.py`：格式硬门槛、合法性、工具名 F1、参数准确率、semantic exact；
2. `toolagent/metrics.py`、`schema.py`：评测指标与参数类型；
3. `toolagent/rollout.py`：生成、trim、log-prob；
4. `scripts/train_grpo.py`：GRPO 训练循环、reference-sharing、KL、PPO clip；
5. `scripts/evaluate.py`：三套评测和逐样本记录；
6. `scripts/analyze_08b_ci.py`：配对 bootstrap 和 McNemar；
7. `scripts/prepare_rl_data.py`、`generate_newtool_eval.py`：RL 切分与 ToolShift；
8. `tests/test_core.py`。

## 怎样讲才不会过度承诺

- 不说“RL 比 SFT 强”作为无条件结论；准确说法是“2B SFT-extra 是最强基线；2B GRPO 无增益；0.8B GRPO 一个 seed 高于 SFT、一个低于 SFT，均值低于 SFT”。
- 不说“SFT 显著损害了 0.8B 的新工具泛化”；修复后 SFT−base 是 **+5.5pp，p=0.019**，方向相反。
- 不把 0.8B 的 89 当成稳定结果；两个 seed 是 89/80.5，均值 84.75。
- 不声称做过 learned reward model 对照、执行级状态验证或多轮工具交互。
- 明确局限：单轮、样本量 100/200、2B 方法基本单 seed、0.8B 只有 GRPO 有两个 seed、无真实工具执行。

## 复现与产物

- 公开仓库包含代码、文档、报告、Phase 1 文档和小型 ToolShift 划分。
- SFT / RL 的 processed splits、完整 outputs、训练日志、adapter/checkpoint 在私有存储中，不在公开仓库；数据生成脚本和 manifest 在仓库内。
- 命令和评测说明见 README 与技术报告附录。
- 工作笔记（`INTERVIEW_NOTES.md`、`RESEARCH_DIRECTION.md`）保留在本地，不进入公开仓库。

## 面试前只记三句话

1. 研究问题：强 SFT 之后，SFT/RFT/DPO/GRPO 各自在哪个分布上有效？
2. 关键结果：修复 schema 后 SFT 在 0.8B/2B/4B 都提升 ToolShift；2B SFT-extra 三个评测都最好；2B GRPO 无增益，0.8B GRPO 的 89/80.5 依赖 seed。
3. 关键边界：单轮、无执行级验证、样本小、方法单 seed、0.8B GRPO 的 seed 方差明显。
