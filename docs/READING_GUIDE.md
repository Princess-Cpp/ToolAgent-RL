# 阅读指南（ToolAgent-SFT → ToolAgent-RL）

这份指南按“先结论、再证据、最后代码”的顺序组织。项目是 **1 个两阶段 ToolAgent 项目**（Phase 1 SFT → Phase 2 RL），不是两个独立项目；OpenCSR 是另一个项目。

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
| base | 64 | 64 | 80.5 |
| SFT | 77 | 76 | 74 |
| GRPO seed 42 | 77 | 77 | 82.5 |
| GRPO seed 43 | 79 | 78 | 78.5 |
| GRPO 均值 | 78 | 77.5 | 80.5 |

配对 bootstrap / McNemar（10,000 次重采样）：

- SFT − base：−6.5pp，95% CI [−13.0, 0.0]，p=0.072；**SFT 的 0.8B OOD 下降不显著**。
- seed 42 − SFT：+8.5pp，[3.0, 14.0]，p=0.0046；seed 43 − SFT：+4.5pp，[1.0, 8.5]，p=0.035。
- seed 42 − base：+2.0pp，[−3.0, 6.5]，p=0.541；seed 43 − base：−2.0pp，[−7.5, 3.5]，p=0.608；**两个 seed 的均值 80.5 只回到 base**。
- 0.8B 训练：seed 42 为 19/50 usable（38%）、mean reward 0.8504、KL 约 2.9e-4、峰值 11.75GB、约 13.5 分钟；seed 43 为 26/50（52%）、mean reward 0.8352、KL 约 1.3e-4、峰值 11.9GB、约 17.3 分钟。两者都是 G=16、50 步。

2B：

- RL-val / xLAM / ToolShift：SFT 81/83/88；RFT 87/81/88；DPO 81/82/90；SFT-extra 81/80/90.5；GRPO 81/81/88。
- 2B GRPO 是 G=8、30 步，8/30 usable（26.7%），没有可测量的 held-out 增益。
- 2B RL prompt（G=4）上 SFT 为 76.5% exact、pass@4 83.8%、usable 21.6%。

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

- 不说“RL 比 SFT 强”或“GRPO 修复了 0.8B OOD”作为无条件结论；准确说法是“两个 seed 都高于 SFT，但均值只回到 base，且 seed 方差明显”。
- 不说“SFT 显著损害了 0.8B 的新工具泛化”；CI 含 0，p=0.072。
- 不把 0.8B 的 82.5 当成稳定结果；两个 seed 是 82.5/78.5。
- 不声称做过 learned reward model 对照、执行级状态验证或多轮工具交互。
- 明确局限：单轮、样本量 100/200、2B 方法基本单 seed、G/步数/硬件不匹配、batch 4/8 不一致。

## 复现与产物

- 公开仓库包含代码、文档、报告、Phase 1 文档和小型 ToolShift 划分。
- SFT / RL 的 processed splits、完整 outputs、训练日志、adapter/checkpoint 在私有共享存储 `/root/shared-nvme/ToolAgent-RL`，不在公开仓库。
- 命令见 README；报告的 `outputs/eval/` 说明见仓库内文档。
- 工作笔记（`INTERVIEW_NOTES.md`、`RESEARCH_DIRECTION.md`）保留在本地，不进入公开仓库。

## 面试前只记三句话

1. 研究问题：强 SFT 之后，SFT/RFT/DPO/GRPO 各自在哪个分布上有效？
2. 关键结果：0.8B 两个 G=16 seed 都高于 SFT，但均值只回到 base；SFT 的 OOD 下降不显著。
3. 关键边界：单轮、无执行级验证、样本小、预算与 batch 未对齐、seed 方差明显。
