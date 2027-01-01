# Schema Audits and Data Baselines: No Stable RL Gain from Verifier-Based Post-Training of Tool-Calling LLMs

**Technical Report · 2027-01-01**  
**Xueyan Hu, Fudan University, Shanghai, China**  
*Preprint-style technical report; not peer reviewed.*

## Abstract

This report presents a reproducibility-oriented study of verifier-based
post-training for tool-calling language models. Starting from a single-GPU
comparison of SFT, SFT-extra (gold-data continuation SFT), verifier-filtered self-training (RFT), DPO, and
GRPO on public xLAM data, the study found that the public 60k xLAM file does not
provide the `required` field described by its dataset card and uses
Python-style type annotations (`int, optional`, `List[...]`, `Tuple[...]`,
`Dict[...]`). The project's original converter mis-parsed these annotations
and treated almost all parameters as optional. Fixing the converter changed
18.33% of converted parameter types, made 25.43% of parameters required under
an inference rule, and supplied inferred `items` for 22,196 of 26,447 array
parameters. All SFT and RL experiments were rebuilt and rerun.

Under the corrected protocol, SFT improves the held-out ToolShift-200 set at
all three scales: 0.8B 80.5→86, 2B 80→88, and 4B 84→90.5 (semantic exact). On
0.8B, the paired SFT−base difference is +5.5pp (95% CI [1.5, 10.0], McNemar
p≈0.019). The original pre-fix 0.8B checkpoint still scores 74 under the
corrected evaluation. However, fresh legacy-schema retraining reaches 84.5 and
85.0 across two seeds, while fixed-schema retraining reaches 87 and 85; the
historical 74→86 gap cannot be attributed to the schema fix alone.

At 2B, the strongest single method on all three evaluation sets is SFT-extra
(gold-data continuation SFT), which adds gold answers for the 500 RL prompts:
83/83/90.5 on
xLAM-val/RL-val/ToolShift. RFT (81/82/90.5) and DPO (80/80/90.5) improve
ToolShift but do not beat SFT-extra; 2B GRPO has no held-out gain (9/30 usable
groups). At 0.8B, GRPO is seed-sensitive: its two seeds reach 89 and 80.5 on
ToolShift, with mean 84.75 below SFT's 86. A controlled two-seed 2×2 schema
ablation at 0.8B separates type/items parsing from required inference. At
seed 42, fixing type annotations and `items` yields 87.0 vs 84.5 legacy
(+2.5pp, 95% CI [0.5, 5.0], exact McNemar p≈0.0625); at seed 43 it yields
85.0 vs 85.0 (0.0pp, 95% CI [−1.5, 1.5], p=1.0). The two-seed mean difference
is +1.25pp. Required inference alone yields 84.5 and 85.5 (mean +0.25pp), and
adding it to the type/items fix changes nothing. The type effect is therefore
not stable across seeds. xLAM-val means show no corresponding gain
(73.0/73.5/73.0/72.5 for legacy/types/required/fixed). The data remain
consistent with **no stable RL gain**: in this small, single-turn regime,
gold-data baselines and schema auditing matter more than the choice among RL
methods. The report documents the corrected numbers, the pre-fix/corrected
audit, the two-seed component ablation, and the limitations that prevent a
stronger claim. It is not a method paper and does not claim that RL improves
tool calling in general.

**Keywords:** tool calling, verifier-based RL, GRPO, DPO, data quality,
schema auditing, reproducibility, no stable RL gain

## 1. Introduction

Tool-calling language models must select a function, fill typed arguments,
and sometimes issue multiple calls. Public benchmarks such as BFCL and
τ-bench expose failures in tool choice, argument completeness, and state
maintenance [1,2]. A natural question is whether post-training beyond SFT can
improve these behaviors. With a deterministic verifier, tool calls provide a
cheap reward signal; this places tool calling in the broader family of
verifier-based or RLVR-style post-training.

This technical report does **not** introduce a new RL algorithm. It asks a
narrower and more operational question:

> After a strong SFT baseline, do RFT, DPO, and GRPO reliably improve held-out
> tool-calling behavior, and is a claimed OOD effect robust to the data
> conversion pipeline?

The initial run produced a striking scale-dependent result: SFT improved
ToolShift-200 at 2B and 4B but appeared to reduce it at 0.8B (80.5→74). Before
submission, the xLAM tool-schema conversion was audited. The check revealed
that the original pipeline did not correctly parse the public dataset's
non-standard type annotations, inferred almost all parameters as optional, and
omitted array `items`. After correcting the converter and rerunning the
experiments, the original 0.8B checkpoint still scores 74 under the corrected
evaluation, but fresh SFT runs score 84.5/85.0 (legacy schema) and 87.0/85.0
(fixed schema) across two seeds. The original negative-transfer claim is
therefore withdrawn as a general result; at the same time, the old 74
checkpoint is not reproduced by fresh legacy retraining, so the 74→86 gap
cannot be attributed to the schema fix alone.

The report has three contributions:

1. **A schema-audit finding with a small, seed-sensitive consequence.** The
   converter affected 18.33% of parameter types and 25.43% of required flags,
   and changed the prompt and verifier. A two-seed 2×2 component ablation
   gives a type/items effect of +2.5pp at seed 42 and 0.0pp at seed 43 (mean
   +1.25pp), while required inference has no measurable effect; the historical
   74→86 gap is not reproduced by fresh legacy retraining.
2. **A corrected controlled comparison.** This report provides paired
   statistics for SFT at 0.8B/2B/4B, a 2B grid including
   SFT-extra/RFT/DPO/GRPO, two seeds of 0.8B GRPO, and a two-seed 0.8B
   schema component ablation.
3. **No stable RL gain, stated carefully.** With corrected data, gold-data
   SFT-extra is the strongest 2B baseline; 2B GRPO has no held-out gain; 0.8B
   GRPO is seed-sensitive. This report does not claim that RL is useless or
   that SFT is universally better.

## 2. Related work

**Tool-calling benchmarks and data.** BFCL and τ-bench evaluate function
selection, argument filling, and stateful interaction [1,2]. APIGen generated
the xLAM-style verifiable function-calling data [3]. The xLAM dataset is
publicly distributed under CC-BY-4.0, but its metadata does not match a
strict JSON-Schema representation: types are Python-like strings and
`required` is absent in the public file.

**Post-training with preferences and verifiers.** DPO optimizes a policy from
preference pairs without an explicit reward model [4]; PPO uses clipped
on-policy updates [5]; GRPO replaces a learned value function with
group-normalised reward baselines [6]. Deterministic verifiers have become a
common reward source for reasoning and tool-use RL, but the data and reward
plumbing can dominate the measured effect.

**Negative results and reproducibility.** A negative result is informative
only when the protocol is auditable. The contribution here is not merely to
report that several methods did not improve; it is to show that an earlier
“negative-transfer” conclusion was caused by a data-conversion bug and to
document the corrected protocol and its remaining limits.

## 3. Data and schema audit

### 3.1 The public xLAM file

This study used the official `Salesforce/xlam-function-calling-60k` file (96,116,570
bytes; SHA256
`4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6`), also
available from the `lockon/xlam-function-calling-60k` mirror. It contains
60,000 samples. Each sample has query, tool definitions, and answers.

The public file does not contain a `required` field. Types appear as strings
such as `int, optional`, `List[int]`, `Tuple[float, float]`, and
`Dict[str, Any]`. These are not directly valid JSON Schema. The fixed
converter:

- strips `optional`/default qualifiers;
- maps Python annotations to JSON Schema types;
- infers `items` for arrays and `additionalProperties` for objects;
- infers `required` when the explicit field is absent, no default exists, and
  the qualifier is not optional.

The last rule is a **heuristic**, not a recovered ground-truth label. This is a
central limitation of the corrected results.

### 3.2 Quantified effect

| item | effect on fixed data |
|---|---:|
| parameters whose converted type changed | 66,430 / 362,482 (18.33%) |
| parameters becoming `required` under the inference rule | 92,168 / 362,482 (25.43%) |
| array parameters receiving inferred `items` | 22,196 / 26,447 |
| SFT total tokens, train | 623,286 → 629,737 |
| SFT total tokens, val | 68,529 → 69,353 |
| SFT supervised tokens, train / val | 71,780 / 7,913 (unchanged) |

The unchanged supervised-token count is important: the assistant targets did
not change. The schema shown to the model and used by legality/reward did
change. No xLAM answers were rewritten. These figures quantify the conversion
change, not its performance effect; the controlled ablation is in Section 6.4.

### 3.3 Splits

- **xLAM-val (validation split)**: the 100 validation examples from the SFT
  split, used as the `--val-file` for validation-loss monitoring. They do not
  update model weights, but they are not an untouched final test set.
- **SFT**: 900 train / 100 validation; assistant-only masking.
- **RL prompts**: 500 prompts (seed 43), disjoint from the 1,000 SFT raw ids.
- **RL-val**: 100 held-out test prompts (seed 44), disjoint from SFT and the
  500 RL prompts. It is used to check same-distribution prompt generalization
  on prompts that were not used for SFT or RL training.
- **ToolShift-200**: 200 held-out test prompts over 20 new APIs in five domains
  (160 single-call, 40 two-call; six candidate tools per prompt). Never used
  for training.

RL-val and ToolShift-200 are the held-out test sets. xLAM-val is the SFT
validation split and is not presented as an untouched test set.

The corrected files are under `data/fixed/`; old pre-fix artifacts remain under
`data/processed/` and `outputs/` for audit.

## 4. Methods

All experiments use Qwen3.5 base models at 0.8B, 2B, and 4B and LoRA adapters
(r=16, alpha=32, dropout=0.05). The verifier is deterministic:

```text
reward = 0.10*legal + 0.20*name_f1 + 0.50*arg_field_acc + 0.20*semantic_exact
```

Format is a hard gate. Strict schema-typed exact and semantic exact are
reported separately; semantic exact normalizes to the gold/API type to avoid
xLAM's declared-type vs gold-type noise.

| method | initialization | signal |
|---|---|---|
| base | Qwen3.5-0.8B / 2B / 4B | none |
| SFT | base + LoRA | 900 gold xLAM conversations |
| SFT-extra (gold-data continuation) | SFT + new LoRA | gold answers for the 500 RL prompts |
| RFT | SFT + new LoRA | G=4 samples; keep verifier-exact trajectories; fine-tune |
| DPO | SFT + new LoRA | verifier-preference pairs; reference = SFT |
| GRPO | SFT + new LoRA | on-policy groups; group-normalized advantage; KL(k3); PPO clip 0.2 |

**SFT-extra is a project-specific data baseline, not a standard method name.**
It denotes a second-stage SFT on the model after SFT, using the gold answers of
the same 500 RL prompts; it is not an additional general SFT stage or an RL
method.

RFT used 814 filtered trajectories; DPO used 90 pairs. GRPO reference sharing
uses the same SFT weights through `model.disable_adapter()`, avoiding a second
model copy. Rollouts use Hugging Face generation; the reported experiments did
not use vLLM. A post-hoc vLLM 0.36 engine check on the base and SFT-LoRA
models is documented separately in the repository and does not enter the
reported numbers.

**Budgets.** SFT: 50 steps (0.8B/4B), 100 steps (2B). SFT-extra/RFT: 50 steps.
DPO: 20 steps. GRPO: 2B G=8, 30 steps; 0.8B G=16, 50 steps with seeds 42 and
43. All training and evaluation used one 24GB GPU.

**Validation/test roles.** xLAM-val is the validation split: SFT computes
validation loss on it, and the current training code does not implement
best-checkpoint selection from it; the reported SFT models use fixed step
budgets. xLAM-val is therefore reported as validation, not as an untouched test
set. RL-val and ToolShift-200 are the held-out test sets. If either is later
used for checkpoint, hyperparameter, or seed selection, it must also be treated
as validation.

## 5. Evaluation protocol

Greedy decoding, `max_new_tokens=256`, batch size 4 for the corrected runs.
"Semantic exact" is the existing `tool_call_exact_semantic` metric, not a new
metric. "Held-out semantic exact" means that same metric computed on
evaluation sets that did not participate in training: xLAM-val is the SFT
validation split, while RL-val and ToolShift-200 are held-out test sets. The
xLAM-val numbers are validation metrics, not an untouched test result. Metrics
include format, legality, tool-name exact/F1, parameter-field accuracy, group
reward variance, and usable-group rate where relevant.

Paired comparisons use 10,000 bootstrap resamples of prompt ids (seed 42) and
exact McNemar tests. Confidence intervals for individual proportions use Wilson
intervals. The primary comparisons are on the same prompt ids; two independent
binomial intervals are not treated as a paired test.

## 6. Results

### 6.1 SFT at three scales

| model | base xLAM-val | SFT xLAM-val | base ToolShift | SFT ToolShift |
|---|---:|---:|---:|---:|
| 0.8B | 68 | 72 | 80.5 | **86** |
| 2B | 77 | 81 | 80 | 88 |
| 4B | 78 | 84 | 84 | 90.5 |

SFT improves ToolShift at all three scales. The 0.8B SFT−base paired
difference on ToolShift is **+5.5pp**, 95% CI **[1.5, 10.0]**, McNemar
**p≈0.019**. The old 0.8B SFT checkpoint, re-evaluated with the corrected
schema and ToolShift data, still scores 74; the newly trained fixed-schema
0.8B SFT scores 86, with component-ablation replicates 87 (seed 42) and 85
(seed 43), mean 86. Fresh legacy-schema retraining scores 84.5 (seed 42) and
85.0 (seed 43), mean 84.75 (Section 6.4). The historical 74→86 gap therefore
contains a large run-specific component and cannot be attributed to the schema
fix alone.

### 6.2 2B post-training grid

| method | xLAM-val | RL-val | ToolShift |
|---|---:|---:|---:|
| SFT | 81 | 81 | 88 |
| SFT-extra (gold continuation) | **83** | **83** | **90.5** |
| RFT | 81 | 82 | 90.5 |
| DPO | 80 | 80 | 90.5 |
| GRPO (G=8, 30 steps) | 80 | 81 | 88 |

SFT-extra is the strongest single 2B method on all three evaluation sets. RFT
and DPO improve ToolShift relative to SFT but do not beat SFT-extra; RFT
matches SFT on xLAM (81 vs 81), while DPO is slightly lower (80). 2B GRPO has
9/30 usable groups and no held-out gain.
These observations are consistent with a data-baseline explanation: when gold
answers for the RL prompts are available, supervised use of that data is
stronger than learning from sampled reward.

### 6.3 0.8B GRPO: seed sensitivity

| 0.8B (semantic exact) | xLAM-val | RL-val | ToolShift |
|---|---:|---:|---:|
| base | 68 | 71 | 80.5 |
| SFT | 72 | 75 | 86 |
| GRPO seed 42 (G=16, 50 steps) | 68 | 75 | 89 |
| GRPO seed 43 (G=16, 50 steps) | 71 | 75 | 80.5 |
| GRPO mean | 69.5 | 75 | 84.75 |

Paired ToolShift comparisons:

| comparison | difference | 95% CI | p |
|---|---:|---:|---:|
| seed42 − SFT | +3.0pp | [1.0, 5.5] | 0.031 |
| seed43 − SFT | −5.5pp | [−10.5, −0.5] | 0.052 |
| seed42 − base | +8.5pp | [5.0, 12.5] | 1.5e-5 |
| seed43 − base | 0.0pp | [−6.5, 6.5] | 1.0 |

The two seeds differ substantially. The mean is below SFT on ToolShift, and
RL-val/xLAM do not improve over SFT. Group statistics are 16/50 (32%) and
22/50 (44%) usable groups, mean reward 0.8722 and 0.8666.

### 6.4 Schema component ablation at 0.8B

To separate the converter's two changes, four 0.8B SFT models were trained
from the same base with identical rows, 50 steps, and learning rate 2e-5 (the
rate used by the report's fixed 0.8B SFT), once at seed 42 and once at seed
43. Only the tool conversion differed:

| condition | type/items | required | ToolShift seed42 | ToolShift seed43 | mean | xLAM mean |
|---|---|---|---:|---:|---:|---:|
| legacy | old | old | 84.5 | 85.0 | 84.75 | 73.0 |
| types | fixed | old | **87.0** | 85.0 | 86.0 | 73.5 |
| required | old | fixed | 84.5 | 85.5 | 85.0 | 73.0 |
| fixed | fixed | fixed | **87.0** | 85.0 | 86.0 | 72.5 |

At seed 42, `types` minus `legacy` is **+2.5pp** (95% CI [0.5, 5.0], exact
McNemar p≈0.0625); at seed 43 it is 0.0pp (95% CI [−1.5, 1.5], p=1.0). The
two-seed mean difference is **+1.25pp**. `required` minus `legacy` is 0.0pp
at seed 42 and +0.5pp at seed 43 (mean +0.25pp); `fixed` minus `types` is 0.0
at both seeds. The type/items effect is therefore **seed-sensitive and not
robust**, while required inference has no measurable effect. On xLAM-val the
two-seed means show no corresponding gain (73.0/73.5/73.0/72.5). The fixed
models average 86.0, matching the report's 0.8B SFT score; the 74-point
original checkpoint is not reproduced by either fresh legacy seed and is
discussed in Section 7.1.

## 7. Analysis

### 7.1 The earlier negative-transfer claim, and the limits of its attribution

The pre-fix report claimed that SFT reduced ToolShift at 0.8B while 2B/4B
improved. The old 0.8B SFT checkpoint still scores 74 under the corrected
evaluation, but fresh SFT models reach 84.5/85.0 (legacy schema) and 87/85
(fixed schema) across two seeds. The old checkpoint is therefore a low outlier
relative to the current training pipeline. Because the old and fresh legacy
runs use the same 900 rows (identical messages, tools, and gold calls), the
74→84.5 difference is not explained by the schema change; it is likely a
training-run/seed or historical-environment effect, which this report does not
resolve.

The controlled two-seed 2×2 ablation in Section 6.4 gives a small,
seed-sensitive schema effect: type/items +2.5pp at seed 42 and 0.0pp at seed
43 (mean +1.25pp), while required inference is +0.0/+0.5pp (mean +0.25pp).
Thus the 74→86 comparison overstates the schema contribution. The schema audit
remains methodologically important, but it should be described as changing the
prompt and verifier—not as the sole cause of a twelve-point swing. A
negative-transfer claim needs both a schema/data audit and a same-protocol
retraining control, not only re-scoring of the old checkpoint.

### 7.2 Data baselines are strong

At 2B, SFT-extra is better than all RL methods on all three evaluation sets. If
gold answers for the same prompts are available, using them as supervised data
is stronger than sampling reward. This does not prove that RL is generally
useless, but it sets a high baseline that RL must beat.

### 7.3 Why this report does not claim a stable RL gain

- 2B GRPO has only 9/30 usable groups and no held-out gain.
- RFT/DPO improve ToolShift but do not beat SFT-extra; xLAM changes are flat or
  negative.
- 0.8B GRPO is seed-dependent (89 vs 80.5 on ToolShift); the two-seed mean is
  below SFT.
- G, step budget, model scale, and hardware differ between 2B and 0.8B runs;
  the data do not support a clean scale causal claim.
- The corrected protocol still uses a heuristic required-field inference. The
  2×2 ablation finds a small type/items effect and no detectable required
  effect; the old 74 checkpoint is not reproduced by fresh legacy retraining.

## 8. Limitations

1. **No execution-level verification.** The verifier checks schema and
   argument match, not real tool execution or final state. No multi-turn
   observations, tool failures, or process rewards.
2. **Small evidence base.** 100/200 evaluation prompts, 500 RL prompts, and
   small models. The 2B method grid is single-seed; 4B has no RL; only 0.8B
   GRPO has two seeds.
3. **Unmatched RL budgets.** 2B GRPO uses G=8/30 steps and 0.8B uses G=16/50
   steps; SFT/DPO/RFT steps also differ. This is not a clean compute-matched
   comparison.
4. **Heuristic required inference.** The official xLAM file has no ground-truth
   required field. The rule used here is a protocol choice. The 2×2 ablation
   finds no measurable effect of required inference on these endpoints.
5. **One dataset.** ToolShift is synthetic; only xLAM is used. Contamination
   cannot be excluded.
6. **No learned reward-model baseline.** This is a deterministic-verifier
   study, not a verifier-vs-learned-RM comparison.
7. **Old-checkpoint anomaly.** The original 0.8B SFT checkpoint remains at 74,
   while fresh legacy retraining reaches 84.5 and 85.0 across two seeds. The
   cause is not resolved; a training-run/seed or historical-environment effect
   is plausible.
8. **Ablation scope.** The two-seed component ablation is 0.8B-only and gives
   +2.5pp at seed 42 but 0.0pp at seed 43 (mean +1.25pp); the type effect is
   not robust. It uses the fixed 0.8B SFT learning rate 2e-5; an exploratory
   run at 2e-4 showed no variant differences. The ablation does not establish
   generality across scales.
9. **Artifact scope.** The public repository contains code, documentation, and a
   small ToolShift split; full data, weights, and logs are on private storage.
   A full independent reproduction requires access to those artifacts.
10. **Validation role of xLAM-val.** xLAM-val is the SFT validation split used
    for val-loss monitoring; its scores are validation metrics, not clean final
    test results. Final test claims use RL-val and ToolShift-200; if those are
    used for model selection, they must also be treated as validation.

## 9. Reproducibility and artifacts

- Public code: https://github.com/Princess-Cpp/ToolAgent-RL
- Corrected data: `data/fixed/` (private shared storage; generation scripts and
  manifests are in the repository).
- Corrected adapters/logs: `outputs/fixed_sft_*`, `outputs/fixed_rft_2b`,
  `outputs/fixed_dpo_2b`, `outputs/fixed_sft_extra_2b`,
  `outputs/fixed_grpo_*`.
- Corrected evaluation: `outputs/fixed_eval/`.
- Schema ablation: `data/ablation/` (four variants) and
  `outputs/ablation/`; the summary is
  `outputs/ablation/eval/schema_ablation_summary.json`.
- Pre-fix artifacts: `data/processed/`, `outputs/` (retained for audit).
- Unit tests: `tests/test_core.py` (10 tests, including type/required/items
  cases and the four-way schema-variant test).
- Rerun log and evidence: `docs/RERUN_STATUS.md`.

## 10. Conclusion

This report documents a corrected verifier-based post-training comparison for
tool-calling LLMs and a scoped negative finding: with corrected xLAM schema
handling, SFT improves ToolShift at all three scales, SFT-extra is the
strongest 2B baseline, 2B GRPO has no held-out gain, and 0.8B GRPO is
seed-sensitive. The two-seed component ablation sharpens the schema lesson:
the type/items fix gives +2.5pp at seed 42 but 0.0pp at seed 43 (mean
+1.25pp), required inference has no measurable effect, and the original 74
checkpoint is not reproduced by fresh legacy retraining. The most important methodological lesson is that a
schema-conversion change must be followed by a controlled retraining
comparison, not only by re-scoring an old checkpoint. Gold-data baselines can
also be stronger than the RL methods being compared. This work is therefore
positioned as a technical report and audit, not as evidence that RL improves
tool calling.

## References

1. Patil et al. The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models. ICML 2025.
2. Yao et al. τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains. 2024.
3. Liu et al. APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets. arXiv:2406.18518, 2024.
4. Rafailov et al. Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023.
5. Schulman et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.
6. Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. 2024.
7. Qwen Team. Qwen3.5 model cards (Qwen3.5-0.8B/2B/4B).

## Appendix A. Pre-fix vs corrected results

The pre-fix numbers are retained only to explain the revision; they must not be
mixed with the corrected results.

| metric | pre-fix | corrected |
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

The corrected 0.8B SFT−base ToolShift comparison is +5.5pp, 95% CI
[1.5, 10.0], McNemar p≈0.019. The old “80.5→74, CI includes 0, p=0.072” claim
is withdrawn.

**Old-model control.** The old 0.8B SFT checkpoint
(`outputs/sft_08b_merged`) was evaluated on the corrected ToolShift data with
the corrected schema; it still scores 74%. The newly trained fixed-schema SFT
scores 86 (ablation seeds 87 and 85, mean 86), while fresh legacy-schema
retraining scores 84.5 and 85.0 (mean 84.75). The 74→86 comparison therefore
mixes the old checkpoint with a new run and cannot be read as a schema-only
effect.

**Component ablation.** The two-seed 2×2 ablation in Section 6.4 gives, on
ToolShift: legacy 84.5/85.0, types 87.0/85.0, required 84.5/85.5, fixed
87.0/85.0 for seeds 42/43. The type/items effect is +2.5pp at seed 42 and
0.0pp at seed 43 (mean +1.25pp); required inference has no measurable effect.
Raw query/tool/answer labels and supervised token count are unchanged. The old
74 checkpoint is not reproduced by fresh legacy retraining; the cause remains
unresolved.

## Appendix B. Metric definitions

- **xLAM-val (validation split)**: the 100 validation examples from the SFT
  split, used for validation-loss monitoring during SFT; not an untouched final
  test set.
- **RL-val**: 100 held-out test prompts, disjoint from SFT and from the 500 RL
  training prompts; used to test same-distribution prompt generalization on
  prompts that were not used for training.
- **format**: whether the assistant emits parseable tool-call XML.
- **legal**: every predicted call conforms to the schema and required fields.
- **tool-name exact / F1**: whether predicted tool names match the gold calls.
- **strict exact**: predicted calls exactly match the declared schema-typed
  gold calls.
- **semantic exact**: predicted calls match after normalizing to the gold/API
  type, handling xLAM's declared-vs-gold type noise. This is the existing
  `tool_call_exact_semantic` metric, not a new metric.
- **held-out semantic exact**: the semantic exact rate computed on evaluation
  sets that did not participate in training; xLAM-val is validation, while
  RL-val and ToolShift-200 are held-out test sets. It is not a new metric.
- **SFT-extra (gold-data continuation SFT)**: a project-specific second-stage
  SFT on the gold answers of the same 500 RL prompts; it is a data baseline,
  not a standard RL method.
- **usable group (GRPO)**: a prompt group with non-zero reward variance, hence
  a non-zero group-normalized advantage.
