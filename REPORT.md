# ToolAgent-RL: corrected post-training results after fixing xLAM tool-schema handling

**Revision date:** 2027-01-01  
**Scope:** single-GPU post-training for tool-calling Qwen3.5 models  
**Important:** this report supersedes the 2026-12-27 results. Every number below
was produced after rebuilding the data and retraining/evaluating with the fixed
tool-schema converter.

**Schema-component correction (2027-01-01):** a two-seed controlled 2×2
ablation shows that type/items parsing contributes +2.5pp at seed 42 and
0.0pp at seed 43 (mean +1.25pp), and required inference has no measurable
effect. The original 74 checkpoint is not reproduced by fresh legacy-schema
retraining (84.5/85.0). The 74→86 attribution in Section 6.1 and Appendix A is
therefore superseded; see
[`PUBLIC_TECHNICAL_REPORT.md`](docs/arxiv/PUBLIC_TECHNICAL_REPORT.md).

## Abstract

This report studies post-training for tool-calling language models when the reward
comes from a deterministic verifier: SFT, verifier-filtered self-training (RFT),
direct preference optimization (DPO), and GRPO. The original run used a converter
that silently misread many xLAM type annotations and inferred required fields
incorrectly. After fixing type parsing, array `items`, and required-field
inference, the SFT/RL splits were rebuilt and SFT, RFT, DPO, and GRPO were rerun at
0.8B/2B/4B.

The corrected results change the main conclusion of the earlier report:

1. **SFT improves ToolShift-200 at all three scales**, including 0.8B. On 0.8B,
   SFT raises ToolShift from 80.5% to 86% (paired difference +5.5pp, 95% CI
   [1.5, 10.0], McNemar p≈0.019). The old “0.8B SFT negative transfer” result
   is retracted.
2. At 2B, **SFT-extra** (same SFT model plus gold answers for the 500 RL
   prompts) is the strongest single method on all three evaluation sets
   (83% xLAM / 83% RL-val / 90.5% ToolShift). RFT and DPO improve ToolShift but
   do not beat SFT-extra.
3. **GRPO is not a reliable improvement.** 2B GRPO has no held-out gain
   (9/30 usable groups). 0.8B GRPO is strongly seed-dependent: seed 42 reaches
   89% ToolShift, seed 43 falls to 80.5%, and the two-seed mean (84.75%) is
   below SFT's 86%.
4. No single RL method consistently dominates; the corrected role of the
   methods is “SFT-extra dominates at 2B, while RL gains are method- and
   seed-dependent.”

## 1. Research questions

1. After SFT, does on-policy RL (GRPO) improve tool-call accuracy, or is a
   verifier-filtered self-training baseline (RFT) enough?
2. Does the answer depend on base-model scale (Qwen3.5-0.8B/2B/4B), data
   distribution, or group reward variance?
3. Do gains on the xLAM validation split transfer to new tool schemas
   (ToolShift-200) that never appear in training?

## 2. Data and converter correction

### 2.1 xLAM data

This report uses the official `Salesforce/xlam-function-calling-60k` file (96,116,570
bytes, SHA256
`4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6`), also
available from the `lockon/xlam-function-calling-60k` mirror. The data is
CC-BY-4.0; APIGen (arXiv:2406.18518) should be cited.

The public xLAM file does not contain the `required` field described by its
dataset card. Its Python-style type annotations often include `optional`,
defaults, and container types. The fixed converter:

- strips optional/default qualifiers and recognizes `int`, `bool`, `float`,
  `str`, `List[...]`, `Tuple[...]`, `Dict[K, V]` and `Union[...]`;
- infers array `items` and object `additionalProperties`;
- treats a parameter as required when there is no explicit `required` field,
  no default, and no `optional`/`default` qualifier.

Impact over the 60k samples:

| item | changed / total | share |
|---|---:|---:|
| parameter type conversion | 66,430 / 362,482 | 18.33% |
| parameter becoming required | 92,168 / 362,482 | 25.43% |
| arrays receiving inferred `items` | 22,196 / 26,447 | — |

### 2.2 Splits

- **SFT**: 900 train / 100 validation; total tokens 629,737 / 69,353;
  supervised tokens 71,780 / 7,913; mask contract passes (`failures=[]` on both
  splits).
- **RL prompts**: 500 prompts (seed 43), disjoint from all 1,000 SFT raw ids.
- **RL-val**: 100 prompts (seed 44), disjoint from SFT and the 500 RL prompts.
- **ToolShift-200**: 200 held-out prompts over 20 new APIs in five domains;
       160 single-call + 40 two-call; six candidate tools per prompt; never used
       for training.

The older `data/processed/` and `outputs/` remain on private storage as pre-fix
audit material. The corrected artifacts are under `data/fixed/` and
`outputs/fixed_*`.

## 3. Methods

All models use Qwen3.5 base weights; SFT/adapter training uses LoRA
(r=16, alpha=32). The deterministic verifier rewards format, legality,
tool-name F1, argument-field accuracy, and semantic exact; format is a hard
gate. GRPO uses group-normalized advantage, on-policy rollouts, KL(k3) to the
SFT reference, and PPO clipping.

| method | initialization | signal |
|---|---|---|
| base | Qwen3.5-0.8B / 2B / 4B | none |
| SFT | base + LoRA | 900 gold xLAM conversations |
| SFT-extra (gold-data continuation) | SFT + new LoRA | gold answers for the 500 RL prompts |
| RFT | SFT + new LoRA | G=4 samples, keep verifier-exact generations, fine-tune |
| DPO | SFT + new LoRA | verifier-preference pairs, reference = SFT |
| GRPO | SFT + new LoRA | on-policy G-sample groups; group-normalized reward; KL + clip |

**SFT-extra is a project-specific data baseline, not a standard method name.**
It is a second-stage SFT on the model after SFT using the gold answers of the
same 500 RL prompts; it is not extra general SFT or an RL method.

Reference sharing uses the same SFT weights through `model.disable_adapter()`;
no second 4B reference copy is loaded. Rollouts use HF generation; vLLM is not
required for the reported single-GPU results. A post-hoc vLLM 0.36
base/SFT-LoRA check is documented in
[`docs/VLLM_BENCHMARK.md`](docs/VLLM_BENCHMARK.md).

## 4. Evaluation protocol

Greedy decoding, `max_new_tokens=256`, batch size 4 for the corrected runs.
Metrics are semantic exact (primary), strict schema-typed exact, format, legal
rate, tool-name exact/F1, and parameter-field accuracy. `xLAM-val` is the SFT
validation split (used for val-loss monitoring); RL-val and ToolShift-200 are
the held-out test sets.

Statistical comparisons use paired bootstrap on the same prompt ids (10,000
resamples, seed 42) and exact McNemar tests. Confidence intervals for individual
proportions use Wilson intervals.

## 5. Results

### 5.1 Scale and SFT (semantic exact)

| model | base xLAM-val | SFT xLAM-val | base ToolShift | SFT ToolShift |
|---|---:|---:|---:|---:|
| 0.8B | 68 | 72 | 80.5 | **86** |
| 2B | 77 | 81 | 80 | 88 |
| 4B | 78 | 84 | 84 | 90.5 |

SFT improves ToolShift at all three scales. On 0.8B:

```text
SFT−base on ToolShift = +5.5pp
95% paired-bootstrap CI = [1.5, 10.0] pp
McNemar p ≈ 0.019
```

The old 0.8B SFT checkpoint, re-evaluated with the fixed schema and fixed
ToolShift data, still scores 74%; the new 0.8B SFT scores 86%. Thus the change
comes from retraining on fixed data, not from evaluation-only re-scoring.

### 5.2 2B post-training grid (semantic exact)

| method | xLAM-val | RL-val | ToolShift |
|---|---:|---:|---:|
| SFT | 81 | 81 | 88 |
| SFT-extra | **83** | **83** | **90.5** |
| RFT | 81 | 82 | 90.5 |
| DPO | 80 | 80 | 90.5 |
| GRPO (G=8, 30 steps) | 80 | 81 | 88 |

- SFT-extra is the strongest single 2B method on all three evaluation sets.
- RFT and DPO improve ToolShift over SFT but do not beat SFT-extra; RFT's xLAM is
  flat (81 vs 81), while DPO's is slightly lower (80).
- 2B GRPO has 9/30 usable groups (mean reward 0.8904) and no held-out gain.
- RFT used 814 filtered trajectories; DPO used 90 pairs.

### 5.3 0.8B GRPO: seed dependence

| 0.8B (semantic exact) | RL-val | xLAM-val | ToolShift |
|---|---:|---:|---:|
| base | 71 | 68 | 80.5 |
| SFT | 75 | 72 | 86 |
| GRPO seed 42 (G=16, 50 steps) | 75 | 68 | 89 |
| GRPO seed 43 (G=16, 50 steps) | 75 | 71 | 80.5 |
| GRPO mean | 75 | 69.5 | 84.75 |

Paired comparisons on ToolShift:

| comparison | difference | 95% CI | p |
|---|---:|---:|---:|
| seed42 − SFT | +3.0pp | [1.0, 5.5] | 0.031 |
| seed43 − SFT | −5.5pp | [−10.5, −0.5] | 0.052 |
| seed42 − base | +8.5pp | [5.0, 12.5] | 1.5e-5 |
| seed43 − base | 0.0pp | [−6.5, 6.5] | 1.0 |

The two seeds differ substantially; the mean does not beat SFT on ToolShift and
does not improve RL-val/xLAM over SFT.

## 6. Analysis

### 6.1 The earlier negative-transfer result and its limited schema attribution

The pre-fix report claimed that SFT reduced ToolShift at 0.8B (80.5→74) while
2B/4B improved. Re-evaluating the old 0.8B SFT checkpoint under the corrected
evaluation still gives 74, while fresh SFT reaches 84.5/85.0 (legacy schema)
and 87/85 (fixed schema) across two seeds. The earlier scale-reversal claim is
withdrawn as a general result, but the old checkpoint is not reproduced by a
fresh legacy retraining. The controlled two-seed 2×2 ablation finds
type/items +2.5/+0.0pp (mean +1.25pp) and required inference +0.0/+0.5pp (mean
+0.25pp); the 74→86 gap is not solely a schema effect.

### 6.2 Data baselines are strong

At 2B, SFT-extra (gold answers for the same RL prompts) is better than all RL
methods on all three evaluation sets. This is consistent with the phase-1
observation that agent/tool data quality dominates: if gold answers are
available, using them as supervised data is stronger than learning a policy
from sampled reward.

### 6.3 RL is not uniformly better

- 2B GRPO has sparse group reward: only 9/30 steps have a usable group, and no
  held-out metric improves.
- RFT and DPO can improve ToolShift, but not SFT-extra; RFT matches SFT on xLAM
  (81 vs 81), while DPO is slightly lower (80).
- 0.8B GRPO is seed-dependent (89 vs 80.5 ToolShift); the mean is below SFT.
  This is evidence of high variance, not a stable RL advantage.

## 7. Limitations

- 2B method grid and 4B are single-seed; 0.8B GRPO has two seeds but lacks
  multi-seed CIs for other methods.
- Single-turn tool calls; no real tool execution, multi-turn credit assignment,
  or process reward.
- xLAM is synthetic/public; contamination cannot be excluded. ToolShift-200 is
  a mitigation, not proof.
- Small models and small evaluation sets (100/200); SFT budgets are not equal
  (0.8B/4B 50 steps, 2B 100).
- The corrected conclusions depend on the fixed converter; old pre-fix numbers
  and old resume/report statements must not be mixed with the new ones.

## 8. Reproducibility and artifacts

- `data/fixed/`: corrected SFT/RL/ToolShift splits and manifests.
- `outputs/fixed_sft_*`, `outputs/fixed_rft_2b`, `outputs/fixed_dpo_2b`,
  `outputs/fixed_sft_extra_2b`, `outputs/fixed_grpo_*`: new adapters/logs.
- `outputs/fixed_eval/`: corrected base/SFT/RL predictions and metrics.
- `docs/RERUN_STATUS.md`: rerun status and evidence.
- `docs/EXPERIMENT_STEPS.md`: step-by-step data/SFT commands.
- Old `data/processed/` and `outputs/` are retained on private storage as
  pre-fix artifacts.

## References

1. Liu et al. APIGen: Automated Pipeline for Generating Verifiable and Diverse
   Function-Calling Datasets. arXiv:2406.18518, 2024.
2. Rafailov et al. Direct Preference Optimization. NeurIPS 2023.
3. Shao et al. DeepSeekMath / GRPO. 2024.
4. Qwen Team. Qwen3.5 model cards (Qwen3.5-0.8B/2B/4B).

## Appendix A. Pre-fix vs corrected results

This appendix is the audit trail for the revision. The pre-fix numbers are
retained only to explain why the old conclusion changed; they must not be mixed
into the corrected results.

### A.1 Raw data, converter, and target tokens

The raw xLAM file was not edited. The corrected pipeline only changed how its
tool definitions are converted into JSON Schema:

| item | effect on fixed data |
|---|---:|
| parameters whose converted type changed | 66,430 / 362,482 (18.33%) |
| parameters becoming `required` under the inference rule | 92,168 / 362,482 (25.43%) |
| array parameters receiving inferred `items` | 22,196 / 26,447 |
| SFT total tokens, train | 623,286 → 629,737 |
| SFT total tokens, val | 68,529 → 69,353 |
| SFT supervised tokens, train / val | 71,780 / 7,913 (unchanged) |

The supervised token count being unchanged is important: the assistant answers
and SFT targets did not change. What changed is the schema shown in the prompt
and used by the legality/reward logic.

`required` is not a ground-truth label in the official file. The corrected
pipeline uses the common inference rule “no explicit required, no default, and
no optional/default qualifier ⇒ required”; this is a protocol choice, not a
recovered hidden annotation.

### A.2 Key metric comparison

Semantic exact; xLAM-val 100 prompts, ToolShift-200 200 prompts. The old and
new runs use the same splits, but the old run used the pre-fix converter and
the new run used the corrected converter.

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
[1.5, 10.0], McNemar p≈0.019. The old “80.5→74, CI includes 0, p=0.072”
claim is withdrawn.

### A.3 Control: old model under the corrected evaluation

To separate re-evaluation from retraining, the old 0.8B SFT checkpoint was
evaluated on the corrected ToolShift data with the corrected schema. It still
scores 74%. Fresh legacy-schema retraining scores 84.5/85.0, and fixed-schema
SFT scores 87/85 (two seeds). The historical 74→86 comparison therefore mixes
the old checkpoint with a new run and cannot be read as a schema-only effect.

### A.4 What can and cannot be attributed

- Clearly fixed: parsing of `int, optional`, `List[...]`, `Tuple[...]`,
  `Dict[...]`, and missing required/items in conversion; 10 unit tests pass.
- Changed by the corrected protocol: prompt tool schemas, legality/reward,
  training inputs, and therefore the trained model.
- Controlled two-seed 2×2 ablation: type/items +2.5pp at seed 42 and 0.0pp at
  seed 43 (mean +1.25pp); required inference +0.0/+0.5pp (mean +0.25pp); fixed
  equals types. The old 74 checkpoint is not reproduced by fresh legacy
  retraining (84.5/85.0); the historical 74→86 gap is not solely schema.
- Not fixed: xLAM's inherent declared-type vs gold-type noise. Strict vs
  semantic exact is still reported separately.
- Not changed: raw query/tool/answer labels and supervised token count.


