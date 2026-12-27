# ToolAgent-RL: When Does Post-Training Beat SFT for Verifiable Tool Calling?

> This report is Phase 2 of the **ToolAgent-SFT → ToolAgent-RL** two-phase project; the Phase 1 SFT report is [`docs/PHASE1_SFT.md`](docs/PHASE1_SFT.md).

## Abstract

We study post-training for tool-calling LLMs when the reward is a deterministic
verifier rather than a learned reward model. Starting from Qwen3.5 base models
(0.8B/2B/4B), we compare supervised fine-tuning (SFT), verifier-filtered
self-training (RFT), direct preference optimisation (DPO), and group-relative
policy optimisation (GRPO) on public xLAM data. Evaluation uses an in-distribution
xLAM holdout, a held-out RL-val split (100 prompts disjoint from both SFT and RL
training), and ToolShift-200, 200 prompts over 20 new tool schemas never used in
training. The central finding is that post-training effects are **distribution-
and scale-dependent**: SFT improves xLAM semantic exact at all scales, but on
unseen tools it improves 2B/4B (80→88, 84→90.5) while the 0.8B point estimate
falls (80.5→74; 95% CI includes 0, McNemar p=0.072). RFT improves the held-out
RL-val split (81→87) while not improving OOD; DPO and SFT-extra improve
ToolShift (88→90/90.5) while slightly lowering xLAM. At 2B, GRPO had only 21.6%
usable groups at G=4 and 26.7% at G=8 and produced no measurable held-out gain;
at 0.8B, two G=16 seeds (42/43) are above SFT on ToolShift (82.5/78.5 vs 74;
both paired CIs exclude 0), but their mean 80.5 only matches base, and RL-val is
77/79. No method dominates: the contribution is a controlled map of where each
post-training method helps, plus a reproducible single-GPU recipe.

## 1. Research questions

1. After SFT on a strong instruction-tuned base, does on-policy GRPO improve
   verifier-judged tool calls over a verifier-filtered self-training baseline
   (RFT)?
2. How do base scale, distribution shift, reward density, and group reward
   variance change the answer?
3. Do gains on xLAM transfer to unseen tool schemas (ToolShift-200)?

## 2. Related work

- **SFT/RLHF.** Instruction tuning and RLHF (Ouyang et al., 2022) established
  the SFT -> preference/RL pipeline. PPO (Schulman et al., 2017) and DPO
  (Rafailov et al., 2023) are the canonical online and offline preference
  objectives.
- **Group-relative RL.** GRPO removes the critic and normalises sequence rewards
  within a sampled group (Shao et al., 2024); DeepSeek-R1 (2025) popularised
  verifier-based RL for reasoning. DAPO/GSPO and related work study clip/ratio
  and group-level variance; our focus is the empirical headroom question under
  a small single-GPU budget.
- **Self-training / rejection sampling.** STaR (Zelikman et al., 2022) and ReST
  (Singh et al., 2023) iterate sample -> filter -> SFT. RFT is a strong,
  rollout-cheap baseline for verifiable rewards.
- **Tool calling.** APIGen/xLAM (Liu et al., 2024) generates function-calling
  data; BFCL is a public tool-calling benchmark; ReAct (Yao et al., 2022),
  WebGPT (Nakano et al., 2021), and Voyager (Wang et al., 2023) motivate
  agentic, tool-using policies. ToolShift-200 is a small synthetic OOD check,
  not a leaderboard.

## 3. Data and deterministic verifier

### 3.1 xLAM splits

The official `Salesforce/xlam-function-calling-60k` dataset is gated; we use
the public `lockon/xlam-function-calling-60k` mirror (CC-BY-4.0; cite APIGen).

- **SFT:** 900 train / 100 validation, seed 42, max sequence 2048; assistant-only
  labels (system/user/tool tokens masked).
- **RL prompts:** 500 prompts, seed 43, excluding all 1,000 SFT raw ids. This
  split is disjoint from both SFT train and SFT validation. Max prompt length
  1,912; 259/500 are multi-call.
- **ToolShift-200:** 200 prompts over 20 new APIs in five domains (clinic,
  fleet, ledger, cloud, campus); each prompt exposes six tools; 160 single-call
  and 40 two-call examples. No ToolShift prompt is used for training.

### 3.2 Verifier reward

`toolagent/reward.py` computes a scalar reward with format as a hard gate:

```
r = 0.10 * legal
  + 0.20 * name_f1
  + 0.50 * argument_field_accuracy
  + 0.20 * semantic_exact
```

`legal` requires at least one parsed call, known tool names, all required
arguments, no unknown arguments, and schema-convertible values. `name_f1` is
the multiset F1 of tool names. `argument_field_accuracy` is the average
per-gold-call fraction of argument keys that match semantically after coercing
to the gold/API type. `semantic_exact` requires the full (name + arguments)
multiset to match. The strict schema-typed exact metric is also reported; the
semantic version tolerates xLAM's known type-card noise (e.g. an integer field
whose default is a float).

## 4. Methods

All methods use LoRA (r=16, alpha=32, dropout 0.0 for RL, 0.05 for SFT) on the
Qwen3.5 language model; the vision tower is frozen. The SFT base is merged once;
RL adapters are evaluated against that merged base.

- **SFT:** assistant-only cross-entropy on gold xLAM conversations.
- **SFT-extra:** continue SFT from the SFT model on the gold answers of the 500
  RL prompts; the data-matched control for "more SFT data". It is **not** an RL
  method; it isolates the data effect from the policy-optimisation effect.
- **RFT / iterative self-training:** sample G=4 completions per RL prompt from
  the SFT model, keep verifier-exact completions (at most two per prompt), and
  fine-tune from the SFT model.
- **DPO:** from the same G=4 rollouts, choose the highest-reward legal completion
  and the lowest-reward legal completion when the reward gap is at least 0.1;
  train with beta=0.1 and the SFT model as reference.
- **GRPO:** on-policy rollouts from the SFT model (G=4 in the headroom probe;
  G=8 for the 2B run after the probe showed 21.6% usable groups; G=16 for the
  0.8B runs, seeds 42 and 43, 50 steps); group-normalised advantage; PPO clip
  0.2; KL(k3) to the SFT reference with coefficient 0.001. The reference is the
  same weights with the RL adapter disabled (`model.disable_adapter()`), so no
  second base model is stored.

SFT/RFT use `train_sft.py`; DPO and GRPO use custom single-GPU trainers
(`train_dpo.py`, `train_grpo.py`). All use HuggingFace generation; vLLM is not
required for this study.

## 5. Experimental setup

- **Models:** Qwen3.5-0.8B, -2B, -4B; base and SFT at all three scales.
- **Full method comparison:** 2B base/SFT/SFT-extra/RFT/DPO/GRPO; 0.8B
  base/SFT/GRPO; 4B base/SFT as scale controls.
- **Single GPU:** RTX 3090 24GB for 2B/4B and 0.8B SFT; 0.8B GRPO seed 42 on
  an RTX 4090 24GB (3090 stock was unavailable), seed 43 on a 3090. SFT:
  effective batch 8, 100 steps at 2B (50 at 0.8B/4B); RFT/SFT-extra: 50 steps;
  DPO: 20 steps (95 pairs); GRPO: 2B 30 steps (G=8), 0.8B 50 steps (G=16,
  seeds 42/43).
- **Evaluation:** greedy decoding, 256 new tokens, xLAM val (100), held-out
  RL-val (100), and ToolShift-200 (200); format/legal/tool-name/strict-exact/
  semantic-exact.

## 6. Results

### 6.1 Scale and SFT saturation (xLAM val, 100 prompts)

| model | base format | base legal | base name | base semantic | SFT semantic |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | 97 | 97 | 94 | 64 | 76 |
| Qwen3.5-2B | 99 | 99 | 98 | 74 | 83 |
| Qwen3.5-4B | 100 | 100 | 99 | 75 | 85 |

SFT raises semantic exact and fixes most format/legality failures, but the
headline format/legal numbers saturate early; the 2B SFT is already close to
the 4B SFT (83 vs 85).

### 6.2 ToolShift-200 (unseen tools)

| model | base name | base semantic | SFT semantic |
|---|---:|---:|---:|
| 0.8B | 89 | 80.5 | 74 |
| 2B | 89.5 | 80 | 88 |
| 4B | 95.5 | 84 | 90.5 |

The effect of SFT on unseen tools is scale-dependent in the point estimates: it
improves 2B (80 -> 88) and 4B (84 -> 90.5), while the **0.8B point estimate
falls (80.5 -> 74; 95% CI includes 0, p=0.072)** even though 0.8B's
in-distribution semantic exact improves (64 -> 76). The 2B improvement
also fixes multi-call under-prediction (mean predicted calls 1.095 -> 1.2, gold
1.2). This is evidence that small-capacity SFT can overfit xLAM's tool
distribution and lose zero-shot tool generalisation.

### 6.3 RL prompt headroom (2B SFT, full 500 prompts)

On the full 500-prompt disjoint RL split (2,000 samples, G=4), the SFT model has
76.5% semantic exact, 83.8% pass@4, mean reward 0.9036, and only **21.6% usable
groups** (group reward std > 1e-6). Format/legal are 99.25%/99.1%, so the
remaining error is concentrated in arguments/multi-call behaviour. This is the
regime GRPO must operate in: most groups produce zero advantage. RL-method results on the held-out RL-val/xLAM/ToolShift evaluations are reported in Sections 6.4–6.5.

### 6.4 Post-training methods at 2B (held-out semantic exact)

| method | RL-val | xLAM val | ToolShift |
|---|---:|---:|---:|
| SFT | 81 | 83 | 88 |
| SFT-extra (gold RL prompts) | 81 | 80 | 90.5 |
| RFT (verifier-filtered self-training) | 87 | 81 | 88 |
| DPO (verifier preferences) | 81 | 82 | 90 |
| GRPO (G=8, 30 steps) | 81 | 81 | 88 |

The control SFT-extra does **not** improve RL-val over SFT (81 vs 81), while RFT
improves it by 6 points (81 -> 87) and does not improve xLAM/ToolShift. DPO and
SFT-extra improve ToolShift (88 -> 90/90.5) at a small xLAM cost. GRPO had 8/30
usable groups (26.7%), KL around 1e-5 and no measurable held-out gain. No method
dominates on all three evaluations.

### 6.5 0.8B GRPO: OOD repair relative to SFT, with seed variance

| 0.8B | RL-val | xLAM val | ToolShift |
|---|---:|---:|---:|
| base | 64 | 64 | 80.5 |
| SFT | 77 | 76 | 74 |
| GRPO seed 42 (G=16, 50 steps) | 77 | 77 | **82.5** |
| GRPO seed 43 (G=16, 50 steps) | 79 | 78 | 78.5 |
| GRPO mean | 78 | 77.5 | 80.5 |

The paired bootstrap/McNemar analysis (10,000 resamples) gives SFT−base
−6.5pp, 95% CI [−13.0, 0.0], p=0.072: the SFT OOD drop is a point estimate,
not statistically significant at 0.05. Against SFT, seed 42 is +8.5pp
([3.0, 14.0], p=0.0046) and seed 43 is +4.5pp ([1.0, 8.5], p=0.035); both
seed runs are above SFT. Against base, seed 42 is +2.0pp ([−3.0, 6.5],
p=0.541) and seed 43 is −2.0pp ([−7.5, 3.5], p=0.608): the two-seed mean 80.5
only matches base. RL-val (77/79) and xLAM (77/78) differences are small
(0–2pp) and their CIs include 0. Seed 42 used 19/50 usable groups (38%),
mean reward 0.8504, KL ~2.9e-4, peak 11.75GB, 13.5min on a 4090; seed 43 used
26/50 (52%), mean reward 0.8352, KL ~1.3e-4, peak 11.9GB, 17.3min on a 3090.
Both used G=16 and 50 steps. Thus the evidence supports an **OOD repair relative
to SFT** with seed variance, but not a robust gain over base or a robust
RL-val/in-distribution gain. A batch caveat: the 0.8B ToolShift base/SFT
predictions were generated with batch size 4 while the GRPO predictions used
batch 8; an accidental batch-8 base rerun moved base 80.5→81.5 (2/200), and the
CI uses the original batch-4 predictions.

## 7. Analysis

- **Saturation is metric-specific.** Format and legality are easy for a strong
  instruction-tuned base; semantic exact and multi-call behaviour are the useful
  headroom.
- **Distribution-specific effects.** The same 2B SFT model scores 83% on xLAM
  val but 76.5% on the disjoint RL prompt split; the RL-val split is 81%.
  Training on the RL prompts therefore measures a different distribution than
  xLAM/ToolShift. RFT improves RL-val (81 -> 87) but not the OOD sets; DPO and
  SFT-extra improve ToolShift but not RL-val/xLAM. Headroom, method choice, and
  evaluation distribution must be reported together.
- **Scale-dependent OOD effect.** SFT improves ToolShift at 2B/4B while the
  0.8B point estimate falls (80.5→74); the 0.8B CI includes 0 (p=0.072), so the
  negative-transfer claim is suggestive, not statistically established. With
  two G=16 GRPO seeds the 0.8B ToolShift numbers are 82.5/78.5 (mean 80.5),
  above SFT but only at base level on average.
- **GRPO's bottleneck is group variance, not rollout count.** At G=4 the 500
  RL prompts give only 21.6% usable groups; the 2B G=8 training run gives 26.7%
  usable groups over 30 steps, eight usable groups and KL around 1e-5, not
  enough to move held-out metrics. The 0.8B G=16 runs have 38%/52% usable
  groups and both exceed SFT on ToolShift, but the two-seed mean equals base and
  RL-val differences are small; the effect is regime-specific and seed-variable,
  not a blanket "GRPO works" or "GRPO fails".
- **RL vs more SFT.** RFT's RL-val gain is not reproduced by the data-matched
  SFT-extra control, suggesting a self-training/filtering effect rather than
  pure extra supervision. At 2B, GRPO does not beat either baseline; at 0.8B,
  G=16 GRPO is above SFT on ToolShift across two seeds but the mean 80.5 only
  matches base and RL-val does not robustly improve. The honest conclusion is
  that post-training is distribution-, scale-, seed- and budget-specific, not
  uniformly better than SFT.

## 8. Limitations

- One seed for the 2B method grid and 4B; the 0.8B GRPO result has two seeds
  (42/43), but no multi-seed confidence intervals for the other methods.
- Single-turn tool calls; no tool execution, no multi-turn credit assignment.
- xLAM is synthetic/public; Qwen3.5 may have seen related public tool-calling
  data. ToolShift is a mitigation, not a contamination proof.
- Small-scale 0.8B/2B/4B models and 1k SFT + 500 RL prompts; results are evidence
  about headroom and method behaviour, not a BFCL-level claim.
- 0.8B SFT was intentionally stopped at checkpoint-50 (to free the GPU for
  2B RL); the 0.8B/4B SFT step budgets differ from 2B's 100 steps. DPO used
  20 steps/95 pairs; 2B GRPO used 30 steps/G=8; 0.8B GRPO used 50 steps/G=16
  (seeds 42/43). These are small budgets. RL-val has 100 prompts and is used as
  a held-out check, not a leaderboard.
- The scale/step budgets and method step counts differ (SFT 2B=100,
  0.8B/4B=50; SFT-extra/RFT=50; DPO=20; 2B GRPO=30; 0.8B GRPO=50), and the 0.8B
  GRPO seed 42 ran on a 4090 while seed 43 ran on a 3090, so the 0.8B-vs-2B GRPO
  comparison is not budget- or hardware-matched. The method comparison is an
  initial controlled grid, not a compute-matched final answer.
- Batch-size sensitivity: the 0.8B ToolShift base/SFT predictions were generated
  with batch 4 while GRPO used batch 8. An accidental batch-8 base rerun moved
  base 80.5→81.5 (2/200); the CIs use the original batch-4 predictions. Batch
  size should be fixed in a final protocol.

## 9. Contributions and reproducibility

1. A reproducible single-GPU comparison of SFT, RFT, DPO and GRPO with a
   deterministic verifier, including a data-matched SFT-extra control and a
   held-out RL-val split.
2. A distribution-specific/scale-dependent finding: RFT improves RL-val but
   not OOD; DPO/SFT-extra improve ToolShift but not RL-val/xLAM; SFT improves
   ToolShift at 2B/4B while the 0.8B point estimate falls (CI includes 0); at
   0.8B, two G=16 GRPO seeds are above SFT on ToolShift (82.5/78.5 vs 74) but
   the mean 80.5 only matches base; the 2B G=8 GRPO run leaves no measurable
   held-out gain.
3. ToolShift-200, a small unseen-tool evaluation set, and a dense verifier
   reward that exposes saturation instead of hiding it.
4. Open code, data manifests, logs and an honest negative/positive report with
   explicit limitations.

The public repository contains the code, reports, documentation and the small
ToolShift split; large adapters, checkpoints, training logs and full evaluation
files are on `/root/shared-nvme/ToolAgent-RL`. The full experiment matrix is
reproducible with the commands in
`README.md`.

## References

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
