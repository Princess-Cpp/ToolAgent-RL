# ToolAgent-RL

**Verifiable-reward post-training for tool-calling LLMs: SFT, RFT, DPO, and GRPO under a controlled single-GPU budget.**

> **Revision note (2027-01-01):** the results in this repository were regenerated
> after auditing the xLAM tool-schema converter (type parsing, required-field
> inference, and array `items`). SFT now improves ToolShift at all three
> scales. The original 0.8B checkpoint still scores 74, but two-seed fresh
> legacy-schema retraining scores 84.5/85.0 and fixed SFT 87/85; the controlled
> 2×2 ablation finds a type/items effect of +2.5pp at seed 42 and 0.0pp at seed
> 43 (mean +1.25pp), and no measurable required inference effect. The type
> effect is seed-sensitive; the historical 74→86 gap is not solely a schema
> effect. See the public technical report for the audit, ablation, and
> attribution limits.

This is Phase 2 of a two-phase project; Phase 1 is `ToolAgent-SFT` (report:
[`docs/PHASE1_SFT.md`](docs/PHASE1_SFT.md)). The Phase 1 code is included in
this repository; its SFT baseline is reused in every comparison.

> New here? Start with [`docs/READING_GUIDE.md`](docs/READING_GUIDE.md) for a
> 10/30/90-minute reading path. Current rerun details are in
> [`docs/RERUN_STATUS.md`](docs/RERUN_STATUS.md).

## What changed after the schema fix

The official 60k xLAM file does not actually provide the `required` flag that
the dataset card describes. The fixed converter now:

- parses annotations such as `int, optional`, `List[int]`, `Tuple[float, float]`
  and `Dict[str, Any]`;
- infers array `items` / object `additionalProperties`;
- infers `required` from the absence of `default`/`optional` when the explicit
  field is missing (matching a common upstream-compatible rule).

On the 60k raw data this affects:

| item | count | share |
|---|---:|---:|
| parameter type conversions changed | 66,430 / 362,482 | 18.33% |
| parameters becoming `required` | 92,168 / 362,482 | 25.43% |
| array parameters receiving inferred `items` | 22,196 / 26,447 | — |

The controlled 0.8B ablation finds the type/items effect at +2.5pp in seed 42
and 0.0pp in seed 43 (mean +1.25pp), and no measurable required-inference
effect; these conversion counts are not
performance effects. All training, reward and evaluation code was rerun on the
fixed datasets; the old `outputs/` remain on private storage for audit and are
not used for the numbers below.

## Research questions

1. After SFT, does on-policy RL (GRPO) improve tool-call accuracy, or is a
   verifier-filtered self-training baseline (RFT) enough?
2. Does the answer depend on the base model scale (Qwen3.5-0.8B/2B/4B), data
   distribution, or group reward variance?
3. Do gains on the xLAM validation split transfer to a held-out test set of
   **new tool schemas** that never appear in training?

## Data

- **xLAM public mirror** (`lockon/xlam-function-calling-60k`, CC-BY-4.0,
  citation APIGen arXiv:2406.18518), reprocessed with the fixed converter:
  - SFT: 900 train / 100 validation; total tokens 629,737 / 69,353;
    supervised tokens 71,780 / 7,913; mask check passed.
  - **RL prompt split**: 500 prompts (seed 43), disjoint from the 1,000 SFT raw
    ids.
  - **RL-val**: 100 prompts (seed 44), disjoint from SFT and the 500 RL
    prompts.
- **ToolShift-200**: 200 held-out prompts over 20 new APIs in 5 domains, each
  prompt exposing 6 tools; 160 single-call and 40 two-call examples. Never used
  for training.

## Methods (single 24GB GPU; 3090/4090)

| method | initialisation | training signal |
|---|---|---|
| base | Qwen3.5-0.8B / 2B / 4B | none |
| SFT | base + LoRA | 900 gold xLAM conversations |
| SFT-extra (gold-data continuation) | SFT + new LoRA | gold answers for the 500 RL prompts |
| RFT | SFT + new LoRA | sample G=4, keep verifier-exact generations, fine-tune |
| DPO | SFT + new LoRA | verifier-preference pairs, reference = SFT |
| GRPO | SFT + new LoRA | on-policy rollouts; dense verifier reward; group-normalised advantage; KL(k3) to SFT; PPO clip 0.2 |

**SFT-extra is a project-specific data baseline, not a standard method name.**
It is a second-stage SFT on the model after SFT using the gold answers of the
same 500 RL prompts; it is not extra general SFT or an RL method.

The verifier is deterministic: format hard gate, legality, tool-name F1,
argument-field accuracy and semantic exact. GRPO uses the same SFT weights as
reference via `model.disable_adapter()`. Rollouts use HF generation; vLLM is
not required for the reported single-GPU results. A post-hoc vLLM 0.36 check
on the base and SFT-LoRA 0.8B models is documented in
[`docs/VLLM_BENCHMARK.md`](docs/VLLM_BENCHMARK.md).

## Evaluation

- **xLAM-val**: 100 SFT validation prompts; val loss is monitored during
  training, so it is not an untouched final test set.
- **RL-val**: 100 held-out test prompts from the RL distribution.
- **ToolShift-200**: 200 held-out test prompts with unseen tools.
- Greedy decoding, 256 new tokens; batch size 4 for the corrected runs.
- Metrics: format, legality, tool-name exact/F1, strict and semantic exact,
  parameter-field accuracy, group reward variance and usable-group rate.
- vLLM engine check: on Qwen3.5-0.8B / ToolShift-200, vLLM 0.36.0 reproduces
  semantic exact at base 81.5% and SFT-LoRA 87.0% (HF 81.5% / 86.5%); 200
  prompts take 4.4s / 9.3s after cached loads of ~26s. Single GPU; no
  tensor-parallel or rollout integration. See
  [`docs/VLLM_BENCHMARK.md`](docs/VLLM_BENCHMARK.md).

## Results

### Scale and SFT (semantic exact)

| model | base xLAM-val | SFT xLAM-val | base ToolShift | SFT ToolShift |
|---|---:|---:|---:|---:|
| 0.8B | 68 | 72 | 80.5 | **86** |
| 2B | 77 | 81 | 80 | 88 |
| 4B | 78 | 84 | 84 | 90.5 |

SFT improves ToolShift at **all three scales**. On 0.8B, SFT−base on ToolShift
is **+5.5pp, 95% paired-bootstrap CI [1.5, 10.0], McNemar p≈0.019**. The old
0.8B SFT model, re-evaluated under the fixed schema, still scores 74; two-seed
fresh legacy-schema retraining scores 84.5/85.0, and fixed-schema SFT 87/85.
The controlled 2×2 ablation finds the type/items effect at +2.5pp at seed 42
and 0.0pp at seed 43 (mean +1.25pp), and no measurable effect for required
inference; the historical 74→86 gap is not solely a schema effect.

### 2B post-training grid (semantic exact)

| method | xLAM-val | RL-val | ToolShift |
|---|---:|---:|---:|
| SFT | 81 | 81 | 88 |
| SFT-extra (gold RL prompts) | **83** | **83** | **90.5** |
| RFT | 81 | 82 | 90.5 |
| DPO | 80 | 80 | 90.5 |
| GRPO (G=8, 30 steps) | 80 | 81 | 88 |

- **SFT-extra is the strongest single 2B method on all three evaluation sets.**
- RFT and DPO improve ToolShift relative to SFT but do not beat SFT-extra; RFT
  matches SFT on xLAM (81 vs 81), while DPO is slightly lower (80).
- 2B GRPO has no held-out gain (9/30 usable groups; mean reward 0.8904).
- RFT used 814 filtered trajectories; DPO used 90 pairs.

### 0.8B post-training: SFT is strong; GRPO is seed-dependent

| 0.8B (semantic exact) | RL-val | xLAM-val | ToolShift |
|---|---:|---:|---:|
| base | 71 | 68 | 80.5 |
| SFT | 75 | 72 | **86** |
| GRPO seed 42 (G=16, 50 steps) | 75 | 68 | 89 |
| GRPO seed 43 (G=16, 50 steps) | 75 | 71 | 80.5 |
| GRPO mean | 75 | 69.5 | 84.75 |

- seed 42 vs SFT: **+3.0pp**, 95% CI [1.0, 5.5], p≈0.031; vs base: **+8.5pp**,
  p≈1.5e-5.
- seed 43 vs SFT: **−5.5pp**, 95% CI [−10.5, −0.5], p≈0.052; vs base: 0.0pp,
  p=1.
- The two-seed mean is below SFT on ToolShift (84.75 vs 86), and RL-val/xLAM do
  not improve over SFT. `usable_groups` are 16/50 and 22/50.

## Key findings

1. **SFT's OOD effect is not negative at 0.8B after the converter fix.** The
   old scale-reversal claim is retracted; SFT improves ToolShift at 0.8B/2B/4B.
2. **SFT-extra is the strongest 2B baseline**; RFT/DPO improve some OOD metrics
   but do not beat it.
3. **RL is not a reliable replacement for SFT/data.** 2B GRPO has no held-out
   gain; 0.8B GRPO is seed-sensitive (89 vs 80.5 on ToolShift), with the mean
   below SFT.
4. **No single RL method consistently dominates.** The corrected conclusion is
   not “no method dominates” in the old sense; it is “SFT-extra dominates at 2B,
   while RL gains are method- and seed-dependent.”

## Outputs

- `REPORT.md` / `REPORT.zh-CN.md`: corrected report.
- `docs/TECHNICAL_REPORT.md` / `docs/TECHNICAL_REPORT.pdf`: standalone
  arXiv-style technical report (“schema audit + no stable RL gain + data
  baseline”), with the pre-fix/corrected audit in the appendix.
- `docs/arxiv/`: arXiv submission staging (abstract, metadata, comments,
  categories, author block, and the path-sanitized public PDF).
- `docs/PHASE1_SFT.md`: Phase 1 SFT report (updated for the fixed converter).
- `docs/RERUN_STATUS.md`: rerun status and evidence.
- `docs/VLLM_BENCHMARK.md`: post-hoc vLLM 0.36 engine check and caveats.
- `docs/EXPERIMENT_STEPS.md`: command-by-command SFT guide.
- New artifacts: `data/fixed/`, `outputs/fixed_*`, `outputs/fixed_eval/`
  (private shared storage). Old pre-fix artifacts remain in `data/processed/`
  and `outputs/`.
- Large adapters/checkpoints and raw logs are not committed.

## Limitations

- One seed for the 2B method grid and 4B; 0.8B GRPO has two seeds but other
  methods do not have multi-seed CIs.
- Single-turn tool calls; no real tool execution or multi-turn credit assignment.
- xLAM is synthetic/public; Qwen3.5 may have seen related public data.
  ToolShift-200 is a mitigation, not a contamination proof.
- Small 0.8B/2B/4B models; SFT budgets differ (0.8B/4B 50 steps, 2B 100).
- The corrected results depend on the converter; old reports and resume text
  must not be mixed with the new numbers.
