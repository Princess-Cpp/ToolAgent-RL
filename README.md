# ToolAgent-RL

**Verifiable-reward post-training for tool-calling LLMs: SFT, RFT, DPO, and GRPO under a controlled single-GPU budget.**

This is Phase 2 of a two-phase project; Phase 1 is `ToolAgent-SFT` (report:
[`docs/PHASE1_SFT.md`](docs/PHASE1_SFT.md)). The Phase 1 SFT project showed that
the format/legal metrics saturate on a strong base, so the interesting question
is not "can we fine-tune" but **when does post-training beat a strong SFT
baseline, and where does the gain come from?** The Phase 1 code is included in
this repository; its SFT baseline is reused in every comparison.

> New here? Start with [`docs/READING_GUIDE.md`](docs/READING_GUIDE.md) for a 10/30/90-minute reading path.

## Research questions

1. After SFT, does on-policy RL (GRPO) improve tool-call accuracy, or is a
   verifier-filtered self-training baseline (RFT) enough?
2. Does the answer depend on the base model scale (Qwen3.5-0.8B/2B/4B), data
   distribution, or reward variance across the GRPO group?
3. Do gains on xLAM's in-distribution holdout transfer to a held-out set of
   **new tool schemas** that never appear in training?

## Data

- **xLAM public mirror** (`lockon/xlam-function-calling-60k`, CC-BY-4.0,
  citation APIGen arXiv:2406.18518):
  - SFT: 900 train / 100 validation, token lengths 350/657/1174/1978
    (min/median/p95/max), assistant-only mask check passed.
  - **RL prompt split**: 500 prompts built with seed 43, excluding all 1,000
    SFT raw ids (900 train + 100 val). Max prompt length 1,912; 259/500 are
    multi-call. This split is disjoint from SFT; RFT/DPO/GRPO use these
    prompts.
  - **RL-val**: 100 prompts built with seed 44, excluding SFT train/val and the
    500 RL prompts; 53/100 are multi-call. This is the held-out check for the
    post-training methods.
- **ToolShift-200**: 200 held-out prompts over 20 new APIs in 5 domains
  (`clinic_`, `fleet_`, `ledger_`, `cloud_`, `campus_`), each prompt exposing
  6 tools; 160 single-call and 40 two-call examples. These prompts are never
  used for training. Generator: `scripts/generate_newtool_eval.py`.

Repository scope: this public repository includes the small ToolShift-200
split under `data/processed/`; the processed xLAM SFT/RL splits and large
training artifacts remain on the private shared storage. The scripts and
manifests document how the splits are built.

## Methods (single 24GB GPU; 3090/4090)

| method | initialisation | training signal |
|---|---|---|
| base | Qwen3.5-0.8B / 2B / 4B | none |
| SFT | base + LoRA | 900 gold xLAM conversations |
| SFT-extra | SFT + new LoRA | gold answers for the same 500 RL prompts |
| RFT / self-training | SFT + new LoRA | sample G=4, keep verifier-exact generations, fine-tune |
| DPO | SFT + new LoRA | verifier-preference pairs (chosen vs rejected from G=4 samples), reference = SFT |
| GRPO | SFT + new LoRA | on-policy rollouts (G=4 probe; 2B G=8/30 steps; 0.8B G=16/50 steps, seeds 42/43); dense verifier reward; group-normalised advantage; KL(k3) to SFT; PPO clip 0.2 |

The verifier is deterministic: format hard gate, legality, tool-name F1,
argument-field accuracy and semantic exact. GRPO uses the same SFT weights as
the reference by calling `model.disable_adapter()` — no second 4B copy. Rollouts
use HF generation; vLLM is intentionally not required for this single-GPU
study.

## Evaluation

- **RL-val**: 100 held-out prompts from the RL split distribution.
- **xLAM val**: 100 in-distribution prompts.
- **ToolShift-200**: 200 unseen-tool prompts.
- Greedy decoding, 256 new tokens; format/legal/tool-name/semantic-exact,
  parameter-field accuracy, group reward variance and usable-group rate.
- Saved adapters are evaluated with `scripts/evaluate.py --adapter ...`; no
  merged model is required for each method (only the SFT base is merged).

## Results

### Scale and SFT (semantic exact)

| model | base xLAM | SFT xLAM | base ToolShift | SFT ToolShift |
|---|---:|---:|---:|---:|
| 0.8B | 64 | 76 | 80.5 | **74** |
| 2B | 74 | 83 | 80 | 88 |
| 4B | 75 | 85 | 84 | 90.5 |

SFT improves the in-distribution number at all scales, but its unseen-tool
effect is **scale-dependent in the point estimates**: 2B/4B improve on ToolShift
while 0.8B falls (80.5 -> 74; 95% CI includes 0). The 0.8B SFT was stopped at
checkpoint-50 (50 steps) to free the GPU; 4B SFT also used 50 steps, 2B 100.

### 2B post-training grid (held-out semantic exact)

| method | RL-val | xLAM val | ToolShift |
|---|---:|---:|---:|
| SFT | 81 | 83 | 88 |
| SFT-extra (gold RL prompts) | 81 | 80 | 90.5 |
| RFT (verifier-filtered self-training) | **87** | 81 | 88 |
| DPO (verifier preferences) | 81 | 82 | 90 |
| GRPO (G=8, 30 steps) | 81 | 81 | 88 |

- RFT improves the held-out RL distribution (81 -> 87) but not OOD; SFT-extra
  does not reproduce this gain, suggesting a self-training/filtering effect
  rather than pure extra supervision.
- DPO and SFT-extra improve ToolShift (88 -> 90/90.5) but slightly lower xLAM;
  no method dominates across all three evaluations.
- 2B GRPO has 21.6% usable groups at G=4 and 26.7% at G=8 (8/30 steps); KL is
  ~1e-5 and there is no measurable held-out gain.
- On the RL prompt split, 2B SFT is 76.5% semantic exact / 83.8% pass@4 with
  mean reward 0.9036; format/legal are 99.25%/99.1%.

### 0.8B post-training: GRPO is above SFT, with seed variance

| 0.8B (semantic exact) | RL-val | xLAM val | ToolShift |
|---|---:|---:|---:|
| base | 64 | 64 | 80.5 |
| SFT | 77 | 76 | 74 |
| GRPO seed 42 (G=16, 50 steps) | 77 | 77 | **82.5** |
| GRPO seed 43 (G=16, 50 steps) | 79 | 78 | 78.5 |
| GRPO mean | 78 | 77.5 | **80.5** |

The SFT OOD drop is a point estimate (80.5→74; 95% CI includes 0, McNemar
p=0.072). Both G=16 seeds are above SFT on ToolShift: seed 42 +8.5pp
([3.0, 14.0], p=0.0046), seed 43 +4.5pp ([1.0, 8.5], p=0.035); the two-seed
mean 80.5 only matches base. RL-val (77/79) and xLAM (77/78) differences are
small and CIs include 0. Seed 42: 19/50 usable (38%), mean reward 0.8504,
KL ~2.9e-4, 13.5min on a 4090; seed 43: 26/50 (52%), mean reward 0.8352,
KL ~1.3e-4, 17.3min on a 3090. Both used G=16/50 steps.

Batch caveat: 0.8B ToolShift base/SFT predictions used batch 4; GRPO used
batch 8. An accidental batch-8 base rerun moved 80.5→81.5 (2/200); the CIs use
the original batch-4 predictions.

## Outputs

- `REPORT.md` / `REPORT.zh-CN.md`: research question, related work, method,
  experimental setup, results/ablations and limitations.
- `README.md` / `README.zh-CN.md`: project overview and commands.
- `docs/PHASE1_SFT.md`: Phase 1 (ToolAgent-SFT) report; the Phase 1 code and
  baseline results are included in this repository.
- `outputs/eval/`: per-method metrics, predictions and per-sample records are
  kept on the private shared storage; this repository contains the reports and
  the small processed ToolShift split under `data/processed/`.
- Large adapters/checkpoints, full training logs and outputs are intentionally
  not committed; they remain on `/root/shared-nvme/ToolAgent-RL`.
- Personal interview notes and internal research-direction notes are kept
  privately and are not part of this public repository.

## Limitations

- One seed for the 2B method grid/4B; 0.8B GRPO has two seeds (42/43) but no
  multi-seed CIs for the other methods.
- Single-turn tool calls; no real tool execution, no multi-turn credit
  assignment.
- xLAM is synthetic and public; Qwen3.5 may have seen public function-calling
  data. ToolShift-200 is a mitigation, not a proof of contamination-free
  evaluation.
- Small-scale 0.8B/2B/4B and limited step budgets: 2B SFT 100 steps, 0.8B/4B SFT
  50, SFT-extra/RFT 50, DPO 20 (95 pairs), 2B GRPO 30 (G=8), 0.8B GRPO 50 (G=16,
  seeds 42/43). The 0.8B GRPO seed 42 ran on a 4090 and seed 43 on a 3090; the
  method grid is an initial controlled comparison, not a compute-matched final
  answer.
- Batch-size sensitivity: 0.8B ToolShift base/SFT predictions used batch 4,
  GRPO batch 8; a batch-8 base rerun moved 80.5→81.5 (2/200). The CIs use the
  original batch-4 predictions; a final protocol should fix batch size.
- RL-val has 100 prompts and is a held-out check, not a leaderboard.
