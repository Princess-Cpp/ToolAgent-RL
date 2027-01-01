# ToolAgent-RL rerun audit

> Last updated: 2027-01-01. This note records the corrected rerun after the
> xLAM tool-schema conversion fix. It replaces the pre-fix results.

## 1. Data audit

- Official file: `Salesforce/xlam-function-calling-60k`
  (`xlam_function_calling_60k.json`), 60,000 rows, 96,116,570 bytes.
- SHA256:
  `4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6`.
- The public file has no `required` key even though the dataset card describes
  one, and its types are Python-style annotations such as `int, optional`,
  `List[int]`, `Tuple[float, float]`, and `Dict[str, Any]`.

The corrected converter:

- strips `optional`/default qualifiers and parses container annotations;
- infers array `items` and object `additionalProperties`;
- infers `required` when the key is absent, no default exists, and there is no
  optional/default qualifier.

The fixed conversion changes 66,430 / 362,482 parameter types (18.33%) and makes
92,168 / 362,482 parameters (25.43%) required. And 22,196 / 26,447 array
parameters receive inferred `items`. The assistant answers and supervised token
count (71,780 train / 7,913 val) are unchanged.

`required` is a heuristic inference, not a recovered ground-truth label. A
two-seed controlled 2×2 0.8B ablation separates the components: type/items
+2.5pp at seed 42 and 0.0pp at seed 43 (mean +1.25pp), required inference no
measurable effect; it is summarized in Section 6.4 of the public technical
report.

## 2. Corrected runs

- One RTX 3090 24GB GPU.
- SFT 900/100; RL prompts 500 (seed 43); RL-val 100 (seed 44); ToolShift-200.
- Mask check passed: 900 train / 100 val, `failures=[]`.
- Unit tests: `10 passed` (including the four-way schema-variant test).
- Methods: SFT, SFT-extra, RFT, DPO, GRPO (2B G=8/30 steps; 0.8B G=16/50 steps,
  seeds 42/43); LoRA r=16/alpha=32; deterministic verifier reward.
- RFT used 814 filtered trajectories; DPO used 90 pairs.

## 3. Corrected results (semantic exact)

### 3.1 SFT and scale

| model | base xLAM-val | SFT xLAM-val | base ToolShift | SFT ToolShift |
|---|---:|---:|---:|---:|
| 0.8B | 68 | 72 | 80.5 | **86** |
| 2B | 77 | 81 | 80 | 88 |
| 4B | 78 | 84 | 84 | 90.5 |

0.8B SFT−base ToolShift: **+5.5pp**, 95% paired-bootstrap CI **[1.5, 10.0]**,
McNemar **p≈0.019**.

### 3.2 2B grid

| method | xLAM-val | RL-val | ToolShift |
|---|---:|---:|---:|
| SFT | 81 | 81 | 88 |
| SFT-extra | **83** | **83** | **90.5** |
| RFT | 81 | 82 | 90.5 |
| DPO | 80 | 80 | 90.5 |
| GRPO | 80 | 81 | 88 |

2B GRPO has 9/30 usable groups and no held-out gain.

### 3.3 0.8B GRPO

| 0.8B | xLAM-val | RL-val | ToolShift |
|---|---:|---:|---:|
| base | 68 | 71 | 80.5 |
| SFT | 72 | 75 | 86 |
| GRPO seed 42 | 68 | 75 | 89 |
| GRPO seed 43 | 71 | 75 | 80.5 |
| GRPO mean | 69.5 | 75 | 84.75 |

## 4. Revision evidence

- The old 0.8B SFT ToolShift result was 74.
- The old 0.8B SFT checkpoint, re-evaluated with the corrected schema and
  ToolShift data, still scores 74; fresh legacy-schema retraining scores
  84.5/85.0 and fixed-schema SFT 87/85 across two seeds.
- The two-seed controlled 2×2 ablation finds type/items +2.5/+0.0pp (mean
  +1.25pp), required inference +0.0/+0.5pp (mean +0.25pp), and fixed = types.
  The historical 74→86 change is therefore not solely a schema effect; the old
  74 checkpoint is not reproduced by fresh legacy retraining.
- The old scale-reversal claim is withdrawn: SFT improves ToolShift at all
  three scales.

## 5. Artifacts

Corrected splits, adapters, checkpoints, logs, and evaluation outputs are
retained in private storage and are available from the author for review. The
public repository contains data-generation scripts, manifests, tests, and the
technical report; it does not contain the full data, weights, or logs.

See the technical report and its Appendix A for the full pre-fix/corrected
comparison.
