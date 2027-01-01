# Schema component ablation plan

Status: **completed on 2027-01-01; GPU instance stopped.** The ablation is
reported in Section 6.4 of the public technical report.

## Question

The corrected report originally observed 0.8B SFT ToolShift 74→86 after the
schema fix. The converter changed three things at once:

1. Python-like type annotations (`int, optional`; `List[...]`; `Tuple[...]`);
2. `items` / `additionalProperties` for containers;
3. `required` inference when the released file has no `required` key.

The goal was to isolate the training-side effect without confounding it with an
evaluation-side change. The controlled rerun shows that the old 74 checkpoint
is not reproduced by fresh legacy-schema training; the schema-component effect
is much smaller than the historical gap.

## Results

All four conditions used the same 900/100 rows, 50 steps, and learning rate
2e-5 (the fixed 0.8B SFT setting), at seeds 42 and 43:

| condition | ToolShift seed42 | ToolShift seed43 | mean | xLAM mean |
|---|---:|---:|---:|---:|
| `legacy` | 84.5 | 85.0 | 84.75 | 73.0 |
| `types` | 87.0 | 85.0 | 86.0 | 73.5 |
| `required` | 84.5 | 85.5 | 85.0 | 73.0 |
| `fixed` | 87.0 | 85.0 | 86.0 | 72.5 |

At seed 42, `types`−`legacy` is +2.5pp (95% CI [0.5, 5.0], exact McNemar
p≈0.0625); at seed 43 it is 0.0pp (95% CI [−1.5, 1.5], p=1.0). The two-seed
mean difference is +1.25pp. `required`−`legacy` is 0.0/+0.5pp (mean +0.25);
`fixed`−`types` is 0.0 at both seeds. The type/items effect is therefore
seed-sensitive and not robust, while required inference has no measurable
effect. The old 74 checkpoint is not reproduced by either fresh legacy seed
(84.5/85.0).

## Factorial conditions

`--schema-variant` is now supported by `scripts/prepare_data.py` and
`scripts/prepare_rl_data.py`:

| variant | type/items | required | meaning |
|---|---|---|---|
| `legacy` | old | old | reproduces pre-fix behavior |
| `types` | fixed | old | only type/items fix |
| `required` | old | fixed | only required inference |
| `fixed` | fixed | fixed | both; current corrected protocol |

The four data builders use the same raw xLAM file, seed and split size. The
only difference is the conversion of tool definitions. The answers and
supervised targets are not changed.

## Main protocol

1. On a GPU host with the Qwen3.5 tokenizer, build four SFT datasets:

```bash
for v in legacy types required fixed; do
  python scripts/prepare_data.py \
    --raw data/raw/xlam_function_calling_60k.json \
    --tokenizer /path/to/Qwen3.5-4B \
    --out-dir data/ablation/$v \
    --schema-variant $v \
    --num-samples 1000 --val-size 100 --max-seq-len 2048 --seed 42
done
```

2. Check each dataset with `scripts/check_mask.py`:

```bash
for v in legacy types required fixed; do
  python scripts/check_mask.py \
    --tokenizer /path/to/Qwen3.5-4B \
    --train data/ablation/$v/train.jsonl --val data/ablation/$v/val.jsonl \
    --max-seq-len 2048 --out logs/mask_ablation_$v.json
done
```

3. Train one 0.8B SFT adapter per variant with the same budget. The 0.8B
   fixed SFT uses LR 2e-5; 2B/4B fixed SFT uses LR 2e-4, so do not mix scales:

```bash
python scripts/train_sft.py \
  --model-path /path/to/Qwen3.5-0.8B \
  --train-file data/ablation/$v/train.jsonl \
  --val-file data/ablation/$v/val.jsonl \
  --output-dir outputs/ablation/sft_08b_$v \
  --max-seq-len 2048 --max-steps 50 --gradient-accumulation-steps 8 \
  --learning-rate 2e-5 --warmup-steps 10 \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --eval-every 50 --save-steps 50 --seed 42
```

4. Evaluate **all four models on the same fixed evaluation data**:

```bash
python scripts/evaluate.py \
  --model-path /path/to/Qwen3.5-0.8B \
  --adapter outputs/ablation/sft_08b_$v/checkpoint-50 \
  --data data/fixed/newtool_val.jsonl \
  --output outputs/ablation/eval/sft_08b_${v}_newtool.json \
  --predictions outputs/ablation/eval/sft_08b_${v}_newtool_predictions.jsonl \
  --tokenizer /path/to/Qwen3.5-4B --max-new-tokens 256 --batch-size 4
```

Repeat on `data/fixed/val.jsonl` (xLAM-val). Use the same seed and evaluation
protocol as the report. The old model control remains 74; the fresh fixed model
scores 87, and fresh legacy training scores 84.5.

## Primary endpoint

The primary endpoint is ToolShift-200 semantic exact for the four 0.8B models,
all scored with the same fixed evaluation schema. This isolates the
training-side effect of each schema component. Compare each variant to the
`fixed` model, and report the paired bootstrap/McNemar results on the same 200
prompts.

Secondary endpoints:

- xLAM-val semantic exact (100 prompts);
- 2B replication if the 0.8B effect is clear;
- optional: evaluate each model under its own variant ToolShift schema to
  measure the evaluation-side prompt effect separately.

## Observed interpretation

- `required` alone does not move ToolShift (84.5/85.5 vs legacy 84.5/85.0);
  required inference has no measurable effect in this protocol.
- `types` alone reaches 87.0/85.0 vs fixed 87.0/85.0; type/items gives +2.5pp
  at seed 42 but 0.0pp at seed 43 (mean +1.25pp), so the effect is not robust.
- `fixed` does not exceed `types`; there is no additional interaction gain.
- On xLAM-val there is no gain (means legacy 73.0, fixed 72.5).
- The old 74 checkpoint is not reproduced by fresh legacy retraining
  (84.5/85.0), so the historical 74→86 gap is not a clean schema effect.

The public report now includes the two-seed ablation and the old-checkpoint
caveat. Do
not attribute the historical 74→86 gap to `required` or to the schema fix alone.

## Cost and priority

On the 3090, four 0.8B SFT runs at 50 steps are roughly 45–60 minutes total
plus evaluation. This is the cheapest experiment that can change the report's
interpretation. Start with 0.8B; only replicate at 2B if the effect is large or
reviewers require it.

## Current implementation

- `toolagent/schema.py`: adds `SCHEMA_VARIANTS` and
  `convert_tools(..., schema_variant=...)`;
- `toolagent/data.py`: `build_conversation(..., schema_variant=...)`;
- `scripts/prepare_data.py` and `scripts/prepare_rl_data.py`: new
  `--schema-variant` option and manifest field;
- `tests/test_core.py`: factorial variant test; 10 tests pass;
- the `legacy` variant was compared against the pre-fix converter (commit
  `e167479`) on the first 2,000 raw xLAM items: 0 output differences.
