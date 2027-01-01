# Schema component ablation plan

Status: **CPU-side implementation done; GPU runs not started.** This is the next
step after the corrected technical report.

## Question

The corrected report shows that fixing the xLAM schema converter changes 0.8B
SFT ToolShift from 74 to 86. The converter changed three things at once:

1. Python-like type annotations (`int, optional`; `List[...]`; `Tuple[...]`);
2. `items` / `additionalProperties` for containers;
3. `required` inference when the released file has no `required` key.

We do not yet know which component causes the change. The goal is to isolate
the training-side effect without confounding it with an evaluation-side change.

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

3. Train one 0.8B SFT adapter per variant with the same budget:

```bash
python scripts/train_sft.py \
  --model-path /path/to/Qwen3.5-0.8B \
  --train-file data/ablation/$v/train.jsonl \
  --val-file data/ablation/$v/val.jsonl \
  --output-dir outputs/ablation/sft_08b_$v \
  --max-seq-len 2048 --max-steps 50 --gradient-accumulation-steps 8 \
  --learning-rate 2e-4 --warmup-steps 10 \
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
protocol as the report. The old model control is already known: the pre-fix
0.8B SFT under fixed ToolShift evaluation scores 74; the fixed model scores 86.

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

## Expected interpretation

- If `required` alone moves most of 74→86, the effect is mainly required-field
  supervision / legality.
- If `types` alone moves most of it, the effect is mainly annotation/items
  parsing.
- If only `fixed` reproduces the result, the components interact.
- If `types` and `required` move in opposite directions, report the
  interaction rather than forcing a one-factor story.

The report's claim should be updated only after the four models are run. Do not
attribute 74→86 to `required` or to any single component before that.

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
