#!/usr/bin/env bash
set -e
cd /root/shared-nvme/ToolAgent-RL
unset PYTORCH_CUDA_ALLOC_CONF
PY=/root/shared-nvme/envs/rl5090/bin/python
TOK=/root/shared-nvme/models/Qwen3.5-0.8B

$PY scripts/evaluate.py \
  --model-path "$TOK" --tokenizer "$TOK" \
  --data data/processed/rl_val.jsonl \
  --output outputs/eval/base_08b_rlval.json \
  --predictions outputs/eval/base_08b_rlval_predictions.jsonl \
  --batch-size 8 > logs/eval_base_08b_rlval.log 2>&1

$PY scripts/evaluate.py \
  --model-path outputs/sft_08b_merged --tokenizer "$TOK" \
  --data data/processed/rl_val.jsonl \
  --output outputs/eval/sft_08b_rlval.json \
  --predictions outputs/eval/sft_08b_rlval_predictions.jsonl \
  --batch-size 8 > logs/eval_sft_08b_rlval.log 2>&1

$PY scripts/evaluate.py \
  --model-path outputs/sft_08b_merged --adapter outputs/grpo_08b_g16/final \
  --tokenizer "$TOK" \
  --data data/processed/rl_val.jsonl \
  --output outputs/eval/grpo_08b_rlval.json \
  --predictions outputs/eval/grpo_08b_rlval_predictions.jsonl \
  --batch-size 8 > logs/eval_grpo_08b_rlval.log 2>&1

$PY scripts/evaluate.py \
  --model-path outputs/sft_08b_merged --adapter outputs/grpo_08b_g16/final \
  --tokenizer "$TOK" \
  --data data/processed/xlam_val.jsonl \
  --output outputs/eval/grpo_08b_xlam.json \
  --predictions outputs/eval/grpo_08b_xlam_predictions.jsonl \
  --batch-size 8 > logs/eval_grpo_08b_xlam.log 2>&1

$PY scripts/evaluate.py \
  --model-path outputs/sft_08b_merged --adapter outputs/grpo_08b_g16/final \
  --tokenizer "$TOK" \
  --data data/processed/newtool_val.jsonl \
  --output outputs/eval/grpo_08b_newtool.json \
  --predictions outputs/eval/grpo_08b_newtool_predictions.jsonl \
  --batch-size 8 > logs/eval_grpo_08b_newtool.log 2>&1

echo ALL_EVAL_DONE
