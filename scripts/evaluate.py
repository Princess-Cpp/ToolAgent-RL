"""Evaluate a base or merged Qwen3.5-4B model on the ToolAgent-SFT holdout."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from toolagent.data import render_generation_prompt  # noqa: E402
from toolagent.metrics import (  # noqa: E402
    evaluate_generation,
    gold_calls_from_row,
    summarize,
)


def build_prompt(row: dict, tokenizer) -> list[int]:
    messages = (
        row["messages"][:-1]
        if row["messages"] and row["messages"][-1].get("role") == "assistant"
        else row["messages"]
    )
    return render_generation_prompt(
        tokenizer,
        messages,
        tools=row["tools"],
        enable_thinking=bool(row.get("enable_thinking", False)),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer_path = args.tokenizer or args.model_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, trust_remote_code=False
    )
    tokenizer.padding_side = "left"
    rows = [
        json.loads(line)
        for line in Path(args.data).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        rows = rows[: args.limit]
    examples = []
    for index, row in enumerate(rows):
        prompt_ids = build_prompt(row, tokenizer)
        gold = gold_calls_from_row(row)
        examples.append(
            {
                "index": index,
                "id": row.get("id", str(index)),
                "prompt_ids": prompt_ids,
                "gold_calls": gold,
                "tools": row["tools"],
            }
        )
    examples.sort(key=lambda item: len(item["prompt_ids"]))
    print(
        f"evaluating {len(examples)} examples; prompt tokens "
        f"min={min(len(e['prompt_ids']) for e in examples)} "
        f"max={max(len(e['prompt_ids']) for e in examples)}",
        flush=True,
    )

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, args.adapter, local_files_only=True
        )
        model = model.merge_and_unload()
    model.config.use_cache = True
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    predictions = []
    started = time.perf_counter()
    with torch.no_grad():
        for start_index in range(0, len(examples), args.batch_size):
            batch_examples = examples[start_index : start_index + args.batch_size]
            max_length = max(len(item["prompt_ids"]) for item in batch_examples)
            pad_id = tokenizer.pad_token_id
            input_ids = torch.full(
                (len(batch_examples), max_length), pad_id, dtype=torch.long, device=device
            )
            attention_mask = torch.zeros(
                (len(batch_examples), max_length), dtype=torch.long, device=device
            )
            for row_index, item in enumerate(batch_examples):
                ids = item["prompt_ids"]
                input_ids[row_index, max_length - len(ids) :] = torch.tensor(
                    ids, dtype=torch.long, device=device
                )
                attention_mask[row_index, max_length - len(ids) :] = 1
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = generated[:, max_length:]
            texts = tokenizer.batch_decode(
                new_tokens, skip_special_tokens=True
            )
            for item, text in zip(batch_examples, texts):
                evaluation = evaluate_generation(text, item["gold_calls"], item["tools"])
                record = {
                    "id": item["id"],
                    "index": item["index"],
                    "prompt_tokens": len(item["prompt_ids"]),
                    "gold_calls": item["gold_calls"],
                    "prediction": text,
                    "format_ok": evaluation["format_ok"],
                    "legal_ok": evaluation["legal_ok"],
                    "tool_name_exact": evaluation["tool_name_exact"],
                    "tool_call_exact": evaluation["tool_call_exact"],
                    "tool_call_exact_semantic": evaluation["tool_call_exact_semantic"],
                    "predicted_calls": evaluation["predicted_calls"],
                    "predicted_call_count": evaluation["predicted_call_count"],
                    "legal_call_count": evaluation["legal_call_count"],
                    "reasons": evaluation["reasons"],
                }
                predictions.append(record)
            if (start_index // args.batch_size) % 10 == 0:
                print(
                    f"done {min(start_index + args.batch_size, len(examples))}/{len(examples)} "
                    f"elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )

    predictions.sort(key=lambda item: item["index"])
    summary = summarize(predictions)
    summary["model_path"] = args.model_path
    summary["adapter_path"] = args.adapter
    summary["tokenizer_path"] = tokenizer_path
    summary["data"] = args.data
    summary["max_new_tokens"] = args.max_new_tokens
    summary["batch_size"] = args.batch_size
    summary["decoding"] = "greedy"
    summary["eval_time_s"] = time.perf_counter() - started
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    predictions_path = Path(args.predictions)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w", encoding="utf-8") as handle:
        for record in predictions:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
