"""Sample G verifier-scored completions from the SFT (or base) model for RL prompts.

The resulting JSONL is the shared input for RFT and DPO dataset builders and
for pass@k analysis.  GRPO samples its own on-policy rollouts during training.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from toolagent.data import render_generation_prompt  # noqa: E402
from toolagent.metrics import gold_calls_from_row  # noqa: E402
from toolagent.reward import dense_reward  # noqa: E402
from toolagent.rollout import build_prompt_ids, generate_completions  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples-per-prompt", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer_path = args.tokenizer or args.model_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, trust_remote_code=False
    )
    rows = [
        json.loads(line)
        for line in Path(args.data).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        rows = rows[: args.limit]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids: set[str] = set()
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing_ids.add(json.loads(line)["id"])
    rows = [row for row in rows if row.get("id") not in existing_ids]

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
        model = model.merge_and_unload()
    model.config.use_cache = True
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    started = time.perf_counter()
    print(f"sampling {len(rows)} prompts; output={output_path}", flush=True)

    with output_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            prompt_ids = build_prompt_ids(tokenizer, row)
            gold = gold_calls_from_row(row)
            try:
                completions = generate_completions(
                    model,
                    tokenizer,
                    prompt_ids,
                    num_return_sequences=args.samples_per_prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=args.seed + index,
                )
            except Exception as exc:
                print(f"skip {row.get('id')}: {type(exc).__name__}: {exc}", flush=True)
                continue
            samples = []
            for completion in completions:
                evaluation = dense_reward(completion["text"], gold, row["tools"])
                samples.append(
                    {
                        "text": completion["text"],
                        "completion_tokens": len(completion["completion_ids"]),
                        "reward": evaluation["reward"],
                        "format_ok": evaluation["format_ok"],
                        "legal_ok": evaluation["legal_ok"],
                        "tool_name_exact": evaluation["tool_name_exact"],
                        "tool_call_exact_semantic": evaluation["tool_call_exact_semantic"],
                        "name_f1": evaluation["name_f1"],
                        "field_accuracy": evaluation["field_accuracy"],
                        "predicted_calls": evaluation["predicted_calls"],
                    }
                )
            record = {
                "id": row["id"],
                "prompt_tokens": len(prompt_ids),
                "gold_calls": gold,
                "samples": samples,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 20 == 0:
                print(
                    f"done {index + 1}/{len(rows)} elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )

    all_samples = []
    for line in output_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            all_samples.extend(json.loads(line)["samples"])
    if all_samples:
        print(
            json.dumps(
                {
                    "prompts": sum(
                        1 for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()
                    ),
                    "samples": len(all_samples),
                    "mean_reward": statistics.mean(s["reward"] for s in all_samples),
                    "format_rate": statistics.mean(float(s["format_ok"]) for s in all_samples),
                    "legal_rate": statistics.mean(float(s["legal_ok"]) for s in all_samples),
                    "exact_rate": statistics.mean(
                        float(s["tool_call_exact_semantic"]) for s in all_samples
                    ),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
