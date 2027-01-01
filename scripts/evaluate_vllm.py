"""Evaluate a merged/base Qwen3.5 model with vLLM on a ToolAgent JSONL split."""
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
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    import torch
    import transformers
    from vllm import LLM, SamplingParams

    try:
        from vllm.inputs import TokensPrompt
    except ImportError:  # pragma: no cover - compatibility across vLLM releases
        TokensPrompt = None
    try:
        from vllm.lora.request import LoRARequest
    except ImportError:  # pragma: no cover
        LoRARequest = None

    from transformers import AutoTokenizer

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
    examples = []
    for index, row in enumerate(rows):
        prompt_ids = build_prompt(row, tokenizer)
        examples.append(
            {
                "index": index,
                "id": row.get("id", str(index)),
                "prompt_ids": prompt_ids,
                "gold_calls": gold_calls_from_row(row),
                "tools": row["tools"],
            }
        )
    print(
        f"evaluating {len(examples)} examples; prompt tokens "
        f"min={min(len(e['prompt_ids']) for e in examples)} "
        f"max={max(len(e['prompt_ids']) for e in examples)}",
        flush=True,
    )

    if args.adapter and LoRARequest is None:
        raise SystemExit("vLLM LoRA support is unavailable in this installation")
    load_started = time.perf_counter()
    llm = LLM(
        model=args.model_path,
        tokenizer=tokenizer_path,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        trust_remote_code=False,
        enable_lora=bool(args.adapter),
    )
    load_time_s = time.perf_counter() - load_started

    if TokensPrompt is not None:
        prompts = [TokensPrompt(prompt_token_ids=e["prompt_ids"]) for e in examples]
    else:  # pragma: no cover
        prompts = [{"prompt_token_ids": e["prompt_ids"]} for e in examples]
    sampling = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=args.max_new_tokens,
    )

    generation_started = time.perf_counter()
    if args.adapter:
        lora_request = LoRARequest("sft_08b", 1, args.adapter)
        outputs = llm.generate(prompts, sampling, lora_request=lora_request)
    else:
        outputs = llm.generate(prompts, sampling)
    eval_time_s = time.perf_counter() - generation_started

    predictions = []
    for item, request_output in zip(examples, outputs):
        text = request_output.outputs[0].text
        evaluation = evaluate_generation(text, item["gold_calls"], item["tools"])
        predictions.append(
            {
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
        )

    predictions.sort(key=lambda item: item["index"])
    summary = summarize(predictions)
    summary.update(
        {
            "model_path": args.model_path,
            "adapter_path": args.adapter,
            "tokenizer_path": tokenizer_path,
            "data": args.data,
            "max_new_tokens": args.max_new_tokens,
            "decoding": "greedy",
            "engine": "vllm",
            "vllm_version": getattr(__import__("vllm"), "__version__", None),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "load_time_s": load_time_s,
            "eval_time_s": eval_time_s,
            "prompts_per_second": len(predictions) / eval_time_s,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enforce_eager": args.enforce_eager,
        }
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    predictions_path = Path(args.predictions)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w", encoding="utf-8") as handle:
        for record in predictions:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
