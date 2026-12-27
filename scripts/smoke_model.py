"""Load Qwen3.5-4B and generate one holdout example (pre-training smoke test)."""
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
from toolagent.metrics import evaluate_generation, gold_calls_from_row  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, local_files_only=True, trust_remote_code=False
    )
    rows = [
        json.loads(line)
        for line in Path(args.data).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    row = rows[0]
    prompt_messages = row["messages"][:-1]
    prompt_ids = render_generation_prompt(
        tokenizer,
        prompt_messages,
        tools=row["tools"],
        enable_thinking=False,
    )
    print("prompt tokens:", len(prompt_ids), flush=True)
    start = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = True
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(
        f"loaded in {time.perf_counter() - start:.1f}s; "
        f"cuda={torch.cuda.is_available()}; "
        f"allocated={torch.cuda.memory_allocated() / 1024**3:.2f}GB",
        flush=True,
    )
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = generated[:, input_ids.shape[1] :]
    text = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]
    gold = gold_calls_from_row(row)
    evaluation = evaluate_generation(text, gold, row["tools"])
    print("id:", row.get("id"))
    print("gold:", json.dumps(gold, ensure_ascii=False)[:1000])
    print("prediction:", text[:1500])
    print("evaluation:", json.dumps(evaluation, ensure_ascii=False)[:1000])
    print(
        f"generation_time_s={time.perf_counter() - start:.1f}; "
        f"peak={torch.cuda.max_memory_allocated() / 1024**3:.2f}GB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
