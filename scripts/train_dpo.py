"""Single-GPU LoRA DPO on verifier preferences for tool calls."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from toolagent.data import tokenize_conversation  # noqa: E402
from toolagent.rollout import logprobs_for_labels  # noqa: E402
from toolagent.training import discover_lora_target_modules  # noqa: E402


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=str, default="50,100")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.nn import functional
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer_path = args.tokenizer or args.model_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, trust_remote_code=False
    )
    pairs = [
        json.loads(line)
        for line in Path(args.pairs).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        pairs = pairs[: args.limit]
    tokenized: list[dict] = []
    skipped = 0
    for pair in pairs:
        chosen_row = {
            "id": pair["id"] + ":chosen",
            "messages": pair["chosen_messages"],
            "tools": pair["tools"],
            "enable_thinking": False,
        }
        rejected_row = {
            "id": pair["id"] + ":rejected",
            "messages": pair["rejected_messages"],
            "tools": pair["tools"],
            "enable_thinking": False,
        }
        try:
            chosen = tokenize_conversation(
                chosen_row, tokenizer, max_sequence_length=args.max_seq_len
            )
            rejected = tokenize_conversation(
                rejected_row, tokenizer, max_sequence_length=args.max_seq_len
            )
        except Exception:
            skipped += 1
            continue
        tokenized.append(
            {
                "id": pair["id"],
                "chosen": chosen,
                "rejected": rejected,
                "meta": {
                    "chosen_reward": pair.get("chosen_reward"),
                    "rejected_reward": pair.get("rejected_reward"),
                },
            }
        )
    if not tokenized:
        raise RuntimeError("no DPO pairs tokenized")
    print(
        f"tokenized pairs={len(tokenized)} skipped={skipped} "
        f"chosen_tokens_mean={sum(len(p['chosen'].input_ids) for p in tokenized) / len(tokenized):.1f}",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    targets = discover_lora_target_modules(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        ),
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model.to(device)
    model.train()
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_steps = {int(s) for s in args.save_steps.split(",") if s.strip()}
    rng = random.Random(args.seed)
    order = list(range(len(tokenized)))
    rng.shuffle(order)
    position = 0
    log_rows: list[dict] = []
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    for step in range(1, args.max_steps + 1):
        step_started = time.perf_counter()
        step_loss = 0.0
        margins = []
        for _ in range(args.gradient_accumulation_steps):
            if position >= len(order):
                rng.shuffle(order)
                position = 0
            item = tokenized[order[position]]
            position += 1
            chosen_encoded = item["chosen"]
            rejected_encoded = item["rejected"]
            policy_chosen = logprobs_for_labels(
                model,
                tokenizer,
                chosen_encoded.input_ids,
                chosen_encoded.labels,
                use_adapter=True,
                requires_grad=True,
            ).sum()
            policy_rejected = logprobs_for_labels(
                model,
                tokenizer,
                rejected_encoded.input_ids,
                rejected_encoded.labels,
                use_adapter=True,
                requires_grad=True,
            ).sum()
            the_reference = torch.no_grad()
            with the_reference:
                ref_chosen = logprobs_for_labels(
                    model,
                    tokenizer,
                    chosen_encoded.input_ids,
                    chosen_encoded.labels,
                    use_adapter=False,
                    requires_grad=False,
                ).sum()
                ref_rejected = logprobs_for_labels(
                    model,
                    tokenizer,
                    rejected_encoded.input_ids,
                    rejected_encoded.labels,
                    use_adapter=False,
                    requires_grad=False,
                ).sum()
            margin = args.beta * (
                (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)
            )
            loss = -functional.logsigmoid(margin)
            (loss / args.gradient_accumulation_steps).backward()
            step_loss += float(loss.detach())
            margins.append(float(margin.detach()))
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        running_loss += step_loss
        log = {
            "step": step,
            "loss": step_loss / args.gradient_accumulation_steps,
            "margin": sum(margins) / len(margins),
            "elapsed_s": time.perf_counter() - started,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
        }
        log_rows.append(log)
        print(json.dumps(log, ensure_ascii=False), flush=True)
        if step in save_steps:
            model.save_pretrained(output_dir / f"checkpoint-{step}")
    model.save_pretrained(output_dir / "final")
    (output_dir / "train_log.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in log_rows),
        encoding="utf-8",
    )
    summary = {
        "method": "dpo",
        "model_path": args.model_path,
        "tokenizer_path": tokenizer_path,
        "pairs_file": args.pairs,
        "pairs_tokenized": len(tokenized),
        "pairs_skipped": skipped,
        "max_steps": args.max_steps,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_target_modules": len(targets),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
        "final_loss": log_rows[-1]["loss"],
        "final_margin": log_rows[-1]["margin"],
        "total_time_s": time.perf_counter() - started,
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
