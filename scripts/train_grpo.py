"""Single-GPU GRPO on verifiable tool-call rewards.

Policy: the merged SFT model + a new LoRA adapter.  Reference: the same SFT
weights with the adapter disabled (no second copy of the base model).  Rollouts
are sampled with HuggingFace generation; reward is the deterministic dense
verifier in ``toolagent.reward``.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from toolagent.metrics import gold_calls_from_row  # noqa: E402
from toolagent.reward import dense_reward  # noqa: E402
from toolagent.rollout import (  # noqa: E402
    build_prompt_ids,
    generate_completions,
    logprobs_for_completion,
)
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
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--grad-accum-prompts", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=None,
        help="Generate a GRPO group in chunks of this many sequences; the group "
        "size and group-normalised advantage are unchanged.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--kl-coef", type=float, default=0.001)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=str, default="25,50")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    rollout_batch_size = args.rollout_batch_size or args.group_size
    if not 1 <= rollout_batch_size <= args.group_size:
        raise ValueError("rollout-batch-size must be between 1 and group-size")

    seed_everything(args.seed)
    import torch
    from peft import LoraConfig, get_peft_model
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
    if not rows:
        raise RuntimeError("empty RL data")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = True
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
    order = list(range(len(rows)))
    rng.shuffle(order)
    position = 0
    optimizer.zero_grad(set_to_none=True)
    log_rows: list[dict] = []
    started = time.perf_counter()
    sample_counter = 0
    usable_groups = 0
    total_groups = 0
    for step in range(1, args.max_steps + 1):
        step_started = time.perf_counter()
        step_losses: list[float] = []
        step_kls: list[float] = []
        step_rewards: list[float] = []
        step_reward_stds: list[float] = []
        step_usable: list[bool] = []
        prompts_this_step = 0
        for _ in range(args.grad_accum_prompts):
            if position >= len(order):
                rng.shuffle(order)
                position = 0
            row = rows[order[position]]
            position += 1
            prompts_this_step += 1
            total_groups += 1
            prompt_ids = build_prompt_ids(tokenizer, row)
            gold = gold_calls_from_row(row)
            model.eval()
            model.config.use_cache = True
            completions = []
            for chunk_index, chunk_start in enumerate(
                range(0, args.group_size, rollout_batch_size)
            ):
                chunk_n = min(
                    rollout_batch_size, args.group_size - chunk_start
                )
                completions.extend(
                    generate_completions(
                        model,
                        tokenizer,
                        prompt_ids,
                        num_return_sequences=chunk_n,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        seed=args.seed + sample_counter * 1000 + chunk_index,
                    )
                )
            sample_counter += 1
            rewards = []
            evaluations = []
            for completion in completions:
                evaluation = dense_reward(completion["text"], gold, row["tools"])
                rewards.append(evaluation["reward"])
                evaluations.append(evaluation)
            reward_tensor = torch.tensor(rewards, dtype=torch.float32)
            std = float(reward_tensor.std(unbiased=False)) if len(rewards) > 1 else 0.0
            step_rewards.extend(rewards)
            step_reward_stds.append(std)
            usable = std > 1e-6
            step_usable.append(usable)
            if not usable:
                print(
                    json.dumps(
                        {
                            "step": step,
                            "prompt": row["id"],
                            "usable": False,
                            "rewards": rewards,
                            "mean_reward": statistics.mean(rewards),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                continue
            usable_groups += 1
            advantages = (reward_tensor - reward_tensor.mean()) / (reward_tensor.std(unbiased=False) + 1e-8)
            model.config.use_cache = False
            for completion, evaluation, advantage in zip(completions, evaluations, advantages):
                if not completion["completion_ids"]:
                    continue
                old_logp = logprobs_for_completion(
                    model,
                    tokenizer,
                    prompt_ids,
                    completion["completion_ids"],
                    use_adapter=True,
                    requires_grad=False,
                )
                ref_logp = logprobs_for_completion(
                    model,
                    tokenizer,
                    prompt_ids,
                    completion["completion_ids"],
                    use_adapter=False,
                    requires_grad=False,
                )
                model.train()
                new_logp = logprobs_for_completion(
                    model,
                    tokenizer,
                    prompt_ids,
                    completion["completion_ids"],
                    use_adapter=True,
                    requires_grad=True,
                )
                ratio = torch.exp(new_logp - old_logp)
                clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                surrogate = torch.minimum(
                    ratio * advantage.to(ratio.device),
                    clipped * advantage.to(ratio.device),
                )
                kl_diff = torch.clamp(ref_logp - new_logp, -10.0, 10.0)
                kl = torch.exp(kl_diff) - kl_diff - 1.0
                loss = -surrogate.mean() + args.kl_coef * kl.mean()
                scale = args.grad_accum_prompts * args.group_size
                (loss / scale).backward()
                step_losses.append(float(loss.detach()))
                step_kls.append(float(kl.mean().detach()))
            model.eval()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        log = {
            "step": step,
            "prompts": prompts_this_step,
            "usable_groups": sum(step_usable),
            "total_groups": len(step_usable),
            "mean_reward": statistics.mean(step_rewards) if step_rewards else 0.0,
            "mean_reward_std": statistics.mean(step_reward_stds) if step_reward_stds else 0.0,
            "mean_kl": statistics.mean(step_kls) if step_kls else 0.0,
            "mean_loss": statistics.mean(step_losses) if step_losses else 0.0,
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
        "method": "grpo",
        "model_path": args.model_path,
        "tokenizer_path": tokenizer_path,
        "data": args.data,
        "max_steps": args.max_steps,
        "grad_accum_prompts": args.grad_accum_prompts,
        "group_size": args.group_size,
        "rollout_batch_size": rollout_batch_size,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "learning_rate": args.learning_rate,
        "kl_coef": args.kl_coef,
        "clip_eps": args.clip_eps,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_target_modules": len(targets),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
        "total_groups": total_groups,
        "usable_groups": usable_groups,
        "usable_group_rate": usable_groups / total_groups if total_groups else 0.0,
        "mean_reward": statistics.mean(row["mean_reward"] for row in log_rows)
        if log_rows
        else 0.0,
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
