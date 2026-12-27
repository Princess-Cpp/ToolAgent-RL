"""Single-GPU Qwen3.5-4B LoRA SFT for ToolAgent-SFT.

The training set is assistant-only supervised: system/user/tool tokens are
masked to -100.  The loss computes logits only at supervised positions via
Qwen3.5's native ``logits_to_keep`` support.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from toolagent.data import AssistantOnlyCollator, XlamSFTDataset  # noqa: E402
from toolagent.training import (  # noqa: E402
    assistant_only_sparse_loss,
    discover_lora_target_modules,
    evaluate_loss,
)

GB = 1024**3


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
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--save-steps", type=str, default="50,100")
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForImageTextToText,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("this training script expects a CUDA GPU")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_steps = {int(item) for item in args.save_steps.split(",") if item.strip()}

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_dataset = XlamSFTDataset(
        Path(args.train_file),
        tokenizer,
        max_sequence_length=args.max_seq_len,
        limit=args.train_limit,
    )
    val_dataset = XlamSFTDataset(
        Path(args.val_file),
        tokenizer,
        max_sequence_length=args.max_seq_len,
        limit=args.val_limit,
    )
    print(
        f"datasets: train={len(train_dataset)} val={len(val_dataset)} "
        f"max_seq_len={args.max_seq_len}",
        flush=True,
    )

    print("loading model...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    target_modules = discover_lora_target_modules(model)
    print(f"LoRA target modules: {len(target_modules)}", flush=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        ),
    )
    model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in model.parameters())
    print(
        f"trainable params={trainable_count:,}/{total_count:,} "
        f"({100 * trainable_count / total_count:.4f}%)",
        flush=True,
    )
    model_loaded_allocated_gb = None
    model_loaded_peak_gb = None
    if torch.cuda.is_available():
        model_loaded_allocated_gb = torch.cuda.memory_allocated() / GB
        model_loaded_peak_gb = torch.cuda.max_memory_allocated() / GB
        print(
            f"model loaded: allocated={model_loaded_allocated_gb:.2f}GB "
            f"peak={model_loaded_peak_gb:.2f}GB",
            flush=True,
        )
        torch.cuda.reset_peak_memory_stats()

    collator = AssistantOnlyCollator(tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.learning_rate, weight_decay=0.0
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps,
    )

    log_path = output_dir / "train_log.jsonl"
    log_handle = log_path.open("w", encoding="utf-8")
    train_iter = iter(train_loader)
    model.train()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    total_start = time.perf_counter()
    last_val_loss: float | None = None

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        step_start = time.perf_counter()
        micro_losses: list[float] = []
        for _ in range(args.gradient_accumulation_steps):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            batch_ids = batch.pop("ids", None)
            batch = {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in batch.items()
            }
            loss = assistant_only_sparse_loss(model, batch)
            micro_losses.append(float(loss.detach().item()))
            (loss / args.gradient_accumulation_steps).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        step_time = time.perf_counter() - step_start
        peak_allocated = torch.cuda.max_memory_allocated() / GB
        peak_reserved = torch.cuda.max_memory_reserved() / GB
        mean_loss = sum(micro_losses) / len(micro_losses)
        record = {
            "step": step,
            "loss": mean_loss,
            "lr": scheduler.get_last_lr()[0],
            "grad_norm": float(grad_norm),
            "step_time_s": step_time,
            "peak_allocated_gb": peak_allocated,
            "peak_reserved_gb": peak_reserved,
            "micro_batches": len(micro_losses),
        }
        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.max_steps):
            val_start = time.perf_counter()
            last_val_loss = evaluate_loss(model, val_loader, device)
            record["val_loss"] = last_val_loss
            record["val_time_s"] = time.perf_counter() - val_start
            print(
                f"step={step} loss={mean_loss:.4f} val_loss={last_val_loss:.4f} "
                f"peak={peak_allocated:.2f}GB step_time={step_time:.2f}s",
                flush=True,
            )
        else:
            print(
                f"step={step} loss={mean_loss:.4f} grad_norm={float(grad_norm):.3f} "
                f"peak={peak_allocated:.2f}GB step_time={step_time:.2f}s",
                flush=True,
            )
        log_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        log_handle.flush()
        if step in save_steps:
            checkpoint_dir = output_dir / f"checkpoint-{step}"
            model.save_pretrained(checkpoint_dir)
            print(f"saved adapter: {checkpoint_dir}", flush=True)
    log_handle.close()
    total_time = time.perf_counter() - total_start
    final_dir = output_dir / "final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(output_dir / "tokenizer")
    step_records = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = {
        "model_path": args.model_path,
        "train_file": args.train_file,
        "val_file": args.val_file,
        "output_dir": str(output_dir),
        "train_rows": len(train_dataset),
        "val_rows": len(val_dataset),
        "max_seq_len": args.max_seq_len,
        "max_steps": args.max_steps,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_module_count": len(target_modules),
        },
        "trainable_params": trainable_count,
        "total_params": total_count,
        "seed": args.seed,
        "last_val_loss": last_val_loss,
        "total_train_time_s": total_time,
        "final_adapter": str(final_dir),
        "checkpoints": sorted(str(output_dir / f"checkpoint-{step}") for step in save_steps if step <= args.max_steps),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "model_loaded_allocated_gb": model_loaded_allocated_gb,
        "model_loaded_peak_gb": model_loaded_peak_gb,
        "max_training_peak_allocated_gb": max(
            record["peak_allocated_gb"] for record in step_records
        ),
        "max_training_peak_reserved_gb": max(
            record["peak_reserved_gb"] for record in step_records
        ),
        "avg_step_time_s": sum(record["step_time_s"] for record in step_records)
        / len(step_records),
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
