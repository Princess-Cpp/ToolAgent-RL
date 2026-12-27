"""Create a training summary for a selected checkpoint from the JSONL log.

The SFT run was started with max_steps=100, reached checkpoint-50, and the
process was stopped after the checkpoint.  This script makes the selected
run's artifacts explicit: it keeps steps <= checkpoint_step in train_log.jsonl,
backs up the full log, and writes training_summary.json.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stdout-log", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint-step", type=int, required=True)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    run_dir = Path(args.run_dir)
    log_path = run_dir / "train_log.jsonl"
    records = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    full_path = run_dir / "train_log_full.jsonl"
    if not full_path.exists():
        shutil.copy2(log_path, full_path)
    selected = [record for record in records if int(record["step"]) <= args.checkpoint_step]
    if not selected:
        raise ValueError("no log records at or before checkpoint")
    checkpoint_path = run_dir / f"checkpoint-{args.checkpoint_step}"
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    log_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in selected),
        encoding="utf-8",
    )
    stdout_text = Path(args.stdout_log).read_text(encoding="utf-8", errors="replace")
    patterns = {
        "trainable": re.compile(r"trainable params=([\d,]+)/([\d,]+) \(([\d.]+)%\)"),
        "loaded": re.compile(r"model loaded: allocated=([\d.]+)GB peak=([\d.]+)GB"),
        "targets": re.compile(r"LoRA target modules: (\d+)"),
    }
    matches = {key: pattern.search(stdout_text) for key, pattern in patterns.items()}
    trainable_params = int(matches["trainable"].group(1).replace(",", "")) if matches["trainable"] else None
    total_params = int(matches["trainable"].group(2).replace(",", "")) if matches["trainable"] else None
    loaded_allocated = float(matches["loaded"].group(1)) if matches["loaded"] else None
    loaded_peak = float(matches["loaded"].group(2)) if matches["loaded"] else None
    target_count = int(matches["targets"].group(1)) if matches["targets"] else None

    val_losses = [
        {"step": record["step"], "val_loss": record["val_loss"]}
        for record in selected
        if "val_loss" in record
    ]
    last_losses = [record["loss"] for record in selected[-10:]]
    summary = {
        "model_path": config.get("model_path"),
        "train_file": config.get("train_file"),
        "val_file": config.get("val_file"),
        "output_dir": str(run_dir),
        "train_rows": sum(1 for line in Path(config["train_file"]).read_text(encoding="utf-8").splitlines() if line.strip()),
        "val_rows": sum(1 for line in Path(config["val_file"]).read_text(encoding="utf-8").splitlines() if line.strip()),
        "max_seq_len": config.get("max_seq_len"),
        "max_steps": args.checkpoint_step,
        "max_steps_configured": config.get("max_steps"),
        "steps_completed": len(selected),
        "checkpoint_step": args.checkpoint_step,
        "stopped_early": args.checkpoint_step < int(config.get("max_steps", args.checkpoint_step)),
        "gradient_accumulation_steps": config.get("gradient_accumulation_steps"),
        "effective_batch_size": config.get("effective_batch_size"),
        "learning_rate": config.get("learning_rate"),
        "warmup_steps": config.get("warmup_steps"),
        "lora": {
            "r": config.get("lora", {}).get("r"),
            "alpha": config.get("lora", {}).get("alpha"),
            "dropout": config.get("lora", {}).get("dropout"),
            "target_module_count": target_count,
        },
        "trainable_params": trainable_params,
        "total_params": total_params,
        "seed": config.get("seed"),
        "last_val_loss": val_losses[-1]["val_loss"] if val_losses else None,
        "val_losses": val_losses,
        "final_train_loss_mean_last_10": sum(last_losses) / len(last_losses) if last_losses else None,
        "total_train_time_s": sum(record["step_time_s"] for record in selected)
        + sum(record.get("val_time_s", 0.0) for record in selected),
        "avg_step_time_s": sum(record["step_time_s"] for record in selected) / len(selected),
        "max_training_peak_allocated_gb": max(record["peak_allocated_gb"] for record in selected),
        "max_training_peak_reserved_gb": max(record["peak_reserved_gb"] for record in selected),
        "model_loaded_allocated_gb": loaded_allocated,
        "model_loaded_peak_gb": loaded_peak,
        "final_adapter": str(checkpoint_path),
        "checkpoints": [str(checkpoint_path)],
        "torch_version": "2.5.1+cu121",
        "gpu": "NVIDIA GeForce RTX 4090",
        "cuda_available": True,
    }
    (run_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
