"""Write a training summary for an SFT run that was intentionally stopped at a checkpoint."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--checkpoint", default="checkpoint-50")
    parser.add_argument("--note", default="Stopped early to prioritize RL experiments.")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    rows = [
        json.loads(line)
        for line in (output_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_losses = [
        {"step": row["step"], "val_loss": row["val_loss"]}
        for row in rows
        if "val_loss" in row
    ]
    summary = {
        "model_path": args.base_model,
        "output_dir": str(output_dir),
        "max_steps_completed": max(row["step"] for row in rows),
        "stopped_early": True,
        "note": args.note,
        "learning_rate": rows[0].get("lr"),
        "last_val_loss": val_losses[-1]["val_loss"] if val_losses else None,
        "val_losses": val_losses,
        "avg_step_time_s": statistics.mean(row["step_time_s"] for row in rows),
        "total_train_time_s": sum(row["step_time_s"] for row in rows),
        "max_training_peak_allocated_gb": max(row["peak_allocated_gb"] for row in rows),
        "max_training_peak_reserved_gb": max(row["peak_reserved_gb"] for row in rows),
        "final_adapter": str(output_dir / args.checkpoint),
        "checkpoints": sorted(str(path) for path in output_dir.glob("checkpoint-*")),
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
