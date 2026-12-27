"""Collect training/eval artifacts into a compact JSON and Markdown report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()

    manifest = load_json(root / "data/processed/manifest.json")
    mask = load_json(root / "logs/mask_check.json")
    summary = load_json(root / "outputs/lora_qwen3_5_4b/training_summary.json")
    log_path = root / "outputs/lora_qwen3_5_4b/train_log.jsonl"
    log_rows = []
    if log_path.exists():
        log_rows = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    base = load_json(root / "outputs/eval/base_metrics.json")
    sft = load_json(root / "outputs/eval/sft_metrics.json")

    training = None
    if summary:
        last_losses = [row["loss"] for row in log_rows[-10:]]
        training = {
            "optimizer_steps": len(log_rows),
            "max_steps": summary.get("max_steps"),
            "effective_batch_size": summary.get("effective_batch_size"),
            "trainable_params": summary.get("trainable_params"),
            "total_params": summary.get("total_params"),
            "lora": summary.get("lora"),
            "final_train_loss_mean_last_10": sum(last_losses) / len(last_losses)
            if last_losses
            else None,
            "last_val_loss": summary.get("last_val_loss"),
            "val_losses": [
                {"step": row["step"], "val_loss": row["val_loss"]}
                for row in log_rows
                if "val_loss" in row
            ],
            "max_training_peak_allocated_gb": summary.get("max_training_peak_allocated_gb"),
            "max_training_peak_reserved_gb": summary.get("max_training_peak_reserved_gb"),
            "avg_step_time_s": summary.get("avg_step_time_s"),
            "total_train_time_s": summary.get("total_train_time_s"),
            "device_gpu": summary.get("gpu"),
            "torch_version": summary.get("torch_version"),
            "seed": summary.get("seed"),
        }

    report = {
        "data": manifest,
        "mask_check": mask,
        "training": training,
        "evaluation": {"base": base, "sft": sft},
    }
    if base and sft:
        keys = [
            "format_pass_rate",
            "legal_rate",
            "call_legal_rate",
            "tool_name_exact_rate",
            "tool_call_exact_rate",
            "tool_call_exact_semantic_rate",
            "mean_predicted_calls",
            "mean_gold_calls",
        ]
        report["evaluation"]["delta"] = {
            key: (sft.get(key, 0) - base.get(key, 0)) for key in keys
        }

    (root / "results_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = ["# ToolAgent-SFT results", ""]
    if training:
        lines += [
            "## Training",
            "",
            f"- optimizer steps: {training['optimizer_steps']}",
            f"- effective batch size: {training['effective_batch_size']}",
            f"- trainable params: {training['trainable_params']:,} / {training['total_params']:,}",
            f"- final train loss (last 10 mean): {training['final_train_loss_mean_last_10']:.4f}",
            f"- val loss: {training['val_losses']}",
            f"- max training peak allocated: {training['max_training_peak_allocated_gb']:.2f} GB",
            f"- max training peak reserved: {training['max_training_peak_reserved_gb']:.2f} GB",
            f"- avg step time: {training['avg_step_time_s']:.2f} s",
            f"- total train time: {training['total_train_time_s']:.1f} s",
            f"- GPU: {training['device_gpu']}",
            "",
        ]
    if base and sft:
        lines += [
            "## Holdout",
            "",
            "| metric | base | SFT | delta |",
            "|---|---:|---:|---:|",
        ]
        for key in [
            "format_pass_rate",
            "legal_rate",
            "call_legal_rate",
            "tool_name_exact_rate",
            "tool_call_exact_rate",
            "tool_call_exact_semantic_rate",
            "mean_predicted_calls",
            "mean_gold_calls",
        ]:
            delta = sft.get(key, 0) - base.get(key, 0)
            if key.startswith("mean_"):
                delta_text = f"{delta:+.2f}"
            else:
                delta_text = f"{delta:+.4f}"
            lines.append(
                f"| {key} | {base.get(key):.4f} | {sft.get(key):.4f} | {delta_text} |"
            )
        lines += [
            "",
            f"n = {sft.get('n')}; decoding = {sft.get('decoding')}; max_new_tokens = {sft.get('max_new_tokens')}",
        ]
    (root / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
