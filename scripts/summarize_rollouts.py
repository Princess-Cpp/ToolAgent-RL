"""Summarize scored rollouts: pass@k, reward variance, and group usability."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


def pass_at_k(n: int, c: int, k: int) -> float:
    if k > n:
        return float(c > 0)
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ks", default="1,4")
    args = parser.parse_args()
    ks = [int(k) for k in args.ks.split(",") if k.strip()]
    records = [
        json.loads(line)
        for line in Path(args.rollouts).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows: list[dict[str, Any]] = []
    all_samples: list[dict[str, Any]] = []
    group_stds: list[float] = []
    for record in records:
        samples = record["samples"]
        all_samples.extend(samples)
        rewards = [sample["reward"] for sample in samples]
        exacts = [bool(sample["tool_call_exact_semantic"]) for sample in samples]
        std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
        group_stds.append(std)
        row = {
            "id": record["id"],
            "n": len(samples),
            "exact_count": sum(exacts),
            "mean_reward": statistics.mean(rewards),
            "reward_std": std,
            "usable": std > 1e-6,
        }
        for k in ks:
            row[f"pass@{k}"] = pass_at_k(len(samples), sum(exacts), k)
        rows.append(row)
    summary = {
        "prompts": len(rows),
        "samples": len(all_samples),
        "mean_reward": statistics.mean(s["reward"] for s in all_samples),
        "format_rate": statistics.mean(float(s["format_ok"]) for s in all_samples),
        "legal_rate": statistics.mean(float(s["legal_ok"]) for s in all_samples),
        "tool_name_exact_rate": statistics.mean(float(s["tool_name_exact"]) for s in all_samples),
        "semantic_exact_rate": statistics.mean(
            float(s["tool_call_exact_semantic"]) for s in all_samples
        ),
        "mean_name_f1": statistics.mean(s["name_f1"] for s in all_samples),
        "mean_field_accuracy": statistics.mean(s["field_accuracy"] for s in all_samples),
        "mean_reward_std_per_prompt": statistics.mean(group_stds) if group_stds else 0.0,
        "usable_group_rate": statistics.mean(float(r["usable"]) for r in rows) if rows else 0.0,
        "pass@k": {
            f"pass@{k}": statistics.mean(r[f"pass@{k}"] for r in rows)
            for k in ks
        },
        "samples_per_prompt": sorted({r["n"] for r in rows}),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rows_path = output.with_suffix(".per_prompt.jsonl")
    rows_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
