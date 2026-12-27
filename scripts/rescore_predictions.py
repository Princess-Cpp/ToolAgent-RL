"""Re-score existing predictions with the current metric definitions (CPU only)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from toolagent.metrics import (  # noqa: E402
    evaluate_generation,
    gold_calls_from_row,
    summarize,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--metrics", required=True)
    args = parser.parse_args()

    rows = {}
    for line in Path(args.data).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row
    old_metrics = {}
    if Path(args.metrics).exists():
        old_metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    predictions_path = Path(args.predictions)
    records = []
    for line in predictions_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        old = json.loads(line)
        row = rows[old["id"]]
        gold = gold_calls_from_row(row)
        evaluation = evaluate_generation(old["prediction"], gold, row["tools"])
        records.append(
            {
                "id": old["id"],
                "index": old.get("index"),
                "prompt_tokens": old.get("prompt_tokens"),
                "gold_calls": gold,
                "prediction": old["prediction"],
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
    summary = summarize(records)
    for key in (
        "model_path",
        "tokenizer_path",
        "data",
        "max_new_tokens",
        "batch_size",
        "decoding",
        "eval_time_s",
    ):
        if key in old_metrics:
            summary[key] = old_metrics[key]
    summary["rescored_with"] = "semantic exact + lenient integer/number validation"
    predictions_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    Path(args.metrics).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
