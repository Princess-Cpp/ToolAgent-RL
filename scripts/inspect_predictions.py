"""Print selected/failed prediction records from an evaluation JSONL."""
from __future__ import annotations

import argparse
import json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--only-failures", action="store_true")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    shown = 0
    for line in open(args.path, encoding="utf-8"):
        if not line.strip():
            continue
        record = json.loads(line)
        if args.only_failures and record.get("legal_ok"):
            continue
        print(
            json.dumps(
                {
                    "id": record.get("id"),
                    "gold_calls": record.get("gold_calls"),
                    "prediction": record.get("prediction"),
                    "legal_ok": record.get("legal_ok"),
                    "tool_name_exact": record.get("tool_name_exact"),
                    "tool_call_exact": record.get("tool_call_exact"),
                    "reasons": record.get("reasons"),
                    "predicted_calls": record.get("predicted_calls"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        shown += 1
        if shown >= args.limit:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
