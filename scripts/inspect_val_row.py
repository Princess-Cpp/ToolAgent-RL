"""Print one processed validation row's tools and gold calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("row_id")
    args = parser.parse_args()
    for line in Path(args.data).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("id") != args.row_id:
            continue
        print("gold:", json.dumps(row.get("gold_calls"), ensure_ascii=False, indent=2))
        for tool in row["tools"]:
            function = tool["function"]
            if function["name"] in {
                call.get("name") for call in row.get("gold_calls", [])
            }:
                print(json.dumps(tool, ensure_ascii=False, indent=2))
        break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
