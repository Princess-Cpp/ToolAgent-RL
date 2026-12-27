"""Build rejection-sampling fine-tuning (RFT/self-training) data from sampled rollouts."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl-data", required=True)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--max-per-prompt", type=int, default=2)
    parser.add_argument("--accept", choices=["exact", "legal", "reward"], default="exact")
    parser.add_argument("--min-reward", type=float, default=0.95)
    args = parser.parse_args()

    rl_rows = {
        row["id"]: row
        for row in (
            json.loads(line)
            for line in Path(args.rl_data).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    accepted: list[dict] = []
    stats = Counter()
    for line in Path(args.rollouts).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        row = rl_rows.get(record["id"])
        if row is None:
            stats["unknown_prompt"] += 1
            continue
        candidates = []
        for sample_index, sample in enumerate(record["samples"]):
            if args.accept == "exact" and not sample["tool_call_exact_semantic"]:
                continue
            if args.accept == "legal" and not sample["legal_ok"]:
                continue
            if args.accept == "reward" and sample["reward"] < args.min_reward:
                continue
            if not sample.get("predicted_calls"):
                continue
            candidates.append((sample, sample_index))
        candidates.sort(key=lambda item: item[0]["reward"], reverse=True)
        for sample, sample_index in candidates[: args.max_per_prompt]:
            assistant_calls = [
                {
                    "id": f"call_{index}",
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": call["arguments"],
                    },
                }
                for index, call in enumerate(sample["predicted_calls"])
            ]
            prompt_messages = [
                message
                for message in row["messages"]
                if message.get("role") != "assistant"
            ]
            messages = prompt_messages + [
                {"role": "assistant", "content": "", "tool_calls": assistant_calls}
            ]
            accepted.append(
                {
                    "id": f"rft-{row['id']}-{sample_index}",
                    "messages": messages,
                    "tools": row["tools"],
                    "enable_thinking": row.get("enable_thinking", False),
                    "gold_calls": row["gold_calls"],
                    "meta": {
                        "source": "rft_rejection_sampling",
                        "prompt_id": row["id"],
                        "sample_index": sample_index,
                        "reward": sample["reward"],
                        "field_accuracy": sample["field_accuracy"],
                        "name_f1": sample["name_f1"],
                        "generated_text": sample["text"],
                    },
                }
            )
            stats["accepted"] += 1
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in accepted),
        encoding="utf-8",
    )
    manifest = {
        "accept": args.accept,
        "max_per_prompt": args.max_per_prompt,
        "prompt_count": len(rl_rows),
        "accepted_rows": len(accepted),
        "stats": dict(stats),
    }
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
