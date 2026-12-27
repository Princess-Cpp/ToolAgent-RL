"""Build verifier-preference pairs from the sampled RL rollouts for DPO."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def assistant_message(calls: list[dict]) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
            for index, call in enumerate(calls)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl-data", required=True)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--min-margin", type=float, default=0.1)
    args = parser.parse_args()

    rl_rows = {
        row["id"]: row
        for row in (
            json.loads(line)
            for line in Path(args.rl_data).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    pairs: list[dict] = []
    margins: list[float] = []
    skipped = 0
    for line in Path(args.rollouts).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        row = rl_rows.get(record["id"])
        if row is None:
            continue
        candidates = [
            sample
            for sample in record["samples"]
            if sample["legal_ok"] and sample.get("predicted_calls")
        ]
        if len(candidates) < 2:
            skipped += 1
            continue
        chosen = max(candidates, key=lambda sample: sample["reward"])
        rejected = min(candidates, key=lambda sample: sample["reward"])
        margin = chosen["reward"] - rejected["reward"]
        if margin < args.min_margin:
            skipped += 1
            continue
        if chosen["predicted_calls"] == rejected["predicted_calls"]:
            skipped += 1
            continue
        prompt_messages = [
            message for message in row["messages"] if message.get("role") != "assistant"
        ]
        pairs.append(
            {
                "id": f"dpo-{row['id']}",
                "tools": row["tools"],
                "chosen_messages": prompt_messages + [assistant_message(chosen["predicted_calls"])],
                "rejected_messages": prompt_messages + [assistant_message(rejected["predicted_calls"])],
                "prompt_id": row["id"],
                "chosen_reward": chosen["reward"],
                "rejected_reward": rejected["reward"],
                "chosen_exact": chosen["tool_call_exact_semantic"],
                "rejected_exact": rejected["tool_call_exact_semantic"],
                "meta": {"source": "verifier_preference_from_rollouts"},
            }
        )
        margins.append(margin)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs),
        encoding="utf-8",
    )
    manifest = {
        "pairs": len(pairs),
        "skipped_prompts": skipped,
        "min_margin": args.min_margin,
        "mean_reward_margin": statistics.mean(margins) if margins else 0.0,
        "chosen_exact_rate": statistics.mean(float(p["chosen_exact"]) for p in pairs) if pairs else 0.0,
        "rejected_exact_rate": statistics.mean(float(p["rejected_exact"]) for p in pairs) if pairs else 0.0,
    }
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
