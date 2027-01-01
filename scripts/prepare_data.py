"""Build the ~1k ToolAgent-SFT dataset from the public xLAM function-calling set."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from toolagent.data import (  # noqa: E402
    ConversationBuildError,
    build_conversation,
    chat_template_length,
    tokenize_conversation,
)


def quantile(sorted_values: list[int], fraction: float) -> int:
    if not sorted_values:
        return 0
    index = max(0, min(len(sorted_values) - 1, int(round((len(sorted_values) - 1) * fraction))))
    return sorted_values[index]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--val-size", type=int, default=100)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--schema-variant",
        choices=["legacy", "types", "required", "fixed"],
        default="fixed",
        help="legacy: old type+required; types: fixed types/items only; "
        "required: fixed required only; fixed: both",
    )
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        local_files_only=True,
        trust_remote_code=False,
    )
    raw_path = Path(args.raw)
    with raw_path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise TypeError("xLAM raw JSON must be a list")
    print(f"raw items: {len(raw)}", flush=True)

    # Deterministic shuffle of all raw indices; consume the first accepted
    # examples until num_samples is reached (sampling without replacement).
    rng = random.Random(args.seed)
    indices = list(range(len(raw)))
    rng.shuffle(indices)

    accepted: list[dict] = []
    skipped: Counter[str] = Counter()
    lengths: list[int] = []
    supervised: list[int] = []
    scanned = 0
    for index in indices:
        if len(accepted) >= args.num_samples:
            break
        scanned += 1
        item = raw[index]
        try:
            row = build_conversation(
                item,
                row_id=item.get("id", index),
                schema_variant=args.schema_variant,
            )
        except ConversationBuildError as exc:
            skipped[str(exc)] += 1
            continue
        try:
            length = chat_template_length(row, tokenizer)
        except Exception as exc:  # template errors should be visible, not silent
            skipped[f"template_error:{type(exc).__name__}"] += 1
            continue
        if length > args.max_seq_len:
            skipped["too_long"] += 1
            continue
        try:
            encoded = tokenize_conversation(
                row, tokenizer, max_sequence_length=args.max_seq_len
            )
        except Exception as exc:
            skipped[f"mask_error:{type(exc).__name__}"] += 1
            continue
        lengths.append(len(encoded.input_ids))
        supervised.append(encoded.supervised_tokens)
        accepted.append(row)
        if len(accepted) % 100 == 0:
            print(
                f"accepted={len(accepted)} scanned={scanned} skipped={dict(skipped)}",
                flush=True,
            )

    if len(accepted) < args.num_samples:
        print(
            f"WARNING: only {len(accepted)} accepted after scanning {scanned} items",
            flush=True,
        )
    if args.val_size >= len(accepted):
        raise ValueError("val-size must be smaller than the number of accepted samples")

    # Independently re-shuffle the accepted SFT pool before the 900/100 split.
    # With the default seed=42, this split uses seed 43.
    split_rng = random.Random(args.seed + 1)
    split_rng.shuffle(accepted)
    val_rows = accepted[: args.val_size]
    train_rows = accepted[args.val_size :]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
        for row in train_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "val.jsonl").open("w", encoding="utf-8") as handle:
        for row in val_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    sorted_lengths = sorted(lengths)
    sorted_supervised = sorted(supervised)
    multi_call = sum(1 for row in accepted if row["meta"]["num_calls"] > 1)
    tool_counts = sorted(row["meta"]["num_tools"] for row in accepted)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_path": str(raw_path),
        "raw_items": len(raw),
        "tokenizer_path": str(args.tokenizer),
        "schema_variant": args.schema_variant,
        "seed": args.seed,
        "max_sequence_length": args.max_seq_len,
        "requested_samples": args.num_samples,
        "accepted_samples": len(accepted),
        "val_size": args.val_size,
        "train_size": len(train_rows),
        "scanned": scanned,
        "skipped": dict(skipped),
        "token_length": {
            "min": sorted_lengths[0],
            "median": int(statistics.median(lengths)),
            "p95": quantile(sorted_lengths, 0.95),
            "max": sorted_lengths[-1],
        },
        "supervised_tokens": {
            "min": sorted_supervised[0],
            "median": int(statistics.median(supervised)),
            "p95": quantile(sorted_supervised, 0.95),
            "max": sorted_supervised[-1],
        },
        "multi_call_samples": multi_call,
        "tool_count": {
            "min": tool_counts[0],
            "median": int(statistics.median(tool_counts)),
            "max": tool_counts[-1],
        },
        "data_source": {
            "original": "Salesforce/xlam-function-calling-60k",
            "mirror_used": "lockon/xlam-function-calling-60k",
            "license": "CC-BY-4.0",
            "citation": "APIGen (Liu et al., arXiv:2406.18518)",
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
