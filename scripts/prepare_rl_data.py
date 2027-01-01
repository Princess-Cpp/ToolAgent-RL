"""Build a disjoint RL prompt split from xLAM, excluding the SFT train/val ids."""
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


def load_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def quantile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction))))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--sft-train", required=True)
    parser.add_argument("--sft-val", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=43)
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
        args.tokenizer, local_files_only=True, trust_remote_code=False
    )
    sft_rows = load_rows(Path(args.sft_train)) + load_rows(Path(args.sft_val))
    excluded = {
        row.get("meta", {}).get("raw_id")
        for row in sft_rows
        if row.get("meta", {}).get("raw_id") is not None
    }
    excluded_ids = {row.get("id") for row in sft_rows}
    # Also exclude raw ids parsed from the stable xlam-<raw_id> id when meta is absent.
    for row in sft_rows:
        row_id = str(row.get("id", ""))
        if row_id.startswith("xlam-"):
            try:
                excluded.add(int(row_id[len("xlam-") :]))
            except ValueError:
                pass

    raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError("xLAM raw JSON must be a list")
    rng = random.Random(args.seed)
    indices = list(range(len(raw)))
    rng.shuffle(indices)

    accepted: list[dict] = []
    skipped: Counter[str] = Counter()
    scanned = 0
    overlaps = 0
    lengths: list[int] = []
    supervised: list[int] = []
    for index in indices:
        if len(accepted) >= args.num_samples:
            break
        scanned += 1
        item = raw[index]
        raw_id = item.get("id", index)
        if raw_id in excluded:
            overlaps += 1
            continue
        try:
            row = build_conversation(
                item,
                row_id=raw_id,
                schema_variant=args.schema_variant,
            )
        except ConversationBuildError as exc:
            skipped[str(exc)] += 1
            continue
        if row.get("id") in excluded_ids:
            overlaps += 1
            continue
        try:
            length = chat_template_length(row, tokenizer)
        except Exception as exc:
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
                f"accepted={len(accepted)} scanned={scanned} overlaps={overlaps} "
                f"skipped={dict(skipped)}",
                flush=True,
            )

    if len(accepted) < args.num_samples:
        raise RuntimeError(
            f"only {len(accepted)} accepted after scanning {scanned}; requested {args.num_samples}"
        )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in accepted),
        encoding="utf-8",
    )
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_path": args.raw,
        "sft_train": args.sft_train,
        "sft_val": args.sft_val,
        "tokenizer_path": args.tokenizer,
        "schema_variant": args.schema_variant,
        "seed": args.seed,
        "max_sequence_length": args.max_seq_len,
        "requested_samples": args.num_samples,
        "accepted_samples": len(accepted),
        "scanned": scanned,
        "overlaps_with_sft": overlaps,
        "excluded_raw_ids": len(excluded),
        "skipped": dict(skipped),
        "token_length": {
            "min": min(lengths),
            "median": int(statistics.median(lengths)),
            "p95": quantile(lengths, 0.95),
            "max": max(lengths),
        },
        "supervised_tokens": {
            "min": min(supervised),
            "median": int(statistics.median(supervised)),
            "p95": quantile(supervised, 0.95),
            "max": max(supervised),
        },
        "multi_call_samples": sum(1 for row in accepted if row["meta"]["num_calls"] > 1),
        "note": "RL prompt split; disjoint raw ids from ToolAgent-SFT train/val",
    }
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
