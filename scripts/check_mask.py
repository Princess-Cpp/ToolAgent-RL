"""Explicitly validate the assistant-only label contract on processed data."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from toolagent.data import IGNORE_INDEX, tokenize_conversation  # noqa: E402


def check_rows(path: Path, tokenizer, max_sequence_length: int) -> dict:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    failures: list[dict] = []
    total_tokens = 0
    total_supervised = 0
    assistant_spans = 0
    context_spans = 0
    for row in rows:
        encoded = tokenize_conversation(
            row, tokenizer, max_sequence_length=max_sequence_length
        )
        total_tokens += len(encoded.input_ids)
        total_supervised += encoded.supervised_tokens
        for span in encoded.spans:
            block = encoded.labels[span.start : span.end]
            if span.train_on:
                assistant_spans += 1
                if span.role != "assistant":
                    failures.append({"id": row.get("id"), "reason": "non_assistant_train_span"})
                if any(label == IGNORE_INDEX for label in block):
                    failures.append({"id": row.get("id"), "reason": "assistant_span_has_ignore"})
            else:
                context_spans += 1
                if span.role == "assistant":
                    failures.append({"id": row.get("id"), "reason": "assistant_span_not_trained"})
                if any(label != IGNORE_INDEX for label in block):
                    failures.append({"id": row.get("id"), "reason": "context_span_has_labels"})
        if encoded.supervised_tokens == 0:
            failures.append({"id": row.get("id"), "reason": "no_supervised_tokens"})
    return {
        "path": str(path),
        "rows": len(rows),
        "total_tokens": total_tokens,
        "total_supervised_tokens": total_supervised,
        "assistant_spans": assistant_spans,
        "context_spans": context_spans,
        "failures": failures,
        "passed": not failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        local_files_only=True,
        trust_remote_code=False,
    )
    report = {
        "train": check_rows(Path(args.train), tokenizer, args.max_seq_len),
        "val": check_rows(Path(args.val), tokenizer, args.max_seq_len),
    }
    report["passed"] = report["train"]["passed"] and report["val"]["passed"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
