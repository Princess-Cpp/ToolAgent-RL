"""Restore the 0.8B base ToolShift summary from the original batch-4 predictions."""
from __future__ import annotations

import json
from pathlib import Path

from toolagent.metrics import summarize


ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "outputs" / "eval"


def main() -> int:
    predictions = [
        json.loads(line)
        for line in (EVAL / "base_08b_newtool.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = summarize(predictions)
    metadata = json.loads((EVAL / "base_08b_newtool.json").read_text(encoding="utf-8"))
    for key in ["model_path", "adapter_path", "tokenizer_path", "data", "max_new_tokens", "decoding"]:
        if key in metadata:
            summary[key] = metadata[key]
    summary["batch_size"] = 4
    summary["eval_time_s"] = None
    summary["note"] = (
        "Reconstructed from the original batch-4 predictions (base_08b_newtool.jsonl); "
        "an accidental batch-8 rerun had overwritten the summary with 81.5."
    )
    (EVAL / "base_08b_newtool.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
