"""Paired bootstrap and exact McNemar tests for the 0.8B predictions."""
from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "outputs" / "eval"
DATASETS = {
    "RL-val-100": {
        "base": "base_08b_rlval_predictions.jsonl",
        "sft": "sft_08b_rlval_predictions.jsonl",
        "grpo": "grpo_08b_rlval_predictions.jsonl",
    },
    "xLAM-100": {
        "base": "base_08b_xlam.jsonl",
        "sft": "sft_08b_xlam.jsonl",
        "grpo": "grpo_08b_xlam_predictions.jsonl",
    },
    "ToolShift-200": {
        "base": "base_08b_newtool.jsonl",
        "sft": "sft_08b_newtool.jsonl",
        "grpo": "grpo_08b_newtool_predictions.jsonl",
    },
    "RL-val-100 seed43": {
        "base": "base_08b_rlval_predictions.jsonl",
        "sft": "sft_08b_rlval_predictions.jsonl",
        "grpo": "grpo_08b_seed43_rlval_predictions.jsonl",
    },
    "xLAM-100 seed43": {
        "base": "base_08b_xlam.jsonl",
        "sft": "sft_08b_xlam.jsonl",
        "grpo": "grpo_08b_seed43_xlam_predictions.jsonl",
    },
    "ToolShift-200 seed43": {
        "base": "base_08b_newtool.jsonl",
        "sft": "sft_08b_newtool.jsonl",
        "grpo": "grpo_08b_seed43_newtool_predictions.jsonl",
    },
}
FIELD = "tool_call_exact_semantic"
RESAMPLES = 10000
RNG_SEED = 42


def load_predictions(path: Path) -> dict[str, bool]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {str(row.get("id", row.get("index"))): bool(row[FIELD]) for row in rows}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1))
    return min(1.0, 2.0 * tail / (2.0**n))


def paired_bootstrap(a: list[bool], b: list[bool], rng: random.Random) -> dict:
    n = len(a)
    observed = 100.0 * (sum(b) - sum(a)) / n
    diffs: list[float] = []
    for _ in range(RESAMPLES):
        delta = 0
        for _ in range(n):
            i = rng.randrange(n)
            delta += int(b[i]) - int(a[i])
        diffs.append(100.0 * delta / n)
    diffs.sort()
    lo = diffs[int(0.025 * (RESAMPLES - 1))]
    hi = diffs[int(0.975 * (RESAMPLES - 1))]
    sft_only = sum(1 for x, y in zip(a, b) if x and not y)
    grpo_only = sum(1 for x, y in zip(a, b) if y and not x)
    return {
        "diff_pp": round(observed, 3),
        "ci95_pp": [round(lo, 3), round(hi, 3)],
        "sft_only": sft_only,
        "grpo_only": grpo_only,
        "mcnemar_p": mcnemar_exact(sft_only, grpo_only),
        "n": n,
    }


def main() -> int:
    rng = random.Random(RNG_SEED)
    output = {"field": FIELD, "resamples": RESAMPLES, "rng_seed": RNG_SEED, "datasets": {}}
    for dataset, files in DATASETS.items():
        missing = [name for name, filename in files.items() if not (EVAL / filename).exists()]
        if missing:
            output["datasets"][dataset] = {"missing": missing}
            print(f"{dataset}: missing {missing}", flush=True)
            continue
        data = {name: load_predictions(EVAL / filename) for name, filename in files.items()}
        keys = sorted(set.intersection(*(set(values) for values in data.values())))
        aligned = {name: [values[key] for key in keys] for name, values in data.items()}
        acc = {name: 100.0 * sum(values) / len(values) for name, values in aligned.items()}
        comparisons = {
            "grpo_minus_sft": paired_bootstrap(aligned["sft"], aligned["grpo"], rng),
            "sft_minus_base": paired_bootstrap(aligned["base"], aligned["sft"], rng),
            "grpo_minus_base": paired_bootstrap(aligned["base"], aligned["grpo"], rng),
        }
        output["datasets"][dataset] = {
            "n": len(keys),
            "accuracy_semantic_exact": {name: round(value, 2) for name, value in acc.items()},
            "comparisons": comparisons,
        }
        print(dataset, json.dumps(output["datasets"][dataset], ensure_ascii=False), flush=True)
    out = EVAL / "ci_08b_grpo.json"
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
