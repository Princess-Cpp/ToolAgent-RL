"""Summarize the 0.8B schema-component ablation.

Reads the four evaluation outputs under outputs/ablation/eval and compares
each condition with the `fixed` condition on the same 200/100 prompts.  The
paired bootstrap and exact McNemar helpers follow analyze_08b_ci.py.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "outputs" / "ablation" / "eval"
VARIANTS = ("legacy", "types", "required", "fixed")
DATASETS = {
    "ToolShift-200": "newtool_val",
    "xLAM-100": "val",
}
FIELD = "tool_call_exact_semantic"
RESAMPLES = 10000
RNG_SEED = 42


def load_predictions(path: Path) -> dict[str, bool]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {
        str(row.get("id", row.get("index"))): bool(row[FIELD])
        for row in rows
    }


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1))
    return min(1.0, 2.0 * tail / (2.0**n))


def paired_bootstrap(
    a: list[bool],
    b: list[bool],
    rng: random.Random,
) -> dict:
    n = len(a)
    observed = 100.0 * (sum(b) - sum(a)) / n
    diffs: list[float] = []
    for _ in range(RESAMPLES):
        delta = 0
        for _ in range(n):
            index = rng.randrange(n)
            delta += int(b[index]) - int(a[index])
        diffs.append(100.0 * delta / n)
    diffs.sort()
    lo = diffs[int(0.025 * (RESAMPLES - 1))]
    hi = diffs[int(0.975 * (RESAMPLES - 1))]
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    return {
        "diff_pp": round(observed, 3),
        "ci95_pp": [round(lo, 3), round(hi, 3)],
        "a_only": a_only,
        "b_only": b_only,
        "mcnemar_p": mcnemar_exact(a_only, b_only),
        "n": n,
    }


def main() -> int:
    rng = random.Random(RNG_SEED)
    output = {
        "field": FIELD,
        "resamples": RESAMPLES,
        "rng_seed": RNG_SEED,
        "datasets": {},
    }
    for dataset, suffix in DATASETS.items():
        data: dict[str, dict[str, bool]] = {}
        summaries: dict[str, dict] = {}
        missing: list[str] = []
        for variant in VARIANTS:
            predictions = EVAL / f"sft_08b_{variant}_{suffix}_predictions.jsonl"
            summary = EVAL / f"sft_08b_{variant}_{suffix}.json"
            if not predictions.exists() or not summary.exists():
                missing.append(variant)
                continue
            data[variant] = load_predictions(predictions)
            summaries[variant] = json.loads(
                summary.read_text(encoding="utf-8")
            )
        if missing:
            output["datasets"][dataset] = {"missing": missing}
            print(f"{dataset}: missing {missing}", flush=True)
            continue
        keys = sorted(set.intersection(*(set(v) for v in data.values())))
        aligned = {
            variant: [data[variant][key] for key in keys]
            for variant in VARIANTS
        }
        accuracy = {
            variant: round(100.0 * sum(values) / len(values), 2)
            for variant, values in aligned.items()
        }
        comparisons = {
            "legacy_minus_fixed": paired_bootstrap(
                aligned["fixed"], aligned["legacy"], rng
            ),
            "types_minus_fixed": paired_bootstrap(
                aligned["fixed"], aligned["types"], rng
            ),
            "required_minus_fixed": paired_bootstrap(
                aligned["fixed"], aligned["required"], rng
            ),
            "types_minus_legacy": paired_bootstrap(
                aligned["legacy"], aligned["types"], rng
            ),
            "required_minus_legacy": paired_bootstrap(
                aligned["legacy"], aligned["required"], rng
            ),
            "fixed_minus_types": paired_bootstrap(
                aligned["types"], aligned["fixed"], rng
            ),
            "fixed_minus_required": paired_bootstrap(
                aligned["required"], aligned["fixed"], rng
            ),
        }
        output["datasets"][dataset] = {
            "n": len(keys),
            "accuracy_semantic_exact": accuracy,
            "summary_metrics": {
                variant: {
                    key: summaries[variant].get(key)
                    for key in (
                        "format_pass_rate",
                        "legal_rate",
                        "tool_call_exact_rate",
                        "tool_call_exact_semantic_rate",
                    )
                }
                for variant in VARIANTS
            },
            "comparisons": comparisons,
        }
        print(
            dataset,
            json.dumps(
                output["datasets"][dataset],
                ensure_ascii=False,
            ),
            flush=True,
        )
    out = EVAL / "schema_ablation_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
