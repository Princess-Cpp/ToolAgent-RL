"""Holdout metrics for tool-call generation."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .schema import (
    call_key,
    normalize_comparable,
    parse_generated_tool_calls,
    tools_by_name,
    validate_and_coerce_call,
)


def _values_semantically_equal(predicted: Any, gold: Any) -> bool:
    """Compare arguments after coercing to the gold/API type.

    xLAM's generated tool cards have noisy type declarations (for example, an
    integer field whose default is boolean, or a ``str, optional`` field whose
    gold value is a bool).  The strict schema-typed comparison remains in
    ``tool_call_exact_rate``; this semantic comparison is reported separately.
    """
    if isinstance(gold, bool):
        if isinstance(predicted, bool):
            return predicted == gold
        if isinstance(predicted, str):
            lowered = predicted.strip().lower()
            if lowered in {"true", "false"}:
                return (lowered == "true") == gold
        return False
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        if isinstance(predicted, bool):
            return False
        try:
            return float(predicted) == float(gold)
        except (TypeError, ValueError):
            return False
    if isinstance(gold, dict):
        if isinstance(predicted, str):
            try:
                predicted = json.loads(predicted)
            except json.JSONDecodeError:
                return False
        if not isinstance(predicted, dict) or set(predicted) != set(gold):
            return False
        return all(_values_semantically_equal(predicted[key], gold[key]) for key in gold)
    if isinstance(gold, list):
        if isinstance(predicted, str):
            try:
                predicted = json.loads(predicted)
            except json.JSONDecodeError:
                return False
        if not isinstance(predicted, list) or len(predicted) != len(gold):
            return False
        return all(
            _values_semantically_equal(pred_item, gold_item)
            for pred_item, gold_item in zip(predicted, gold)
        )
    if gold is None:
        return predicted is None
    if isinstance(gold, str):
        return predicted == gold
    return predicted == gold


def _calls_semantically_equal(
    predicted_calls: list[dict[str, Any]], gold_calls: list[dict[str, Any]]
) -> bool:
    if len(predicted_calls) != len(gold_calls):
        return False
    used = [False] * len(gold_calls)

    def match(index: int) -> bool:
        if index == len(predicted_calls):
            return True
        predicted = predicted_calls[index]
        for gold_index, gold in enumerate(gold_calls):
            if used[gold_index] or predicted.get("name") != gold.get("name"):
                continue
            if not _values_semantically_equal(
                predicted.get("arguments", {}), gold.get("arguments", {})
            ):
                continue
            used[gold_index] = True
            if match(index + 1):
                return True
            used[gold_index] = False
        return False

    return match(0)


def gold_calls_from_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(row.get("gold_calls"), list):
        return row["gold_calls"]
    calls: list[dict[str, Any]] = []
    for message in row.get("messages", []):
        for tool_call in message.get("tool_calls", []) or []:
            function = tool_call.get("function", tool_call)
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                import json

                arguments = json.loads(arguments)
            calls.append({"name": function.get("name"), "arguments": arguments})
    return calls


@dataclass
class SampleEvaluation:
    sample_id: str
    format_ok: bool
    legal_ok: bool
    tool_name_exact: bool
    tool_call_exact: bool
    predicted_calls: list[dict[str, Any]]
    predicted_legal: list[bool]
    gold_calls: list[dict[str, Any]]
    reasons: list[str]


def evaluate_generation(text: str, gold_calls: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate one generation with sample-level format/legal/exact metrics."""
    functions = tools_by_name(tools)
    parsed, all_blocks_well_formed = parse_generated_tool_calls(text)
    format_ok = bool(all_blocks_well_formed and parsed)

    typed_calls: list[dict[str, Any]] = []
    legal_flags: list[bool] = []
    reasons: list[str] = []
    for call in parsed:
        legal, typed, reason = validate_and_coerce_call(call, functions)
        legal_flags.append(legal)
        if legal:
            typed_calls.append(typed)
        else:
            typed_calls.append({"name": call.get("name"), "arguments": {}})
            if reason:
                reasons.append(reason)
    legal_ok = bool(format_ok and parsed and all(legal_flags))

    gold_names = sorted(str(call.get("name")) for call in gold_calls)
    pred_names = sorted(str(call.get("name")) for call in parsed)
    tool_name_exact = bool(format_ok and pred_names == gold_names)

    gold_counter = Counter(call_key(call) for call in gold_calls)
    pred_counter = Counter(call_key(call) for call in typed_calls) if legal_ok else Counter()
    tool_call_exact = bool(legal_ok and gold_counter == pred_counter)
    tool_call_exact_semantic = bool(
        legal_ok and _calls_semantically_equal(typed_calls, gold_calls)
    )

    return {
        "format_ok": format_ok,
        "legal_ok": legal_ok,
        "tool_name_exact": tool_name_exact,
        "tool_call_exact": tool_call_exact,
        "tool_call_exact_semantic": tool_call_exact_semantic,
        "predicted_calls": typed_calls,
        "predicted_legal": legal_flags,
        "reasons": reasons,
        "format_all_blocks_well_formed": all_blocks_well_formed,
        "predicted_call_count": len(parsed),
        "legal_call_count": sum(legal_flags),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        raise ValueError("no evaluation results")
    predicted_calls = sum(int(result.get("predicted_call_count", 0)) for result in results)
    legal_calls = sum(int(result.get("legal_call_count", 0)) for result in results)
    gold_calls = sum(len(result.get("gold_calls", [])) for result in results)
    return {
        "n": total,
        "format_pass_rate": sum(bool(result["format_ok"]) for result in results) / total,
        "legal_rate": sum(bool(result["legal_ok"]) for result in results) / total,
        "tool_name_exact_rate": sum(bool(result["tool_name_exact"]) for result in results) / total,
        "tool_call_exact_rate": sum(bool(result["tool_call_exact"]) for result in results) / total,
        "tool_call_exact_semantic_rate": sum(
            bool(result.get("tool_call_exact_semantic", False)) for result in results
        )
        / total,
        "sample_legal_rate": sum(bool(result["legal_ok"]) for result in results) / total,
        "call_legal_rate": legal_calls / predicted_calls if predicted_calls else 0.0,
        "mean_predicted_calls": predicted_calls / total,
        "mean_gold_calls": gold_calls / total,
        "format_failures": total - sum(bool(result["format_ok"]) for result in results),
        "legal_failures": total - sum(bool(result["legal_ok"]) for result in results),
        "reason_counts": dict(
            Counter(reason for result in results for reason in result.get("reasons", []))
        ),
    }
