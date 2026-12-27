"""Dense verifier reward for tool-call RL (no external reward model)."""
from __future__ import annotations

from collections import Counter
from typing import Any

from .metrics import _values_semantically_equal, evaluate_generation


def _name_f1(predicted: list[dict[str, Any]], gold: list[dict[str, Any]]) -> float:
    pred_counts = Counter(str(call.get("name")) for call in predicted)
    gold_counts = Counter(str(call.get("name")) for call in gold)
    matches = sum(min(pred_counts[name], gold_counts[name]) for name in gold_counts)
    if not predicted or not gold:
        return 0.0
    precision = matches / len(predicted)
    recall = matches / len(gold)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _field_accuracy(
    predicted: list[dict[str, Any]], gold: list[dict[str, Any]]
) -> float:
    """Average per-gold-call argument-key accuracy, with greedy name matching."""
    if not gold:
        return 0.0
    used: set[int] = set()
    scores: list[float] = []
    for gold_call in gold:
        best_score = 0.0
        best_index: int | None = None
        gold_args = gold_call.get("arguments", {})
        for index, predicted_call in enumerate(predicted):
            if index in used or predicted_call.get("name") != gold_call.get("name"):
                continue
            predicted_args = predicted_call.get("arguments", {})
            if not gold_args:
                score = 1.0
            else:
                correct = sum(
                    1
                    for key, gold_value in gold_args.items()
                    if key in predicted_args
                    and _values_semantically_equal(predicted_args[key], gold_value)
                )
                score = correct / len(gold_args)
            if score > best_score:
                best_score = score
                best_index = index
        if best_index is not None:
            used.add(best_index)
        scores.append(best_score)
    return sum(scores) / len(scores)


def dense_reward(
    text: str, gold_calls: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> dict[str, Any]:
    """Scalar reward in [0, 1] with format/legal/name/arguments components.

    Format is a hard gate.  Name F1 and per-field argument accuracy give the
    group-level signal that binary exact-match reward lacks on strong bases.
    """
    evaluation = evaluate_generation(text, gold_calls, tools)
    name_f1 = _name_f1(evaluation["predicted_calls"], gold_calls)
    field_accuracy = _field_accuracy(evaluation["predicted_calls"], gold_calls)
    if evaluation["format_ok"]:
        reward = (
            0.10 * float(evaluation["legal_ok"])
            + 0.20 * name_f1
            + 0.50 * field_accuracy
            + 0.20 * float(evaluation["tool_call_exact_semantic"])
        )
    else:
        reward = 0.0
    return {
        "reward": float(reward),
        "format_ok": evaluation["format_ok"],
        "legal_ok": evaluation["legal_ok"],
        "tool_name_exact": evaluation["tool_name_exact"],
        "tool_call_exact_semantic": evaluation["tool_call_exact_semantic"],
        "name_f1": float(name_f1),
        "field_accuracy": float(field_accuracy),
        "predicted_calls": evaluation["predicted_calls"],
        "predicted_call_count": evaluation["predicted_call_count"],
        "legal_call_count": evaluation["legal_call_count"],
        "reasons": evaluation["reasons"],
    }
