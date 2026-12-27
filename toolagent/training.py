"""Qwen3.5 LoRA utilities and assistant-only sparse loss."""
from __future__ import annotations

import re
from typing import Any

from .data import IGNORE_INDEX

_LORA_LAYER_PATTERN = re.compile(
    r"^model\.language_model\.layers\.\d+\."
    r"(?:"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"
    r"|self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(?:gate_proj|up_proj|down_proj)"
    r")$"
)


def discover_lora_target_modules(model: Any) -> list[str]:
    """Select Qwen3.5 language-model projections, never the vision encoder."""
    targets = [
        name
        for name, module in model.named_modules()
        if module.__class__.__name__ == "Linear"
        and _LORA_LAYER_PATTERN.fullmatch(name)
    ]
    if targets:
        return targets

    # Defensive fallback for a differently wrapped model.  Restricting to
    # names containing ``language_model`` keeps the vision tower frozen.
    fallback = re.compile(
        r"(?:^|\.)language_model\.layers\.\d+\."
        r"(?:"
        r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"
        r"|self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
        r"|mlp\.(?:gate_proj|up_proj|down_proj)"
        r")$"
    )
    targets = [
        name
        for name, module in model.named_modules()
        if module.__class__.__name__ == "Linear" and fallback.search(name)
    ]
    if not targets:
        sample = [name for name, _ in model.named_modules()][:30]
        raise RuntimeError(
            "no Qwen3.5 language-model LoRA targets discovered; first modules: "
            + ", ".join(sample)
        )
    return targets


def assistant_only_sparse_loss(model: Any, batch: dict[str, Any]) -> Any:
    """Compute LM-head logits only at positions predicting assistant labels.

    Qwen3.5-4B has a 248,320-token vocabulary.  Materializing logits for every
    position is wasteful because only assistant tokens are supervised.  Qwen3.5
    accepts ``logits_to_keep``; we select the predictor immediately before each
    supervised label and compute cross entropy over just those rows.
    """
    import torch
    from torch.nn import functional

    labels = batch["labels"]
    if labels.shape[0] != 1:
        raise ValueError("assistant_only_sparse_loss requires per-device batch size 1")
    target_positions = (labels[0, 1:] != IGNORE_INDEX).nonzero(as_tuple=False).flatten() + 1
    if target_positions.numel() == 0:
        raise ValueError("batch contains no supervised assistant labels")
    predictor_positions = target_positions - 1
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=None,
        logits_to_keep=predictor_positions,
    )
    logits = outputs.logits[0].float()
    targets = labels[0, target_positions]
    return functional.cross_entropy(logits, targets.to(logits.device))


def evaluate_loss(model: Any, loader: Any, device: Any) -> float:
    import torch

    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch.pop("ids", None)
            batch = {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}
            losses.append(float(assistant_only_sparse_loss(model, batch).item()))
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")
