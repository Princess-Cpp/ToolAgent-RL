"""Prompt building, sampling, and per-token log-prob helpers for tool-call RL."""
from __future__ import annotations

from typing import Any

from .data import render_generation_prompt


def build_prompt_ids(tokenizer: Any, row: dict[str, Any]) -> list[int]:
    messages = row["messages"]
    if messages and messages[-1].get("role") == "assistant":
        messages = messages[:-1]
    return render_generation_prompt(
        tokenizer,
        messages,
        tools=row["tools"],
        enable_thinking=bool(row.get("enable_thinking", False)),
    )


def _trim_completion(tokenizer: Any, generated: list[int]) -> list[int]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    if pad_id is not None:
        while generated and generated[-1] == pad_id:
            generated = generated[:-1]
    if eos_id is not None and eos_id in generated:
        generated = generated[: generated.index(eos_id) + 1]
    return generated


def generate_completions(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    num_return_sequences: int = 4,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    import torch

    if num_return_sequences < 1:
        raise ValueError("num_return_sequences must be >= 1")
    device = next(model.parameters()).device
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=num_return_sequences > 1 or temperature > 0,
            temperature=temperature if (num_return_sequences > 1 or temperature > 0) else None,
            top_p=top_p if (num_return_sequences > 1 or temperature > 0) else None,
            num_return_sequences=num_return_sequences,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    prompt_len = input_ids.shape[1]
    outputs: list[dict[str, Any]] = []
    for row in generated:
        completion_ids = _trim_completion(tokenizer, row[prompt_len:].tolist())
        text = tokenizer.decode(completion_ids, skip_special_tokens=True)
        outputs.append(
            {
                "completion_ids": completion_ids,
                "text": text,
                "prompt_len": prompt_len,
            }
        )
    return outputs


def logprobs_for_labels(
    model: Any,
    tokenizer: Any,
    input_ids: list[int],
    labels: list[int],
    *,
    use_adapter: bool = True,
    requires_grad: bool = False,
) -> Any:
    """Per-token log-probs for positions with a non--100 label."""
    import torch
    from contextlib import nullcontext
    from torch.nn import functional

    device = next(model.parameters()).device
    target_positions = (
        torch.tensor(labels[1:], device=device) != -100
    ).nonzero(as_tuple=False).flatten() + 1
    if target_positions.numel() == 0:
        raise ValueError("no supervised labels")
    predictor_positions = target_positions - 1
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_tensor)
    context = torch.no_grad() if not requires_grad else torch.enable_grad()
    with context:
        adapter_context = model.disable_adapter() if not use_adapter else nullcontext()
        with adapter_context:
            outputs = model(
                input_ids=input_tensor,
                attention_mask=attention_mask,
                labels=None,
                logits_to_keep=predictor_positions,
            )
    logits = outputs.logits[0].float()
    targets = torch.tensor(
        [labels[int(position)] for position in target_positions],
        dtype=torch.long,
        device=logits.device,
    )
    return functional.log_softmax(logits, dim=-1).gather(
        1, targets.unsqueeze(1)
    ).squeeze(1)


def logprobs_for_completion(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    completion_ids: list[int],
    *,
    use_adapter: bool = True,
    requires_grad: bool = False,
) -> Any:
    """Sum next-token log-probs for the completion tokens only.

    The model's ``logits_to_keep`` support avoids materialising vocab-sized
    logits for the 2k+ prompt tokens.  For a PeftModel, ``use_adapter=False``
    is the reference model (the frozen SFT weights).
    """
    import torch
    from contextlib import nullcontext
    from torch.nn import functional

    if not completion_ids:
        raise ValueError("completion_ids must not be empty")
    full_ids = list(prompt_ids) + list(completion_ids)
    labels = [-100] * len(prompt_ids) + list(completion_ids)
    return logprobs_for_labels(
        model,
        tokenizer,
        full_ids,
        labels,
        use_adapter=use_adapter,
        requires_grad=requires_grad,
    )
