"""xLAM conversations, Qwen3.5 rendering, assistant-only labels, and batching."""
from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .schema import convert_tools, parse_jsonish

IGNORE_INDEX = -100

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the provided functions when they are "
    "needed, with the correct function names and arguments."
)


class ConversationBuildError(ValueError):
    """Raised when an xLAM item cannot be turned into a valid conversation."""


def build_conversation(
    item: dict[str, Any],
    *,
    row_id: Any = None,
    system_prompt: str = SYSTEM_PROMPT,
    schema_variant: str = "fixed",
) -> dict[str, Any]:
    """Convert one raw xLAM item into a single-turn messages+tools row."""
    if not isinstance(item, dict):
        raise ConversationBuildError("not_object")
    query = item.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ConversationBuildError("empty_query")
    tools = convert_tools(item.get("tools"), schema_variant=schema_variant)
    if not tools:
        raise ConversationBuildError("no_tools")
    tool_names = {tool["function"]["name"] for tool in tools}
    raw_answers = parse_jsonish(item.get("answers"))
    if not isinstance(raw_answers, list) or not raw_answers:
        raise ConversationBuildError("no_answers")

    gold_calls: list[dict[str, Any]] = []
    for answer in raw_answers:
        if not isinstance(answer, dict):
            raise ConversationBuildError("answer_not_object")
        name = answer.get("name")
        arguments = answer.get("arguments")
        if isinstance(arguments, str):
            arguments = parse_jsonish(arguments)
        if not isinstance(name, str) or name not in tool_names:
            raise ConversationBuildError("answer_unknown_tool")
        if not isinstance(arguments, dict):
            raise ConversationBuildError("answer_arguments_not_object")
        gold_calls.append({"name": name, "arguments": arguments})
    if not gold_calls:
        raise ConversationBuildError("no_answers")

    assistant_tool_calls = [
        {
            "id": f"call_{index}",
            "type": "function",
            "function": {
                "name": call["name"],
                # Qwen3.5's template iterates the arguments mapping.  Storing a
                # mapping (rather than JSON text) keeps the training and eval
                # renderings identical.
                "arguments": copy.deepcopy(call["arguments"]),
            },
        }
        for index, call in enumerate(gold_calls)
    ]
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query.strip()},
        {"role": "assistant", "content": "", "tool_calls": assistant_tool_calls},
    ]
    if row_id is None:
        row_id = item.get("id")
    return {
        "id": f"xlam-{row_id}" if row_id is not None else None,
        "messages": messages,
        "tools": tools,
        "enable_thinking": False,
        "gold_calls": gold_calls,
        "meta": {
            "raw_id": item.get("id"),
            "num_tools": len(tools),
            "num_calls": len(gold_calls),
            "schema_variant": schema_variant,
        },
    }


def adapt_messages_for_qwen35(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Make tool-call arguments mappings, as required by Qwen3.5's template."""
    adapted = copy.deepcopy(messages)
    for message in adapted:
        for tool_call in message.get("tool_calls", []) or []:
            function = tool_call.get("function", tool_call)
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                parsed = json.loads(arguments)
                if not isinstance(parsed, dict):
                    raise TypeError("tool arguments JSON must decode to an object")
                function["arguments"] = parsed
            elif arguments is not None and not isinstance(arguments, dict):
                raise TypeError("tool arguments must be JSON text or a mapping")
    return adapted


def _normalize_token_ids(token_ids: Any) -> list[int]:
    if isinstance(token_ids, Mapping):
        token_ids = token_ids["input_ids"]
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    return [int(token_id) for token_id in token_ids]


def _render(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]],
    enable_thinking: bool,
    add_generation_prompt: bool = False,
) -> list[int]:
    token_ids = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )
    return _normalize_token_ids(token_ids)


def render_generation_prompt(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]],
    enable_thinking: bool,
) -> list[int]:
    return _render(
        tokenizer,
        messages,
        tools=tools,
        enable_thinking=enable_thinking,
        add_generation_prompt=True,
    )


def chat_template_length(row: dict[str, Any], tokenizer: Any) -> int:
    messages = adapt_messages_for_qwen35(row["messages"])
    return len(
        _render(
            tokenizer,
            messages,
            tools=row["tools"],
            enable_thinking=bool(row.get("enable_thinking", False)),
        )
    )


@dataclass(frozen=True)
class MessageSpan:
    role: str
    message_index: int
    start: int
    end: int
    train_on: bool


@dataclass(frozen=True)
class TokenizedConversation:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    spans: list[MessageSpan]

    @property
    def supervised_tokens(self) -> int:
        return sum(label != IGNORE_INDEX for label in self.labels)


def tokenize_conversation(
    row: dict[str, Any],
    tokenizer: Any,
    *,
    max_sequence_length: int,
) -> TokenizedConversation:
    """Render a conversation and supervise only complete assistant blocks.

    Qwen3.5's bundled chat template does not return Jinja generation spans, so
    we render successive prefixes.  The prefix is asserted to be stable; if a
    future template changes that contract we fail loudly instead of shifting
    the loss mask.  System, user and tool-observation tokens are ignored.
    """
    messages = adapt_messages_for_qwen35(row["messages"])
    tools = row["tools"]
    enable_thinking = bool(row.get("enable_thinking", False))
    first_user = next(
        (index for index, message in enumerate(messages) if message.get("role") == "user"),
        None,
    )
    if first_user is None:
        raise ValueError(f"{row.get('id', '<unknown>')}: no user message")

    previous = _render(
        tokenizer,
        messages[: first_user + 1],
        tools=tools,
        enable_thinking=enable_thinking,
    )
    labels = [IGNORE_INDEX] * len(previous)
    spans = [
        MessageSpan(
            role="context",
            message_index=first_user,
            start=0,
            end=len(previous),
            train_on=False,
        )
    ]
    for index in range(first_user + 1, len(messages)):
        current = _render(
            tokenizer,
            messages[: index + 1],
            tools=tools,
            enable_thinking=enable_thinking,
        )
        if current[: len(previous)] != previous:
            raise ValueError(
                f"{row.get('id', '<unknown>')}: Qwen template is not prefix-stable "
                f"when appending message {index} ({messages[index].get('role')})"
            )
        start = len(previous)
        end = len(current)
        role = str(messages[index].get("role"))
        train_on = role == "assistant"
        labels.extend(current[start:end] if train_on else [IGNORE_INDEX] * (end - start))
        spans.append(
            MessageSpan(
                role=role,
                message_index=index,
                start=start,
                end=end,
                train_on=train_on,
            )
        )
        previous = current

    if len(previous) > max_sequence_length:
        raise ValueError(
            f"{row.get('id', '<unknown>')}: {len(previous)} tokens exceeds "
            f"max_sequence_length={max_sequence_length}; truncation is disabled"
        )
    if not any(label != IGNORE_INDEX for label in labels):
        raise ValueError(f"{row.get('id', '<unknown>')}: no assistant tokens supervised")
    return TokenizedConversation(
        input_ids=previous,
        attention_mask=[1] * len(previous),
        labels=labels,
        spans=spans,
    )


class XlamSFTDataset:
    """Eagerly caches tokenized rows; 1k rows is small enough for CPU RAM."""

    def __init__(
        self,
        path: Path,
        tokenizer: Any,
        *,
        max_sequence_length: int,
        limit: int | None = None,
    ) -> None:
        self.rows = [
            json.loads(line)
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if limit is not None:
            self.rows = self.rows[:limit]
        self.tokenizer = tokenizer
        self.max_sequence_length = max_sequence_length
        self._cache: dict[int, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index not in self._cache:
            row = self.rows[index]
            encoded = tokenize_conversation(
                row,
                self.tokenizer,
                max_sequence_length=self.max_sequence_length,
            )
            self._cache[index] = {
                "input_ids": encoded.input_ids,
                "attention_mask": encoded.attention_mask,
                "labels": encoded.labels,
                "id": row.get("id", str(index)),
            }
        return self._cache[index]


class AssistantOnlyCollator:
    """Right-pad variable-length conversations while ignoring labels on padding."""

    def __init__(self, tokenizer: Any, *, pad_to_multiple_of: int = 8) -> None:
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("tokenizer must define pad_token_id or eos_token_id")
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        maximum = max(len(feature["input_ids"]) for feature in features)
        if self.pad_to_multiple_of:
            multiple = self.pad_to_multiple_of
            maximum = ((maximum + multiple - 1) // multiple) * multiple

        def pad(values: list[int], fill: int) -> list[int]:
            return values + [fill] * (maximum - len(values))

        return {
            "input_ids": torch.tensor(
                [pad(feature["input_ids"], self.pad_token_id) for feature in features],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                [pad(feature["attention_mask"], 0) for feature in features],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                [pad(feature["labels"], IGNORE_INDEX) for feature in features],
                dtype=torch.long,
            ),
            "ids": [feature["id"] for feature in features],
        }
