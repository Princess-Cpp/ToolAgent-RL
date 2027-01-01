from __future__ import annotations

import json

import pytest

from toolagent.data import ConversationBuildError, build_conversation
from toolagent.metrics import evaluate_generation
from toolagent.reward import dense_reward
from toolagent.schema import (
    convert_tools,
    parse_generated_tool_calls,
    tools_by_name,
    validate_and_coerce_call,
)


def _xlam_item() -> dict:
    return {
        "id": 1,
        "query": "What is the weather in Paris?",
        "tools": json.dumps(
            [
                {
                    "name": "get_weather",
                    "description": "Get the weather.",
                    "parameters": {
                        "city": {"type": "str", "description": "City", "required": True},
                        "days": {"type": "int", "description": "Forecast days", "required": False},
                    },
                }
            ]
        ),
        "answers": json.dumps(
            [{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}]
        ),
    }


def test_xlam_conversion_builds_openai_schema_and_assistant_call() -> None:
    row = build_conversation(_xlam_item())
    tool = row["tools"][0]["function"]
    assert tool["parameters"]["required"] == ["city"]
    assert tool["parameters"]["properties"]["days"]["type"] == "integer"
    assert row["messages"][-1]["role"] == "assistant"
    call = row["messages"][-1]["tool_calls"][0]["function"]
    assert call["name"] == "get_weather"
    assert call["arguments"] == {"city": "Paris", "days": 3}
    assert row["gold_calls"] == [{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}]


def test_xlam_annotation_variants_are_normalized() -> None:
    tools = convert_tools(
        [
            {
                "name": "annotations",
                "description": "Type annotation variants.",
                "parameters": {
                    "i": {"type": "int, optional"},
                    "b": {"type": "bool, optional"},
                    "f": {"type": "float, optional, default=1.5"},
                    "s": {"type": "str, optional, default 'x'"},
                    "li": {"type": "List[int]"},
                    "lli": {"type": "List[List[int]]"},
                    "luf": {"type": "List[Union[int, float]]"},
                    "ltp": {"type": "List[Tuple[float, float]]"},
                    "t": {"type": "Tuple[float, float]"},
                    "d": {"type": "Dict"},
                    "d2": {"type": "Dict[str, int]"},
                    "st": {"type": "set"},
                    "cb": {"type": "Callable[[float], float]"},
                },
            }
        ]
    )
    props = tools_by_name(tools)["annotations"]["parameters"]["properties"]
    assert props["i"]["type"] == "integer"
    assert props["b"]["type"] == "boolean"
    assert props["f"]["type"] == "number"
    assert props["s"]["type"] == "string"
    assert props["li"] == {
        "type": "array",
        "items": {"type": "integer"},
        "description": "",
    }
    assert props["lli"]["items"] == {
        "type": "array",
        "items": {"type": "integer"},
    }
    assert props["luf"]["items"] == {"type": "number"}
    assert props["ltp"]["items"] == {
        "type": "array",
        "items": {"type": "number"},
        "minItems": 2,
        "maxItems": 2,
    }
    assert props["t"]["items"] == {"type": "number"}
    assert props["d"]["type"] == "object"
    assert props["d2"]["type"] == "object"
    assert props["d2"]["additionalProperties"] == {"type": "integer"}
    assert props["st"]["type"] == "array"
    assert props["st"]["uniqueItems"] is True
    assert props["cb"]["type"] == "string"


def test_xlam_required_is_inferred_when_released_data_has_no_required_key() -> None:
    tools = convert_tools(
        [
            {
                "name": "requiredness",
                "description": "Requiredness inference.",
                "parameters": {
                    "req": {"type": "int", "description": "Required"},
                    "opt": {"type": "int, optional", "description": "Optional annotation"},
                    "defaulted": {"type": "int", "default": 0, "description": "Has default"},
                    "inline_default": {
                        "type": "str, default='x'",
                        "description": "Inline default annotation",
                    },
                    "explicit_false": {
                        "type": "int",
                        "required": False,
                        "description": "Explicitly optional",
                    },
                },
            }
        ]
    )
    required = tools_by_name(tools)["requiredness"]["parameters"]["required"]
    assert set(required) == {"req"}


def test_xlam_conversion_rejects_unknown_answer_tool() -> None:
    item = _xlam_item()
    item["answers"] = json.dumps([{"name": "missing", "arguments": {}}])
    with pytest.raises(ConversationBuildError, match="answer_unknown_tool"):
        build_conversation(item)


def test_qwen_xml_parser_and_schema_validation() -> None:
    tools = convert_tools(json.loads(_xlam_item()["tools"]))
    text = (
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    calls, well_formed = parse_generated_tool_calls(text)
    assert well_formed and len(calls) == 1
    legal, typed, reason = validate_and_coerce_call(calls[0], tools_by_name(tools))
    assert legal and reason is None
    assert typed == {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}


def test_missing_required_and_unknown_tool_are_illegal() -> None:
    tools = convert_tools(json.loads(_xlam_item()["tools"]))
    functions = tools_by_name(tools)
    missing_required = {
        "name": "get_weather",
        "raw_arguments": {"days": "3"},
    }
    legal, _, reason = validate_and_coerce_call(missing_required, functions)
    assert not legal and reason == "missing_required"

    unknown_tool = {"name": "not_a_tool", "raw_arguments": {}}
    legal, _, reason = validate_and_coerce_call(unknown_tool, functions)
    assert not legal and reason == "unknown_tool"


def test_semantic_exact_handles_xlam_type_noise() -> None:
    tools = convert_tools(
        [
            {
                "name": "timezone",
                "description": "Timezone lookup.",
                "parameters": {
                    "lng": {"type": "int", "description": "Longitude"},
                    "flag": {"type": "str", "description": "Flag"},
                },
            }
        ]
    )
    text = (
        "<tool_call>\n<function=timezone>\n"
        "<parameter=lng>\n31.2357\n</parameter>\n"
        "<parameter=flag>\nTrue\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    gold = [{"name": "timezone", "arguments": {"lng": 31.2357, "flag": True}}]
    metrics = evaluate_generation(text, gold, tools)
    assert metrics["legal_ok"]
    assert metrics["tool_call_exact_semantic"]
    assert not metrics["tool_call_exact"]


def test_dense_reward_is_partial_and_bounded() -> None:
    row = build_conversation(_xlam_item())
    exact = (
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    wrong_city = exact.replace("Paris", "London")
    missing_optional = (
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    exact_reward = dense_reward(exact, row["gold_calls"], row["tools"])
    wrong_reward = dense_reward(wrong_city, row["gold_calls"], row["tools"])
    missing_reward = dense_reward(missing_optional, row["gold_calls"], row["tools"])
    assert exact_reward["reward"] == pytest.approx(1.0)
    assert 0.0 < wrong_reward["reward"] < 1.0
    assert 0.0 < missing_reward["reward"] < exact_reward["reward"]


def test_exact_metrics_match_name_and_arguments() -> None:
    row = build_conversation(_xlam_item())
    text = (
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    metrics = evaluate_generation(text, row["gold_calls"], row["tools"])
    assert metrics["format_ok"]
    assert metrics["legal_ok"]
    assert metrics["tool_name_exact"]
    assert metrics["tool_call_exact"]


def test_schema_variants_isolate_type_and_required_components() -> None:
    tools = [
        {
            "name": "variant_demo",
            "description": "Variant behavior.",
            "parameters": {
                "req": {"type": "int"},
                "optional_annotated": {"type": "int, optional"},
                "array_annotated": {"type": "List[int]"},
            },
        }
    ]

    def converted(variant: str) -> dict:
        return convert_tools(tools, schema_variant=variant)[0]["function"]["parameters"]

    legacy = converted("legacy")
    assert legacy["properties"]["req"]["type"] == "integer"
    assert legacy["properties"]["optional_annotated"]["type"] == "string"
    assert legacy["properties"]["array_annotated"]["type"] == "string"
    assert "items" not in legacy["properties"]["array_annotated"]
    assert legacy["required"] == []

    types_only = converted("types")
    assert types_only["properties"]["optional_annotated"]["type"] == "integer"
    assert types_only["properties"]["array_annotated"] == {
        "type": "array",
        "items": {"type": "integer"},
        "description": "",
    }
    assert types_only["required"] == []

    required_only = converted("required")
    assert required_only["properties"]["optional_annotated"]["type"] == "string"
    assert required_only["required"] == ["req", "array_annotated"]

    fixed = converted("fixed")
    assert fixed["properties"]["optional_annotated"]["type"] == "integer"
    assert fixed["required"] == ["req", "array_annotated"]
