"""Convert xLAM tool definitions to OpenAI/Qwen tool schemas.

xLAM stores ``tools`` as a JSON string.  Each tool has a flat parameter map
``name -> {type, description, required?, default?}``.  Qwen3.5's chat template
expects the OpenAI function-tool envelope with a JSON-Schema ``parameters``
object, so this module performs that conversion and also contains the
evaluation-side parser/validator for the Qwen3.5 XML tool-call format.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any

SCHEMA_VARIANTS = {"legacy", "types", "required", "fixed"}

LEGACY_TYPE_MAP = {
    "str": "string",
    "string": "string",
    "text": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "double": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "object",
    "object": "object",
    "mapping": "object",
}


TYPE_MAP = {
    "str": "string",
    "string": "string",
    "text": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "double": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "tuple": "array",
    "set": "array",
    "sequence": "array",
    "dict": "object",
    "object": "object",
    "mapping": "object",
}


def parse_jsonish(value: Any) -> Any:
    """Decode a JSON string when it looks like a JSON container."""
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in {"{", "["}:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return value
    return value


def _is_required(spec: dict[str, Any]) -> bool:
    """Infer requiredness when xLAM omits the documented ``required`` key.

    The dataset card describes a boolean ``required`` field, but the released
    60k JSON contains no such keys.  Its annotations instead mark optional
    arguments with an ``optional`` or ``default...`` qualifier and/or a
    ``default`` value.  Preserve an explicit boolean when present, otherwise
    treat a parameter with no default and no such qualifier as required.
    """
    if "required" in spec:
        value = spec["required"]
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "required"}
        return bool(value)
    if "default" in spec:
        return False
    annotation = str(spec.get("type", "")).lower()
    if "optional" in annotation or "default" in annotation:
        return False
    return True


def _legacy_is_required(spec: dict[str, Any]) -> bool:
    """Pre-fix required behavior: only an explicit truthy ``required`` counts."""
    value = spec.get("required", False)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "required"}
    return bool(value)


def _legacy_json_type(raw: Any) -> str:
    """Pre-fix type behavior: only exact, simple xLAM type names are mapped."""
    if not isinstance(raw, str):
        return "string"
    return LEGACY_TYPE_MAP.get(raw.strip().lower(), "string")


def _annotation_expression(raw: Any) -> str:
    """Strip the optional/default qualifiers from an xLAM annotation."""
    if not isinstance(raw, str):
        return ""
    text = raw.strip()
    depth = 0
    for index, char in enumerate(text):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            return text[:index].strip()
    return text


def _annotation_base(raw: Any) -> str:
    """Return the leading type name of an xLAM annotation.

    xLAM uses Python-like annotations such as ``int, optional``,
    ``List[int]`` and ``Tuple[float, float]``.  The optional/default metadata
    and generic arguments must be stripped before consulting ``TYPE_MAP``.
    """
    text = _annotation_expression(raw)
    match = re.match(r"[A-Za-z_][A-Za-z0-9_]*", text)
    return match.group(0) if match else text


def _node_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _node_parts(node: ast.AST) -> tuple[str, list[ast.AST]]:
    if isinstance(node, ast.Subscript):
        base = _node_name(node.value)
        inner = node.slice
        args = list(inner.elts) if isinstance(inner, ast.Tuple) else [inner]
        return base, args
    return _node_name(node), []


def _is_none_node(node: ast.AST) -> bool:
    return (isinstance(node, ast.Constant) and node.value is None) or (
        isinstance(node, ast.Name) and node.id == "None"
    )


def _union_schema(args: list[ast.AST]) -> dict[str, Any]:
    children = [_schema_from_node(arg) for arg in args if not _is_none_node(arg)]
    if not children:
        return {"type": "string"}
    if len(children) == 1:
        return children[0]
    types = {child.get("type") for child in children if child.get("type")}
    if types <= {"integer", "number"}:
        return {"type": "number"}
    if len(types) == 1:
        return children[0]
    return {"type": "string"}


def _schema_from_node(node: ast.AST) -> dict[str, Any]:
    base, args = _node_parts(node)
    name = base.lower()
    if name == "optional" and args:
        return _schema_from_node(args[0])
    if name == "union":
        return _union_schema(args)
    if name in {"list", "sequence", "set", "frozenset"}:
        schema: dict[str, Any] = {"type": "array"}
        if args:
            schema["items"] = _schema_from_node(args[0])
        if name in {"set", "frozenset"}:
            schema["uniqueItems"] = True
        return schema
    if name == "tuple":
        schema = {"type": "array"}
        if args:
            children = [_schema_from_node(arg) for arg in args]
            if all(child == children[0] for child in children):
                schema["items"] = children[0]
            schema["minItems"] = len(children)
            schema["maxItems"] = len(children)
        return schema
    if name in {"dict", "mapping"}:
        schema = {"type": "object"}
        if len(args) >= 2:
            schema["additionalProperties"] = _schema_from_node(args[1])
        return schema
    if name == "callable":
        return {"type": "string"}
    return {"type": TYPE_MAP.get(name, "string")}


def _annotation_schema(raw: Any) -> dict[str, Any]:
    """Convert a Python-like xLAM type annotation to a JSON Schema fragment."""
    if not isinstance(raw, str) or not raw.strip():
        return {"type": "string"}
    expression = _annotation_expression(raw)
    try:
        node = ast.parse(expression, mode="eval").body
    except SyntaxError:
        return {"type": TYPE_MAP.get(_annotation_base(expression).lower(), "string")}
    return _schema_from_node(node)


def _json_type(raw: Any) -> str:
    return _annotation_schema(raw).get("type", "string")


def _parameter_schema(
    spec: Any,
    *,
    legacy_types: bool = False,
    legacy_required: bool = False,
) -> dict[str, Any]:
    if not isinstance(spec, dict):
        return {"type": "string"}
    if legacy_types:
        js_type = _legacy_json_type(spec.get("type", "string"))
        prop: dict[str, Any] = {
            "type": js_type,
            "description": str(spec.get("description", "")),
        }
    else:
        type_schema = _annotation_schema(spec.get("type", "string"))
        js_type = type_schema.get("type", "string")
        prop = {
            "type": js_type,
            **{key: value for key, value in type_schema.items() if key != "type"},
            "description": str(spec.get("description", "")),
        }
    for key in ("default", "enum", "minimum", "maximum"):
        if key in spec:
            prop[key] = spec[key]
    if js_type == "array":
        items = spec.get("items")
        if isinstance(items, str):
            prop["items"] = (
                {"type": _legacy_json_type(items)}
                if legacy_types
                else _annotation_schema(items)
            )
        elif isinstance(items, dict):
            if "properties" in items:
                prop["items"] = _object_schema(
                    items,
                    legacy_types=legacy_types,
                    legacy_required=legacy_required,
                )
            else:
                prop["items"] = _parameter_schema(
                    items,
                    legacy_types=legacy_types,
                    legacy_required=legacy_required,
                )
        elif items is not None:
            prop["items"] = {}
    elif js_type == "object" and isinstance(spec.get("properties"), dict):
        prop.update(
            _object_schema(
                spec,
                legacy_types=legacy_types,
                legacy_required=legacy_required,
            )
        )
    return prop


def _object_schema(
    spec: dict[str, Any],
    *,
    legacy_types: bool = False,
    legacy_required: bool = False,
) -> dict[str, Any]:
    raw_properties = spec.get("properties")
    if not isinstance(raw_properties, dict):
        raw_properties = {}
    properties = {
        str(name): _parameter_schema(
            param_spec,
            legacy_types=legacy_types,
            legacy_required=legacy_required,
        )
        for name, param_spec in raw_properties.items()
    }
    required: list[str] = []
    for name, param_spec in raw_properties.items():
        if not isinstance(param_spec, dict):
            continue
        required_flag = (
            _legacy_is_required(param_spec)
            if legacy_required
            else _is_required(param_spec)
        )
        if required_flag:
            required.append(str(name))
    explicit_required = spec.get("required")
    if isinstance(explicit_required, list):
        for name in explicit_required:
            if str(name) not in required:
                required.append(str(name))
    return {"type": "object", "properties": properties, "required": required}


def convert_tool(
    tool: Any,
    *,
    schema_variant: str = "fixed",
) -> dict[str, Any] | None:
    if schema_variant not in SCHEMA_VARIANTS:
        raise ValueError(f"unknown schema_variant: {schema_variant}")
    if not isinstance(tool, dict):
        return None
    name = tool.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    legacy_types = schema_variant in {"legacy", "required"}
    legacy_required = schema_variant in {"legacy", "types"}
    parameters = parse_jsonish(tool.get("parameters", {}))
    if not isinstance(parameters, dict):
        parameters = {}
    if "properties" in parameters:
        schema = _object_schema(
            parameters,
            legacy_types=legacy_types,
            legacy_required=legacy_required,
        )
    else:
        schema = _object_schema(
            {"properties": parameters},
            legacy_types=legacy_types,
            legacy_required=legacy_required,
        )
    return {
        "type": "function",
        "function": {
            "name": name.strip(),
            "description": str(tool.get("description", "")),
            "parameters": schema,
        },
    }


def convert_tools(
    raw_tools: Any,
    *,
    schema_variant: str = "fixed",
) -> list[dict[str, Any]]:
    if schema_variant not in SCHEMA_VARIANTS:
        raise ValueError(f"unknown schema_variant: {schema_variant}")
    tools = parse_jsonish(raw_tools)
    if not isinstance(tools, list):
        return []
    converted: list[dict[str, Any]] = []
    for tool in tools:
        converted_tool = convert_tool(tool, schema_variant=schema_variant)
        if converted_tool is not None:
            converted.append(converted_tool)
    return converted


def tools_by_name(tools: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        tool["function"]["name"]: tool["function"]
        for tool in tools
        if isinstance(tool, dict) and "function" in tool
    }


# ---------------------------------------------------------------------------
# Qwen3.5 XML tool-call parser and validator
# ---------------------------------------------------------------------------

_TOOL_BLOCK_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
_PARAMETER_RE = re.compile(
    r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)


def parse_generated_tool_calls(text: str) -> tuple[list[dict[str, Any]], bool]:
    """Parse Qwen3.5 ``<tool_call>`` blocks.

    Returns ``(calls, all_blocks_well_formed)``.  Argument values are kept as
    raw strings here; :func:`validate_and_coerce_call` applies the tool schema.
    """
    if not isinstance(text, str) or "<tool_call>" not in text:
        return [], False
    blocks = _TOOL_BLOCK_RE.findall(text)
    opens = text.count("<tool_call>")
    all_well_formed = bool(blocks) and len(blocks) == opens
    calls: list[dict[str, Any]] = []
    for name, body in blocks:
        raw_arguments: dict[str, str] = {}
        for param_name, raw_value in _PARAMETER_RE.findall(body):
            raw_arguments[param_name] = raw_value
        calls.append({"name": name, "raw_arguments": raw_arguments})
    return calls, all_well_formed


def _coerce_scalar(raw: str, expected_type: str) -> tuple[bool, Any]:
    value = raw.strip()
    if expected_type == "string":
        return True, value
    if expected_type == "integer":
        # xLAM's tool cards sometimes declare a numeric field as ``int`` while
        # gold arguments are floats (e.g. timezone.lat/lng).  Accept both integer
        # and non-integer JSON numbers rather than turning a semantically valid
        # argument into a false negative.
        try:
            number = float(value)
        except ValueError:
            return False, None
        return True, int(number) if number.is_integer() else number
    if expected_type == "number":
        try:
            return True, float(value)
        except ValueError:
            return False, None
    if expected_type == "boolean":
        lowered = value.lower()
        if lowered in {"true", "1"}:
            return True, True
        if lowered in {"false", "0"}:
            return True, False
        return False, None
    if expected_type in {"array", "object"}:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return False, None
        if expected_type == "array" and not isinstance(parsed, list):
            return False, None
        if expected_type == "object" and not isinstance(parsed, dict):
            return False, None
        return True, parsed
    # Unknown schema type: prefer JSON, but fall back to a string.
    try:
        return True, json.loads(value)
    except json.JSONDecodeError:
        return True, value


def validate_and_coerce_call(
    call: dict[str, Any],
    tool_functions: dict[str, dict[str, Any]],
) -> tuple[bool, dict[str, Any], str | None]:
    """Return ``(legal, call_with_typed_arguments, reason)``."""
    name = call.get("name")
    if not isinstance(name, str) or name not in tool_functions:
        return False, {"name": name, "arguments": {}}, "unknown_tool"
    function = tool_functions[name]
    schema = function.get("parameters", {})
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    raw_arguments = call.get("raw_arguments", {})
    for param_name in raw_arguments:
        if param_name not in properties:
            return False, {"name": name, "arguments": {}}, "unknown_parameter"
    for param_name in required:
        if param_name not in raw_arguments:
            return False, {"name": name, "arguments": {}}, "missing_required"
    arguments: dict[str, Any] = {}
    for param_name, raw_value in raw_arguments.items():
        expected_type = properties.get(param_name, {}).get("type", "string")
        ok, value = _coerce_scalar(raw_value, expected_type)
        if not ok:
            return False, {"name": name, "arguments": {}}, f"type:{param_name}"
        arguments[param_name] = value
    return True, {"name": name, "arguments": arguments}, None


def normalize_comparable(value: Any) -> Any:
    """Normalize values for exact argument comparison.

    Booleans stay booleans, numbers stay numbers, and dict/list recursion keeps
    the comparison structural.  Strings are left untouched.
    """
    if isinstance(value, dict):
        return {str(k): normalize_comparable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize_comparable(v) for v in value]
    return value


def call_key(call: dict[str, Any]) -> str:
    return json.dumps(
        {"name": call.get("name"), "arguments": normalize_comparable(call.get("arguments", {}))},
        ensure_ascii=False,
        sort_keys=True,
    )
