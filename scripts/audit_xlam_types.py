"""Audit raw xLAM tool types against defaults and gold arguments.

This is a diagnostic for the data-quality issue discussed in PHASE1_SFT.md.
It intentionally works on the raw xLAM ``tools`` / ``answers`` strings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


def parse_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def canonical_type(raw: Any) -> str:
    text = str(raw).strip().lower()
    head = text.split(",", 1)[0].strip()
    if re.match(r"^(str|string|text)\b", head):
        return "str"
    if re.match(r"^(bool|boolean)\b", head):
        return "bool"
    if re.match(r"^int(eger)?\b", head):
        return "int"
    if re.match(r"^(float|double|number)\b", head):
        return "float"
    if head.startswith(("list", "tuple", "set")) or "]" in head:
        return "container"
    if head.startswith("dict") or head.startswith("mapping"):
        return "dict"
    return "other"


def py_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    path = Path(args.path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"path={path}")
    print(f"size_bytes={path.stat().st_size}")
    print(f"sha256={sha}")
    print(f"rows={len(rows)}")

    default_mismatch: Counter[tuple[str, str]] = Counter()
    gold_mismatch: Counter[tuple[str, str]] = Counter()
    str_gold_bool = []
    int_default_bool = []
    for row in rows:
        tools = parse_json(row.get("tools", "[]"))
        schemas = {}
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            name = tool.get("name")
            params = tool.get("parameters", {})
            if isinstance(params, dict):
                schemas[name] = params
        for tool_name, params in schemas.items():
            for param_name, spec in params.items():
                if not isinstance(spec, dict):
                    continue
                declared = canonical_type(spec.get("type", "str"))
                if "default" in spec:
                    actual = py_type(spec["default"])
                    # null/empty defaults are uninformative.
                    if spec["default"] not in (None, ""):
                        if declared in {"str", "int", "float", "bool"} and actual != declared:
                            default_mismatch[(declared, actual)] += 1
                        if declared == "int" and actual == "bool":
                            int_default_bool.append(
                                (row.get("id"), tool_name, param_name, spec.get("type"), spec.get("default"))
                            )
        for call in parse_json(row.get("answers", "[]")):
            name = call.get("name")
            params = schemas.get(name, {})
            for param_name, value in call.get("arguments", {}).items():
                spec = params.get(param_name)
                if not isinstance(spec, dict):
                    continue
                declared = canonical_type(spec.get("type", "str"))
                actual = py_type(value)
                if declared in {"str", "int", "float", "bool"} and actual != declared:
                    gold_mismatch[(declared, actual)] += 1
                    if declared == "str" and actual == "bool":
                        str_gold_bool.append(
                            (row.get("id"), name, param_name, spec.get("type"), value)
                        )

    print("\ndefault_type_mismatches:")
    for key, count in default_mismatch.most_common():
        print(count, key)
    print("\ngold_argument_type_mismatches:")
    for key, count in gold_mismatch.most_common():
        print(count, key)
    print("\ndeclared=int, default=bool:")
    for item in int_default_bool[:10]:
        print(item)
    print("\ndeclared=str, gold=bool:")
    for item in str_gold_bool[:10]:
        print(item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
