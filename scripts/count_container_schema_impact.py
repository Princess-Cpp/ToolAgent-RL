"""Count xLAM container annotations that now receive item schemas."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from toolagent.schema import _annotation_schema

rows = json.loads((ROOT / "data/raw/official/xlam_function_calling_60k.json").read_text(encoding="utf-8"))
total = arrays = arrays_with_items = dicts = dicts_with_additional = 0
samples = []
for row in rows:
    for tool in json.loads(row["tools"]):
        for name, spec in (tool.get("parameters") or {}).items():
            if not isinstance(spec, dict):
                continue
            total += 1
            schema = _annotation_schema(spec.get("type", ""))
            raw = spec.get("type", "")
            if schema.get("type") == "array":
                arrays += 1
                if "items" in schema:
                    arrays_with_items += 1
                    if len(samples) < 10:
                        samples.append((row.get("id"), tool.get("name"), name, raw, schema))
            if schema.get("type") == "object":
                dicts += 1
                if "additionalProperties" in schema:
                    dicts_with_additional += 1
print("total", total)
print("arrays", arrays, "with_items", arrays_with_items)
print("objects", dicts, "with_additionalProperties", dicts_with_additional)
for item in samples:
    print(item)
