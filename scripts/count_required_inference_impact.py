"""Count xLAM parameters that become required after optionality inference."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from toolagent.schema import _is_required

rows = json.loads((ROOT / "data/raw/official/xlam_function_calling_60k.json").read_text(encoding="utf-8"))
total = required = 0
param_types = Counter()
required_types = Counter()
for row in rows:
    for tool in json.loads(row["tools"]):
        for name, spec in (tool.get("parameters") or {}).items():
            if not isinstance(spec, dict):
                continue
            total += 1
            kind = str(spec.get("type", ""))
            param_types[kind] += 1
            if _is_required(spec):
                required += 1
                required_types[kind] += 1
print("total_parameters", total)
print("new_required", required, f"({required / total:.2%})")
print("top_required_raw_types")
for key, count in required_types.most_common(20):
    print(count, repr(key))
