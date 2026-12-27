"""Inspect the raw xLAM function-calling dataset format."""
import json
import sys
from pathlib import Path


def maybe_json(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


path = Path(sys.argv[1])
with path.open(encoding="utf-8") as f:
    data = json.load(f)

print("root type:", type(data).__name__, "len:", len(data))
item = data[0]
print("item keys:", list(item))
for key, value in item.items():
    parsed = maybe_json(value)
    print(f"\n--- {key} ({type(value).__name__} -> {type(parsed).__name__}) ---")
    print(str(parsed)[:1500])

tools = maybe_json(item["tools"])
answers = maybe_json(item["answers"])
print("\nparsed tools len:", len(tools), "answers len:", len(answers))
if tools:
    print("tool[0] keys:", list(tools[0]))
    print("tool[0] parameters:", json.dumps(tools[0].get("parameters"), ensure_ascii=False)[:800])
if answers:
    print("answer[0]:", json.dumps(answers[0], ensure_ascii=False)[:800])
