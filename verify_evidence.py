"""Check the recorded run without loading either model or starting a server."""

import json
from collections import Counter
from pathlib import Path

from evaluate import cases, check, summarize

root = Path("evidence")
rows = [json.loads(s) for s in (root / "runs.jsonl").read_text().splitlines()]
summary = json.loads((root / "summary.json").read_text())
for case, row in zip(cases, rows, strict=True):
    assert row["case"] == case["case"]
    response = row["response"]
    assert response["decision"] == case["decision"]
    assert response["needs_human_review"] == (case["decision"] == "manual_review")
    assert all(check(case, response).values())
    for arm in ["baseline", "graph"]:
        assert row[arm]["correct"] == (row[arm]["decision"] == case["decision"])
for group, values in [
    ("all", rows),
    ("without_faults", [r for r in rows if not r["fault"]]),
]:
    for arm in ["baseline", "graph"]:
        assert summarize(values, arm) == summary[group][arm]
print("Verified recorded results", Counter(r["expected"] for r in rows))
