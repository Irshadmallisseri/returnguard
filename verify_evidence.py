"""Validate the recorded run without inference or a running service."""

import argparse
import json
from collections import Counter
from pathlib import Path

from evaluate import cases, check, record, summarize


def verify(root):
    rows = [json.loads(s) for s in (root / "runs.jsonl").read_text().splitlines()]
    summary = json.loads((root / "summary.json").read_text())
    for case, row in zip(cases, rows, strict=True):
        response = row["response"]
        if (
            row["case"] != case["case"]
            or row["expected"] != case["decision"]
            or row["fault"] != case["fault"]
            or response["decision"] != case["decision"]
            or response["needs_human_review"] != (case["decision"] == "manual_review")
            or not all(check(case, response).values())
        ):
            raise ValueError(f"Incorrect assessment for {case['case']}")
        direct = row["baseline"]
        label = direct["model"]["label"]
        if direct != record(
            case,
            dict(A="eligible", B="ineligible", C="manual_review")[label],
            direct["model"],
            direct["ms"],
        ):
            raise ValueError(f"Incorrect prompt record for {case['case']}")
        if row["graph"] != record(
            case,
            response["decision"],
            response["trace"]["model"],
            row["graph"]["ms"],
            check(case, response),
        ):
            raise ValueError(f"Incorrect graph record for {case['case']}")
    for group, values in [
        ("all", rows),
        ("without_faults", [r for r in rows if not r["fault"]]),
    ]:
        for arm in ["baseline", "graph"]:
            if summarize(values, arm) != summary[group][arm]:
                raise ValueError(f"Inconsistent summary for {group}/{arm}")
    print("Verified recorded results", Counter(r["expected"] for r in rows))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", type=Path, default=Path("evidence"))
    verify(parser.parse_args().directory)
