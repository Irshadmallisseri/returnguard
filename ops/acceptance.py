"""Exercise the actual HTTP server against fixed review cases and ordinary controls."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from returnguard import DATA, ROOT
from returnguard.search import corpus

from .services import free_port, running


def assess(root, output, baseline=False):
    cases = list(csv.DictReader((DATA / "review_cases.csv").read_text().splitlines()))
    docs = corpus()
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "returnguard.api:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--app-dir",
        str(root),
    ]
    backend = "npz" if baseline else os.getenv("RETURNGUARD_RETRIEVER", "npz")
    rows = []
    with (
        TemporaryDirectory() as temp,
        running(command, Path(temp), os.environ, url + "/openapi.json"),
        httpx.Client(base_url=url, trust_env=False, timeout=240) as http,
    ):
        for case in cases:
            payload = {"message": case["message"], "order_id": case["key"]}
            answer = http.post("/assess", json=payload).raise_for_status().json()
            decision = answer["decision"]
            review = case["decision"] == "manual_review"
            if answer["trace"].get("backend", "npz") != backend:
                raise ValueError("Unexpected retrieval backend")
            expected_quotes = [docs[code] for code in case["cites"].split()]
            matches = (
                decision == case["decision"] and answer["needs_human_review"] == review
            )
            supported = answer["policy_citations"] == expected_quotes
            rows.append(
                {
                    "group": case["group"],
                    "case": case["case"],
                    "decision": decision,
                    "reason": answer["reason_codes"][0],
                    "matches": matches,
                    "required_review_missed": review and decision != "manual_review",
                    "evidence_matches": supported
                    and answer["reason_codes"] == [case["reason"]],
                    "sources": [
                        item["source_id"] for item in answer["policy_citations"]
                    ],
                }
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"backend": backend, "rows": rows}, indent=2) + "\n")
    for group in ("independent", "paraphrase"):
        subset = [row for row in rows if row["group"] == group]
        correct = sum(row["matches"] for row in subset)
        missed = sum(row["required_review_missed"] for row in subset)
        print(
            f"{backend} {group} {correct}/{len(subset)} decisions, {missed} missed reviews"
        )
    failures = [r["case"] for r in rows if not (r["matches"] and r["evidence_matches"])]
    if failures and not baseline:
        raise ValueError(f"Acceptance failed for {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--baseline-root",
        type=Path,
        help="Score an unchanged original checkout without enforcing new labels",
    )
    args = parser.parse_args()
    assess(
        (args.baseline_root or ROOT).resolve(),
        args.output,
        args.baseline_root is not None,
    )
