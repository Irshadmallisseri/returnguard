"""Run against a live local FastAPI process."""

import argparse
import os

import httpx

PORT = int(os.getenv("RETURNGUARD_API_PORT", "8000"))

parser = argparse.ArgumentParser()
parser.add_argument("--cutoff", action="store_true", help="Also check days 30 and 31")
examples = [
    ("RG1001", "I bought a backpack 5 days ago and want to return it."),
    ("RG1002", "I want to return my opened headphones."),
    ("RG1003", "Refund my order now."),
]
if parser.parse_args().cutoff:
    examples.extend(
        [
            ("RG1004", "Can I return this bottle?"),
            ("RG1005", "I would like to return the scarf."),
        ]
    )
for key, msg in examples:
    print(f"\n{key}   {msg}", flush=True)
    r = httpx.post(
        f"http://127.0.0.1:{PORT}/assess",
        json={"message": msg, "order_id": key},
        timeout=120,
        trust_env=False,
    )
    a = r.raise_for_status().json()
    print(a["decision"].upper(), *a["reason_codes"], " • ", a["customer_reply"])
    print(a["order_evidence"])
    for cite in a["policy_citations"]:
        print(cite["source_id"], cite["quote"])
    t = a["trace"]
    print(
        "Backend",
        t["backend"],
        "Qwen3",
        t["model"],
        "\nMCP",
        [c["name"] for c in t["tools"]],
        t["elapsed_ms"],
        "ms",
        a["trace_id"],
    )
