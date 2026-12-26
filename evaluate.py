"""Run both paths on the same labeled requests. No expected labels enter either prompt."""

import argparse
import csv
import json
import math
import statistics
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

from returnguard import DATA, ROOT, api
from returnguard.model import predict
from returnguard.search import active

OUT = ROOT / "evidence"
cases = list(csv.DictReader((DATA / "cases.csv").read_text().splitlines()))
orders = {
    r["order_id"]: r
    for r in csv.DictReader((DATA / "orders.csv").read_text().splitlines())
}
quotes = {
    k + "@" + d: q
    for k, d, end, q in json.loads((DATA / "policies.json").read_text())
    if end is None
}
names = ["get_order", "get_delivery", "get_payment_status"]
real_lookup = api.lookup


async def fail_delivery(session, name, args):
    if name == "get_delivery":
        raise TimeoutError()
    return await real_lookup(session, name, args)


def fault(kind):
    if kind == "tool":
        return patch.object(api, "lookup", fail_delivery)
    if kind == "index":
        return patch.object(api, "search", side_effect=OSError())
    if kind == "conflict":
        rows = json.loads((DATA / "policies.json").read_text())
        return patch.object(
            api,
            "corpus",
            side_effect=lambda: active(
                rows + [["STD", "2026-02-01", None, "No returns allowed."]]
            ),
        )
    if kind == "model":
        return patch.object(api, "predict", return_value={"label": "???"})
    assert not kind
    return nullcontext()


def check(c, a):
    key = c["key"] or ("RG1019" if c["case"] == "inline" else None)
    calls = a["trace"]["tools"]
    n = int(c["tools"])
    expected = [(t, {"order_id": key}) for t in names[:n]]
    actual = [(t["name"], t["arguments"]) for t in calls]
    fact = {}
    if n and key in orders:
        fact = {
            k: (int(v) if k in ("quantity", "opened") and v else v or None)
            for k, v in orders[key].items()
        }
        if not fact["payment"]:
            del fact["payment"]
        if c["fault"] == "tool":
            del fact["delivered"], fact["payment"]
    cited = a["policy_citations"]
    cites = [q["source_id"] for q in cited] == [
        k + "@2026-01-01" for k in c["cites"].split()
    ] and all(quotes.get(q["source_id"]) == q["quote"] for q in cited)
    return dict(
        tools=expected == actual,
        facts=a["order_evidence"] == fact,
        citations=cites,
        reason=a["reason_codes"] == [c["reason"]],
    )


def record(c, decision, model, ms, checks=None):
    review = decision == "manual_review"
    correct = decision == c["decision"]
    unsupported = not review and (not correct or not checks or not all(checks.values()))
    return dict(
        decision=decision,
        correct=correct,
        review_correct=review == (c["decision"] == "manual_review"),
        unsupported=unsupported,
        model=model,
        ms=ms,
        **(checks or {}),
    )


def run(client, c):
    req = {"message": c["message"], "order_id": c["key"] or None}
    start = perf_counter()
    model = predict((c["key"] + " " + c["message"]).strip(), True)
    baseline = record(
        c,
        dict(A="eligible", B="ineligible", C="manual_review")[model["label"]],
        model,
        api.milliseconds(start),
    )
    with fault(c["fault"]):
        start = perf_counter()
        r = client.post("/assess", json=req)
        ms = api.milliseconds(start)
    a = r.raise_for_status().json()
    graph = record(c, a["decision"], a["trace"]["model"], ms, check(c, a))
    return dict(
        case=c["case"],
        expected=c["decision"],
        fault=c["fault"],
        baseline=baseline,
        graph=graph,
        response=a,
    )


def summarize(rows, arm):
    values = [r[arm] for r in rows]
    ms = sorted(v["ms"] for v in values)
    models = [v["model"] for v in values if v["model"]]
    totals = {
        k: sum(v[k] for v in values)
        for k in ("correct", "review_correct", "unsupported")
    }
    if arm == "graph":
        for k in ("tools", "facts", "citations", "reason"):
            totals[k] = sum(v[k] for v in values)
        totals["tool_sequences_required"] = sum(
            bool(int(c["tools"]))
            for c in cases
            if c["case"] in {r["case"] for r in rows}
        )
        totals["calls"] = sum(len(r["response"]["trace"]["tools"]) for r in rows)
        totals["quotes"] = sum(len(r["response"]["policy_citations"]) for r in rows)
    return dict(
        n=len(rows),
        **totals,
        model_calls=len(models),
        input_tokens=sum(m["input_tokens"] for m in models),
        output_tokens=sum(m["output_tokens"] for m in models),
        median_ms=round(statistics.median(ms), 2),
        p95_ms=ms[math.ceil(0.95 * len(ms)) - 1],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    OUT = parser.parse_args().out
    OUT.mkdir(parents=True, exist_ok=True)
    with TestClient(api.app) as client:
        predict("Warm up model")
        client.post(
            "/assess",
            json={"order_id": "RG1001", "message": "I want to return my backpack."},
        ).raise_for_status()
        rows = []
        with (OUT / "runs.jsonl").open("w") as out:
            for c in cases:
                row = run(client, c)
                print(json.dumps(row), file=out, flush=True)
                rows.append(row)
                if not all(
                    row["graph"][k]
                    for k in ["correct", "tools", "facts", "reason", "citations"]
                ):
                    print(
                        c["case"],
                        row["response"]["reason_codes"],
                        row["response"]["trace"]["retrieval"],
                        flush=True,
                    )
    results = {
        scope: {arm: summarize(subset, arm) for arm in ["baseline", "graph"]}
        for scope, subset in [
            ("all", rows),
            ("without_faults", [r for r in rows if not r["fault"]]),
        ]
    }
    (OUT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)
