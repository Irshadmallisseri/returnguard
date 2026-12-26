import json
from copy import deepcopy

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from returnguard import api, qdrant, search


def test_backend_typo_is_an_error(monkeypatch):
    monkeypatch.setenv("RETURNGUARD_RETRIEVER", "qdrnat")
    with pytest.raises(ValueError, match="RETURNGUARD_RETRIEVER"), search.backend():
        pass


def test_unreviewed_policy(tmp_path, monkeypatch):
    changed = tmp_path / "policies.json"
    changed.write_bytes(search.CORPUS.read_bytes() + b" ")
    monkeypatch.setattr(search, "CORPUS", changed)
    with pytest.raises(ValueError, match="Unreviewed"):
        search.corpus()


@pytest.mark.parametrize(
    "fault",
    ["missing", "duplicate", "unknown", "forged", "rank", "metadata", "timeout"],
)
def test_invalid_response(fault):
    rows = search.reviewed_rows()
    docs = search.active(rows)
    points = [
        {"id": i, "score": 0.5, "payload": qdrant.payload(row, search.RELEASE)}
        for i, row in enumerate(rows, 1)
        if row[1] == "2026-01-01"
    ]
    if fault == "missing":
        points.pop()
    if fault == "duplicate":
        points.append(deepcopy(points[0]))
    if fault == "unknown":
        points[0]["id"] = 0
    if fault == "forged":
        points[0]["payload"]["source_id"] = "STD@2025-01-01"
    if fault == "rank":
        points[0]["score"] = 5.0
    if fault == "metadata":
        points[0]["payload"]["end"] = 0

    def handler(request):
        if fault == "timeout":
            raise httpx.ReadTimeout("synthetic timeout")
        return httpx.Response(200, json={"result": {"points": points}})

    with httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        with pytest.raises(httpx.ReadTimeout if fault == "timeout" else ValueError):
            qdrant.query(client, np.zeros(384), rows, search.RELEASE, search.DAY, docs)


def samples(response):
    assert response.status_code == 200
    return [
        s
        for family in text_string_to_metric_families(response.text)
        for s in family.samples
    ]


def test_metrics_do_not_include_inputs(monkeypatch):
    monkeypatch.setenv("RETURNGUARD_RETRIEVER", "npz")
    with TestClient(api.app) as client:
        assert client.post("/assess", json={}).status_code == 422
        reply = client.post(
            "/assess", json={"message": "unique marker", "order_id": "RG1001"}
        ).json()
        metrics = client.get("/metrics")
        assert all(
            x not in metrics.text
            for x in ["RG1001", reply["trace_id"], "unique marker"]
        )
        series = samples(metrics)
        assert any(
            s.name == "returnguard_assess_seconds_count"
            and s.labels["status"] == "422"
            and s.value >= 1
            for s in series
        )
        assert any(
            s.name == "returnguard_decisions_total"
            and s.labels
            == {"backend": "npz", "decision": "manual_review", "reason": "REQUEST"}
            and s.value >= 1
            for s in series
        )


def test_refuse_non_numeric_port(monkeypatch):
    monkeypatch.setenv("RETURNGUARD_RETRIEVER", "qdrant")
    monkeypatch.setenv("RETURNGUARD_QDRANT_PORT", "example.org")
    with pytest.raises(ValueError), search.backend():
        pass


def test_payload_contains_no_order_data():
    row = search.reviewed_rows()[0]
    data = qdrant.payload(row, search.RELEASE)
    assert set(data) == {"release", "source_id", "start", "end"}
    assert row[3] not in json.dumps(data)


def test_false_evidence_fails_gate(tmp_path):
    from returnguard import ROOT
    from verify_evidence import verify

    evidence = ROOT / "evidence"
    rows = (evidence / "runs.jsonl").read_text().splitlines()
    case = json.loads(rows[0])
    case["response"]["policy_citations"][0]["quote"] = "All returns are allowed."
    rows[0] = json.dumps(case)
    (tmp_path / "runs.jsonl").write_text("\n".join(rows))
    (tmp_path / "summary.json").write_bytes((evidence / "summary.json").read_bytes())
    with pytest.raises(ValueError, match="Incorrect assessment"):
        verify(tmp_path)


def test_online_timeout_is_not_seed_timeout(monkeypatch):
    monkeypatch.setenv("RETURNGUARD_RETRIEVER", "qdrant")
    with search.backend() as live, search.backend(bootstrap=True) as bootstrap:
        assert live.timeout.read == 2
        assert bootstrap.timeout.read == 30


@pytest.mark.parametrize("loss", ["creation", "upsert", "persistent"])
def test_bounded_seed_retry(monkeypatch, loss):
    schema = {"size": 384, "distance": "Cosine"}
    state = {"created": False, "attempts": 0, "writes": []}
    monkeypatch.setattr(qdrant, "embed", lambda quote: np.ones(384))

    def request(req):
        if req.method == "GET":
            if not state["created"]:
                return httpx.Response(404)
            return httpx.Response(
                200, json={"result": {"config": {"params": {"vectors": schema}}}}
            )
        if req.url.path.endswith("/points"):
            state["writes"].append(json.loads(req.content))
            if loss == "persistent" or loss == "upsert" and len(state["writes"]) == 1:
                raise httpx.ReadTimeout("lost write acknowledgement")
            return httpx.Response(200, json={"result": {"status": "completed"}})
        state["created"] = True
        state["attempts"] += 1
        if loss == "creation":
            raise httpx.ReadTimeout("lost creation acknowledgement")
        return httpx.Response(200)

    with httpx.Client(
        transport=httpx.MockTransport(request), base_url="http://test/collection/"
    ) as client:
        if loss == "persistent":
            with pytest.raises(httpx.ReadTimeout):
                qdrant.seed(client, search.reviewed_rows(), search.RELEASE)
        else:
            qdrant.seed(client, search.reviewed_rows(), search.RELEASE)
    assert state["attempts"] == 1
    assert len(state["writes"]) == (1 if loss == "creation" else 2)
    assert state["writes"][0] == state["writes"][-1]
