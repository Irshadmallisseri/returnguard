"""Real services, isolated Qdrant storage. Enable with RETURNGUARD_LIVE=1."""

import os
import subprocess
import sys

import httpx
import pytest

from ops.services import free_port, qdrant_service, running
from returnguard import ROOT, qdrant, search
from returnguard.model import embed

pytestmark = pytest.mark.skipif(
    os.getenv("RETURNGUARD_LIVE") != "1",
    reason="opt in to local Qdrant with RETURNGUARD_LIVE=1",
)


@pytest.fixture
def port(monkeypatch):
    port = free_port()
    monkeypatch.setenv("RETURNGUARD_RETRIEVER", "qdrant")
    monkeypatch.setenv("RETURNGUARD_QDRANT_PORT", str(port))
    return port


def test_version_boundary_and_repeat_seed(tmp_path, port):
    with qdrant_service(tmp_path, port), search.backend() as index:
        for _ in range(2):
            subprocess.run(
                [sys.executable, "-m", "returnguard.seed"], cwd=ROOT, check=True
            )
        result = index.get("").raise_for_status().json()["result"]
        assert result["points_count"] == 9
        rows = search.reviewed_rows()
        vector = embed("Standard 45 day return window")
        # An unrelated release has an exact vector match and a different ID.
        # The database must exclude it before candidates reach the application.
        stale = {
            "id": 10,
            "vector": vector.tolist(),
            "payload": qdrant.payload(rows[6], "older-release"),
        }
        index.put("points?wait=true", json={"points": [stale]}).raise_for_status()
        for day, version, count in [
            ("2025-12-31", "STD@2025-01-01", 1),
            ("2026-01-01", "STD@2026-01-01", 8),
        ]:
            docs = search.active(rows, day)
            scores = qdrant.query(index, vector, rows, search.RELEASE, day, docs)
            assert docs["STD"]["source_id"] == version
            assert len(scores) == count and "STD" in scores


def test_live_recovery_and_stale_evidence(tmp_path, port):
    api_port = free_port()
    env = dict(os.environ, RETURNGUARD_API_PORT=str(api_port))
    url = f"http://127.0.0.1:{api_port}"
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "returnguard.api:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(api_port),
        "--app-dir",
        str(ROOT),
    ]

    def assess():
        request = {"order_id": "RG1001", "message": "I want to return my backpack."}
        response = http.post("/assess", json=request).raise_for_status().json()
        assert response["trace"]["backend"] == "qdrant"
        return response

    def review():
        answer = assess()
        assert answer["needs_human_review"] and answer["decision"] == "manual_review"
        assert answer["reason_codes"] == ["POLICY"]
        assert not answer["policy_citations"] and not answer["trace"]["retrieval"]

    with (
        running(command, tmp_path, env, url + "/metrics"),
        httpx.Client(base_url=url, trust_env=False, timeout=120) as http,
    ):
        with qdrant_service(tmp_path, port):
            review()  # Collection does not exist yet.
            search.build()
            demo = subprocess.run(
                [sys.executable, "demo.py", "--cutoff"],
                cwd=ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            assert [
                line.split("  •  ")[0]
                for line in demo.stdout.splitlines()
                if " • " in line
            ] == [
                "ELIGIBLE INSIDE",
                "INELIGIBLE OPEN",
                "MANUAL_REVIEW PAYMENT",
                "ELIGIBLE INSIDE",
                "INELIGIBLE LATE",
            ]
            assert assess()["decision"] == "eligible"
        review()  # Real service outage, while a working NPZ index exists.
        with qdrant_service(tmp_path, port), search.backend() as index:
            recovered = assess()
            assert recovered["decision"] == "eligible"
            assert recovered["policy_citations"][0]["source_id"] == "STD@2026-01-01"
            for change in [{"source_id": "STD@2025-01-01"}, {"release": "old"}]:
                index.post(
                    "points/payload?wait=true", json={"points": [7], "payload": change}
                ).raise_for_status()
                review()
            search.build()
            assert assess()["decision"] == "eligible"
        metrics = http.get("/metrics").raise_for_status().text
        assert (
            'returnguard_retrieval_failures_total{backend="qdrant",kind="unavailable"} 2.0'
            in metrics
        )
        assert (
            'returnguard_retrieval_failures_total{backend="qdrant",kind="invalid"} 2.0'
            in metrics
        )
        assert "RG1001" not in metrics
