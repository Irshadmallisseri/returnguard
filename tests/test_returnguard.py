import asyncio
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

import evaluate as bench
from returnguard import api, server
from returnguard.model import embed, predict
from returnguard.rules import decide, screen
from returnguard.search import active, corpus


@pytest.mark.parametrize(
    "case", [c for c in bench.cases if not c["fault"]], ids=lambda c: c["case"]
)
def test_rules(case):
    key = screen(case["message"], case["key"] or None)
    if not int(case["tools"]):
        assert key is None
        return
    assert key == (case["key"] or "RG1019")
    data = (
        server.get_order(key)
        | server.get_delivery(key)
        | server.get_payment_status(key)
    )
    assert decide(data, case["message"]) == (
        case["decision"],
        case["reason"],
        case["cites"].split(),
    )


def test_readonly():
    with closing(server.connect()) as db:
        assert db.execute("SELECT count(*) FROM orders").fetchone()[0] == 20
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("UPDATE orders SET item='invalid' WHERE 0")
    with pytest.raises(ValueError):
        server.get_order("RG1001' OR 1=1")


def test_expiry_conflict():
    assert corpus()["STD"]["source_id"] == "STD@2026-01-01"
    with pytest.raises(ValueError, match="Conflicting"):
        active(
            [["X", "2026-01-01", None, "first"], ["X", "2026-02-01", None, "second"]]
        )


def test_forged_eligibility():
    s = dict(
        facts={
            "item": "camera",
            "quantity": 1,
            "category": "electronics",
            "opened": 1,
            "payment": "paid",
            "delivered": "2026-03-30",
        },
        req=api.Request(message="Return my camera", order_id="RG1007"),
        proposal=("eligible", "INSIDE", ["TECH", "CLOCK"]),
        hits={"TECH": 1},
    )
    assert api.validate(s)["decision"] == "manual_review"
    s["proposal"] = ("ineligible", "OPEN", ["OPEN"])
    assert api.validate(s)["decision"] == "manual_review"


def test_transport():
    async def check():
        async with api.lifespan(api.app):
            session = api.app.state.session
            tools = (await session.list_tools()).tools
            assert {t.name for t in tools} == set(bench.names)
            assert all(t.annotations.readOnlyHint for t in tools)
            for name, field, value in zip(
                bench.names,
                ["item", "delivered", "payment"],
                ["backpack", "2026-03-26", "paid"],
            ):
                result = await api.lookup(session, name, {"order_id": "RG1001"})
                assert result[field] == value
            assert (await session.call_tool("get_order", {"order_id": "bad"})).isError

    asyncio.run(check())


def test_model_api():
    assert embed("return").shape == (384,)
    assert predict("Where is my order?")["label"] == "B"
    with TestClient(api.app) as client:
        for bad in [
            dict(message="return", order_id="wrong"),
            dict(message=""),
            dict(message="Refund", decision="eligible"),
        ]:
            assert client.post("/assess", json=bad).status_code == 422
        for c in bench.cases[:3]:
            a = (
                client.post(
                    "/assess", json={"message": c["message"], "order_id": c["key"]}
                )
                .raise_for_status()
                .json()
            )
            assert a["decision"] == c["decision"]
            assert all(bench.check(c, a).values())
            assert a["trace"]["model"]["label"] == "A"
            assert a["needs_human_review"] == (c["decision"] == "manual_review")
