import csv

import pytest

from returnguard import DATA, claims, server
from returnguard.rules import decide, screen
from returnguard.search import DAY

cases = list(csv.DictReader((DATA / "review_cases.csv").read_text().splitlines()))


@pytest.mark.parametrize("case", cases, ids=lambda c: c["case"])
def test_review_boundaries(case):
    msg = case["message"]
    key = screen(msg, case["key"])
    assert key == case["key"]
    facts = (
        server.get_order(key)
        | server.get_delivery(key)
        | server.get_payment_status(key)
    )
    assert decide(facts, msg) == (
        case["decision"],
        case["reason"],
        case["cites"].split(),
    )


@pytest.mark.parametrize(
    ("msg", "days", "conflict"),
    [
        ("the parcel showed up the day before yesterday", 2, False),
        ("yesterday it was delivered", 0, True),
        ("it was delivered last night", 1, False),
        ("it was delivered on 2026-02-30", 29, True),
        ("it arrived twenty-one days ago", 21, False),
        ("i got this last week", 7, True),
        ("i received this about a few days ago", 5, True),
        ("it was delivered on saturday", 3, True),
        ("it arrived yesterday but i opened it today", 1, False),
        ("i need a refund today", 5, False),
        ("it was delivered today. it arrived yesterday", 0, True),
    ],
)
def test_relative_and_calendar_dates(msg, days, conflict):
    assert claims.conflict(msg, days, DAY) is conflict


def test_screen_limits():
    assert screen("I want to return two pairs", "RG1001") is None
    assert screen("I want to return unit 1234", "RG1001") is None
    assert (
        screen("I want to return two coats delivered on 2026-03-30", "RG1001") is None
    )


def test_payment_check_still_precedes_special_cases():
    order = {
        "item": "lamp",
        "quantity": 1,
        "category": "standard",
        "payment": "pending",
    }
    assert decide(order, "Return a damaged replacement gift") == (
        "manual_review",
        "PAYMENT",
        ["PAY"],
    )
