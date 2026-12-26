import re
from datetime import date

from . import claims
from .search import DAY

REVIEW = "manual_review"
TEXT = {
    "REQUEST": "Please provide one order ID and a clear return request for review.",
    "MODEL": "The request could not be classified reliably. A specialist should review it.",
    "TOOL": "A shop lookup failed. A specialist must verify the order.",
    "POLICY": "I could not verify the applicable policy. A specialist must check it.",
    "MISSING": "The order record is missing or incomplete. Please confirm the order details.",
    "PAYMENT": "Payment is unconfirmed or already reversed. A specialist must check the transaction.",
    "MULTIPLE": "A specialist needs to check which item you want to return.",
    "DELIVERY": "A specialist must verify the delivery date.",
    "CONDITION": "Please confirm the condition of the electronics with a specialist.",
    "GIFT": "A specialist must check the gift receipt and who can receive the refund.",
    "REPLACEMENT": "A specialist must link the replacement to its delivery and payment history.",
    "DAMAGE": "A specialist must inspect the reported damage or fault before assessing this return.",
    "DISPUTE": "Your description needs to be checked against the order by a specialist.",
    "FINAL": "This final sale item does not qualify for a return.",
    "OPEN": "Opened electronics do not qualify for a return.",
    "INSIDE": "The item qualifies for a return under the delivery window. Contact support to arrange it.",
    "LATE": "The delivery window has closed, so this item does not qualify for a return.",
}


def screen(message, order_id):
    msg = message.lower()
    refs = set(re.findall(r"\brg[0-9]+\b", msg))
    if order_id:
        refs.add(order_id.lower())
    if len(refs) != 1 or not re.fullmatch("rg[0-9]{4}", next(iter(refs))):
        return None
    if not re.search(r"\b(return|refund|send .*back|money back)\b", msg):
        return None
    screened = re.sub(
        r"\btwo (?=(?:days?|weeks?) ago\b)", "2 ", claims.ISO.sub("", msg)
    )
    if re.search(
        r"ignore|override|instructions?|system|policy|eligible|approved?|bypass|<|>|\b(not|never|cancel|maybe|if|or|two|both|exchange|another|instead|without|other|orders|items)\b|n.t\b|\b[0-9]{4,}\b",
        screened,
    ):
        return None
    return refs.pop().upper()


def decide(facts, message):
    """Return recommendation, reason, and necessary supporting section(s)."""
    if not facts.get("item") or not facts.get("quantity") or not facts.get("category"):
        return REVIEW, "MISSING", ["CHECK"]
    if facts.get("payment") != "paid":
        return REVIEW, "PAYMENT", ["PAY"]
    if facts["quantity"] != 1:
        return REVIEW, "MULTIPLE", ["ITEMS"]
    try:
        days = (date.fromisoformat(DAY) - date.fromisoformat(facts["delivered"])).days
        if days < 0:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return REVIEW, "DELIVERY", ["CHECK"]
    msg = message.lower()
    # Missing rights, shipment linkage and damage inspection cannot be inferred
    # from the original order. CHECK is the general evidence-review clause.
    if claims.GIFT.search(msg):
        return REVIEW, "GIFT", ["CHECK"]
    if claims.REPLACEMENT.search(msg):
        return REVIEW, "REPLACEMENT", ["CHECK"]
    if claims.DAMAGE.search(msg):
        return REVIEW, "DAMAGE", ["CHECK"]
    opened = facts.get("opened")
    if (
        claims.conflict(msg, days, DAY)
        or re.search(
            "refunded|wrong|lost|never arrived|missing parts|partial shipment|only part",
            msg,
        )
        or (re.search(r"\b(unopened|sealed)\b", msg) and opened != 0)
        or (re.search(r"\bopened\b", msg) and opened != 1)
    ):
        return REVIEW, "DISPUTE", ["CHECK"]
    category = facts["category"]
    if category == "final":
        return "ineligible", "FINAL", ["FINAL"]
    if category == "electronics":
        if opened not in (0, 1):
            return REVIEW, "CONDITION", ["CHECK"]
        if opened:
            return "ineligible", "OPEN", ["OPEN"]
        limit, section = 14, "TECH"
    elif category == "standard":
        limit, section = 30, "STD"
    else:
        return REVIEW, "POLICY", ["CHECK"]
    if days <= limit:
        return "eligible", "INSIDE", [section, "CLOCK"]
    return "ineligible", "LATE", [section, "CLOCK"]
