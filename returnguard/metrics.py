"""Only fixed labels. No messages, order references, trace IDs or tool arguments."""

from prometheus_client import CollectorRegistry, Counter, Histogram

registry = CollectorRegistry()
BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30)
requests = Histogram(
    "returnguard_assess_seconds",
    "Time to build a POST /assess response, including validation.",
    ("status",),
    buckets=BUCKETS,
    registry=registry,
)
stage = Histogram(
    "returnguard_stage_seconds",
    "Time per attempted prediction, MCP call or policy search.",
    ("stage",),
    buckets=BUCKETS,
    registry=registry,
)
decisions = Counter(
    "returnguard_decisions",
    "Completed assessments by policy backend, outcome and rule.",
    ("backend", "decision", "reason"),
    registry=registry,
)
failures = Counter(
    "returnguard_retrieval_failures",
    "Policy searches sent to review after connection or evidence failure.",
    ("backend", "kind"),
    registry=registry,
)
