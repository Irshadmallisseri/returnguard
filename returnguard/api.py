import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Literal, TypedDict
from uuid import uuid4

import httpx
from fastapi import FastAPI, Response
from langgraph.graph import END, START, StateGraph
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from . import ROOT, metrics
from .model import predict
from .rules import REVIEW, TEXT, decide, screen
from .search import DAY, backend, corpus, search

logger = logging.getLogger(__name__)

TOOLS = ["get_order", "get_delivery", "get_payment_status"]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=280)
    order_id: str | None = Field(default=None, pattern=r"^RG[0-9]{4}$")


class Citation(BaseModel):
    source_id: str
    quote: str


class Answer(BaseModel):
    decision: Literal["eligible", "ineligible", "manual_review"]
    reason_codes: list[str]
    needs_human_review: bool
    policy_citations: list[Citation]
    order_evidence: dict
    customer_reply: str
    trace_id: str
    trace: dict


class State(TypedDict, total=False):
    req: Request
    key: str
    calls: list
    facts: dict
    model: dict
    hits: dict
    error: str
    proposal: tuple
    decision: str
    code: str
    citations: list


def classify(s):
    req = s["req"]
    key = screen(req.message, req.order_id)
    if not key:
        return {"error": "REQUEST"}
    try:
        with metrics.stage.labels("predict").time():
            result = predict(req.message)
        if result["label"] not in ("A", "B"):
            raise ValueError
        return {
            "key": key,
            "model": result,
            "error": "" if result["label"] == "A" else "REQUEST",
        }
    except Exception:
        return {"error": "MODEL"}


def milliseconds(start):
    return round((perf_counter() - start) * 1000, 2)


async def lookup(session, name, args):
    result = await asyncio.wait_for(session.call_tool(name, args), timeout=5)
    if result.isError or not isinstance(result.structuredContent, dict):
        raise ValueError("Tool error")
    data = result.structuredContent
    if data and data.get("order_id") != args["order_id"]:
        raise ValueError("Order mismatch")
    return data


async def fetch(s):
    calls = []
    facts = {}
    fields = [
        {"order_id", "item", "category", "opened", "quantity"},
        {"order_id", "delivered"},
        {"order_id", "payment"},
    ]
    for name, allowed in zip(TOOLS, fields):
        start = perf_counter()
        args = {"order_id": s["key"]}
        call = dict(name=name, arguments=args)
        calls.append(call)
        try:
            with metrics.stage.labels("mcp").time():
                data = await lookup(app.state.session, name, args)
            if data and set(data) != allowed:
                raise ValueError
            facts.update(data)
            call["status"] = "ok" if data else "missing"
            if name == "get_order" and not data:
                break
        except Exception as exc:
            call["status"] = type(exc).__name__
            return dict(facts=facts, calls=calls, error="TOOL")
        finally:
            call["ms"] = milliseconds(start)
    return dict(facts=facts, calls=calls)


def retrieve(s):
    f = s["facts"]
    terms = [s["req"].message, str(f.get("category", "")), str(f.get("item", ""))]
    if f.get("payment") != "paid":
        terms.append("payment status " + str(f.get("payment", "missing")))
    if f.get("quantity", 1) != 1:
        terms.append("multiple items")
    if f.get("category") == "electronics":
        terms.append(
            {1: "opened", 0: "unopened"}.get(f.get("opened"), "missing condition")
        )
    if not f.get("delivered") or f["delivered"] > DAY:
        terms.append("missing or conflicting delivery date evidence")
    terms.append("return after delivery")
    try:
        with metrics.stage.labels("retrieve").time():
            return {"hits": search(" ".join(terms), app.state.index)}
    except Exception as exc:
        kind = (
            "unavailable" if isinstance(exc, (httpx.HTTPError, OSError)) else "invalid"
        )
        metrics.failures.labels(app.state.backend, kind).inc()
        logger.warning(
            "Policy search failed backend=%s kind=%s", app.state.backend, kind
        )
        return {"error": "POLICY"}


def apply_rules(s):
    return {"proposal": decide(s["facts"], s["req"].message)}


def validate(s):
    if s.get("error"):
        return dict(decision=REVIEW, code=s["error"], citations=[])
    try:
        decision, code, sections = s["proposal"]
        if s["proposal"] != decide(s["facts"], s["req"].message):
            raise ValueError
        # Clock and general evidence checks are mandatory joins, independent of rank.
        if not s["hits"] or any(
            k not in s["hits"] for k in sections if k not in ("CHECK", "CLOCK")
        ):
            raise ValueError
        docs = corpus()
        return dict(decision=decision, code=code, citations=[docs[k] for k in sections])
    except Exception:
        return dict(decision=REVIEW, code="POLICY", citations=[])


def workflow():
    graph = StateGraph(State)
    for fn in [classify, fetch, retrieve, apply_rules, validate]:
        graph.add_node(fn)
    graph.add_edge(START, "classify")
    for here, following in [
        ("classify", "fetch"),
        ("fetch", "retrieve"),
        ("retrieve", "apply_rules"),
    ]:
        graph.add_conditional_edges(
            here,
            lambda s: "stop" if s.get("error") else "next",
            {"stop": "validate", "next": following},
        )
    graph.add_edge("apply_rules", "validate")
    graph.add_edge("validate", END)
    return graph.compile()


graph = workflow()


@asynccontextmanager
async def lifespan(app):
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "returnguard.server"], cwd=ROOT
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        app.state.session = session
        with backend() as index:
            app.state.index = index
            app.state.backend = "npz" if index is None else "qdrant"
            yield


app = FastAPI(title="ReturnGuard • Northwind Trail", version="1.0", lifespan=lifespan)


@app.get("/metrics", include_in_schema=False)
def scrape():
    return Response(
        generate_latest(metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
    )


@app.middleware("http")
async def measure_request(request, call_next):
    if request.method != "POST" or request.url.path != "/assess":
        return await call_next(request)
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        metrics.requests.labels(str(status)).observe(perf_counter() - start)


@app.post("/assess", response_model=Answer)
async def assess(req: Request):
    start = perf_counter()
    s = await graph.ainvoke({"req": req})
    answer = Answer(
        decision=s["decision"],
        reason_codes=[s["code"]],
        needs_human_review=s["decision"] == REVIEW,
        order_evidence=s.get("facts", {}),
        policy_citations=s["citations"],
        customer_reply=TEXT[s["code"]]
        + " No refund has been issued by this assistant.",
        trace_id=str(uuid4()),
        trace=dict(
            as_of=DAY,
            backend=app.state.backend,
            model=s.get("model"),
            tools=s.get("calls", []),
            retrieval=s.get("hits", {}),
            elapsed_ms=milliseconds(start),
            decision=s["decision"],
            error=s.get("error") or None,
        ),
    )
    metrics.decisions.labels(app.state.backend, s["decision"], s["code"]).inc()
    return answer
