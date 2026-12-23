# ReturnGuard

Support teams need to check delivery dates, product exceptions and payment status before advising a customer. A language model that sees only the message cannot verify those facts. ReturnGuard pairs local intent classification with read-only lookups, policy retrieval and explicit rules.

This demo for a fictional shop accepts a short English request and one synthetic order reference. The response includes a decision, rule code, selected facts, exact policy quotes, a specialist review flag and a trace. The service cannot authorize or execute a refund.

Start with **ReturnGuard-Demo.mp4** for a two-minute silent walkthrough assembled from recorded results. For the actual terminal output, see [evidence/demo.txt](evidence/demo.txt). No accounts, API keys or hosted inference are needed.

## Run it

Tested on Linux x86-64 with Python 3.12.16, CPU inference, about 10 GiB system RAM. Allow several GB of disk space and network access for installation and the initial ~908 MiB download. Run from the extracted ReturnGuard directory. Keep both terminals there.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch.py
python -m returnguard.seed
uvicorn returnguard.api:app --host 127.0.0.1 --port 8000
~~~

In a second terminal run the three-request demo or try a single case.

~~~bash
source .venv/bin/activate
python demo.py
curl -sS http://127.0.0.1:8000/assess \
  -H 'Content-Type: application/json' \
  -d '{"order_id":"RG1001","message":"Can I return my backpack?"}' | python -m json.tool
~~~

FastAPI also provides local Swagger at http://127.0.0.1:8000/docs. The live demo used HTTP from Python. No browser is needed. The first request loads model weights and can take several seconds. Use only fictional inputs. The order ID can appear in the message instead of its own field. Invalid schema, extra fields and messages over 280 characters receive HTTP 422.

| Order | Example | Result from live demo |
|---|---|---|
| RG1001 | Backpack delivered 5 days ago | eligible · INSIDE · STD + CLOCK |
| RG1002 | Opened headphones | ineligible · OPEN |
| RG1003 | Already refunded boots | manual_review · PAYMENT |

An abridged response from the first recorded demo request (`{"order_id":"RG1001","message":"I bought a backpack 5 days ago and want to return it."}`) shows one of its two quotes.

~~~json
{
  "decision": "eligible",
  "reason_codes": ["INSIDE"],
  "needs_human_review": false,
  "policy_citations": [
    {
      "source_id": "STD@2026-01-01",
      "quote": "Standard goods, opened or sealed, qualify for return through day 30 inclusive after delivery. Later returns are ineligible."
    }
  ]
}
~~~

After setup, test and evaluate locally. These commands start their own MCP process. Stop Uvicorn before reseeding. Seed replaces only the local synthetic DB and index. The benchmark overwrites its JSON results, so save a copy first if comparing runs.

~~~bash
python -m pytest -q
python evaluate.py
~~~

The clean verification environment used `uv pip sync requirements.txt` inside a fresh virtual environment. The lockfile covers transitive dependencies. The tested download script verifies SHA-256 for the public [Qwen3 0.6B ONNX](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX) Q4 and [MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2) quantized files. Weights are excluded. If upstream main changes, restore files matching models.sha256 before proceeding. The source repository revisions reported at build time were 79346d370dfae34801d26993fda9ae2372900fd0 and 751bff37182d3f1213fa05d7196b954e230abad9 respectively. No Ollama installation or GPU is required.

## Architecture

~~~text
POST /assess -> Pydantic validation
                  |
             LangGraph
                  |
             classify     single ID + intent screen -> Qwen3
                  |
             fetch        MCP ClientSession -> stdio child -> SQLite mode=ro
                  |
             retrieve     MiniLM -> cosine top 5 active policy clauses
                  |
             apply_rules  deterministic proposal
                  |
             validate     recheck proposal and require supporting sources
                  |
             structured reply + timings, tool arguments, scores and trace ID
~~~

Failure branches from classify, fetch and retrieve go straight to validate for manual review. The Python MCP SDK starts [server.py](returnguard/server.py) in a separate process at API startup. It exposes only get_order, get_delivery and get_payment_status. Each accepts a validated order_id and executes one parameterized SELECT. The client checks the returned ID and fields. A missing order stops further lookups. Tool timeouts or malformed replies cause review. Failure to start the server itself prevents service startup.

**Language and trust.** Qwen3 runs locally via ONNX Runtime on CPU, choosing one letter from constrained next-token logits. It classifies return intent. Python selects tools and arguments. The model never sets eligibility or writes customer-facing facts. Replies use fixed templates keyed by verified rules. Logits in traces are raw scores, not calibrated probabilities. The API records a trace in each response. Only the evaluation harness saves traces.

**Policy.** [The corpus](data/policies.json) includes eight active sections and a retired 45-day version. Assessment date is frozen at 2026-03-31. Effective ranges include the start and exclude the end. Seed mean-pools unpadded MiniLM embeddings, normalizes 384-dimensional vectors and persists them in an NPZ file. Retrieval combines the request with verified category and status terms. Business clauses must appear among the top five. CHECK and CLOCK are mandatory direct lookups when required. Each quote is copied from the active source. Duplicate active versions, changed policy bytes, an unavailable index or insufficient support cause review. To change policy, review the rule code and labels, update the RELEASE digest in search.py and reseed.

**Precedence.** Missing identity or intent stops assessment. Check completeness, paid status, single quantity, valid delivery date and supported claim consistency before exclusions. Already refunded, pending, disputed or absent payment requires review. Final sale and opened electronics are excluded. Unopened electronics get 14 calendar days and standard items get 30. Day zero is delivery, cutoff inclusive, no grace. Unknown categories or electronics of unknown condition require review. See [rules.py](returnguard/rules.py).

## Measured results

One warm, sequential CPU run. [Cases](data/cases.csv) contain independent expected outputs, never included in the prompts. [Per-case evidence](evidence/runs.jsonl) includes model logits, tokens, decisions, traces and each check. [Summary](evidence/summary.json) and [test output](evidence/tests.txt) are included.

| Metric across 32 cases | Prompt only | Graph |
|---|---:|---:|
| Decision matches | 20/32 | 32/32 |
| Human-review flag matches | 20/32 | 32/32 |
| Unsupported definitive decisions | 4 | 0 |
| Exact fact sets / reason codes | N/A | 32/32 each |
| Expected citation sets including abstentions | N/A | 32/32 |
| Expected tool sequences and IDs including skips | N/A | 32/32 |
| Median / p95 in ms | 529.39 / 674.21 | 498.71 / 719.07 |
| Actual Qwen calls | 32 | 26 |
| Total Qwen input / selected output tokens | 1957 / 32 | 1369 / 26 |

- Same CPU model, greedy letter selection and same incoming requests. The direct prompt predicts three decisions with no tools or policy. The graph has privileged evidence, deterministic logic and a simpler binary classification task. This measures the whole system. It cannot isolate LangGraph's benefit or establish general model quality.
- Without the four injected faults the direct path matched 16/28 and the graph matched 28/28. In that subset 23 requests made real model and MCP calls. Five requests failed screening. The 23 requests made 67 real tool calls. Across all cases there were 75 attempted calls, including one simulated delivery timeout, and 31 verified quotes. A missing order ends after one lookup.
- The four fault cases use a patched delivery timeout, index error, overlapping active policy during validation, and malformed model output. The last substitutes for inference. The other three still classify with Qwen. Faults target graph components only. The prompt baseline has no such dependencies.
- Facts are compared against the CSV, including deliberately absent values. Tool checks compare ordered names and exact arguments. Citation checks compare expected IDs and verbatim active quotes, including required empty lists. A definitive answer counts as unsupported if incorrect or missing required evidence. The prompt-only path offers no evidence, so every definitive prediction there counts. This metric does not evaluate arbitrary prose. Review abstentions are scored separately for correctness.
- Timings include direct inference for baseline and FastAPI TestClient round trips with real stdio for graph. They exclude process startup, warmup, HTTP networking and download. p95 uses nearest rank. Early stops reduce median latency. Token totals count Qwen only. This single small run is no speed guarantee.
- The clean-install suite passed 33 tests, including actual SQLite write denial, MCP discovery and invocation, real local inference, API schema checks, forged eligibility, expired rules and boundary cases. Re-running the evaluation is separate from pytest.

## Scope and next steps

This is a synthetic portfolio prototype with explicit rules and a small, visible fixture set. Input screening covers specific phrases, conflicting IDs, numeric date claims and condition mismatches. It cannot understand every paraphrase, product mismatch or malicious instruction. A user-supplied ID is not authorization. The API has no account authentication, tenant boundary, production audit store, rate limiting or human-ticket integration. The review flag asks a support specialist to intervene. It creates no ticket. Keep the service on loopback. Before any deployment, add access controls, independent policy review, stronger evidence validation, blind evaluation on unseen examples and load tests.

## Contributing

1. Use a local branch and reproduce the relevant failure with a synthetic fixture. Keep expected answers in data/cases.csv separate from application logic.
2. Add a focused regression test. For policy changes, include the old and new cutoff and explain precedence.
3. Run `python -m pytest -q`, `python evaluate.py` and `python verify_evidence.py`. The last command checks stored results without model inference. Explain any changed decisions, evidence or latency in the proposed change.
4. Keep model downloads, databases, local settings and personal records out of version control. To regenerate the optional walkthrough after a new run, use `python walkthrough.py` on Linux with FFmpeg, drawtext and DejaVu fonts installed.
