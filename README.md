# ReturnGuard

A customer says a scarf arrived yesterday. The order shows delivery 31 days ago. A support agent needs to resolve that discrepancy before denying the return. ReturnGuard retrieves the order and policy, checks what the evidence can establish, and recommends **manual review** in that situation.

This local FastAPI prototype uses 20 fictional orders. It makes recommendations only. It cannot issue refunds, update orders, or open support tickets. It requires no hosted inference, API keys, or paid services. The assessment date is fixed at **2026-03-31** so every deadline can be replayed.

## Run the default demo

Use Python 3.12 on Linux x86-64, a few GB of free disk and a CPU. The model download is about 908 MiB. Start in the repository root.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python fetch.py
python -m returnguard.seed
python -m uvicorn returnguard.api:app --host 127.0.0.1 --port 8000
~~~

In another terminal, from the same directory, run the demo. Omit `--cutoff` for the original three requests. The first prediction loads the weights and can be slow on a shared CPU.

~~~bash
source .venv/bin/activate
python demo.py --cutoff
curl -fsS http://127.0.0.1:8000/assess \
  -H 'Content-Type: application/json' \
  -d '{"order_id":"RG1005","message":"I want to return my scarf. It arrived yesterday."}' \
  | python -m json.tool
~~~

| Request | Decision | Reason and source |
|---|---|---|
| RG1001 · backpack on day 5 | eligible | INSIDE · STD + CLOCK |
| RG1002 · ordinary opened headphones | ineligible | OPEN · OPEN |
| RG1003 · boots already refunded | manual_review | PAYMENT · PAY |
| RG1004 · bottle on day 30 | eligible | INSIDE · STD + CLOCK |
| RG1005 · scarf on day 31 | ineligible | LATE · STD + CLOCK |
| RG1005 · same scarf, conflicting delivery claim | manual_review | DISPUTE · CHECK |

Use only synthetic inputs. Supply one order reference, either in the message or separately. Requests with invalid fields, missing text or messages over 280 characters receive HTTP 422. The response includes a rule code, exact policy quotes, order facts, a review flag and a trace of model scores, MCP calls, retrieval backend and timings. The [original walkthrough](ReturnGuard-Demo.mp4) and [terminal recording](evidence/demo.txt) cover the first three examples.

## Try persistent policy search

The default **NPZ** backend performs exact cosine search on a local NumPy file. For **Qdrant**, stop the API and run the server below in its own terminal. The launcher verifies the [Qdrant 1.21.0 Linux x86-64 archive](https://github.com/qdrant/qdrant/releases/tag/v1.21.0), disables telemetry, binds HTTP and gRPC to loopback on ports 6333 and 6334, and persists storage under `.local/qdrant-data/`. It does not install a system service.

~~~bash
source .venv/bin/activate
python -m ops.qdrant
~~~

In the API terminal, use the same backend when seeding and serving. On a different platform, run a compatible local Qdrant service separately. If the HTTP port changes, set `RETURNGUARD_QDRANT_PORT` in both terminals. The client accepts a port on 127.0.0.1 only.

~~~bash
source .venv/bin/activate
export RETURNGUARD_RETRIEVER=qdrant
python -m returnguard.seed
python -m uvicorn returnguard.api:app --host 127.0.0.1 --port 8000
~~~

Repeat the demo and check for `Backend qdrant`. Stop Qdrant with Ctrl+C while leaving the API up. Repeating the backpack request now returns `manual_review`, reason `POLICY` and no quotes. Restart Qdrant with the same command and retry without seeding. The stored collection should supply the original answer. ReturnGuard never silently switches backends. To switch deliberately, stop the API, unset `RETURNGUARD_RETRIEVER`, seed and restart.

**Setup and failure handling.** Seed replaces the local synthetic SQLite database. Stop the API before reseeding. It writes the selected index, with stable Qdrant point IDs for all nine policy versions. Collection creation and [synchronous upsert](https://api.qdrant.tech/api-reference/points/upsert-points) use a 30-second HTTPX phase timeout and one retry on transport failure. A missed acknowledgement triggers a schema recheck and a repeat of the same IDs. Online searches use a separate two-second phase timeout and no application retry. These are per-operation limits. Model inference and tool calls add to the total request time.

## How a decision is made

1. **Classify.** The LangGraph workflow screens for one order and a return request. Local [Qwen3 0.6B Q4](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX) selects a constrained intent label via ONNX Runtime. Its scores are raw logits. Python owns all tool arguments, business decisions and reply templates.
2. **Verify the order.** A separate [MCP process](returnguard/server.py) exposes only `get_order`, `get_delivery` and `get_payment_status`. Each performs a parameterized SELECT through read-only SQLite. Unexpected fields, mismatched order IDs, timeouts or incomplete facts trigger review.
3. **Retrieve policy.** [MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2) embeds the message plus verified order terms into 384 dimensions. Qdrant receives a vector and [filters](https://qdrant.tech/documentation/search/filtering/) for the reviewed release and the inclusive start and exclusive end of each clause. No order reference or message is stored in Qdrant. The 45-day rule retired on 2026-01-01, when the 30-day rule took effect.
4. **Validate evidence.** This small corpus allows an [exact search](https://api.qdrant.tech/api-reference/search/query-points) over the entire active set. The client requests one extra result to detect duplicates, checks IDs, metadata, score ranges and completeness against the local [policy release](data/policies.json), and takes the top five. Required business clauses must rank in those five. CHECK and CLOCK are mandatory direct joins when required. All quotes come from the hash-pinned local release. Missing or invalid support routes to review.
5. **Apply and recheck rules.** [Rules](returnguard/rules.py) give priority to missing facts, payment, quantity and delivery validity. Standard returns allow 30 calendar days and unopened electronics 14, counting delivery as day zero. Final sale and opened electronics are normally excluded. [Claim checks](returnguard/claims.py) defer possible gift recipients, replacement shipments, reported damage and conflicting dates before applying ordinary exclusions. The original three lookups cannot establish recipient rights, replacement history or damage inspection. CHECK justifies review without inventing a special refund entitlement.

The date parser checks simple English delivery clauses against the recorded delivery date. It recognizes ISO dates, today, yesterday, the day before yesterday, and common day or week counts. It keeps the original numeric “N days ago” consistency check. An opening date or a request to return something today does not by itself change the delivery date. Some vague, malformed or conflicting dates trigger review. The parser remains conservative and may miss unfamiliar wording.

## Monitor and profile

~~~bash
curl -fsS http://127.0.0.1:8000/metrics
python -m ops.profile_service build/profile
python -c 'import pstats; pstats.Stats("build/profile/predict.prof").strip_dirs().sort_stats("cumulative").print_stats(8)'
~~~

Use the same backend environment as for the API. The profiling command starts its own FastAPI TestClient and MCP process. It warms up once, checks eight examples, measures stage totals, then replays the captured model and retrieval inputs serially under [cProfile](https://docs.python.org/3.12/library/profile.html). Native ONNX runtime is attributed to the Python `run` wrapper. The script requires eight complete calls per replay. It writes `profile.json`, two local `.prof` files and `metrics.prom`. The scrape includes the warm-up. The stage totals exclude it. Replay times include profiling overhead.

The Prometheus endpoint uses a process-local registry with [bounded labels](https://prometheus.io/docs/practices/instrumentation/). It excludes messages, order references, trace IDs and raw exception text. For a single worker, check these signals in an existing local Prometheus instance.

| Signal | PromQL |
|---|---|
| Retrieval failures over five minutes | `sum by (backend, kind) (increase(returnguard_retrieval_failures_total[5m]))` |
| Review reasons | `sum by (reason) (increase(returnguard_decisions_total{decision="manual_review"}[5m]))` |
| p95 time per prediction, tool call or search | `histogram_quantile(0.95, sum by (le, stage) (rate(returnguard_stage_seconds_bucket[5m])))` |
| Schema errors | `increase(returnguard_assess_seconds_count{status="422"}[5m])` |

A spike in `unavailable` calls for checking the Qdrant process, port and collection. For `invalid`, compare the indexed release, active IDs and reviewed file before reseeding. A manual review still returns HTTP 200, so HTTP status alone misses these incidents. Counters reset with the worker. No monitoring server or alert service is bundled.

## Evidence

### Returns that need a specialist

The [21 synthetic requests](data/review_cases.csv) went through a live Uvicorn HTTP server with real CPU inference, the stdio MCP process and SQLite. The [unmodified release](https://github.com/Irshadmallisseri/returnguard/commit/9ef2105108fcda766bb6c4f8ec75f3ff40e16750) used its original NPZ index. The updated service used each backend separately.

| Outcome | [Original](evidence/reliability/prior/acceptance.json) | [Updated NPZ](evidence/reliability/npz/acceptance.json) | [Qdrant](evidence/reliability/qdrant/acceptance.json) |
|---|---:|---:|---:|
| Independently supplied decisions matched | 3/7 | 7/7 | 7/7 |
| Additional paraphrases matched | 5/14 | 14/14 | 14/14 |
| Required reviews missed | 11/13 | 0/13 | 0/13 |
| Ordinary controls decided correctly | 6/8 | 8/8 | 8/8 |

The original seven exposed four missed reviews involving gift recipients, replacement shipments, damage and a conflicting delivery date. Their labels informed the fix. Fourteen additional prompts cover new wording and ordinary controls. These are visible regression fixtures. They do not establish performance on unseen customer traffic. Both updated backends also matched every expected reason and exact quote. The new claim checks account for the change in outcomes.

### Original benchmark and operating evidence

All three graph runs used the [same 32 cases](data/cases.csv), [orders](data/orders.csv), policy bytes and model hashes. The rerun of the unmodified release is retained separately from the [original published run](evidence/summary.json).

| Metric | [Original rerun](evidence/reliability/prior/summary.json) | [Updated NPZ](evidence/reliability/npz/summary.json) | [Qdrant](evidence/reliability/qdrant/summary.json) |
|---|---:|---:|---:|
| Prompt-only decisions matched | 20/32 | 20/32 | 20/32 |
| Graph decisions matched | 32/32 | 32/32 | 32/32 |
| Exact reasons, facts, citation sets and tool sequences | 32/32 each | 32/32 each | 32/32 each |
| Unsupported definitive decisions, prompt / graph | 4 / 0 | 4 / 0 | 4 / 0 |
| Graph median / p95 in ms | 510.58 / 4636.54 | 627.44 / 3116.76 | 956.61 / 2247.00 |

All 24 nonempty top-five rankings matched the original order. The [comparison](evidence/reliability/comparison.json) and [per-case Qdrant traces](evidence/reliability/qdrant/runs.jsonl) show the measurements. The workflow made 75 attempted MCP calls and returned 31 verified quotes per run. Four graph tests injected a delivery timeout, an index failure, conflicting policies and invalid model output. The other 28 matched 28/28 for the graph and 16/28 for the direct prompt. The direct prompt has no tools or evidence, so every definitive answer on that path counts as unsupported. This compares whole systems with different evidence and tasks.

The benchmarks use warm, sequential TestClient requests on a shared CPU. They exclude process startup, network access to the API and model downloads. p95 uses nearest rank. The three runs took place under variable load. They provide no evidence of a speedup or a production latency guarantee.

| Total stage time across eight warm requests | [NPZ](evidence/reliability/npz/profile.json) | [Qdrant](evidence/reliability/qdrant/profile.json) |
|---|---:|---:|
| Qwen intent prediction | 19.936 s | 13.000 s |
| MCP calls | 0.537 s | 0.320 s |
| MiniLM and policy search | 0.398 s | 0.784 s |

Prediction accounted for most of the measured time. In the separate Qdrant replay, the ONNX wrapper accounted for 11.201 of 11.216 seconds spent predicting. That makes inference the first place to investigate performance. The [metrics sample](evidence/reliability/qdrant/metrics.prom) contains only aggregate counters and histograms.

The [local test record](evidence/reliability/tests.txt) shows 33 original tests and 88 tests on the new branch. The live checks covered clean creation, repeat seed, a competing policy release, the exact policy date change, missing collection, stale metadata, outage, restart with persisted data and recovery after reseeding. Other tests simulated lost write acknowledgements and verified that a forged quote fails the gate. The workflow passed local linting and the checks ran locally. A hosted Actions run and deployment have not been performed.

## Reproduce the quality gate

Run from a clean checkout with the locked dependencies installed. Stop the API before the full gate. It uses disposable loopback services, seeds the synthetic database and downloads the pinned files on first use. A wrong digest never replaces an existing file.

~~~bash
python -m ops.check
bash ops/package.sh
~~~

The [GitHub Actions workflow](.github/workflows/quality.yml) runs Ruff lint and formatting, verifies model hashes, runs pytest including the live failure drill, replays the HTTP cases, compares both retrieval backends against the original fixture outputs and profiles both paths. A changed prompt decision, ordered retrieval result, unsupported response, incorrect quote, tool sequence, facts, reason or failed profile stops the run. [Artifact delivery](https://docs.github.com/en/actions/tutorials/store-and-share-data) is configured for pushes to main and manual runs after checks pass. The package comes from the committed Git tree. Models, local databases, service files and environment settings stay out of the ZIP. No deployment or external release is configured.

For shorter checks after seeding, use `python -m pytest -q` or `RETURNGUARD_LIVE=1 python -m pytest -q` for the live tests too. To rerun one backend, use `python evaluate.py --out build/run`, `python verify_evidence.py build/run` and `python -m ops.acceptance build/run/acceptance.json`. The original `python evaluate.py` invocation overwrites the original evidence, so use a separate output directory for comparisons. The complete gate writes to `build/npz/`, `build/qdrant/` and `build/comparison.json`.

## Limits and contributions

This is a synthetic portfolio project. The fixture set is small and visible. The complete-set check is suitable for eight active records and has not been tested at scale. The language checks cannot resolve every ambiguous date, product mismatch or malicious instruction. A supplied order reference does not establish account ownership. Keep the API on loopback. A production service would need authentication, authorization, tenant isolation, redacted audit storage, load tests, human case management and independently reviewed policies.

Keep fixture labels separate from the application. For a policy change, review the rules, both sides of each cutoff and the expected citations, then update the release digest in [search.py](returnguard/search.py) and reseed. Document any decision, timing or evidence changes. Preserve the original benchmark for comparison. After staging all intended files, refresh the manifest with `git ls-files -z -- ':!MANIFEST.sha256' | xargs -0 sha256sum > MANIFEST.sha256`, then stage the manifest and commit.
