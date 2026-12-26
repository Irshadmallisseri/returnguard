"""Capture HTTP stage timings and profile a serial replay of the same worker inputs."""

import argparse
import cProfile
import json
import pstats
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from evaluate import cases, check
from returnguard import api, metrics, search


def profile(output):
    output.mkdir(parents=True, exist_ok=True)
    stages = ("predict", "mcp", "retrieve")
    examples = cases[:8]

    def assess(case):
        request = {"message": case["message"], "order_id": case["key"]}
        reply = client.post("/assess", json=request).raise_for_status().json()
        if reply["decision"] != case["decision"] or not all(
            check(case, reply).values()
        ):
            raise ValueError(f"Failed profile case {case['case']}")

    def seconds(stage):
        return metrics.registry.get_sample_value(
            "returnguard_stage_seconds_sum", {"stage": stage}
        )

    with TestClient(api.app) as client:
        assess(examples[0])
        start = {stage: seconds(stage) for stage in stages}
        with (
            patch.object(api, "predict", wraps=api.predict) as prediction,
            patch.object(api, "search", wraps=api.search) as retrieval,
        ):
            for case in examples:
                assess(case)
        report = {
            "backend": api.app.state.backend,
            "cases": [case["case"] for case in examples],
            "assess_stage_total_ms": {
                s: round(1000 * (seconds(s) - start[s]), 2) for s in stages
            },
        }
        (output / "metrics.prom").write_text(
            client.get("/metrics").raise_for_status().text
        )
    # Profile serially after TestClient exits so the event loop and graph
    # worker threads do not contaminate cProfile call trees.
    for stage, calls_recorded in [
        ("predict", prediction.call_args_list),
        ("search", retrieval.call_args_list),
    ]:
        # Attribute native ONNX time to its Python wrapper.
        profiler = cProfile.Profile(builtins=False)
        with search.backend() as index:
            for call in calls_recorded:
                args = (call.args[0],) if stage == "predict" else (call.args[0], index)
                profiler.runcall(getattr(api, stage), *args)
        profiler.dump_stats(str(output / f"{stage}.prof"))
        stats = pstats.Stats(profiler).strip_dirs()
        calls = [
            (key, values)
            for key, values in stats.stats.items()
            if key[2] == stage and key[0] in ("model.py", "search.py")
        ]
        if len(calls) != 1 or calls[0][1][1] != len(examples):
            raise ValueError(f"Incomplete profile for {stage}")
        onnx = sum(
            v[3]
            for k, v in stats.stats.items()
            if k[0] == "onnxruntime_inference_collection.py" and k[2] == "run"
        )
        if not onnx:
            raise ValueError("Expected ONNX inference")
        report[stage + "_replay"] = {
            "calls": len(examples),
            "total_ms": round(1000 * stats.total_tt, 2),
            "onnx_run_cumulative_ms": round(1000 * onnx, 2),
        }
    (output / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    profile(parser.parse_args().output)
