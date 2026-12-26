"""Run the same offline evaluations and live-service checks locally and in CI."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from returnguard import ROOT

from .services import free_port, qdrant_service

BUILD = ROOT / "build"


def run(*args, env):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


def evaluate(name, env):
    output = BUILD / name
    run("-m", "ops.acceptance", output / "acceptance.json", env=env)
    run("evaluate.py", "--out", output, env=env)
    run("-m", "ops.profile_service", output, env=env)


def compare():
    from verify_evidence import verify

    reference = verify(ROOT / "evidence")
    report = {}
    for name in ("npz", "qdrant"):
        output = BUILD / name
        rows = verify(output)
        rankings = 0
        for original, current in zip(reference, rows, strict=True):
            before = original["response"]["trace"]["retrieval"]
            trace = current["response"]["trace"]
            if trace["backend"] != name or list(before) != list(trace["retrieval"]):
                raise ValueError(f"Retrieval changed for {name}/{current['case']}")
            if current["baseline"]["decision"] != original["baseline"]["decision"]:
                raise ValueError(f"Prompt baseline changed for {current['case']}")
            rankings += bool(before)
        summary = json.loads((output / "summary.json").read_text())["all"]
        report[name] = {
            "nonempty_rankings_matched": rankings,
            "all": summary,
            "review_cases_verified": len(
                json.loads((output / "acceptance.json").read_text())["rows"]
            ),
            "profile": json.loads((output / "profile.json").read_text()),
        }
    (BUILD / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Both backends verified against the original {len(reference)} cases.")


def main():
    env = dict(os.environ, RETURNGUARD_RETRIEVER="npz", RETURNGUARD_LIVE="1")
    run("-m", "ruff", "check", ".", env=env)
    run("-m", "ruff", "format", "--check", ".", env=env)
    run("fetch.py", env=env)
    run("-m", "returnguard.seed", env=env)
    run("-m", "pytest", "-q", env=env)
    evaluate("npz", env)
    port = free_port()
    env.update(RETURNGUARD_RETRIEVER="qdrant", RETURNGUARD_QDRANT_PORT=str(port))
    with TemporaryDirectory() as temp, qdrant_service(Path(temp), port):
        run("-m", "returnguard.seed", env=env)
        evaluate("qdrant", env)
    compare()


if __name__ == "__main__":
    main()
