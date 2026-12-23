"""Render a silent two-minute walkthrough from recorded API outputs using FFmpeg on Linux."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import fill

root = Path("evidence")
rows = [json.loads(s) for s in (root / "runs.jsonl").read_text().splitlines()]
stats = json.loads((root / "summary.json").read_text())["all"]
pages = [
    (
        "Return eligibility, step by step",
        "A local support assistant for a fictional shop.\n\n$ uvicorn returnguard.api:app\n$ python demo.py\n\nFollow three recorded requests through POST /assess.\nEach answer is a recommendation. No money moves.",
    ),
    (
        "How the assistant checks a request",
        "01  Screen the order ID and classify intent with Qwen3.\n\n02  Read order, delivery and payment over MCP stdio.\n\n03  Rank active clauses with MiniLM vector search.\n\n04  Apply explicit rules and verify the evidence.\n\n05  Show cited advice or ask for human review.",
    ),
]
for r, block in zip(rows[:3], (root / "demo.txt").read_text().strip().split("\n\n")):
    a = r["response"]
    q = block.splitlines()[0]
    f = a["order_evidence"]
    quote = a["policy_citations"][0]
    pages.append(
        (
            a["decision"].replace("_", " ").title() + "   /   " + a["reason_codes"][0],
            q
            + "\n\nDelivered "
            + f["delivered"]
            + "   |   "
            + f["category"]
            + "   |   "
            + f["payment"]
            + "\n\n"
            + quote["source_id"]
            + "\n"
            + fill(quote["quote"], 75)
            + "\n\n"
            + fill(a["customer_reply"], 75),
        )
    )
r = next(r for r in rows if r["case"] == "false_claim")["response"]
pages.append(
    (
        "When evidence conflicts",
        "RG1002   I want to return sealed headphones.\n\nThe shop record says opened. The customer says sealed.\n\n"
        + r["decision"].upper()
        + "   /   "
        + r["reason_codes"][0]
        + "\n\n"
        + fill(r["policy_citations"][0]["quote"], 75)
        + "\n\nThe assistant leaves the dispute to a specialist.",
    )
)
g, b = stats["graph"], stats["baseline"]
pages.append(
    (
        "What the benchmark measured",
        f"$ python evaluate.py\n\n32 synthetic cases including four injected failures\n\n                           Correct     Median      p95\nPrompt only                {b['correct']}/32       {b['median_ms']:.0f} ms    {b['p95_ms']:.0f} ms\nGraph with evidence        {g['correct']}/32       {g['median_ms']:.0f} ms    {g['p95_ms']:.0f} ms\n\nOnly the graph has shop data and rules. This comparison\ntests the full workflow on fixtures, not general accuracy.",
    )
)
pages.append(
    (
        "Inspect the evidence",
        "data/cases.csv          Expected decisions and citations\nevidence/runs.jsonl     Model scores and tool traces\nevidence/demo.txt       Live HTTP transcript\nevidence/tests.txt      Verification results\n\nChange a case and replay it locally. Keep the service\non loopback and use only synthetic records.",
    )
)
with TemporaryDirectory() as tmp:
    filters = []
    for i, (title, body) in enumerate(pages):
        assert max(map(len, body.splitlines())) <= 79
        for j, (text, size, color, y) in enumerate(
            [
                (
                    f"RETURNGUARD      /      RECORDED EXAMPLES                            0{i + 1} / 08",
                    23,
                    "6ae6c1",
                    54,
                ),
                (title, 43, "ffffff", 123),
                (body, 24, "dae5f2", 228),
                (
                    "SYNTHETIC SHOP     /     READ ONLY     /     AS OF 31 MAR 2026",
                    19,
                    "9ab5d4",
                    656,
                ),
            ]
        ):
            file = Path(tmp) / f"{i}-{j}.txt"
            file.write_text(text)
            font = "Sans-Bold" if j == 1 else "SansMono"
            filters.append(
                f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVu{font}.ttf:textfile={file}:fontsize={size}:fontcolor={color}:x=76:y={y}:line_spacing=12:enable='between(t,{i * 15},{i * 15 + 14})'"
            )
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=0x0d1d32:size=1280x720:rate=1:duration=120",
            "-vf",
            ",".join(filters),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "ReturnGuard-Demo.mp4",
        ],
        check=True,
    )
