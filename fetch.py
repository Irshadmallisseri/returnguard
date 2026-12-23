"""Download four public files only, verify pinned bytes before installing."""

import hashlib
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

repos = {"mini": "Xenova/all-MiniLM-L6-v2", "qwen": "onnx-community/Qwen3-0.6B-ONNX"}
Path("models").mkdir(exist_ok=True)
for line in Path("models.sha256").read_text().splitlines():
    digest, filename = line.split()
    dest = Path(filename)
    key, name = dest.name.split("-", 1)
    if name.endswith(".onnx"):
        name = "onnx/" + name

    def valid(path, digest=digest):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == digest

    if not dest.exists() or not valid(dest):
        print("Fetching", dest, flush=True)
        tmp = dest.with_suffix(".part")
        with (
            urlopen(
                f"https://huggingface.co/{repos[key]}/resolve/main/{name}", timeout=180
            ) as resp,
            tmp.open("wb") as out,
        ):
            copyfileobj(resp, out)
        if not valid(tmp):
            raise ValueError(
                f"Unexpected weights for {dest}. Check the upstream revision."
            )
        tmp.replace(dest)
    print("Verified", dest)
