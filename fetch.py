"""Download four public files only, verify pinned bytes before installing."""

from pathlib import Path

from ops.download import download

repos = {"mini": "Xenova/all-MiniLM-L6-v2", "qwen": "onnx-community/Qwen3-0.6B-ONNX"}
revisions = {
    "mini": "751bff37182d3f1213fa05d7196b954e230abad9",
    "qwen": "79346d370dfae34801d26993fda9ae2372900fd0",
}
Path("models").mkdir(exist_ok=True)
for line in Path("models.sha256").read_text().splitlines():
    digest, filename = line.split()
    dest = Path(filename)
    key, name = dest.name.split("-", 1)
    if name.endswith(".onnx"):
        name = "onnx/" + name

    url = f"https://huggingface.co/{repos[key]}/resolve/{revisions[key]}/{name}"
    download(url, dest, digest)
    print("Verified", dest)
