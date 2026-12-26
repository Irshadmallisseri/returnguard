"""Run a pinned loopback Qdrant service for this Linux x86-64 demo."""

import os
import platform
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from returnguard import ROOT

from .download import download

VERSION = "1.21.0"
ARCHIVE = "qdrant-x86_64-unknown-linux-musl.tar.gz"
DIGEST = "3d31e85e54cf6e461680dafdbe7d45ac6e16635ba6e7fa721e1b65c707d03e69"
HOME = ROOT / ".local"
BIN = HOME / f"qdrant-{VERSION}"


def install():
    """Verify the public release before extracting the server executable."""
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise RuntimeError("Use a local Qdrant service on this platform. See README.")
    HOME.mkdir(exist_ok=True)
    archive = HOME / ARCHIVE
    url = f"https://github.com/qdrant/qdrant/releases/download/v{VERSION}/{ARCHIVE}"
    download(url, archive, DIGEST)
    if not BIN.is_file():
        with TemporaryDirectory(dir=HOME) as tmp, tarfile.open(archive) as tar:
            tar.extract("qdrant", path=tmp, filter="data")
            (Path(tmp) / "qdrant").replace(BIN)
    return BIN


def environment(port):
    return {
        **{
            key: value
            for key, value in os.environ.items()
            if not key.startswith("QDRANT__")
        },
        "QDRANT__SERVICE__HOST": "127.0.0.1",
        "QDRANT__SERVICE__HTTP_PORT": str(port),
        "QDRANT__SERVICE__GRPC_PORT": str(port + 1),
        "QDRANT__TELEMETRY_DISABLED": "true",
    }


if __name__ == "__main__":
    binary = install()
    work = HOME / "qdrant-data"
    work.mkdir(exist_ok=True)
    os.chdir(work)
    os.execve(
        binary,
        [str(binary)],
        environment(int(os.getenv("RETURNGUARD_QDRANT_PORT", "6333"))),
    )
