"""Install only fully verified public artifacts, with one bounded retry."""

import hashlib
from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def download(url, dest, expected):
    if valid(dest, expected):
        return
    print("Fetching", dest.name, flush=True)
    for attempt in (1, 2):
        try:
            with TemporaryDirectory(dir=dest.parent) as tmp:
                part = Path(tmp) / dest.name
                with urlopen(url, timeout=180) as response, part.open("wb") as stream:
                    copyfileobj(response, stream, length=1024 * 1024)
                if not valid(part, expected):
                    raise ValueError("Checksum mismatch")
                part.replace(dest)
                return
        except (OSError, HTTPException, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError(
                    f"Could not verify {dest.name} after two attempts"
                ) from exc
            print("Retrying", dest.name, type(exc).__name__, flush=True)
