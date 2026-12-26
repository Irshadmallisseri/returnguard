import hashlib
import io

import pytest

from ops import download


@pytest.mark.parametrize("second", [b"complete", b"bad"])
def test_download_retry_is_atomic(tmp_path, monkeypatch, second):
    dest = tmp_path / "example"
    dest.write_bytes(b"existing")
    digest = hashlib.sha256(b"complete").hexdigest()
    responses = iter([b"truncated", second])
    monkeypatch.setattr(
        download, "urlopen", lambda url, timeout: io.BytesIO(next(responses))
    )
    if second == b"bad":
        with pytest.raises(RuntimeError):
            download.download("https://example.invalid/", dest, digest)
        assert dest.read_bytes() == b"existing"
    else:
        download.download("https://example.invalid/", dest, digest)
        assert dest.read_bytes() == second
        download.download("https://example.invalid/", dest, digest)
    assert list(tmp_path.iterdir()) == [dest]
