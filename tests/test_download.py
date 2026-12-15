import hashlib
from pathlib import Path

import pytest

from rop.download import fetch


def _src(tmp_path, data=b"hello"):
    p = tmp_path / "src.bin"
    p.write_bytes(data)
    return p, hashlib.md5(data).hexdigest()


def test_fetch_skips_when_checksum_matches(tmp_path):
    src, md5 = _src(tmp_path)
    dest = tmp_path / "out" / "f.bin"
    fetch(src.as_uri(), dest, md5)
    src.unlink()  # a second call must not need the source
    assert fetch(src.as_uri(), dest, md5) == dest


def test_fetch_rejects_bad_checksum(tmp_path):
    src, _ = _src(tmp_path)
    dest = tmp_path / "f.bin"
    with pytest.raises(ValueError):
        fetch(src.as_uri(), dest, "0" * 32)
    assert not dest.exists()
