"""Minimal TFRecord reader/writer (no TensorFlow). Format: uint64 len, uint32 crc(len), data, uint32 crc(data).
CRCs are not verified when reading (WOD files are from Google's bucket); the writer is for tests only."""
from __future__ import annotations

import struct
from typing import Iterator


def read_records(path: str) -> Iterator[bytes]:
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if not head:
                return
            if len(head) < 12:
                raise IOError(f"truncated record header in {path}")
            (n,) = struct.unpack("<Q", head[:8])
            data = f.read(n)
            if len(data) < n:
                raise IOError(f"truncated record in {path}")
            f.read(4)
            yield data


def _masked_crc(data: bytes) -> int:
    try:
        import crc32c  # type: ignore

        crc = crc32c.crc32c(data)
    except ImportError:  # tests only; readers don't check
        crc = 0
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def write_records(path: str, records) -> None:
    with open(path, "wb") as f:
        for r in records:
            n = struct.pack("<Q", len(r))
            f.write(n + struct.pack("<I", _masked_crc(n)) + r + struct.pack("<I", _masked_crc(r)))
