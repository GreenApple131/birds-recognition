"""Read single members of a huge ZIP over HTTP Range requests.

A ZIP keeps its table of contents (central directory) at the END of the file, with the byte
offset of every member. So: read the tail, look the member up, request only its bytes.
1200 clips of freefield1010 cost ~1 GB of traffic instead of the 5.8 GB archive.
"""

import io
import struct
import zipfile
import zlib
from collections.abc import Callable

FetchRange = Callable[[int, int], bytes]  # (start, end inclusive) -> bytes

_LOCAL_HEADER = struct.Struct("<4s5H3I2H")  # fixed part of a local file header, 30 bytes


class _RangeFile(io.RawIOBase):
    """Read-only seekable file over a range getter: enough for zipfile's directory parser."""

    def __init__(self, fetch: FetchRange, size: int) -> None:
        self._fetch = fetch
        self._size = size
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = base + offset
        return self._pos

    def readinto(self, buffer) -> int:
        length = min(len(buffer), self._size - self._pos)
        if length <= 0:
            return 0
        data = self._fetch(self._pos, self._pos + length - 1)
        buffer[: len(data)] = data
        self._pos += len(data)
        return len(data)


class RemoteZip:
    def __init__(self, fetch: FetchRange, size: int) -> None:
        self._fetch = fetch
        self._size = size
        reader = io.BufferedReader(_RangeFile(fetch, size), buffer_size=1 << 20)
        with zipfile.ZipFile(reader) as archive:
            self._members = {info.filename: info for info in archive.infolist()}

    def names(self) -> list[str]:
        return list(self._members)

    def read(self, name: str) -> bytes:
        """One member, decompressed and checked against the archive's CRC-32."""
        info = self._members[name]
        # local header: 30 fixed bytes + name + extra; its extra may be longer than the central
        # one, so ask for a little more than needed and get everything in one request
        slack = _LOCAL_HEADER.size + len(info.filename.encode()) + 1024
        end = min(info.header_offset + slack + info.compress_size, self._size) - 1
        blob = self._fetch(info.header_offset, end)
        signature, *_, name_len, extra_len = _LOCAL_HEADER.unpack_from(blob)
        if signature != b"PK\x03\x04":
            raise zipfile.BadZipFile(f"no local header for {name}")
        start = _LOCAL_HEADER.size + name_len + extra_len
        data = blob[start : start + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, wbits=-15)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise NotImplementedError(f"compression {info.compress_type}")
        if zlib.crc32(data) != info.CRC:
            raise zipfile.BadZipFile(f"CRC mismatch in {name}")
        return data
