#!/usr/bin/env python3
"""Read remote ZIP directory + single entries over HTTP Range requests (pure stdlib, 0 bulk download)."""

import io
import urllib.request
import zipfile


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str) -> None:
        self.url = url
        self.pos = 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=15) as r:
            self.size = int(r.headers["Content-Length"])
            # Follow redirect URL so Range requests go straight to CDN
            self.url = r.geturl()
        self._cache_start = 0
        self._cache = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size - 1, self.pos + n - 1)
        if self._cache_start <= self.pos and end < self._cache_start + len(self._cache):
            off = self.pos - self._cache_start
            data = self._cache[off : off + n]
            self.pos += len(data)
            return data
        # Prefetch tail/small chunks (up to 256 KB) to avoid dozens of tiny requests reading central dir
        fetch_start = self.pos
        fetch_end = min(self.size - 1, max(end, fetch_start + 262144 - 1)) if n <= 262144 else end
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={fetch_start}-{fetch_end}"})
        with urllib.request.urlopen(req, timeout=25) as r:
            buf = r.read()
        self._cache_start = fetch_start
        self._cache = buf
        data = buf[: end - fetch_start + 1]
        self.pos += len(data)
        return data


print("=== AIGIBench README (first 2500 chars) ===")
readme = urllib.request.urlopen("https://huggingface.co/datasets/HorizonTEL/AIGIBench/raw/main/README.md", timeout=15).read().decode("utf-8", "replace")
print(readme[:2500])

print("\n=== INSPECTING REMOTE ZIP: test/FLUX1-dev.zip ===")
url = "https://huggingface.co/datasets/HorizonTEL/AIGIBench/resolve/main/test/FLUX1-dev.zip"
hf = HttpRangeFile(url)
print(f"Remote size: {hf.size/1e6:.1f} MB")
with zipfile.ZipFile(hf) as zf:
    names = [n for n in zf.namelist() if not n.endswith("/")]
    print(f"Total files in ZIP: {len(names)}")
    prefixes = sorted(set("/".join(n.split("/")[:-1]) for n in names))
    print("Folder prefixes:", prefixes[:20])
    print("Sample entries:", names[:8], "...", names[-4:])
