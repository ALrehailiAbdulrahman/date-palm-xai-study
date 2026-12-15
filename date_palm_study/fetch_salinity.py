"""Read the 2005 map of Ivushkin et al. (2019) in a 0.2 degree box around every site, over HTTP range requests.
Writes date_palm_raw/soil_salinity/windows_2005.csv with one row per site and map code."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import tifffile

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "date_palm_raw" / "soil_salinity"
URL = "https://files.isric.org/public/global_soil_salinity/salmap2005/salMap2005-0000000000-{:010d}.tif"
X0, Y0, PX, TILE = -180.00217084365943, 87.949557891721753, 2.2457882102988043e-03, 32768


def unlzw(data):
    """TIFF LZW (most significant bit first, early change)."""
    out, table, width, prev, acc, bits = bytearray(), None, 9, None, 0, 0
    for byte in data:
        acc, bits = (acc << 8) | byte, bits + 8
        if bits < width:
            continue
        bits -= width
        code, acc = acc >> bits, acc & ((1 << bits) - 1)
        if code == 256:
            table, width, prev = [bytes([i]) for i in range(256)] + [b"", b""], 9, None
            continue
        if code == 257:
            break
        if prev is None:
            entry = table[code]
        else:
            entry = table[code] if code < len(table) else prev + prev[:1]
            table.append(prev + entry[:1])
        out += entry
        prev = entry
        width = 9 if len(table) < 511 else 10 if len(table) < 1023 else 11 if len(table) < 2047 else 12
    return bytes(out)


class Remote(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos, self.s, self.cache = url, 0, requests.Session(), {}
        self.size = int(self.s.head(url, timeout=120).headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, o, w=0):
        self.pos = o + (0, self.pos, self.size)[w]
        return self.pos

    def block(self, k, n=262144):
        if k not in self.cache:
            for attempt in range(6):
                try:
                    r = self.s.get(self.url, headers={"Range": f"bytes={k * n}-{min(self.size, (k + 1) * n) - 1}"}, timeout=120)
                    assert r.status_code == 206 and len(r.content) == min(self.size, (k + 1) * n) - k * n
                    self.cache[k] = r.content
                    break
                except (requests.RequestException, AssertionError):
                    if attempt == 5:
                        raise
        return self.cache[k]

    def read(self, size=-1, n=262144):
        end = self.size if size < 0 else min(self.size, self.pos + size)
        if end <= self.pos:
            return b""
        a, b = self.pos // n, (end - 1) // n
        data = b"".join(self.block(k) for k in range(a, b + 1))[self.pos - a * n:end - a * n]
        self.pos = end
        return data

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d
        return len(d)


def main():
    pages, rows = {}, []
    for s in pd.read_csv(HERE / "sites.csv").itertuples():
        c0, c1 = int((s.lon - .1 - X0) / PX), int((s.lon + .1 - X0) / PX)
        r0, r1 = int((Y0 - s.lat - .1) / PX), int((Y0 - s.lat + .1) / PX)
        got = []
        for t in {c0 // TILE, c1 // TILE}:
            if t not in pages:
                pages[t] = tifffile.TiffFile(Remote(URL.format(t * TILE))).pages[0]
                assert pages[t].shape == (TILE, TILE), pages[t].shape
            p = pages[t]
            (th, tw), across = p.tile[::-1], -(-TILE // p.tilewidth)
            for i in range(r0 // th, r1 // th + 1):
                for j in range(max(0, c0 - t * TILE) // tw, min(TILE - 1, c1 - t * TILE) // tw + 1):
                    k = i * across + j
                    fh = p.parent.filehandle
                    fh.seek(p.dataoffsets[k])
                    raw = unlzw(fh.read(p.databytecounts[k]))
                    assert p.compression == 5 and p.dtype == np.int32 and len(raw) == 4 * th * tw, (p.compression, p.dtype, len(raw))
                    a = np.frombuffer(raw, p.parent.byteorder + "i4").reshape(th, tw)
                    if p.predictor == 2:
                        a = np.cumsum(a, axis=1, dtype="i4")
                    rr, cc = np.arange(th) + i * th, np.arange(tw) + j * tw + t * TILE
                    got.append(a[np.ix_((rr >= r0) & (rr <= r1), (cc >= c0) & (cc <= c1))].ravel())
        v = np.concatenate(got)
        assert len(v) == (r1 - r0 + 1) * (c1 - c0 + 1)
        rows += [{"region": s.region, "site": s.site, "code": int(k), "pixels": int(n)} for k, n in zip(*np.unique(v, return_counts=True))]
        print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "windows_2005.csv", index=False)
    print(d.pivot_table(index=["region", "site"], columns="code", values="pixels", fill_value=0).astype(int).to_string())


if __name__ == "__main__":
    main()
