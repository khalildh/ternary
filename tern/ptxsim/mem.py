"""Address spaces of the simulator.

Generic (64-bit) addresses: the global space is mapped one-to-one (a global address is its generic
address, as on the GPU); the shared, local and const spaces sit in windows of their own:

    0x7000_0000_0000 ...   global: the launch's buffers and the module's .global variables
    0x6000_0000_0000 + a   local address a (per thread)
    0x5000_0000_0000 + a   shared address a (per block)
    0x4000_0000_0000 + a   const address a

Space-specific addresses of .shared and .local variables start at 0x1000 and 0x40000 (not at 0, so a
pointer of the wrong space faults instead of aliasing). Every variable and buffer is its own region
with a gap after it; an access must lie inside one region and be aligned to its size."""

import numpy as np

GLOBAL_BASE = 0x7000_0000_0000
SHARED_WIN = 0x5000_0000_0000
LOCAL_WIN = 0x6000_0000_0000
CONST_WIN = 0x4000_0000_0000
WIN_SHIFT = 44
SHARED_START = 0x1000
LOCAL_START = 0x40000
CONST_START = 0x1000
GAP = 256

WINDOW_OF = {7: "global", 6: "local", 5: "shared", 4: "const"}
WINDOW_BASE = {"global": 0, "local": LOCAL_WIN, "shared": SHARED_WIN, "const": CONST_WIN}


class Fault(Exception):
    """An error raised while executing an instruction; `pos` is the index of the offending lane in
    the instruction's lane group (or None)."""

    def __init__(self, msg, pos=None, tid=None):
        super().__init__(msg)
        self.msg, self.pos, self.tid = msg, pos, tid


class Region:
    __slots__ = ("base", "size", "arr", "label", "col0", "views")

    def __init__(self, base, size, arr, label, col0=0):
        self.base, self.size, self.arr, self.label, self.col0 = base, size, arr, label, col0
        self.views = {}

    def view(self, dt):
        v = self.views.get(dt)
        if v is None:
            it = np.dtype(dt).itemsize
            n = self.arr.size - self.arr.size % it
            v = self.views[dt] = self.arr[:n].view(dt)
        return v


class Space:
    """Regions of one state space. kind: 'flat' (one array per region), 'block' or 'thread' (one
    2-D array [rows, stride] for the space, a row per block / thread of the wave)."""

    def __init__(self, name, kind):
        self.name, self.kind = name, kind
        self.regions = []
        self.rows = None        # thread -> row (block index or thread index), for 'block' / 'thread'
        self.arr = None         # [rows, stride] uint8, for 'block' / 'thread'
        self.stride = 0
        self.views = {}

    def add(self, r):
        self.regions.append(r)

    def finish(self):
        self.regions.sort(key=lambda r: r.base)
        self.bases = np.array([r.base for r in self.regions], np.uint64)
        self.ends = np.array([r.base + r.size for r in self.regions], np.uint64)
        self.views = {}

    def view(self, dt):
        v = self.views.get(dt)
        if v is None:
            v = self.views[dt] = self.arr.reshape(-1).view(dt)
        return v

    def describe(self, a):
        a = int(a)
        if not self.regions:
            return f"there is no {self.name} memory in this launch"
        k = int(np.searchsorted(self.bases, np.uint64(a), "right")) - 1
        near = []
        if k >= 0:
            r = self.regions[k]
            near.append(f"{a - r.base} bytes past the start of {r.label} ({r.size} bytes at 0x{r.base:x})")
        if k + 1 < len(self.regions):
            r = self.regions[k + 1]
            near.append(f"{r.base - a} bytes before {r.label} (at 0x{r.base:x})")
        return "; ".join(near) if near else ""

    def locate(self, a, nbytes, what):
        """a: uint64 address array of the lanes. Returns [(sel, region, off)]: sel is None (every lane)
        or an index array into the lanes; off the byte offsets (int64) in the region."""
        if not self.regions:
            raise Fault(f"{what} at 0x{int(a[0]):x}: there is no {self.name} memory in this launch", 0)
        mn, mx = a.min(), a.max()
        k = int(np.searchsorted(self.bases, mn, "right")) - 1
        if k >= 0 and int(mx) <= int(self.ends[k]) - nbytes:
            r = self.regions[k]
            return [(None, r, (a - np.uint64(r.base)).astype(np.int64))]
        ks = np.searchsorted(self.bases, a, "right").astype(np.int64) - 1
        kc = np.maximum(ks, 0)
        bad = (ks < 0) | (a > self.ends[kc] - np.uint64(nbytes)) | (self.ends[kc] < np.uint64(nbytes))
        if bad.any():
            j = int(np.argmax(bad))
            raise Fault(f"{what} of {nbytes} bytes at {self.name} address 0x{int(a[j]):x} is out of bounds: "
                        + self.describe(a[j]), j)
        out = []
        for k in np.unique(ks):
            sel = np.flatnonzero(ks == k)
            r = self.regions[int(k)]
            out.append((sel, r, (a[sel] - np.uint64(r.base)).astype(np.int64)))
        return out


def region_label(name, space):
    return f"{space} variable {name}"
