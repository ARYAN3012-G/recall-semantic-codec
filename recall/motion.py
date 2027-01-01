"""Compact motion stream.

Mouth shape is stored for every frame (it must follow the speech). Head pose and the rest of
the expression are stored only at the samples chosen by the allocator, SAMPLE bytes each."""
import struct
import zlib
import numpy as np
from .face import LIP, REST

LIPK, EXPK, SAMPLE = 6, 10, 18                       # 2-byte frame index + 6 pose + 10 expression bytes
_lip = np.array([6 + 3 * k + d for k in LIP for d in range(3)])
_rest = np.array([6 + 3 * k + d for k in REST for d in range(3)])


def _pca(x, k):
    mu = x.mean(0)
    return mu, np.linalg.svd(x - mu, full_matrices=False)[2][:k]


def _q(x):
    lo, hi = x.min(0), x.max(0)
    st = np.maximum((hi - lo) / 255, 1e-7)
    return lo.astype(np.float32), st.astype(np.float32), np.clip(np.round((x - lo) / st), 0, 255).astype(np.uint8)


class Motion:
    """Quantised motion of one clip, from which a stream with any sample set can be written."""

    def __init__(self, m):
        self.n = len(m)
        self.lmu, self.lb = (a.astype(np.float16) for a in _pca(m[:, _lip], LIPK))
        self.emu, self.eb = (a.astype(np.float16) for a in _pca(m[:, _rest], EXPK))
        self.llo, self.lst, self.lq = _q((m[:, _lip] - self.lmu) @ self.lb.T.astype(np.float32))
        pose_exp = np.concatenate([m[:, :6], (m[:, _rest] - self.emu) @ self.eb.T.astype(np.float32)], 1)
        self.slo, self.sst, self.sq = _q(pose_exp)
        d = np.diff(self.lq.astype(np.int16), axis=0, prepend=0).astype(np.uint8)
        self.lz = zlib.compress(d.T.tobytes(), 9)
        self.head = struct.pack("<4sHI", b"RCM1", self.n, len(self.lz)) + b"".join(
            a.tobytes() for a in (self.lmu, self.lb, self.llo, self.lst, self.emu, self.eb, self.slo, self.sst))

    def size(self, k):
        return len(self.head) + len(self.lz) + SAMPLE * k

    def write(self, idx):
        idx = np.asarray(sorted(idx), np.uint16)
        return self.head + self.lz + idx.astype("<u2").tobytes() + self.sq[idx].tobytes()


def read(buf):
    """Return (T x 69 motion, sample indices)."""
    magic, n, nl = struct.unpack_from("<4sHI", buf)
    if magic != b"RCM1":
        raise ValueError("not a Recall motion stream")
    o = 10

    def take(shape, t):
        nonlocal o
        a = np.frombuffer(buf, t, int(np.prod(shape)), o).reshape(shape)
        o += a.nbytes
        return a.astype(np.float32) if a.dtype != np.uint8 else a
    f2, f4 = np.float16, np.float32
    lmu, lb, llo, lst = take((18,), f2), take((LIPK, 18), f2), take((LIPK,), f4), take((LIPK,), f4)
    emu, eb, slo, sst = take((45,), f2), take((EXPK, 45), f2), take((6 + EXPK,), f4), take((6 + EXPK,), f4)
    d = np.frombuffer(zlib.decompress(buf[o:o + nl]), np.uint8).reshape(LIPK, n).T
    o += nl
    lq = np.cumsum(d, 0, dtype=np.uint8)
    k = (len(buf) - o) // SAMPLE
    idx = np.frombuffer(buf, "<u2", k, o).astype(int)
    s = np.frombuffer(buf, np.uint8, k * (6 + EXPK), o + 2 * k).reshape(k, -1) * sst + slo
    t = np.arange(n)
    s = np.stack([np.interp(t, idx, c) for c in s.T], 1)
    m = np.zeros((n, 69), np.float32)
    m[:, :6], m[:, _rest], m[:, _lip] = s[:, :6], s[:, 6:] @ eb + emu, (lq * lst + llo) @ lb + lmu
    return m, idx
