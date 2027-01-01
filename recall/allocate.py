"""Choose which motion samples to store.

uniform         evenly spaced samples
reconstruction  greedy: largest error reduction per byte
semantic        the same loop with each frame's error multiplied by its semantic importance

Every sample costs the same number of bytes, so error reduction per sample equals error
reduction per byte. The preview is made in keypoint space, not by rendering pixels."""
import heapq
import numpy as np

EXP_GAIN = 3.0        # eye and brow motion is small in distance but easy to see
VELOCITY = 0.5        # weight of the discontinuity term
CANDIDATES = 7        # single positions tried in each gap
GROUPS = (2, 3, 5, 8, 13)


def features(motion, kp):
    """Per-frame keypoint positions without the mouth, plus amplified expression values."""
    from .face import REST
    p, y, r = np.radians(motion[:, :3]).T
    one, o = np.ones_like(p), np.zeros_like(p)
    m = lambda *a: np.stack(a, -1).reshape(-1, 3, 3)
    rx = m(one, o, o, o, np.cos(p), -np.sin(p), o, np.sin(p), np.cos(p))
    ry = m(np.cos(y), o, np.sin(y), o, one, o, -np.sin(y), o, np.cos(y))
    rz = m(np.cos(r), -np.sin(r), o, np.sin(r), np.cos(r), o, o, o, one)
    rot = (rz @ ry @ rx).transpose(0, 2, 1)
    e = motion[:, 6:].reshape(-1, 21, 3)
    x = (kp @ rot + e) * motion[:, 5, None, None]
    x[..., :2] += motion[:, None, 3:5]
    return np.concatenate([x[:, REST, :2].reshape(len(x), -1), EXP_GAIN * e[:, REST].reshape(len(x), -1)], 1).astype(np.float64)


def frame_error(x, xh):
    """Squared position error plus discontinuity for every frame."""
    d = x - xh
    v = np.diff(d, axis=0, prepend=d[:1])
    return (d ** 2).mean(1) + VELOCITY * (v ** 2).mean(1)


def _gap(x, w, a, b):
    if b - a < 2:
        return 0.0
    u = np.linspace(0, 1, b - a + 1)[:, None]
    return float((w[a:b + 1] * frame_error(x[a:b + 1], x[a] * (1 - u) + x[b] * u)).sum())


def uniform(n, k):
    return sorted(set(np.linspace(0, n - 1, k).round().astype(int).tolist()))


def greedy(x, w, k):
    """Return (sorted sample frames, log of every decision).

    For each gap we try single samples and small evenly spaced groups. Groups matter: one
    sample in a long gap can fail to help although two or three together help a lot."""
    n = len(x)
    heap, log, chosen = [], [], {0, n - 1}

    def push(a, b, err):
        if b - a < 2:
            return
        u = np.linspace(0, 1, b - a + 1)[:, None]
        worst = a + int(np.argmax(w[a:b + 1] * frame_error(x[a:b + 1], x[a] * (1 - u) + x[b] * u)))
        trials = {(int(q),) for q in np.linspace(a, b, CANDIDATES + 2)[1:-1].round()} | {(worst,)}
        trials |= {tuple(sorted({int(q) for q in np.linspace(a, b, g + 2)[1:-1].round()})) for g in GROUPS}
        best = None
        for t in trials:
            if t[0] <= a or t[-1] >= b:
                continue
            e = [_gap(x, w, p, q) for p, q in zip((a, *t), (*t, b))]
            gain = (err - sum(e)) / len(t)
            if best is None or gain > best[0]:
                best = (gain, t, e)
        if best:
            heapq.heappush(heap, (-best[0], a, b, best[1], best[2]))
    total = _gap(x, w, 0, n - 1)
    push(0, n - 1, total)
    while len(chosen) < k and heap:
        gain, a, b, t, e = heapq.heappop(heap)
        if len(chosen) + len(t) > k:                    # the group no longer fits: fall back to its middle sample
            t = (t[len(t) // 2],)
            e = [_gap(x, w, a, t[0]), _gap(x, w, t[0], b)]
        chosen.update(t)
        total += gain * len(t)
        log.append(dict(frames=list(t), reduction_per_sample=round(-gain, 6), remaining=round(total, 6)))
        for (p, q), v in zip(zip((a, *t), (*t, b)), e):
            push(p, q, v)
    return sorted(chosen), log


def choose(method, x, importance, k):
    if method == "uniform":
        return uniform(len(x), k), []
    return greedy(x, importance if method == "semantic" else np.ones(len(x)), k)
