"""Slide-state detection on the frame with the speaker box masked out."""
import cv2
import numpy as np
from .media import frames


def mask_box(frame, box, pad=0):
    x, y, w, h = box
    frame[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = 0
    return frame


def detect(path, box, fps, changed=0.003, settle=0.4):
    """Return [(first_frame, BGR image)]. A state starts where the picture leaves the
    previous state; its image is the median of settled frames, which removes codec noise."""
    small = [cv2.cvtColor(cv2.resize(mask_box(f.copy(), box), (640, 360), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2GRAY) for f in frames(path)]
    n, hold = len(small), max(1, round(settle * fps))
    diff = lambda a, b: float((cv2.absdiff(small[a], small[b]) > 20).mean())
    starts, ref, i = [0], min(hold, n - 1), 1
    while i < n:
        if diff(i, ref) > changed and i > starts[-1] + hold:
            j = i                                   # wait for a transition to finish
            while j + hold < n and diff(j, j + hold) > changed:
                j += 1
            if diff(min(j + hold, n - 1), ref) > changed:
                starts.append(i)
                ref = min(j + hold, n - 1)
                i = ref
        i += 1
    want = {}
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else n
        lo = min(s + 2 * hold, e - 1)
        for q in np.unique(np.linspace(lo, max(lo, e - 3), 9).astype(int)):
            want.setdefault(int(q), []).append(k)
    picks = [[] for _ in starts]
    for q, f in enumerate(frames(path)):
        for k in want.get(q, ()):
            picks[k].append(f)
    states = []
    for s, p in zip(starts, picks):
        im = mask_box(np.median(p, 0).astype(np.uint8), box)
        if states:
            im = keep_static(states[-1][1], im)
        states.append((s, im))
    return states, n


def keep_static(prev, cur, block=16, tol=12):
    """Copy blocks that did not really change (only codec noise) from the previous state."""
    d = cv2.absdiff(prev, cur).max(2)
    h, w = d.shape
    out = cur.copy()
    for y in range(0, h, block):
        for x in range(0, w, block):
            if d[y:y + block, x:x + block].max() <= tol:
                out[y:y + block, x:x + block] = prev[y:y + block, x:x + block]
    return out


def regions(prev, cur):
    """Rectangles (x, y, w, h) that turn prev into cur; nearby changes are grouped."""
    m = (prev != cur).any(2).astype(np.uint8)
    if not m.any():
        return []
    g = cv2.dilate(m, np.ones((49, 49), np.uint8))
    out = []
    _, labels = cv2.connectedComponents(g)
    for lab in range(1, labels.max() + 1):
        ys, xs = np.nonzero(m & (labels == lab))
        out.append([int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1])
    return out


def compress(images, quality=101):
    """Per state, a list of (x, y, WebP bytes). The first state is complete; later ones are patches.
    Quality 101 is lossless."""
    enc = lambda im: cv2.imencode(".webp", im, [cv2.IMWRITE_WEBP_QUALITY, quality])[1].tobytes()
    out = [[(0, 0, enc(images[0]))]]
    for prev, cur in zip(images, images[1:]):
        patches = [(x, y, enc(cur[y:y + h, x:x + w])) for x, y, w, h in regions(prev, cur)]
        full = enc(cur)
        out.append([(0, 0, full)] if sum(len(p[2]) for p in patches) >= len(full) else patches)
    return out


def rebuild(states):
    """Inverse of compress."""
    canvas, out = None, []
    for patches in states:
        canvas = None if canvas is None else canvas.copy()
        for x, y, data in patches:
            im = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
            if canvas is None:
                canvas = im
            else:
                canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
        out.append(canvas)
    return out
