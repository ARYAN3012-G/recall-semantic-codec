"""Suggest the speaker box: the rectangle around the face whose straight borders stay while slides change."""
import cv2
import numpy as np
from .face import detector
from .media import probe


def sample(path, count):
    """Read evenly spaced frames without decoding every picture to BGR."""
    cap, out = cv2.VideoCapture(str(path)), []
    n = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    want = set(np.linspace(0, n - 1, count).astype(int).tolist())
    for i in range(n):
        if not cap.grab():
            break
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                out.append(f)
    return out


def find_face(pictures):
    """The speaker is the face seen most often in the same place; photos on slides come and go."""
    H, W = pictures[0].shape[:2]
    d, faces = detector((W, H)), []
    for f in pictures:
        r = d.detect(f)[1]
        if r is not None:
            faces += [q[:4] for q in r if q[2] * q[3] > 400]
    if not faces:
        return None
    faces = np.array(faces)
    c, size = faces[:, :2] + faces[:, 2:] / 2, faces[:, 2:].max(1)
    near = np.linalg.norm(c[:, None] - c[None], axis=2) < size[:, None]
    group = near[near.sum(1).argmax()]
    return None if group.sum() < .3 * len(pictures) else np.median(faces[group], 0)


def suggest_box(path, count=40):
    """Return ([x, y, w, h], sure). box is None if no face is found. The user should check the suggestion."""
    _, W, H = probe(path)
    pictures = sample(path, count)
    face = find_face(pictures)
    if face is None:
        return None, False
    x, y, w, h = face
    # A border is a jump between neighbouring pixels that is there in most frames.
    dx = np.mean([cv2.absdiff(f[:, 1:], f[:, :-1]).max(2) > 9 for f in pictures], 0) > .6       # dx[:, k]: between column k and k + 1
    dy = np.mean([cv2.absdiff(f[1:], f[:-1]).max(2) > 9 for f in pictures], 0) > .6
    wide = lambda m, ax: m | np.roll(m, 1, ax)                                                      # allow a border that is blurred over two pixels
    cv, ch = np.cumsum(np.pad(wide(dx, 1), ((1, 0), (0, 0))), 0), np.cumsum(np.pad(wide(dy, 0), ((0, 0), (1, 0))), 1)
    lo = lambda a, b: range(max(0, int(a)), max(1, int(b)))
    side = lambda p, last: p <= 0 or p >= last                                                       # the edge of the picture also counts
    V = lambda p, a, b: .9 if side(p, W) else (cv[b, p - 1] - cv[a, p - 1]) / (b - a)
    U = lambda p, a, b: .9 if side(p, H) else (ch[p - 1, b] - ch[p - 1, a]) / (b - a)
    ya, yb, xa, xb = max(0, int(y)), min(H, int(y + h)), max(0, int(x)), min(W, int(x + w))
    best = lambda ps, f: sorted(ps, key=f, reverse=True)[:14]
    L = best(lo(x - 4 * w, x - .15 * w + 1), lambda p: V(p, ya, yb)) + ([0] if x < 4 * w else [])
    R = best(range(int(x + 1.15 * w), min(W, int(x + 5 * w)) + 1), lambda p: V(p, ya, yb)) + ([W] if x + 5 * w > W else [])
    T = best(lo(y - 2 * h, y + 1), lambda p: U(p, xa, xb)) + ([0] if y < 2 * h else [])
    B = best(range(min(H, int(y + 1.1 * h)), min(H, int(y + 4 * h)) + 1), lambda p: U(p, xa, xb)) + ([H] if y + 4 * h > H else [])
    top, box = 0, None
    for x0 in L:
        for x1 in R:
            for y0 in T:
                for y1 in B:
                    s = sorted((V(x0, y0, y1), V(x1, y0, y1), U(y0, x0, x1), U(y1, x0, x1)))
                    s = s[0] + .5 * sum(s) / 4
                    if s > top:
                        top, box = s, (x0, y0, x1, y1)
    if box is None or top < .6:                                                                      # no clear borders: head and shoulders
        box = (max(0, int(x - .8 * w)), max(0, int(y - .5 * h)), min(W, int(x + 1.8 * w)), min(H, int(y + 2 * h)))
    return [int(box[0]), int(box[1]), int(box[2] - box[0]), int(box[3] - box[1])], bool(top >= .6)
