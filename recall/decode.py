"""Decoder: .recall package -> video. It opens the package and the shared models, nothing else."""
import json
import os
import tempfile
import time
import zipfile
import cv2
import numpy as np
from . import motion, slides
from .media import VideoWriter


def load(path):
    z = zipfile.ZipFile(path)
    man = json.loads(z.read("manifest.json"))
    if man.get("format") != "recall" or man["version"] != 1:
        raise ValueError("unsupported package")
    return z, man


def place(slide, patch, box, ring=2):
    """Put the speaker box on the slide. The encoder's box includes a small safety ring that can
    hold pixels of the slide shown in the reference image, so the ring is filled from the current slide."""
    x, y, w, h = box
    H, W = slide.shape[:2]
    f = slide.copy()
    f[y:y + h, x:x + w] = patch
    if x > 0: f[y:y + h, x:x + ring] = f[y:y + h, x - 1:x]
    if x + w < W: f[y:y + h, x + w - ring:x + w] = f[y:y + h, x + w:x + w + 1]
    if y > 0: f[y:y + ring, x:x + w] = f[y - 1:y, x:x + w]
    if y + h < H: f[y + h - ring:y + h, x:x + w] = f[y + h:y + h + 1, x:x + w]
    return f


def decode(package, out, portrait, limit=None, progress=None):
    from . import face
    t0 = time.time()
    z, man = load(package)
    img = lambda n: cv2.imdecode(np.frombuffer(z.read(n), np.uint8), 1)
    n = min(man["frames"], limit or man["frames"])
    x, y, w, h = man["layout"]["speaker_box"]
    sq = man["layout"]["face_square"]
    ref = img(man["speaker"]["reference"])
    mo, _ = motion.read(z.read(man["speaker"]["motion"]))
    pictures = slides.rebuild([[(px, py, z.read(f)) for f, px, py in s["patches"]] for s in man["slides"]])
    states = list(zip([s["start"] for s in man["slides"]], pictures))
    frozen, k = 0, 0
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "a.opus")
        open(a, "wb").write(z.read(man["speech"]))
        v = VideoWriter(out, man["size"], man["fps"], a)
        gen = portrait.render(portrait.source(face.crop(ref, sq)), mo[:n], sq[2], stitch=False)
        for i in range(n):
            while k + 1 < len(states) and states[k + 1][0] <= i:
                k += 1
            box = ref
            if gen is not None:
                try:
                    box = face.paste(ref, next(gen), sq)
                except (RuntimeError, StopIteration):      # show the still image and count it
                    gen = None
            frozen += gen is None
            v.write(place(states[k][1], box, (x, y, w, h)))
            if progress and i % 10 == 0:
                progress((i + 1) / n)
        v.close()
    s = time.time() - t0
    return dict(frames=n, frozen_frames=frozen, seconds=round(s, 1), real_time_factor=round(s / (n / man["fps"]), 2))
