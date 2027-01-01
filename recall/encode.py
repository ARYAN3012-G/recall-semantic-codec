"""Encoder: lecture video -> .recall package."""
import io
import json
import os
import tempfile
import time
import zipfile
import cv2
import numpy as np
from . import __version__, allocate, importance, slides
from .media import audio, ffmpeg, frames, probe
from .motion import Motion


class BudgetTooSmall(ValueError):
    def __init__(self, budget, need):
        super().__init__(f"Budget {budget} B is too small: slides, speech and mouth motion need at least {need} B. Nothing was dropped.")
        self.need = need


def transcribe(path, model="small.en"):
    from faster_whisper import WhisperModel
    m = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=8)
    seg, _ = m.transcribe(str(path), word_timestamps=True)
    return [dict(w=w.word.strip(), s=round(w.start, 2), e=round(w.end, 2)) for s in seg for w in s.words]


def analyse(path, box, portrait, pad=2, speech_kbps=16, slide_quality=101):
    """Everything that does not depend on the budget or the allocation method."""
    from . import face
    T, t0 = {}, time.time()

    def lap(k):
        nonlocal t0
        T[k] = round(time.time() - t0, 2)
        t0 = time.time()
    fps, W, H = probe(path)
    x, y, w, h = box
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    box = [x0, y0, x1 - x0, y1 - y0]
    states, n = slides.detect(path, box, fps); lap("slides")
    words = transcribe(path); lap("transcript")
    pcm = audio(path)
    with tempfile.TemporaryDirectory() as d:
        o = os.path.join(d, "a.opus")
        ffmpeg("-i", path, "-vn", "-ac", 1, "-c:a", "libopus", "-b:a", f"{speech_kbps}k", "-application", "voip", o)
        opus = open(o, "rb").read()
        opus_s = len(audio(o)) / 16000
    lap("speech")
    B = [f[y0:y1, x0:x1].copy() for f in frames(path)]
    sq = face.face_square(B)
    crops = [face.crop(b, sq) for b in B]
    m = portrait.motion(crops); lap("motion")
    ref = int(np.argmin((np.abs(m - np.median(m, 0)) / (m.std(0) + 1e-6)).mean(1)))
    webp = lambda im, q: cv2.imencode(".webp", im, [cv2.IMWRITE_WEBP_QUALITY, q])[1].tobytes()
    images = [im for _, im in states]
    slide_files = slides.compress(images, slide_quality)
    ref_file = webp(B[ref], 92)
    kp = portrait.source(face.crop(cv2.imdecode(np.frombuffer(ref_file, np.uint8), 1), sq))[1].cpu().numpy()[0]
    w, parts = importance.score(n, fps, [s for s, _ in states], words, pcm)
    back = slides.rebuild(slide_files)
    psnr = min(cv2.PSNR(i, j) for i, j in zip(images, back))
    exact = all(np.array_equal(i, j) for i, j in zip(images, back))
    checks = dict(slides_lossless=bool(exact), slides_min_psnr=round(min(psnr, 99), 1), slide_states=len(states),
                  transitions_in_order=all(a[0] < b[0] for a, b in zip(states, states[1:])),
                  speech_duration_error_s=round(abs(opus_s - len(pcm) / 16000), 3))
    if (slide_quality > 100 and not exact) or psnr < 30 or checks["speech_duration_error_s"] > 0.25:
        raise RuntimeError(f"validation failed: {checks}")
    lap("assets")
    return dict(fps=fps, size=[W, H], n=n, box=box, square=sq, starts=[int(s) for s, _ in states], slides=slide_files, slide_images=images,
                opus=opus, ref=ref_file, ref_frame=ref, words=words, motion=m, kp=kp, importance=w, parts=parts, checks=checks, timing=T)


def _zip(a, motion_bytes):
    man = dict(format="recall", version=1, encoder=__version__, fps=a["fps"], size=a["size"], frames=a["n"],
               layout=dict(speaker_box=a["box"], face_square=a["square"]),
               slides=[dict(start=s, patches=[[f"slides/{i}_{j}.webp", x, y] for j, (x, y, _) in enumerate(p)])
                       for i, (s, p) in enumerate(zip(a["starts"], a["slides"]))],
               speech="speech.opus", speaker=dict(reference="ref.webp", motion="motion.bin"),
               transcript=dict(text=" ".join(w["w"] for w in a["words"]), start_cs=[round(w["s"] * 100) for w in a["words"]]))
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        def add(name, data, comp=zipfile.ZIP_STORED):
            z.writestr(zipfile.ZipInfo(name, (2027, 1, 1, 0, 0, 0)), data, comp, 9)
        add("manifest.json", json.dumps(man, separators=(",", ":"), ensure_ascii=False).encode(), zipfile.ZIP_DEFLATED)
        for i, p in enumerate(a["slides"]):
            for j, (_, _, data) in enumerate(p):
                add(f"slides/{i}_{j}.webp", data)
        add("speech.opus", a["opus"])
        add("ref.webp", a["ref"])
        add("motion.bin", motion_bytes)
    return b.getvalue()


def pack(a, budget, method="semantic"):
    """Return (package bytes, log). The package never exceeds the budget."""
    t = time.time()
    mo = Motion(a["motion"])
    base = len(_zip(a, mo.write([0, a["n"] - 1])))
    if base > budget:
        raise BudgetTooSmall(budget, base)
    from .motion import SAMPLE
    k = min(a["n"], 2 + (budget - base) // SAMPLE)
    x = allocate.features(a["motion"], a["kp"])
    idx, steps = allocate.choose(method, x, a["importance"], k)
    data = _zip(a, mo.write(idx))
    assert len(data) <= budget
    sizes = dict(slides=sum(len(d) for p in a["slides"] for _, _, d in p), speech=len(a["opus"]), reference=len(a["ref"]),
                 mouth_motion=mo.size(0), motion_samples=SAMPLE * len(idx))
    sizes["manifest_and_container"] = len(data) - sum(sizes.values())
    return data, dict(method=method, budget=budget, minimum=base, total=len(data), bytes=sizes, samples=idx, steps=steps,
                      checks=a["checks"], timing=dict(a["timing"], allocation=round(time.time() - t, 2)))
