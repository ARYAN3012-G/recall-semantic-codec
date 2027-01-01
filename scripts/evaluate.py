"""Evaluate one clip: allocation methods at equal size, and Recall against H.264 / AV1.

    python scripts/evaluate.py CLIP [CLIP ...]      (needs runs/analysis/CLIP.pkl, runs/base/)
Writes results/CLIP.json, runs/out/CLIP.recall, runs/out/CLIP.mp4"""
import io, json, pickle, re, sys, tempfile, time, zipfile
from pathlib import Path
import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from recall import allocate, face, motion, slides
from recall.decode import decode
from recall.encode import BudgetTooSmall, pack, transcribe
from recall.face import LIP
from recall.media import frames

STEP, EXTRAS = 5, (500, 1000, 2000, 4000)
RUNS, RES = ROOT / "runs", ROOT / "results"
SFACE = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"


def wer(ref, hyp):
    a, b = ([t for t in re.sub(r"[^\w' ]", " ", x.lower()).split()] for x in (ref, hyp))
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1] / max(1, len(a))


def minimum(a):
    try:
        pack(a, 1)
    except BudgetTooSmall as e:
        return e.need


def identity(ref, crops):
    """Mean cosine similarity of SFace embeddings (same person is usually above 0.363)."""
    p = Path.home() / ".cache" / "recall" / "sface.onnx"
    if not p.exists():
        import urllib.request
        urllib.request.urlretrieve(SFACE, p)
    rec, det = cv2.FaceRecognizerSF.create(str(p), ""), face.detector((320, 320))

    def emb(c):
        c = cv2.resize(c, (320, 320))
        r = det.detect(c)[1]
        return None if r is None else rec.feature(rec.alignCrop(c, max(r, key=lambda q: q[2] * q[3]))).copy()
    s = [rec.match(x, y, cv2.FaceRecognizerSF_FR_COSINE) for x, y in ((emb(i), emb(j)) for i, j in zip(ref, crops))
         if x is not None and y is not None]
    return round(float(np.mean(s)), 3)


def face_scores(a, m0, m1, imp):
    """Pose error in degrees and mouth keypoint error, re-measured from rendered pixels."""
    pose = np.abs(m0[:, :3] - m1[:, :3]).mean(1)
    l0, l1 = (m[:, 6:].reshape(-1, 21, 3)[:, LIP] for m in (m0, m1))
    mouth = np.linalg.norm(l0 - l1, axis=2).mean(1) * 1e3
    hi = imp >= np.quantile(imp, .75)
    return dict(pose_deg=round(float(pose.mean()), 3), pose_deg_important=round(float(pose[hi].mean()), 3),
                mouth=round(float(mouth.mean()), 2))


def sync(m0, m1, fps, reach=8):
    """Lag (ms) that best aligns mouth movement with the original, and the correlation there."""
    f = lambda m: m[:, 6:].reshape(-1, 21, 3)[:, LIP].reshape(len(m), -1)
    x, y = f(m0) - f(m0).mean(0), f(m1) - f(m1).mean(0)
    b = np.linalg.svd(x, full_matrices=False)[2][0]
    x, y = x @ b, y @ b
    c = {k: np.corrcoef(x[reach:-reach], y[reach + k:len(y) - reach + k])[0, 1] for k in range(-reach, reach + 1)}
    k = max(c, key=c.get)
    return round(1000 * k / fps), round(float(c[k]), 3)


def video_scores(path, a, orig, m0, P):
    x, y, w, h = a["box"]
    ss, cr = [], []
    for i, f in enumerate(frames(path)):
        if i >= a["n"]:
            break
        cr.append(face.crop(f[y:y + h, x:x + w].copy(), a["square"]))
        if i % 50 == 25:
            g = [cv2.cvtColor(slides.mask_box(q.copy(), a["box"]), 6) for q in (orig[i], f)]
            ss.append(structural_similarity(*g))
    m1 = P.motion(cr)
    n = min(len(m0), len(m1))
    lag, corr = sync(m0[:n], m1[:n], a["fps"])
    jerk = lambda m: np.abs(np.diff(m[:n, :5], 2, axis=0)).mean()
    still = [cv2.absdiff(p, q).max() == 0 for p, q in zip(cr, cr[1:])]
    return dict(slide_ssim=round(float(np.mean(ss)), 4), **face_scores(a, m0[:n], m1[:n], a["importance"][:n]),
                lip_lag_ms=lag, lip_correlation=corr, jitter_vs_original=round(float(jerk(m1) / jerk(m0)), 2),
                frozen_s=round(sum(still) / a["fps"], 2)), cr


def run(name, P):
    t0 = time.time()
    a = pickle.load(open(RUNS / "analysis" / f"{name}.pkl", "rb"))
    R = dict(clip=name, seconds=round(a["n"] / a["fps"], 1), encoder_s=a["timing"], checks=a["checks"])
    x, need, imp = allocate.features(a["motion"], a["kp"]), minimum(a), a["importance"]
    hi = imp >= np.quantile(imp, .75)
    R["minimum_bytes"], R["allocation"], packs = need, [], {}
    for extra in EXTRAS:
        for m in ("uniform", "reconstruction", "semantic"):
            d, log = pack(a, need + extra, m)
            mo, idx = motion.read(zipfile.ZipFile(io.BytesIO(d)).read("motion.bin"))
            e = allocate.frame_error(x, allocate.features(mo, a["kp"])) * 1e3
            R["allocation"].append(dict(extra=extra, method=m, bytes=len(d), samples=len(idx), error=round(e.mean(), 4),
                                        weighted=round((e * imp).mean(), 4), important=round(e[hi].mean(), 4)))
            packs[extra, m] = d, log, mo
    (RUNS / "out").mkdir(exist_ok=True)
    pkg = RUNS / "out" / f"{name}.recall"
    pkg.write_bytes(packs[1000, "semantic"][0])
    json.dump(packs[1000, "semantic"][1], open(str(pkg) + ".log.json", "w"))

    orig = list(frames(ROOT / "clips" / "originals" / f"{name}.mp4"))
    bx, by, bw, bh = a["box"]
    c0 = [face.crop(f[by:by + bh, bx:bx + bw], a["square"]) for f in orig]
    ids = np.arange(0, a["n"], STEP)
    ref = cv2.imdecode(np.frombuffer(a["ref"], np.uint8), 1)
    src = P.source(face.crop(ref, a["square"]))
    R["rendered_methods"] = {}
    for m in ("uniform", "reconstruction", "semantic"):
        im = [face.crop(face.paste(ref, g, a["square"]), a["square"]) for g in P.render(src, packs[1000, m][2][ids], a["square"][2], stitch=False)]
        R["rendered_methods"][m] = face_scores(a, a["motion"][ids], P.motion(im), imp[ids])
    print(name, "methods", R["rendered_methods"], round(time.time() - t0), "s", flush=True)

    torch.cuda.reset_peak_memory_stats()
    R["decoder"] = decode(pkg, RUNS / "out" / f"{name}.mp4", P)
    R["decoder"]["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    s, cr = video_scores(RUNS / "out" / f"{name}.mp4", a, orig, a["motion"], P)
    pick = list(range(0, a["n"], 40))
    idn = lambda cs: identity([c0[i] for i in pick], [cs[i] for i in pick])
    R["systems"] = [dict(system="recall lossless slides", bytes=pkg.stat().st_size, identity=idn(cr), **s)]
    q = slides.compress(a["slide_images"], 90)
    small = len(pack(dict(a, slides=q), need + 1000)[0])
    st, k, ss = slides.rebuild(q), 0, []
    for i in range(25, a["n"], 50):
        k = max(j for j, v in enumerate(a["starts"]) if v <= i)
        ss.append(structural_similarity(*(cv2.cvtColor(slides.mask_box(v.copy(), a["box"]), 6) for v in (orig[i], st[k]))))
    R["systems"].append(dict(R["systems"][0], system="recall compact slides (q90)", bytes=small, slide_ssim=round(float(np.mean(ss)), 4)))
    for b in json.load(open(RUNS / "base" / "sizes.json")):
        if b["clip"] == name:
            s, cr = video_scores(RUNS / "base" / f"{name}_{b['codec']}_{b['crf']}.mkv", a, orig, a["motion"], P)
            R["systems"].append(dict(system=f"{b['codec']} crf {b['crf']}", bytes=b["bytes"], encode_s=b["seconds"], identity=idn(cr), **s))
    with tempfile.TemporaryDirectory() as d:
        o = Path(d) / "a.opus"
        o.write_bytes(a["opus"])
        R["wer_vs_original_audio_asr"] = round(wer(" ".join(w["w"] for w in a["words"]), " ".join(w["w"] for w in transcribe(o))), 4)
    RES.mkdir(exist_ok=True)
    json.dump(R, open(RES / f"{name}.json", "w"), indent=1)
    print(name, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    P = face.Portrait()
    for n in sys.argv[1:]:
        run(n, P)
