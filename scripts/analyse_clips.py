"""Run the encoder's analysis and the H.264 / AV1 baselines for clips in clips/clips.json."""
import json, os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from recall import face
from recall.encode import analyse
from recall.media import ffmpeg
spec = json.load(open("clips/clips.json"))["clips"]
names = sys.argv[1:] or list(spec)
for d in ("runs/analysis", "runs/base"):
    os.makedirs(d, exist_ok=True)
P = face.Portrait()
for n in names:
    pickle.dump(analyse(f"clips/originals/{n}.mp4", spec[n]["box"], P), open(f"runs/analysis/{n}.pkl", "wb"))
    print("analysed", n, flush=True)


def baseline(job):
    n, c, q = job
    o, t = f"runs/base/{n}_{c}_{q}.mkv", time.time()
    v = ["-c:v", "libx264", "-preset", "slow", "-crf", q] if c == "h264" else \
        ["-c:v", "libaom-av1", "-cpu-used", 6, "-row-mt", 1, "-tiles", "2x2", "-threads", 6, "-crf", q, "-b:v", 0, "-g", 1000]
    ffmpeg("-i", f"clips/originals/{n}.mp4", *v, "-pix_fmt", "yuv420p", "-c:a", "libopus", "-b:a", "16k", "-ac", 1, "-application", "voip", o)
    return dict(clip=n, codec=c, crf=q, bytes=os.path.getsize(o), seconds=round(time.time() - t, 1))


jobs = [(n, c, q) for n in names if spec[n]["split"] == "test" for c, q in (("h264", 26), ("h264", 35), ("av1", 40), ("av1", 52), ("av1", 63))]
with ThreadPoolExecutor(2) as ex:
    json.dump(list(ex.map(baseline, jobs)), open("runs/base/sizes.json", "w"))
