"""Collect results for the website:  python scripts/make_site.py   writes web/data.js and web/face_*.mp4, then open index.html"""
import json, pickle, sys, zipfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from recall.allocate import uniform
from recall.media import ffmpeg
CLIPS = json.load(open(ROOT / "clips/clips.json"))["clips"]
NAMES = {"query_optimization": "Query optimization", "theatre_registers": "Theatre registers", "oracle_migration": "Oracle migration"}
out = {}
for n, title in NAMES.items():
    r = json.load(open(ROOT / f"results/{n}.json")); log = json.load(open(ROOT / f"demo/{n}.recall.log.json")); a = pickle.load(open(ROOT / f"runs/analysis/{n}.pkl", "rb"))
    m = json.loads(zipfile.ZipFile(ROOT / f"demo/{n}.recall").read("manifest.json")); fps = a["fps"]
    compact = next(s for s in r["systems"] if "compact" in s["system"])
    av1 = min((s for s in r["systems"] if s["system"].startswith("av1") and s["bytes"] > compact["bytes"]), key=lambda s: s["bytes"])
    x, y, w, h = a["box"]; W, H = w - 8, h - 8; W -= W % 2; H -= H % 2
    crop = f"crop={W}:{H}:{x + 4}:{y + 4},scale=480:{round(480 * H / W / 2) * 2}:flags=lanczos,setsar=1"
    ffmpeg("-i", ROOT / f"clips/originals/{n}.mp4", "-i", ROOT / f"demo/{n}.mp4", "-i", ROOT / f"runs/base/{n}_{av1['system'].replace(' crf ', '_')}.mkv", "-filter_complex",
           f"[0:v]{crop}[a];[1:v]{crop}[b];[2:v]{crop}[c];[a][b][c]hstack=3[v]", "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "23", "-preset", "slow", "-pix_fmt", "yuv420p", "-g", "25", "-movflags", "+faststart", ROOT / f"web/face_{n}.mp4")
    imp = np.asarray(a["importance"], float); q = np.linspace(0, len(imp) - 1, 400)
    out[n] = dict(title=title, duration=round(a["n"] / fps, 2), starts=[round(s / fps, 2) for s in a["starts"]], importance=[round(float(v), 2) for v in np.interp(q, np.arange(len(imp)), imp)],
                  samples=[round(i / fps, 2) for i in log["samples"]], uniform=[round(int(i) / fps, 2) for i in uniform(a["n"], len(log["samples"]))],
                  words=m["transcript"]["text"].split(), wordStarts=[c / 100 for c in m["transcript"]["start_cs"]], parts=log["bytes"], total=log["total"], minimum=log["minimum"],
                  compact=compact["bytes"], av1=dict(name=av1["system"], bytes=av1["bytes"]), faceRatio=round(W / H, 3), faceAt=round((x + w / 2) / 12.8, 1), allocation=[{k: e[k] for k in ("method", "samples", "important")} for e in r["allocation"]],
                  systems=[dict(system=s["system"], bytes=s["bytes"], slide_ssim=s["slide_ssim"], **{k: float(f"{s[k]:.2f}") for k in ("identity", "lip_correlation", "pose_deg")}) for s in r["systems"]], decode=r["decoder"]["real_time_factor"])
    assert len(out[n]["words"]) == len(out[n]["wordStarts"]), n
(ROOT / "web/data.js").write_text("const DATA = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
print("written web/data.js")
