"""Write latex/recall_slides.tex from results/*.json so that every number matches the evaluation."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
N = ["query_optimization", "theatre_registers", "oracle_migration"]
R = [json.load(open(ROOT / "results" / f"{n}.json")) for n in N]
log = json.load(open(ROOT / "demo" / "query_optimization.recall.log.json"))
title = lambda r: r["clip"].replace("_", " ").capitalize()
kb = lambda b: f"{b / 1000:,.0f}\\,KB"
sysm = lambda r, p: next(s for s in r["systems"] if s["system"].startswith(p))
get = lambda r, m: [x for x in r["allocation"] if x["method"] == m]
wins = sum(s["important"] < min(u["important"], c["important"]) for r in R for s, u, c in zip(get(r, "semantic"), get(r, "uniform"), get(r, "reconstruction")))
enc = sum(sum(r["encoder_s"].values()) / r["seconds"] for r in R) / 3
dec = sum(r["decoder"]["real_time_factor"] for r in R) / 3
gpu = max(r["decoder"]["peak_gpu_gb"] for r in R)
frozen = sum(r["decoder"]["frozen_frames"] for r in R)

plots = ""
for r in R:
    c = ""
    for m, st in (("uniform", "unif"), ("reconstruction", "reco"), ("semantic", "sema")):
        points = " ".join("(%d,%s)" % (i, x["important"]) for i, x in enumerate(get(r, m)))
        c += "\\addplot[%s] coordinates {%s};\n" % (st, points)
    plots += f"\\nextgroupplot[title={{{title(r)}}}]\n{c}"
rows = ""
for r in R:
    c = sysm(r, "recall comp")
    av = sorted((s for s in r["systems"] if s["system"].startswith("av1")), key=lambda s: s["bytes"])
    g = [x for x in ([s for s in av if s["bytes"] <= c["bytes"]][-1:] + [c] + [s for s in av if s["bytes"] > c["bytes"]][:1])]
    for k, s in enumerate(g):
        me = s is c
        cells = ["Recall, compact slides" if me else s["system"].replace("av1", "AV1"), kb(s["bytes"]), f"{s['lip_correlation']:.2f}",
                 f"{s['identity']:.2f}", f"{s['pose_deg']:.2f}\\textdegree", f"{s['slide_ssim']:.3f}"]
        cells = [f"\\cellcolor{{soft}}\\textbf{{{x}}}" if me else x for x in cells]
        rows += (f"\\textbf{{{title(r)}}}" if k == 0 else "") + " & " + " & ".join(cells) + " \\\\\n"
    rows += "\\midrule\n"
rows = rows[:-len("\\midrule\n")]
b = log["bytes"]
bars = [("Slides", b["slides"]), ("Speech", b["speech"]), ("Mouth motion", b["mouth_motion"]), ("Speaker image", b["reference"]),
        ("Transcript and layout", b["manifest_and_container"]), ("Head pose samples", b["motion_samples"])]
share = 100 * (b["mouth_motion"] + b["motion_samples"]) / log["total"]
assert share < 3
V = dict(TOTAL=kb(log["total"]), MIN=kb(R[0]["minimum_bytes"]), RC=kb(sysm(R[0], "recall comp")["bytes"]), A52=kb(sysm(R[0], "av1 crf 52")["bytes"]),
         WINS=str(wins), ENC=f"{enc:.1f}x", DEC=f"{dec:.1f}x", GPU=f"{gpu:.1f}\\,GB", FROZEN=str(frozen), PLOTS=plots, ROWS=rows,
         LOSSLESS=", ".join(f"{title(r)} {kb(sysm(r, 'recall loss')['bytes'])}" for r in R),
         BARNAMES=",".join(n for n, _ in bars), BARS=" ".join(f"({v / 1000:.1f},{n})" for n, v in bars))
t = open(ROOT / "latex" / "template.tex", encoding="utf-8").read()
for k, v in V.items():
    t = t.replace(f"<<{k}>>", v)
assert "<<" not in t
open(ROOT / "latex" / "recall_slides.tex", "w", encoding="utf-8", newline="\n").write(t)
