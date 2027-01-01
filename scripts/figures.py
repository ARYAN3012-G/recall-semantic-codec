"""Charts from results/*.json and the allocation logs."""
import json, pickle, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from recall.allocate import uniform
INK, MUTE, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE,
                     "ytick.color": MUTE, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 12, "savefig.dpi": 170})
ORDER = ["query_optimization", "theatre_registers", "oracle_migration"]
R = [json.load(open(ROOT / "results" / f"{n}.json")) for n in ORDER if (ROOT / "results" / f"{n}.json").exists()]
title = lambda r: r["clip"].replace("_", " ").capitalize()
dot = dict(marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5, linewidth=2)
OUT = ROOT / "results"


def save(f, n):
    f.savefig(OUT / n, bbox_inches="tight", facecolor="white"); plt.close(f); print(n)


f, ax = plt.subplots(1, len(R), figsize=(12, 3.9))
for a, r in zip(np.atleast_1d(ax), R):
    for m, c in (("uniform", AQUA), ("reconstruction", ORANGE), ("semantic", BLUE)):
        d = [x for x in r["allocation"] if x["method"] == m]
        a.plot([x["samples"] for x in d], [x["important"] for x in d], color=c, label={"uniform": "Uniform", "reconstruction": "Reconstruction-only", "semantic": "Semantic-weighted (ours)"}[m], **dot)
    a.set(title=title(r), xlabel="Motion samples stored", ylim=(0, None)); a.set_xscale("log"); a.set_xticks([29, 57, 113, 224], ["29", "57", "113", "224"]); a.minorticks_off()
np.atleast_1d(ax)[0].set_ylabel("Motion error at important moments")
f.legend(*np.atleast_1d(ax)[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.07)); f.tight_layout()
save(f, "allocation_error.png")

f, ax = plt.subplots(2, len(R), figsize=(12, 7), sharex="col", sharey="row", squeeze=False)
for j, r in enumerate(R):
    for i, (k, lab) in enumerate((("lip_correlation", "Lip movement match"), ("identity", "Face identity match"))):
        for p, c, lb in (("recall", BLUE, "Recall (compact, lossless slides)"), ("av1", ORANGE, "AV1"), ("h264", AQUA, "H.264")):
            s = sorted((x for x in r["systems"] if x["system"].startswith(p)), key=lambda x: x["bytes"])
            ax[i][j].plot([x["bytes"] / 1000 for x in s], [x[k] for x in s], color=c, label=lb, **dot)
        ax[i][j].set_ylim(.3, 1.02)
        ax[i][0].set_ylabel(lab + " (1 = same)")
    ax[0][j].set_title(title(r)); ax[1][j].set_xlabel("Total size, KB (speech included)")
f.legend(*ax[0][0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.04)); f.tight_layout()
save(f, "size_quality.png")

for r in R:
    n = r["clip"]; a = pickle.load(open(ROOT / "runs/analysis" / f"{n}.pkl", "rb")); log = json.load(open(ROOT / "runs/out" / f"{n}.recall.log.json"))
    t, fps = np.arange(a["n"]) / a["fps"], a["fps"]
    f, (s, w, d) = plt.subplots(3, 1, figsize=(12, 3.7), sharex=True, height_ratios=[.5, 1.5, 1])
    e = [*a["starts"], a["n"]]
    for i, (p, q) in enumerate(zip(e, e[1:])):
        s.axvspan(p / fps + .08, q / fps - .08, color="#cce3fd", lw=0)
        if q - p > 1.5 * fps: s.text((p + q) / 2 / fps, .5, f"Slide {i + 1}", ha="center", va="center", fontsize=9, transform=s.get_xaxis_transform())
    s.set_yticks([]); s.grid(False); s.spines[:].set_visible(False); s.tick_params(length=0)
    w.fill_between(t, a["importance"], color=BLUE, alpha=.1, lw=0); w.plot(t, a["importance"], color=BLUE, lw=1.5); w.set_ylabel("Importance"); w.set_ylim(0, None)
    idx = log["samples"]
    for y, i, c in ((1, uniform(a["n"], len(idx)), AQUA), (0, idx, BLUE)):
        d.plot(np.array(i) / fps, [y] * len(i), ls="", marker="o", ms=7, mec="white", mew=1, color=c, clip_on=False)
    d.set_yticks([1, 0], ["Uniform", "Semantic"]); d.set_ylim(-.6, 1.6); d.grid(False); d.set_xlabel("Time (s)"); d.set_xlim(0, t[-1])
    s.set_title(f"{title(r)}: where {len(idx)} motion samples go", loc="left"); f.align_ylabels(); f.tight_layout(h_pad=.3)
    save(f, f"{n}_timeline.png")
