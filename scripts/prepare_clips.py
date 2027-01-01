"""Cut the test clips from the FOSDEM 2021 recordings (CC BY 2.0 BE)."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recall.media import ffmpeg
root = Path(__file__).resolve().parent.parent / "clips"
spec = json.load(open(root / "clips.json"))
def cut(kv):
    name, c = kv
    out = root / "originals" / f"{name}.mp4"
    if len(sys.argv) > 1:                                   # local excerpts that start at 200 s
        src, ss = f"{sys.argv[1]}/{c['raw']}.mp4", c["start"]
    else:
        src = subprocess.run(["curl", "-sIL", "-o", "-", "-w", "\n%{url_effective}", "https://video.fosdem.org/2021/" + c["source"]],
                             capture_output=True, text=True).stdout.strip().splitlines()[-1]
        ss = c["start"] + 200
    ffmpeg("-ss", ss, "-i", src, "-t", round(c["end"] - c["start"], 2), "-r", 25, "-c:v", "libx264", "-crf", 14,
           "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-ac", 1, out)
    return name, round(out.stat().st_size / 1e6, 2)
with ThreadPoolExecutor(2) as ex:
    for r in ex.map(cut, spec["clips"].items()): print(*r, "MB")
