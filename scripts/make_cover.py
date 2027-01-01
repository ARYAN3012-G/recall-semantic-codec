"""Cover picture: a lecture as a grid of pixels where only the meaningful ones are lit."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
COLS, ROWS, P, Z = 64, 36, 30, 2                      # grid, tile pitch, oversampling
DEEP, WHITE, MIST, TEAL, GOLD, HOT = (15, 61, 58), (255, 255, 255), (185, 214, 208), (46, 160, 146), (242, 177, 52), (228, 98, 42)
lit = {}


def bar(r, c, n, col, h=1):
    for i in range(h):
        for k in range(n): lit[r + i, c + k] = col


L, T = 34, 7                                           # top-left tile of the lecture
bar(T + 1, L, 13, WHITE, 2)                            # slide title
for i, n in enumerate((11, 14, 9)): bar(T + 5 + 2 * i, L, 1, HOT); bar(T + 5 + 2 * i, L + 2, n - 2, MIST)
for i, h in enumerate((2, 4, 3, 6)): bar(T + 17 - h, L + 1 + 3 * i, 2, TEAL, h)   # chart
for r, row in enumerate(("...####...", "..######..", "..######..", "..######..", "..######..", "...####...", "..........", "..######..", ".########.", "##########")):
    for c, v in enumerate(row):                        # speaker
        if v == "#": lit[T + 1 + r, L + 16 + c] = GOLD
for c in range(26):                                    # voice
    h = int(round(.6 + 2.4 * abs(np.sin(c * .9) * np.cos(c * .37 + .4))))
    for r in range(-h + 1, h): lit[T + 21 + r, L + c] = HOT
im = Image.new("RGB", (COLS * P * Z, ROWS * P * Z), DEEP); d = ImageDraw.Draw(im)
rng = np.random.default_rng(3)
for r in range(ROWS):
    for c in range(COLS):
        a = np.clip((c - 24) / 16, 0, 1) * (.07 + .06 * rng.random())
        col = lit.get((r, c)) or tuple(int(x + (y - x) * a) for x, y in zip(DEEP, MIST))
        if (r, c) not in lit and a < .01: continue
        x, y, g = c * P * Z, r * P * Z, 3 * Z
        d.rounded_rectangle((x + g, y + g, x + P * Z - g, y + P * Z - g), 4 * Z, fill=col)
out = Path(__file__).resolve().parent.parent / "latex" / "img" / "cover.png"
im.resize((COLS * P, ROWS * P), Image.LANCZOS).save(out, optimize=True); print(out)
