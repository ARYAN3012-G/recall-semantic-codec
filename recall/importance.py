"""Semantic importance per frame: slide changes, key words, and vocal emphasis or pauses."""
import re
from collections import Counter
import numpy as np

STOP = set("""a about actually after again all also an and another any are as at be because been before being both but by can
could did do does doing down each even few for from further get go going good got had has have having he her here him his how i
i'm if in into is it it's its just kind know let let's like lot made make many may maybe me might more most much must my now
of off ok okay on once one only or other our out over own perhaps quite really same see she should so some something still such
than that that's the their them then there there's these they thing things this those through to too under up us use used using
usually very want was we we're we've were what when where which while who why will with would you your""".split())
NEGATION = {"no", "not", "never", "without", "nor", "cannot", "don't", "doesn't", "isn't", "can't", "won't", "didn't", "aren't"}
NUMBER = re.compile(r"\d|^(two|three|four|five|six|seven|eight|nine|ten|zero|hundred|thousand|million)$")
# Fixed on the development clips (git_tooling, docusaurus); never changed for the test clips.
PARAMS = dict(slide=1.0, keyword=0.6, emphasis=0.4, pause=0.3, gain=3.0, slide_s=0.8, word_s=0.25)


def keywords(words):
    """Indices and weights of words that carry the meaning."""
    w = [re.sub(r"[^\w']", "", x["w"].lower()) for x in words]
    tf = Counter(x for x in w if len(x) > 3 and x not in STOP)
    top = {x for x, c in tf.most_common(12) if c > 1}
    return {i: 1.0 if x in NEGATION or NUMBER.search(x) else 0.8 for i, x in enumerate(w)
            if x in NEGATION or NUMBER.search(x) or x in top}


def score(n, fps, slide_starts, words, pcm, rate=16000, p=PARAMS):
    t = np.arange(n) / fps
    bump = lambda c, s: np.exp(-((t - c) ** 2) / (2 * s * s))
    zero = np.zeros(n)
    slide = np.max([zero] + [bump(s / fps, p["slide_s"]) for s in slide_starts if s], 0)
    key = np.max([zero] + [v * bump((words[i]["s"] + words[i]["e"]) / 2, max(p["word_s"], (words[i]["e"] - words[i]["s"]) / 2))
                           for i, v in keywords(words).items()], 0)
    hop = rate / fps
    rms = np.array([np.sqrt(np.mean(pcm[int(i * hop):int((i + 1) * hop) + 1] ** 2) + 1e-10) if int(i * hop) < len(pcm) else 1e-5
                    for i in range(n)])
    db = np.convolve(20 * np.log10(rms), np.ones(5) / 5, "same")
    loud = db[db > np.median(db) - 15]
    emph = np.clip((db - loud.mean()) / (loud.std() + 1e-6) - 1, 0, 1)
    pause = np.max([zero] + [bump(b["s"], 0.3) for a, b in zip(words, words[1:]) if b["s"] - a["e"] > 0.5], 0)
    parts = dict(slide=slide, keyword=key, emphasis=emph, pause=pause)
    raw = np.clip(sum(p[k] * v for k, v in parts.items()), 0, 1.5)
    w = 1 + p["gain"] * raw
    return w / w.mean(), parts
