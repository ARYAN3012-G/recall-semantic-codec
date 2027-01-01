"""Fast tests that need no GPU and no model downloads:  python -m unittest discover tests"""
import io, sys, unittest, zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recall import allocate, importance, motion, slides
from recall.encode import BudgetTooSmall, pack

rng = np.random.default_rng(0)


def fake(n=600):
    t = np.arange(n) / 25
    m = np.zeros((n, 69), np.float32)
    m[:, 0], m[:, 1], m[:, 2] = 5 * np.sin(t), 8 * np.sin(.7 * t), 2 * np.cos(t)
    m[:, 5] = 1.2
    m[:, 6:] = np.sin(t[:, None] * rng.uniform(.5, 5, 63)) * .01
    a = np.full((180, 320, 3), 240, np.uint8); b = a.copy(); b[40:80, 50:120] = (20, 90, 200)
    w = np.ones(n); w[200:260] = 4
    return dict(fps=25, size=[320, 180], n=n, box=[0, 0, 40, 40], square=[20, 20, 40], starts=[0, 300], slides=slides.compress([a, b]),
                opus=b"x" * 500, ref=b"y" * 200, words=[dict(w="hello", s=0., e=.5)], motion=m, kp=rng.normal(size=(21, 3)) * .2,
                importance=w / w.mean(), checks={}, timing={})


class Codec(unittest.TestCase):
    def setUp(self):
        self.a = fake()
        try:
            pack(self.a, 1)
        except BudgetTooSmall as e:
            self.need = e.need

    def test_budget_is_never_exceeded_and_minimum_is_exact(self):
        for extra in (0, 17, 18, 999):
            self.assertLessEqual(len(pack(self.a, self.need + extra)[0]), self.need + extra)
        with self.assertRaises(BudgetTooSmall):
            pack(self.a, self.need - 1)

    def test_methods_use_identical_bytes(self):
        self.assertEqual(len({len(pack(self.a, self.need + 900, m)[0]) for m in ("uniform", "reconstruction", "semantic")}), 1)

    def test_package_is_deterministic(self):
        self.assertEqual(pack(self.a, self.need + 500)[0], pack(self.a, self.need + 500)[0])

    def test_motion_round_trip_at_samples(self):
        d, log = pack(self.a, self.need + 900)
        m, idx = motion.read(zipfile.ZipFile(io.BytesIO(d)).read("motion.bin"))
        self.assertEqual(list(idx), log["samples"])
        self.assertLess(np.abs(m[idx, :3] - self.a["motion"][idx, :3]).max(), .05)

    def test_mouth_is_stored_for_every_frame(self):
        m, _ = motion.read(motion.Motion(self.a["motion"]).write([0, self.a["n"] - 1]))
        true = self.a["motion"][:, motion._lip]
        self.assertLess(np.abs(m[:, motion._lip] - true).mean(), np.abs(true - true.mean(0)).mean())

    def test_bytes_add_up(self):
        d, log = pack(self.a, self.need + 500)
        self.assertEqual(sum(log["bytes"].values()), len(d))


class Allocation(unittest.TestCase):
    def test_error_falls_as_budget_grows(self):
        """Regression: single-sample greedy used to stall on long gaps."""
        x = np.cumsum(rng.normal(size=(800, 6)), 0)
        def err(k):
            i = allocate.greedy(x, np.ones(800), k)[0]
            return allocate.frame_error(x, np.stack([np.interp(np.arange(800), i, c[i]) for c in x.T], 1)).mean()
        e = [err(k) for k in (20, 60, 180)]
        self.assertTrue(e[0] > 2 * e[1] > 4 * e[2] * .9, e)

    def test_semantic_puts_samples_where_importance_is_high(self):
        x = np.cumsum(rng.normal(size=(600, 6)), 0); w = np.ones(600); w[200:300] = 5
        count = lambda i: sum(200 <= q < 300 for q in i)
        self.assertGreater(count(allocate.greedy(x, w, 60)[0]), count(allocate.greedy(x, np.ones(600), 60)[0]))

    def test_exact_sample_count(self):
        x = np.cumsum(rng.normal(size=(600, 6)), 0)
        for k in (2, 3, 10, 61):
            self.assertEqual(len(allocate.greedy(x, np.ones(600), k)[0]), k)


class Semantics(unittest.TestCase):
    def test_numbers_and_negations_are_keywords(self):
        k = importance.keywords([dict(w=w) for w in "this is not the 12th of March".split()])
        self.assertEqual(set(k), {2, 4})

    def test_slide_change_raises_importance(self):
        w, _ = importance.score(500, 25, [0, 250], [], np.zeros(16000 * 20, np.float32))
        self.assertGreater(w[250], 2 * w[100])

    def test_slides_are_lossless(self):
        a = rng.integers(0, 255, (120, 200, 3), np.uint8); b = a.copy(); b[10:30, 20:60] = 0; b[90:110, 150:190] = 255
        for x, y in zip((a, b), slides.rebuild(slides.compress([a, b]))):
            self.assertTrue(np.array_equal(x, y))


class Decoder(unittest.TestCase):
    def test_old_slide_does_not_leak_around_the_speaker(self):
        from recall.decode import place
        slide = np.full((60, 80, 3), 200, np.uint8); slide[20:50, 30:70] = 0
        patch = np.full((30, 40, 3), 9, np.uint8)                     # 9 = leaked old slide in the ring
        patch[2:-2, 2:-2] = 77
        out = place(slide, patch, (30, 20, 40, 30))
        self.assertFalse((out == 9).any())
        self.assertTrue((out[22:48, 32:68] == 77).all())


if __name__ == "__main__":
    unittest.main()
