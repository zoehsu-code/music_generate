"""Run with python -m unittest discover -s experiments/scene_cuts."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from metrics import HZ, analyze, corr, distance, grid
from run import detect_cuts, nonoverlap
from summarize import bootstrap


class StatisticsTest(unittest.TestCase):
    def test_grid_support(self):
        t = np.arange(250) / HZ
        times, _, _ = grid((t, t), (t[5:-5], t[5:-5]))
        np.testing.assert_allclose(times, t[5:-5])

    def test_constant_and_negative(self):
        self.assertTrue(np.isnan(corr(np.zeros(5), np.arange(5))))
        self.assertAlmostEqual(corr(np.arange(5), -np.arange(5)), -1)

    def test_six_experiments(self):
        t = np.arange(600) / HZ
        x = np.random.default_rng(1).normal(size=t.size)
        cuts = [0, 6, 17, 24]
        a = analyze(t, x, x, cuts, {"cross": (t, -x)}, np.random.default_rng(2))
        self.assertAlmostEqual(a["window/1/31/cut"][0], 1)
        self.assertEqual(a["window/1/31/cut"][2], 2)
        self.assertIn("window/8/61/random", a)
        self.assertIn("window/1/31/noncut", a)
        self.assertGreater(a["cross/delta"][0], 0.3)
        self.assertGreater(a["shift/matched_minus_random"][0], 0.3)
        self.assertEqual(a["eta/0/cut"][2], 2)
        self.assertAlmostEqual(a["mask/1/delta"][0], 0)
        self.assertEqual(a, analyze(t, x, x, cuts, {"cross": (t, -x)}, np.random.default_rng(2)))

    def test_lag_sign_and_no_cuts(self):
        t = np.arange(600) / HZ
        x = np.random.default_rng(0).normal(size=t.size)
        y = np.roll(x, HZ)
        a = analyze(t, x, y, [10], {}, np.random.default_rng(2))
        self.assertAlmostEqual(a["lag/25/cut"][0], 1)
        self.assertEqual(set(analyze(t, x, y, [], {}, None)), {"full"})

    def test_controls(self):
        self.assertFalse(nonoverlap("1_0_0_50", "1_1_30_80"))
        self.assertTrue(nonoverlap("1_0_0_50", "1_1_51_80"))
        np.testing.assert_equal(distance(6, np.array([1, 4])), [1, 0, 1, 1, 0, 1])
        self.assertEqual(bootstrap(np.ones((1, 2)), 1), [None]*4)
        self.assertEqual(bootstrap(np.ones((4, 2)), 1), [1]*4)

    def test_detector_on_known_cut(self):
        try:
            import cv2
            import scenedetect
        except ImportError:
            self.skipTest("Requires detector environment")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cut.avi"
            stream = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 64))
            self.assertTrue(stream.isOpened())
            for i in range(100):
                stream.write(np.full((64, 96, 3), 255 if i >= 50 else 0, np.uint8))
            stream.release()
            self.assertEqual(detect_cuts(path, np.arange(100) / 25), [2.0])
