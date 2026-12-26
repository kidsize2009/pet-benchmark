"""Tests for the generated rain weather loop outputs."""
import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
ROOT = SCRIPTS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.light_kit import weather_loop as WL

OUT = ROOT / "out" / "light_kit" / "weather_loops"
BUILD = ROOT / "build" / "light_kit" / "weather_loops"
METRICS = OUT / "metrics.json"
COSTS = OUT / "costs.csv"


class WeatherLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = json.loads(METRICS.read_text(encoding="utf-8"))

    def test_loop_length(self):
        m = self.metrics
        self.assertEqual(m["raw_probe"]["frames"], 121)
        self.assertEqual(m["duplicate_last_frame"]["loop_frames"], 120)
        self.assertEqual(m["duplicate_last_frame"]["loop_duration_s"], 5.0)
        self.assertEqual(m["versions"]["main"]["frames"], 120)
        room = WL.probe_video(BUILD / "rain_room.mp4")
        self.assertEqual(room["frames"], 480)
        self.assertAlmostEqual(room["fps"], 24.0, places=3)
        self.assertAlmostEqual(room["duration"], 20.0, places=2)
        self.assertEqual((room["width"], room["height"]), (720, 1280))
        zoom = WL.probe_video(BUILD / "rain_window_zoom.mp4")
        self.assertEqual(zoom["frames"], 480)
        self.assertAlmostEqual(zoom["duration"], 20.0, places=2)
        self.assertEqual((zoom["width"], zoom["height"]), (690, 1680))
        mikki = WL.probe_video(BUILD / "rain_mikki.mp4")
        self.assertEqual(mikki["frames"], 362)
        self.assertAlmostEqual(mikki["duration"], 362 / 24.0, places=2)
        self.assertTrue((BUILD / "rain_frames.jpg").exists())
        for key in ("24fps", "12fps"):
            a = m["atlases"]["main"][key]
            self.assertTrue((ROOT / a["file"]).exists())
        self.assertEqual(m["atlases"]["main"]["24fps"]["frames"], 120)
        self.assertEqual(m["atlases"]["main"]["12fps"]["frames"], 60)

    def test_mask_untouched_outside_glass(self):
        m = self.metrics
        self.assertTrue(m["glass_mask_unchanged"])
        self.assertEqual(m["composite"]["outside_mask_max_diff_all_loop_frames"], 0)
        alpha_img = np.asarray(Image.open(ROOT / "scripts" / "light_kit" / "data" / "glass_mask_v2.png").convert("L"), dtype=np.uint8)
        alpha = alpha_img.astype(np.float32) / 255.0
        room = np.asarray(Image.open(WL.SRC_BG).convert("RGB"), dtype=np.uint8)
        view = np.asarray(Image.open(ROOT / "out" / "light_kit" / "weather_rooms" / "rain_B_composite.png").convert("RGB"), dtype=np.uint8)
        comp = WL.composite_glass(room, view, alpha)
        outside = alpha_img == 0
        self.assertGreater(int(outside.sum()), 400000)
        self.assertEqual(int(np.abs(comp.astype(np.int16) - room.astype(np.int16))[outside].max()), 0)
        aligned_path = BUILD / "work" / "aligned_raw.npy"
        if aligned_path.exists():
            aligned = np.memmap(aligned_path, dtype=np.uint8, mode="r", shape=(121, WL.H, WL.W, 3))
            for i in (0, 60, 119):
                c = WL.composite_glass(room, aligned[i], alpha)
                self.assertEqual(int(np.abs(c.astype(np.int16) - room.astype(np.int16))[outside].max()), 0)
        self.assertEqual(hashlib.sha256((ROOT / "scripts" / "light_kit" / "data" / "glass_mask_v2.png").read_bytes()).hexdigest(),
                         m["glass_mask_sha256_before"])

    def test_cost_cap(self):
        with open(COSTS, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r["provider"], "replicate")
        self.assertEqual(r["model"], "bytedance/seedance-2.0")
        self.assertEqual(r["status"], "ok")
        est = float(r["estimate_usd"])
        self.assertLessEqual(est, 1.0 + 1e-9)
        self.assertEqual(r["actual_usd"], "")
        self.assertNotIn("fal", r["note"].lower().replace("fal_key", ""))
        self.assertTrue((ROOT / r["output"]).exists())
        raw_sha = hashlib.sha256((ROOT / r["output"]).read_bytes()).hexdigest()
        self.assertEqual(raw_sha, self.metrics["raw_sha256"])
        pred = json.loads((OUT / "raw" / "rain.prediction.json").read_text(encoding="utf-8"))
        self.assertEqual(pred["id"], r["prediction_id"])
        self.assertEqual(pred["status"], "succeeded")


if __name__ == "__main__":
    unittest.main()
