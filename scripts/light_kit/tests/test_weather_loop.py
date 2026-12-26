"""Tests for the generated weather loop outputs and per-weather safety."""
import csv
import hashlib
import json
import subprocess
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
GEN_SCRIPT = SCRIPTS / "light_kit" / "weather_loop_gen.mjs"
WEATHER = "rain"
METRICS = OUT / f"metrics_{WEATHER}.json"
GENERATION = OUT / f"generation_{WEATHER}.json"
PROMPT = OUT / f"prompt_{WEATHER}.txt"
COSTS = OUT / "costs.csv"


class WeatherLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = json.loads(METRICS.read_text(encoding="utf-8"))
        cls.generation = json.loads(GENERATION.read_text(encoding="utf-8"))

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

    def test_per_weather_files(self):
        for p in (METRICS, GENERATION, PROMPT):
            self.assertTrue(p.exists(), p)
        self.assertEqual(self.metrics["weather"], WEATHER)
        self.assertEqual(self.generation["weather"], WEATHER)
        self.assertEqual(self.generation["variant"], "B")
        self.assertEqual(PROMPT.read_text(encoding="utf-8"), self.generation["prompt"] + "\n")
        # legacy copies are kept alongside the per-weather ones
        self.assertEqual((OUT / "metrics.json").read_bytes(), METRICS.read_bytes())
        self.assertEqual((OUT / "generation.json").read_bytes(), GENERATION.read_bytes())
        self.assertEqual((OUT / "prompt.txt").read_bytes(), PROMPT.read_bytes())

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
        rain_rows = [r for r in rows if r["label"] == "rain loop"]
        self.assertEqual(len(rain_rows), 1)
        r = rain_rows[0]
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

    def test_snow_regions(self):
        glass = np.asarray(Image.open(WL.SRC_MASK).convert("L"), dtype=np.uint8)
        ref = np.asarray(Image.open(ROOT / "out" / "light_kit" / "weather_rooms" / "snow_C_composite.png").convert("RGB"), dtype=np.uint8)
        sky, ground, definition = WL.region_masks(glass, ref, "snow")
        core = glass > 127
        yy, _ = np.indices((WL.H, WL.W))
        expected_sky = core & (yy < 610)
        expected_ground = core & (yy >= 640)
        self.assertTrue(np.array_equal(sky, expected_sky))
        self.assertTrue(np.array_equal(ground, expected_ground))
        self.assertGreater(int(sky.sum()), 0)
        self.assertGreater(int(ground.sum()), 0)
        self.assertEqual(int((sky & ground).sum()), 0)
        self.assertIn("y < 610", definition["sky"])
        self.assertIn("y >= 640", definition["ground"])
        rf = ref.astype(np.int16)
        green = core & (yy >= 630) & (rf[:, :, 1] > rf[:, :, 2] + 15) & (rf[:, :, 1] >= rf[:, :, 0])
        self.assertLess(int(green.sum()), int(ground.sum()))
        # non-snow weathers keep the green grass test
        sky_r, grass_r, def_r = WL.region_masks(glass, ref, "rain")
        self.assertTrue(np.array_equal(sky_r, core & (yy < 630)))
        self.assertIn("G > B + 15", def_r["grass"])
        self.assertGreater(int(grass_r.sum()), 0)

    def test_gen_per_weather_state_and_resume_rules(self):
        js = (
            "import { statePathFor, canResume, PROMPTS } from "
            + json.dumps(GEN_SCRIPT.as_uri())
            + "; console.log(JSON.stringify({"
            + "rain: statePathFor('rain'), snow: statePathFor('snow'),"
            + "cross: canResume({weather:'rain',status:'submitted',prediction_id:'p',row_index:0},'snow'),"
            + "same: canResume({weather:'rain',status:'submitted',prediction_id:'p',row_index:0},'rain'),"
            + "ok: canResume({weather:'rain',status:'ok',prediction_id:'p',row_index:0},'rain'),"
            + "noWeather: canResume({status:'submitted',prediction_id:'p',row_index:0},'rain'),"
            + "prompts: Object.keys(PROMPTS)"
            + "}));"
        )
        p = subprocess.run(["node", "--input-type=module", "-e", js], cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr)
        out = json.loads(p.stdout.strip())
        self.assertEqual(Path(out["rain"]).name, "gen_state_rain.json")
        self.assertEqual(Path(out["snow"]).name, "gen_state_snow.json")
        self.assertNotEqual(out["rain"], out["snow"])
        self.assertFalse(out["cross"])
        self.assertTrue(out["same"])
        self.assertFalse(out["ok"])
        self.assertFalse(out["noWeather"])
        self.assertIn("rain", out["prompts"])
        self.assertIn("snow", out["prompts"])

    def test_gen_unknown_weather_stops_before_call(self):
        p = subprocess.run(["node", str(GEN_SCRIPT), "--weather", "bogus"], cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("unknown weather", (p.stdout + p.stderr).lower())


if __name__ == "__main__":
    unittest.main()
