"""Unit tests for the pure pack_v2 parts: whitelist, split, manifest build.

Run from the repo root:
  python -m unittest discover -s scripts/pack_v2/tests -v
"""
import json
import os
import sys
import unittest
import warnings

warnings.filterwarnings("ignore", category=ResourceWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
if PKG not in sys.path:
    sys.path.insert(0, PKG)
os.environ.setdefault("PACK_V2_WORK_DIR",
                      os.path.join(os.path.dirname(os.path.dirname(PKG)),
                                   "build", "pack_v2_test_work"))
os.environ.setdefault("PACK_V2_ANIMAL", "mikki")

import manifest
import paths as P
import verdict_gate as VG


class WhitelistTests(unittest.TestCase):
    def _hit(self, verdict):
        return {"entry": {"id": "MK-X-01"},
                "take": {"file": "out/x/MK-X-01.mp4", "verdict": verdict,
                         "verdict_reviewer": "Pavel",
                         "verdict_at": "2026-12-15T10:00:00.000Z",
                         "verdict_source": "library"}}

    def test_accept_verdicts(self):
        for v in ("годен", "с оговоркой"):
            r = VG.resolve_verdict_for_take("MK-X-01", {"MK-X-01": self._hit(v)}, {})
            self.assertEqual(r["status"], "accepted_from_library")
            self.assertEqual(r["origin"], "library")

    def test_reject_verdicts(self):
        for v in ("брак", "не берём", "rejected"):
            r = VG.resolve_verdict_for_take("MK-X-01", {"MK-X-01": self._hit(v)}, {})
            self.assertEqual(r["status"], "rejected")

    def test_missing_verdict_rejected(self):
        r = VG.resolve_verdict_for_take("MK-X-01", {}, {})
        self.assertEqual(r["status"], "no_verdict")
        r = VG.resolve_verdict_for_take("MK-X-01", {"MK-X-01": self._hit("")}, {})
        self.assertEqual(r["status"], "no_verdict")

    def test_legacy_never_overrides_library_reject(self):
        legacy = {"MK-X-01": {"verdict": "годен", "reviewer": "Pavel",
                               "date": "2026-12-01", "source": "old"}}
        r = VG.resolve_verdict_for_take("MK-X-01", {"MK-X-01": self._hit("брак")}, legacy)
        self.assertEqual(r["status"], "rejected")
        r = VG.resolve_verdict_for_take("MK-X-01", {}, legacy)
        self.assertEqual(r["status"], "accepted_from_legacy")
        self.assertEqual(VG.load_legacy(), {})

    def test_reverse_and_phase_aliases(self):
        takes = {"MK-S-65_t1": self._hit("годен")}
        self.assertEqual(VG.resolve_source_take("MK-S-65_t1r", takes), "MK-S-65_t1")
        self.assertEqual(VG.resolve_source_take("MK-S-65_t1__morning", takes),
                         "MK-S-65_t1")
        self.assertEqual(VG.entry_take_key("MK-S-45__evening"), "MK-S-45")


class SplitTests(unittest.TestCase):
    def _e(self, cid, **kw):
        base = {"id": cid, "file": "clips/%s.mp4" % cid, "phase": "day",
                "kind": "idle", "poseStart": "standing", "poseEnd": "standing",
                "family": "idle_standing"}
        base.update(kw)
        return base

    def test_free_reasons(self):
        self.assertEqual(manifest.free_reason(self._e("A", poseStart="sitting",
                                                      poseEnd="sitting")),
                         "cushion idle")
        self.assertEqual(manifest.free_reason(self._e("B", kind="transition",
                                                      poseStart="standing",
                                                      poseEnd="lying")),
                         "cushion transition")
        self.assertEqual(manifest.free_reason(self._e("C", kind="transition",
                                                      poseStart="lying",
                                                      poseEnd="standing")),
                         "cushion transition")
        self.assertEqual(manifest.free_reason(self._e("D", kind="story",
                                                      family="wake_story",
                                                      poseStart="standing",
                                                      poseEnd="standing")),
                         "story")
        self.assertEqual(manifest.free_reason(self._e("E", family="yawn")),
                         "free habit")
        self.assertEqual(manifest.free_reason(self._e("F", family="wink")),
                         "free reaction")
        self.assertEqual(manifest.free_reason(self._e("G", family="rain_react")),
                         "weather reaction")
        self.assertIsNone(manifest.free_reason(self._e("H", kind="episode",
                                                       poseStart="standing",
                                                       poseEnd="lying")))

    def test_partition_and_manifest_header(self):
        entries = [
            self._e("base1", poseStart="sitting", poseEnd="sitting"),
            self._e("plus1", kind="episode", poseStart="standing", poseEnd="sitting"),
            self._e("base2", family="yawn", kind="episode",
                    poseStart="standing", poseEnd="standing"),
        ]
        man = {"id": "full", "name": "Pack", "description": "Desc",
               "clips": entries}
        base, plus, reasons = manifest.split_clips(man)
        self.assertEqual([e["id"] for e in base], ["base1", "base2"])
        self.assertEqual([e["id"] for e in plus], ["plus1"])
        self.assertEqual(reasons, {"base1": "cushion idle", "base2": "free habit"})
        bm = manifest.split_manifest_dict(man, base, " (base)", " Free base subset.")
        self.assertEqual(bm["id"], "mikki_room_v2")
        self.assertEqual(bm["name"], "Pack (base)")
        self.assertEqual(bm["description"], "Desc Free base subset.")
        self.assertEqual(bm["clips"], base)


class ManifestBuildTests(unittest.TestCase):
    def test_full_lineage_shape(self):
        meta = json.load(open(os.path.join(PKG, "data", "base_manifest.json"),
                              encoding="utf8"))
        base_stems = sorted({manifest.stem_of(e) for e in meta["clips"]})
        base_recs = {}
        for s in base_stems:
            if s in manifest.REMOVED_STEMS:
                continue
            base_recs[s] = {"mode": "fullframe", "hardJoin": False,
                            "frames": 121, "gate": None}
        loops_recs = {}
        for s in manifest._ENTRY_IDS:
            loops_recs[s] = {"mode": "fullframe", "hardJoin": False,
                             "frames": 121}
        a1_recs = {}
        for s, m in manifest.a1_stem_meta().items():
            a1_recs[s] = {"mode": "fullframe", "hardJoin": False,
                          "frames": m["frames"]}
        h16_recs = {"MK-H-16": {"mode": "fullframe", "hardJoin": False,
                                "frames": 289},
                    "MK-H-16__morning": {"mode": "fullframe", "hardJoin": False,
                                         "frames": 289},
                    "MK-H-16__evening": {"mode": "fullframe", "hardJoin": False,
                                         "frames": 289}}
        man = manifest.assemble_manifest(base_recs, loops_recs, a1_recs,
                                         h16_recs, {})
        self.assertEqual(man["id"], "mikki_room_v2_2_3")
        self.assertEqual(len(man["clips"]), 418)
        enabled = [e for e in man["clips"] if not e.get("disabled")]
        self.assertEqual(len(enabled), 408)
        self.assertEqual(len({e["id"] for e in man["clips"]}), 418)
        ids = {e["id"] for e in man["clips"]}
        for rid in manifest.REMOVED_IDS:
            self.assertNotIn(rid, ids)
        for vid in ("MK-V-14__morning", "MK-V-14__day", "MK-V-14__evening", "MK-V-14__bedtime"):
            self.assertNotIn(vid, ids)
        for hidden in ("MK-H-09__day", "MK-S-16b__day"):
            e = next(x for x in man["clips"] if x["id"] == hidden)
            self.assertTrue(e.get("disabled"))
            self.assertNotIn("avoidNext", e)
        for e in man["clips"]:
            self.assertEqual(e["file"].split("/")[0], "clips")
            self.assertIn(e["mode"], ("patch", "fullframe"))
            if e["mode"] == "fullframe":
                self.assertNotIn("patch", e)
        h16 = [e for e in man["clips"] if e["family"] == "wiggle" and
               e["id"].startswith("MK-H-16")]
        self.assertEqual(len(h16), 4)
        for e in h16:
            self.assertEqual(e["mode"], "fullframe")
            self.assertNotIn("patch", e)

    def test_apply_rec_patch_and_clear(self):
        e = {"phase": "evening", "mode": "fullframe", "hardJoin": False,
             "durationSec": 5.0}
        rec = {"mode": "patch", "hardJoin": True, "frames": 241,
               "gate": {"rect": [0, 786, 480, 1280]}}
        manifest.apply_rec(e, rec)
        self.assertEqual(e["mode"], "patch")
        self.assertTrue(e["hardJoin"])
        self.assertEqual(e["durationSec"], round(241 / 24.0, 6))
        self.assertEqual(e["patch"]["rect"], [0, 786, 480, 1280])
        self.assertEqual(e["patch"]["plate"], "bg_evening.png")
        self.assertEqual(e["patch"]["feather"], 32)
        self.assertEqual(e["patch"]["exposure_ramp"], 16)
        manifest.apply_rec(e, {"mode": "fullframe", "hardJoin": False, "frames": 121})
        self.assertEqual(e["mode"], "fullframe")
        self.assertNotIn("patch", e)


if __name__ == "__main__":
    unittest.main()
