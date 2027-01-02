"""Stage 0 part 1 tests: one zoom rule, animal passport, tail rendering, motions."""
import glob
import json
import math
import os
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
SCRIPTS = os.path.dirname(PKG)
ROOT = os.path.dirname(SCRIPTS)
for path in (PKG, os.path.join(SCRIPTS, "pack_v2"), os.path.join(SCRIPTS, "anchors"),
             os.path.join(SCRIPTS, "animals")):
    if path not in sys.path:
        sys.path.insert(0, path)

import prepare_input as Z  # noqa: E402
import validate_passport as VP  # noqa: E402


class ZoomRuleTests(unittest.TestCase):
    def test_seedance_mean_is_45_takes(self):
        z = Z.seedance_zoom()
        self.assertEqual(z["takes"], 45)
        self.assertEqual(z["samples"], 90)
        self.assertAlmostEqual(z["scale"], 1.02101, places=4)
        self.assertAlmostEqual(z["shift"][0], -7.12, places=1)
        self.assertAlmostEqual(z["shift"][1], -13.49, places=1)
        self.assertIn("seedance_zoom.json", z["model_file"])
        self.assertEqual(z["date"], "2026-12-24")

    def test_prepared_name_has_phase_and_sha8(self):
        out = node(r"""
import { preparedStem } from './scripts/anchors/prepare_input_lib.mjs';
const a = preparedStem('out/loops-20/anchors3d/MK-S-57_anchor.png', 'day');
const b = preparedStem('out/loops-20/anchors3d/MK-S-57_anchor.png', 'night');
const c = preparedStem('out/loops-20/anchors4e/MK-S-57_anchor.png', 'day');
console.log(JSON.stringify({ a, b, c }));
""").stdout
        d = json.loads(out)
        self.assertRegex(d["a"], r"^MK-S-57_anchor_day_[0-9a-f]{8}_prepared$")
        self.assertRegex(d["b"], r"^MK-S-57_anchor_night_[0-9a-f]{8}_prepared$")
        self.assertNotEqual(d["a"], d["b"])
        self.assertNotEqual(d["a"], d["c"])

    def test_no_build_pylibs_or_out_zoom_fact_dependency(self):
        with open(os.path.join(ROOT, "scripts", "anchors", "prepare_input.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("build/quality-q1/pylibs", src)
        self.assertNotIn("zoom_fact.json", src)
        self.assertIn("opencv-python-headless", src)
        with open(os.path.join(ROOT, "scripts", "anchors", "anchor_tools.py"), encoding="utf-8") as fh:
            tools = fh.read()
        self.assertNotIn("build/quality-q1/pylibs", tools)
        self.assertIn("opencv-python-headless", tools)

    def test_plate_scale_anchor_is_preshrunk(self):
        seed = {"scale": 1.021, "shift": [-7.12, -13.49]}
        measured = {"scale": 1.0, "shift": [0.0, 0.0]}
        tr = Z.compose_input_transform(measured, seed)
        case, reason = Z.classify_case(measured, seed, tr)
        self.assertEqual(case, "preshrink")
        self.assertIsNone(reason)
        self.assertAlmostEqual(tr["k"], 1.0 / 1.021, places=6)
        # S(prepared) = s*(k*A + t) + t_s must equal the plate (A here)
        # check x and y for a sample pixel
        for x, y in ((0.0, 0.0), (359.5, 639.5), (719.0, 1279.0)):
            px = tr["k"] * x + tr["tx"]
            py = tr["k"] * y + tr["ty"]
            ox = seed["scale"] * px + seed["shift"][0]
            oy = seed["scale"] * py + seed["shift"][1]
            self.assertAlmostEqual(ox, x, places=6)
            self.assertAlmostEqual(oy, y, places=6)

    def test_base_anchor_is_sent_as_is(self):
        seed = {"scale": 1.021, "shift": [-7.12, -13.49]}
        measured = {"scale": 1.0210, "shift": [-7.15, -13.45]}
        tr = Z.compose_input_transform(measured, seed)
        case, reason = Z.classify_case(measured, seed, tr)
        self.assertEqual(case, "send_as_is")
        self.assertIsNone(reason)
        # residual of S(anchor) vs plate
        cx, cy = 359.5, 639.5
        rx = (measured["scale"] - seed["scale"]) * cx + measured["shift"][0] - seed["shift"][0]
        ry = (measured["scale"] - seed["scale"]) * cy + measured["shift"][1] - seed["shift"][1]
        self.assertLess(math.hypot(rx, ry), 0.3)

    def test_other_scale_stops_with_error(self):
        seed = {"scale": 1.021, "shift": [-7.12, -13.49]}
        measured = {"scale": 1.10, "shift": [0.0, 0.0]}
        tr = Z.compose_input_transform(measured, seed)
        case, reason = Z.classify_case(measured, seed, tr)
        self.assertEqual(case, "error")
        self.assertIn("neither", reason)


class PassportTests(unittest.TestCase):
    def test_repo_passports_are_valid(self):
        self.assertEqual(VP.validate_all(), [])

    def test_invalid_passport_reports_required_fields(self):
        problems = VP.validate_passport({"id": "x", "status": "stage-1"}, check_files=False)
        joined = "\n".join(problems)
        for word in ("identity.name", "species", "idPrefix", "pronoun", "packId", "budgetsUsd", "speciesRules"):
            self.assertIn(word, joined)

    def test_duplicate_prefix_and_id_detected(self):
        tmp = os.path.join(ROOT, "build", "stage0", "test_passports")
        os.makedirs(tmp, exist_ok=True)
        for animal_id, prefix in (("aa", "ZZ"), ("bb", "ZZ")):
            with open(os.path.join(tmp, f"{animal_id}.json"), "w", encoding="utf-8") as fh:
                json.dump({
                    "id": animal_id, "status": "stage-1",
                    "identity": {"name": animal_id, "promptNoun": "dog"},
                    "species": "dog", "idPrefix": prefix, "pronoun": "its",
                    "packId": f"pack_{animal_id}", "safeZone": {"x0": 0, "x1": 1, "topEmptyFraction": 0.3},
                    "budgetsUsd": {"pilot": 1}, "speciesRules": {"forbiddenWords": [], "featuresSeedanceBreaks": []},
                }, fh)
        problems = VP.validate_all([os.path.join(tmp, "aa.json"), os.path.join(tmp, "bb.json")], check_files=False)
        self.assertTrue(any("duplicate idPrefix" in p for p in problems), problems)


def node(js, env=None):
    merged = dict(os.environ)
    if env:
        merged.update(env)
    return subprocess.run(["node", "--input-type=module", "-e", js], cwd=ROOT, capture_output=True,
                          text=True, encoding="utf-8", env=merged, check=True)


class TailAndMotionTests(unittest.TestCase):
    def test_mikki_tail_templates_are_byte_identical(self):
        js = r"""
import { loadSuffixes, loadTailTemplates, loadAnimal, renderTailText, suffixText } from './scripts/prompts/lib.mjs';
const s = await loadSuffixes(); const t = await loadTailTemplates(); const m = await loadAnimal('mikki');
const bad = [];
for (const id of Object.keys(s)) if (renderTailText(id, s, t, m) !== suffixText(s, id)) bad.push(id);
console.log(JSON.stringify({ total: Object.keys(s).length, bad }));
"""
        out = json.loads(node(js).stdout)
        self.assertEqual(out["bad"], [])
        self.assertEqual(out["total"], 29)

    def test_daisy_tail_uses_cat_and_no_mikki_nouns(self):
        js = r"""
import { loadSuffixes, loadTailTemplates, loadAnimal, renderTailText } from './scripts/prompts/lib.mjs';
const s = await loadSuffixes(); const t = await loadTailTemplates(); const d = await loadAnimal('daisy');
const text = renderTailText('shared@3', s, t, d);
console.log(text);
"""
        text = node(js).stdout.strip()
        self.assertIn("The cat starts", text)
        self.assertNotIn("dog", text.lower())
        self.assertNotIn("blue-and-white", text)

    def test_motions_library_fields_and_avoid_list(self):
        motions_dir = os.path.join(ROOT, "prompts", "motions")
        files = [f for f in sorted(glob.glob(os.path.join(motions_dir, "*.json"))) if not os.path.basename(f).startswith("_")]
        self.assertGreaterEqual(len(files), 60)
        for path in files:
            with open(path, encoding="utf-8") as fh:
                m = json.load(fh)
            for key in ("motion", "type", "duration", "action_template", "start_pose", "end_pose",
                        "place", "phases", "species", "source_entries", "takes", "accepted", "known_defects"):
                self.assertIn(key, m, f"{path} missing {key}")
            self.assertIn(m["species"], ("any", "dog", "cat-adaptable"))
            if m["species"] != "dog":
                self.assertNotIn("floppy ears", m["action_template"].lower())
        with open(os.path.join(motions_dir, "_avoid.json"), encoding="utf-8") as fh:
            avoid = json.load(fh)
        ids = {row["entry"] for row in avoid["avoid"]}
        self.assertIn("MK-V-14", ids)
        self.assertIn("MK-R-05", ids)
        self.assertTrue(avoid["skipped_green_screen"])
        self.assertTrue(all(x.startswith("MK-O-") for x in avoid["skipped_green_screen"]))

    def test_motion_sources_match_mikki_with_written_allowlist(self):
        # Differences allowed between a rendered Mikki motion and its source action:
        #  - name_to_animal: the accepted action says "Mikki", the template renders "The dog"
        #  - loop_end_sentence: the accepted full prompt has the loop ending sentence that the action field omits
        allowlist = {
            "belly_up_rest": ["name_to_animal"],
            "belly_up_roll": ["name_to_animal"],
            "body_wiggle": ["name_to_animal"],
            "curled_night_sleep": ["name_to_animal", "loop_end_sentence"],
            "frog_sploot": ["name_to_animal", "loop_end_sentence"],
            "happy_hop": ["name_to_animal"],
            "head_shake": ["name_to_animal"],
            "offer_paw": ["name_to_animal"],
            "sleep_donut_night": ["name_to_animal", "loop_end_sentence"],
            "sleep_snore_night": ["loop_end_sentence"],
            "sniff_air": ["loop_end_sentence"],
            "sniff_cushion": ["loop_end_sentence"],
            "spin_in_place": ["name_to_animal"],
            "sun_spot_doze": ["name_to_animal"],
            "tail_thump": ["loop_end_sentence"],
            "tail_wag_standing": ["loop_end_sentence"],
            "window_watch_loop": ["loop_end_sentence"],
        }
        js = r"""
import fs from 'node:fs';
import { loadAnimal, renderTemplate } from './scripts/prompts/lib.mjs';
const m = await loadAnimal('mikki');
const loopRe = /The action unfolds slowly in the middle of the clip, and in the last second the dog is back in exactly the starting pose\./;
const rows = [];
for (const f of fs.readdirSync('prompts/motions').filter((x) => x.endsWith('.json') && !x.startsWith('_')).sort()) {
  const j = JSON.parse(fs.readFileSync('prompts/motions/' + f, 'utf8'));
  if (!j.source_entries || !j.source_entries.length) continue;
  const e = JSON.parse(fs.readFileSync('prompts/library/mikki/' + j.source_entries[0] + '.json', 'utf8'));
  // a retake adds a version: the motion keeps the wording of the version it was taken from
  const v = e.versions.find((x) => x.v === j.source_version) ?? e.versions.slice().sort((a, b) => a.v - b.v).at(-1);
  const sa = String(v.action || '');
  const ren = renderTemplate(j.action_template, m, { supportPlace: j.place });
  if (ren === sa) continue;
  const reasons = [];
  let base = sa.replace(/(^|[.!?]\s+)Mikki\b/g, '$1The dog').replace(/\bMikki\b/g, 'the dog');
  if (base !== sa) reasons.push('name_to_animal');
  const fm = String(v.full_prompt || '').match(loopRe);
  let expect = base;
  if (fm && !/The action unfolds slowly in the middle/.test(sa)) {
    expect = base + ' ' + fm[0];
    reasons.push('loop_end_sentence');
  }
  rows.push({ motion: j.motion, source: j.source_entries[0], reasons, matchesExpected: ren === expect });
}
console.log(JSON.stringify(rows));
"""
        rows = json.loads(node(js).stdout)
        allowed_rows = []
        for row in rows:
            self.assertTrue(row["matchesExpected"], f"{row['motion']}: unexpected difference from source {row['source']}")
            self.assertEqual(sorted(row["reasons"]), sorted(allowlist.get(row["motion"], [])),
                             f"{row['motion']}: reasons {row['reasons']} not on the written allowlist")
            allowed_rows.append((row["motion"], row["reasons"]))
        print("\nMotion source allowlist (printed):")
        for motion, reasons in allowed_rows:
            print(f"  {motion}: {', '.join(reasons)}")
        self.assertTrue(allowed_rows)
        listed = {name for name, _ in allowed_rows}
        self.assertEqual(listed, set(allowlist.keys()))

    def test_all_motions_render_cleanly_for_both_animals(self):
        js = r"""
import fs from 'node:fs';
import { loadAnimal, renderTemplate, loadSuffixes, loadTailTemplates, renderTailText } from './scripts/prompts/lib.mjs';
const m = await loadAnimal('mikki'); const d = await loadAnimal('daisy');
const s = await loadSuffixes(); const t = await loadTailTemplates();
const issues = [];
const pawRx = /\b(lifts?|raises?|offers?|licks?|scratches?)\b(?:(?!\b(?:head|chin|nose|eyes?|ears?|tail|body)\b)[^.;]){0,70}\bpaws?\b/i;
for (const f of fs.readdirSync('prompts/motions').filter((x) => x.endsWith('.json') && !x.startsWith('_')).sort()) {
  const j = JSON.parse(fs.readFileSync('prompts/motions/' + f, 'utf8'));
  for (const [who, p] of [['mikki', m], ['daisy', d]]) {
    const text = renderTemplate(j.action_template, p, { supportPlace: j.place });
    if (/\{[^}]+\}/.test(text)) issues.push([j.motion, who, 'unresolved placeholder']);
    if (/\b(He|It)\s+(eyes?|body|tail|head|paws?|ears?|nose|chest|back|fur|coat|collar|legs?|face|belly|behind)\b/.test(text)) issues.push([j.motion, who, 'He/It + noun']);
    if (/,,|,\.|\.\.|;\s*[.,;]/.test(text)) issues.push([j.motion, who, 'double punctuation']);
    if (/(^|[.!?]\s+)[a-z]/.test(text)) issues.push([j.motion, who, 'lowercase after full stop']);
    if (/^the \{Animal\}/.test(j.action_template)) issues.push([j.motion, who, 'lowercase template start']);
    if (who === 'daisy') {
      if (/floppy ears|Keep the dog|blue-and-white|striped cushion/i.test(text)) issues.push([j.motion, who, 'mikki species/room wording']);
    }
    if (pawRx.test(text)) {
      for (const sid of j.suffix_ids || []) {
        const tail = renderTailText(sid, s, t, p, { place: j.place });
        if (/all four paws stay/i.test(tail)) issues.push([j.motion, who, `paw-tail conflict with ${sid}`]);
      }
    }
  }
}
console.log(JSON.stringify(issues));
"""
        issues = json.loads(node(js).stdout)
        self.assertEqual(issues, [])

    def test_daisy_windowsill_tail_and_mikki_window_tail(self):
        js = r"""
import { loadSuffixes, loadTailTemplates, loadAnimal, renderTailText } from './scripts/prompts/lib.mjs';
const s = await loadSuffixes(); const t = await loadTailTemplates();
const m = await loadAnimal('mikki'); const d = await loadAnimal('daisy');
console.log(JSON.stringify({
  mikki: renderTailText('loop_window@1', s, t, m, { place: 'window' }),
  mikkiDefault: renderTailText('loop_window@1', s, t, m),
  daisy: renderTailText('loop_window@1', s, t, d, { place: 'windowsill' }),
  daisyWindow: renderTailText('loop_window@1', s, t, d, { place: 'window' }),
}));
"""
        r = json.loads(node(js).stdout)
        self.assertIn("The dog stays at the window with its front paws on the windowsill", r["mikki"])
        self.assertEqual(r["mikki"], r["mikkiDefault"])
        self.assertIn("The cat stays on the wide windowsill with its whole body the whole time", r["daisy"])
        self.assertIn("The cat stays on the wide windowsill with its whole body the whole time", r["daisyWindow"])

    def test_new_motion_rendering_daisy(self):
        out_dir = os.path.join(ROOT, "build", "stage0", "test_motion_render")
        os.makedirs(out_dir, exist_ok=True)
        for motion, entry_id, start, end in (
            ("sit_slow_blink", "DS-T-01", "animals/daisy/anchors/day_sitting.png", "animals/daisy/anchors/day_sitting.png"),
            ("curled_night_sleep", "DS-T-02", "animals/daisy/anchors/night_sleeping_curled.png", "animals/daisy/anchors/night_sleeping_curled.png"),
            ("sniff_air", "DS-T-03", "animals/daisy/anchors/day_standing.png", "animals/daisy/anchors/day_standing.png"),
            ("lying_to_sitting", "DS-T-04", "animals/daisy/anchors/day_lying.png", "animals/daisy/anchors/day_sitting.png"),
        ):
            subprocess.run([
                "node", "scripts/prompts/new.mjs", "--animal", "daisy", "--motion", motion,
                "--id", entry_id, "--anchor", "proof", "--start", start, "--end", end,
                "--out-dir", out_dir, "--allow-missing-files", "--force",
            ], cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8")
            with open(os.path.join(out_dir, f"{entry_id}.json"), encoding="utf-8") as fh:
                e = json.load(fh)
            v = e["versions"][0]
            self.assertEqual(e["status"], "тест")
            self.assertEqual(e["animal"], "daisy")
            self.assertNotIn("{", v["action"])
            self.assertNotIn("dog", v["full_prompt"].lower())
            self.assertTrue(v["why"])
            if motion == "sit_slow_blink":
                self.assertIn("Both eyes close slowly together", v["full_prompt"])
                self.assertNotIn("the eyelid", v["full_prompt"].lower())
            if motion == "sniff_air":
                self.assertIn("No visible breath, steam or mist in the air.", v["full_prompt"])
            if motion == "curled_night_sleep":
                self.assertIn("The room stays dark", v["full_prompt"])
                self.assertIn("No visible breath, steam or mist in the air.", v["full_prompt"])
                self.assertIn("the cat does not stretch", v["full_prompt"])
            if motion in ("paw_groom", "lying_to_sitting"):
                self.assertEqual(e["versions"][0]["suffix_ids"], ["paws_free@1"])
                self.assertNotIn("All four paws stay", v["full_prompt"])
                self.assertIn("front paw" if motion == "paw_groom" else "front paws", v["full_prompt"])
            if motion == "lying_to_sitting":
                self.assertIn(e["type"], ("transition",))

    def test_new_motion_refuses_dog_motion_for_cat(self):
        res = subprocess.run([
            "node", "scripts/prompts/new.mjs", "--animal", "daisy", "--motion", "beg",
            "--id", "DS-T-99", "--anchor", "proof", "--start", "a.png", "--end", "a.png",
            "--out-dir", os.path.join(ROOT, "build", "stage0", "test_motion_render"), "--allow-missing-files",
        ], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("dog-specific", res.stderr + res.stdout)


class SheetGuardTests(unittest.TestCase):
    def test_uniform_crop_and_empty_canon_are_rejected(self):
        import numpy as np
        import anchor_tools as AT
        with self.assertRaises(RuntimeError) as ctx:
            AT._guard_uniform(np.zeros((16, 16, 3), dtype=np.uint8), "test uniform")
        self.assertIn("nearly uniform", str(ctx.exception))
        pp = AT.passport("mikki")
        with self.assertRaises(RuntimeError) as ctx2:
            AT._mask_for_image(pp, pp["plates"]["day"], "day", None, "canon")
        self.assertIn("no animal", str(ctx2.exception))


class LintRuleTests(unittest.TestCase):
    def _write(self, name, entry):
        d = os.path.join(ROOT, "build", "stage0", "test_lint_daisy")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{name}.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(entry, fh, ensure_ascii=False, indent=2)
        return p

    def _entry(self, entry_id, action, suffix_id, date="2026-12-24"):
        prompt = action + " Static tripod shot. The cushion, windowsill, shelf, and room remain completely frozen, rigid, and locked in position. All four paws stay on the cushion. Movements are slow and smooth, no sudden snaps. The cat starts in exactly the first image pose and ends in exactly the last image pose."
        return {
            "id": entry_id, "animal": "daisy", "type": "idle", "anchor": "day_sitting",
            "start": "out/room-v2/bases/base_day_sitting_S18_c2.png",
            "end": "out/room-v2/bases/base_day_sitting_S18_c2.png",
            "duration": 5, "family": "test", "status": "тест", "place": "cushion",
            "versions": [{"v": 1, "date": date, "action": action, "suffix_ids": [suffix_id],
                          "full_prompt": prompt, "why": "test"}],
            "takes": [],
        }

    def test_daisy_dog_and_mikki_look_are_errors(self):
        p = self._write("dog_bad", self._entry("DS-X-01", "The dog sits on the blue-and-white striped cushion and blinks.", "loop_viewer@1"))
        res = subprocess.run(["node", "scripts/prompts/lint.mjs", "--animal", "daisy", "--allow-missing-files", p],
                             cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn('forbidden word "dog"', res.stdout)
        self.assertIn("blue-and-white", res.stdout)

    def test_rule26_warns_for_new_sniff_without_breath_sentence(self):
        p = self._write("sniff_new", self._entry("DS-X-02", "The cat sits on the cushion and sniffs the air, then returns to the starting pose.", "loop_calm@1"))
        res = subprocess.run(["node", "scripts/prompts/lint.mjs", "--animal", "daisy", "--allow-missing-files", p],
                             cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        self.assertIn("rule 26", res.stdout)
        self.assertIn("No visible breath, steam or mist in the air.", res.stdout)

    def test_rule26_ignores_old_entry(self):
        p = self._write("sniff_old", self._entry("DS-X-03", "The cat sits on the cushion and sniffs the air, then returns to the starting pose.", "loop_calm@1", date="2026-12-20"))
        res = subprocess.run(["node", "scripts/prompts/lint.mjs", "--animal", "daisy", "--allow-missing-files", p],
                             cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        self.assertNotIn("rule 26", res.stdout)

    def test_paw_action_with_all_four_paws_tail_is_error_for_new_entries(self):
        action = "The cat sits on the cushion and raises one front paw to lick it, then settles back into the starting pose."
        entry = self._entry("DS-X-04", action, "loop_viewer@1")
        entry["versions"][0]["full_prompt"] = action + " Static tripod shot. The cushion, windowsill, shelf, rug, door and room remain completely frozen, rigid, and locked in position. The window view stays exactly the same. All four paws stay on the cushion. The cat keeps looking at the viewer as in the image. Movements are slow, smooth and natural, no sudden snaps. The cat begins in the exact pose of the first frame and settles smoothly into the exact pose of the final frame."
        p = self._write("paw_conflict", entry)
        res = subprocess.run(["node", "scripts/prompts/lint.mjs", "--animal", "daisy", "--allow-missing-files", p],
                             cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("all four paws stay on the cushion", res.stdout)

    def test_paid_run_guard_refuses_provisional_or_unapproved(self):
        js = r"""
import { loadAnimal, assertPaidRunAllowed } from './scripts/prompts/lib.mjs';
const d = await loadAnimal('daisy'); const m = await loadAnimal('mikki');
const out = {};
try { assertPaidRunAllowed(d, 'daisy', [{ id: 'DS-S-01', start: 'animals/daisy/anchors/day_sitting.png', end: null }]); out.daisy = 'allowed'; }
catch (e) { out.daisy = String(e.message); }
try { assertPaidRunAllowed(m, 'mikki', [{ id: 'X', start: 'out/loops-20/anchors/day_under_blanket.png', end: null }]); out.mikkiUnapproved = 'allowed'; }
catch (e) { out.mikkiUnapproved = String(e.message); }
try { assertPaidRunAllowed(m, 'mikki', [{ id: 'MK-S-01', start: 'out/base-pack/b1/bookend/canon/day_standing.png', end: 'out/base-pack/b1/bookend/canon/day_standing.png' }]); out.mikkiApproved = 'allowed'; }
catch (e) { out.mikkiApproved = String(e.message); }
console.log(JSON.stringify(out));
"""
        r = json.loads(node(js).stdout)
        self.assertIn("provisional", r["daisy"])
        self.assertIn("unapproved", r["mikkiUnapproved"])
        self.assertEqual(r["mikkiApproved"], "allowed")


if __name__ == "__main__":
    unittest.main()
