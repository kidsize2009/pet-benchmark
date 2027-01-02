# Mikki pack v2 builder (`scripts/pack_v2/`)

Version-controlled reconstruction of the code path that produced the accepted
pack **v2.2.3** (`out/exp/e4b_raw_v2/mikki_room_v2_2_3`): base v2 raw rebuild,
loops-20 per-take registration + 5c fill, locomotion A1, MK-H-16 retake-v2,
6c/6d edge fill with the per-frame dog mask, verdict whitelist, D1 split.

No generation / API calls: the pack is rebuilt from the raw takes and the prompt
library verdicts only. All paths are relative to the repo root and come from
`config/mikki.json`; there are no absolute paths or keys in code.

## Rebuild

From the repo root:

```powershell
python scripts/pack_v2/build_pack.py --animal mikki --out build/pack_v2_repro
```

Outputs:

* `build/pack_v2_repro/` — full pack:
  `manifest.json`, `QA.json`, `APP_SPEC.md`, `verdicts.json`,
  `bg_{morning,day,evening,night}.png`, `clips/*.mp4` (325 files, 408 enabled
  entries, 418 entries total with 10 disabled; MK-V-14 removed from all phases).
* `build/pack_v2_repro_split/` — D1 split:
  `mikkibase/src/main/assets/packs/mikki_room_v2/{manifest.json,verdicts.json,bg_*.png,APP_SPEC.md,clips/}`
  and
  `mikkiplus/src/main/assets/packs/mikki_room_v2/{manifest_plus.json,verdicts.json,clips/}`,
  plus `split_files.csv` and `split_summary.json`. The Android P2 import sync
  renames the plus `verdicts.json` to `verdicts_plus.json`.
* Temporary masks/registration/results: `build/pack_v2_work/` (configurable with
  `--work-dir`; stage result JSONs are cached there so `--resume` continues an
  interrupted run).

Useful flags: `--workers N` (default `min(8, cpu_count)`), `--resume`,
`--reuse-setup` (reuse masks/registration already in the work dir),
`--skip-media-check`, `--no-split`, `--split-out <dir>`,
`--only-stages base,base_probe,loops,a1,h16,edge`.

Runtime is dominated by ffmpeg + the exact float warp (~1.5–2.5 h on 8 logical
cores for all 328 clips; every clip was rebuilt from raw with no generation).

Tests for the pure parts:

```powershell
python -m unittest discover -s scripts/pack_v2/tests -v
```

## Inputs (read-only)

Configured in `config/mikki.json`:

* raw takes: `out/base-pack/{b1,b3,b3-fix,b4,b5,b6,b7}/bookend/raw/*.mp4`
  (+ retakes/h09/armchair explicit raws), `out/loops-20/raw/*.mp4`,
  `out/locomotion-a1/*.mp4`, `out/base-pack/b3-fix/20261130T205911/MK-H-16.mp4`;
* base dezoom affines next to the raw takes (`bookend/verify.json`);
* prompt library verdicts/metadata: `prompts/library/mikki/*.json` (only source
  of verdicts; `_legacy_approved.json` is archived/empty);
* plates: `out/exp/colourfix3/mikki_room_v2/bg_{morning,day,evening}.png`,
  `out/exp/e4b_patch/bg_night.png`;
* canon images: `out/base-pack/b1/bookend/canon/*.png`;
* loops-20 anchors: `out/loops-20/anchors4e|4f/*.png`;
* A1 per-frame metrics CSVs: `out/locomotion-a1/metrics/*_frames.csv`;
* committed data snapshots in `scripts/pack_v2/data/`: base manifest metadata
  (`base_manifest.json`), census rects (`census.csv`), disabled list
  (`disabled.json`), static/union dog masks (`static_masks.zip`,
  `union_masks.zip`), zone masks, `APP_SPEC.md` template.

## Steps and code map

| # | step | script(s) in `scripts/pack_v2/` | original | inputs | outputs / parameters |
|---|------|---------------------------------|----------|--------|----------------------|
| 1 | base v2 clips from raw (+ MK-H-09 refine) | `cf4_common.py`, `e4b2_common.py`, `canon.py`, `ramp_gate.py`, `rebuild_join.py`, `rebuild_exact.py`, `rebuild_global.py`, `refine_global.py` (config `base.refine_clips`), `workers.py` | `out/exp/_work/e4b_raw_v2/*`, `colourfix4/cf4_common.py` | raw takes b1–b7, base masks/union, census, plates, canons, verify affines | patch: 3×3 edge-weighted field from a decoded trial, exposure ramp 16 frames, feather 32, rects R1/R2/R3/R1n/R2n/R3n; fallback fullframe: one global per-channel offset + canon bookend; `RESTORE` set uses relaxed swept rect / raw-end hardJoin; MK-H-09 fullframe global gate refined with the per-frame extra global offset loop (4 passes). |
| 2 | loops-20 registration (5b) | `setup.py` (`prepare_loops`), `s5_spec.py`, `s5_common.py` | `build/stage5b/register_takes.py` | `out/loops-20/raw`, loop box masks, plates | 36 takes, 13 body frames (`range(12,109,8)`), robust Gauss-Newton isotropic scale+translation on static room; identity when max displacement ≤ 0.5 px (14 identity, 22 measured ~1.021 zoom); `stage5b/registration.json`. |
| 3 | loops-20 build + 5c bottom band | `workers.py` (`work_loops`), `s5b_common.py`, `s5c_common.py` | `build/stage5b/build_v21b.py`, `build/stage5c/s5c_common.py` | raw takes, registration, masks/rects, anchors4e/4f | belly-up/roll seams blend 4 frames to anchors4e/4f; one global per-channel offset + 16-frame exposure; measured transforms get 8 px feathered plate fill (`edge_feather=8`); 96 loops stems (94 direct + S-61_v2 / S-61_v3draft in step 6). |
| 4 | locomotion A1 (v2.2) | `setup.py` (`prepare_a1`), `s6_spec.py`, `s6_common.py`, `workers.py` (`work_a1`) | `build/stage6/prepare_masks.py`, `register.py`, `build_v22.py` | `out/locomotion-a1/*.mp4` + metrics CSVs, library, sitting canon | 5 takes × day/morning/evening = 15 clips; bbox union + 12 px pad; 13-frame registration (all identity); sitting-canon bookend; patch gate only where it passes (MK-E-05_t2 day), else fullframe. |
| 5 | v2.2.1 rejections + verdict gate (6b) | `manifest.py`, `verdict_gate.py` | `build/stage6b/build_v221.py`, `record_verdicts_r.py`, `verdict_gate.py` | library verdicts, manifest/QA | removes MK-R-05/06/09/10 entries/files, marks QA excluded, drops `avoidNext`; whitelist accept `годен`/`с оговоркой`, reject `брак`; writes `verdicts.json`. |
| 6 | MK-H-16 retake-v2 (6c) | `h16_build.py`, `workers.py` (`work_h16`) | `build/stage6c/h16_build.py` | b3-fix retake-v2 raw, standing canon, provisional base union mask | registration identity, swept mask (dev > 25, cushion zone, dilate 4), standing-canon bookend, fullframe; 3 files (day/morning/evening; bedtime aliases evening). |
| 7 | edge fill fix (6d) | `edge_fix.py`, `edge_lib.py`, `workers.py` (`work_edge`); `rebuild_exact.py`/`rebuild_global.py`/`s5b_common.py` hooks | `build/stage6c/edge_fix.py`, `edge_lib.py`, `build/stage6d/rebuild_edges_v223.py` | raw takes, masks, registration, plates | 22 edge-affected clips; per-frame raw dog mask in edge band (`dev_t=35`, `res_t=150`, dilate 4, temporal max ±1, Gaussian σ=3); plate+8 px feather everywhere else, dog blended last; base clips keep their v2 mode/hardJoin; 10 patch + 10 fullframe base, 2 loops (S-61) fullframe. |
| 8 | finalize + split + verdict check | `build_pack.py`, `manifest.py`, `verdict_gate.py` | `build/stage6c/finalize_v222.py`, `build/stage6d/finalize_v223.py`, `split_v223.py`, `validate_v223.py` | clip build records, library | v2.2.3 manifest/QA/APP_SPEC/plates; library-only verdict gate; D1 split by FreeSet.kt rules (`split.cushion_poses/free_habits/free_reactions/free_stories/weather_tokens`); base/plus verdicts (`mikki_base`/`mikki_plus`). |

## How to add a clip (whitelist rule)

1. **Verdict first.** Add the take verdict in the prompt library
   (`prompts/library/mikki/<id>.json`, take `verdict: "годен"` or
   `"с оговоркой"` with reviewer/date/source). The builder never accepts an
   unverdicted or `брак` take: `verdict_gate` fails the build and lists every
   offending enabled clip. There is no bypass list — `_legacy_approved.json` is
   archived/empty.
2. Add/choose the raw path + registration/mask source in the relevant spec
   (`s5_spec.py` for loops-20 takes, `s6_spec.py` for locomotion A1 takes, or
   the base raw registry in `cf4_common.py`).
3. Declare the phase copies, patch rect (or `FULL`) and any pose/anchor mapping;
   the build reruns registration, masks, gates and patch/fullframe choice from
   raw.
4. Rebuild; the gate writes the new take into `verdicts.json` and the D1 split
   puts the clip into base or plus by the FreeSet rules.

## Repairs of accepted takes (26 Dec 2026)

Two loops-20 poses had a visible defect that a new generation would not have
been worth. Both are fixed in the build and accepted by Pavel (26 Dec).

* **Contour line, MK-S-60 (frog sploot).** The anchor dog was enlarged 1.63x
  together with its sharpened cut-out edge, so both takes start and end with a
  jagged light line. `raw_repair.py` (needs opencv) redraws only that line and
  writes `out/loops-20/raw_fixed/<take>.mp4`; `paths.loops.raw_fixed` in the
  config makes the builder read the repaired file. The provider raw is not
  changed. The per-frame dog masks are in `data/raw_repair/`. Run it once
  before a full build on a clean checkout:
  `python scripts/pack_v2/raw_repair.py`.
* **Stripes at the right border, MK-S-61 (sunny spot).** The raw frame cuts the
  dog, and the ~1.02 zoom leaves 8 columns with no source. `edge_stretch` in
  the config stretches the last 160 columns of the listed rows instead of
  clamping (`edge_fix.EdgeStretch`).

Only these 8 clip files changed (MK-S-60_v2 and _fal x day/morning/evening,
MK-S-61_v2, MK-S-61_v3draft). Names, durations, manifest entries and the pack
version v2.2.4 stay the same.

When an anchor is enlarged, cut the dog out again at the new size: never scale
a sharpened edge.

## Two pictures of one anchor (28 Dec 2026)

Clips of one manifest pose are joined without a cut, so they must start and end
on the same picture. Six loops-20 takes used another picture of the same anchor
(`s5_spec.SECOND_PICTURE`: 50b, 50b_fal, 61_v3draft, 62_3d, 63_3f, 64_c3): the dog
changed its size when the app went from one take to the other. The manifest now
writes the pose `<anchor>_b` for them. A new take made from a new anchor picture
goes into that list.

## Retakes for 0.1.38 (31 Dec 2026)

Ten takes born from accepted frames (`anchors.md`, section 2) replace eight old ones. They
are built with `simple_profile.py --jobs scripts/pack_v2/data/jobs_0138.json` into
`out/retakes-0138/pack/` and put into the app by hand; the full builder still makes v2.2.4.
Job options added for them:

* `rect`: the patch chosen by hand, with its own colour offset measured inside the patch;
* `levelEveryFrame`: the room level is held in every frame, with a fixed fine grain before
  the 8-bit rounding (room step 0.2-0.5 instead of up to 0.85);
* `bookendAnchor`: all loops of a pose and the movement into it share one picture;
* `maskSamples`, `gateLimits`, `crf`.

Raw files have one name per take (`MK-S-59_v4a.mp4`): the verdict gate finds a take by its
file name.

## Checks run by the builder

* `verdict_gate.check_manifest`: library-only allowlist for every enabled clip;
  writes `verdicts.json` and the cross-check CSV in the work dir.
* `_validate`: expected clip files == non-excluded QA stems (no missing/extra),
  manifest/QA mode agreement, patch rect agreement, plate files present, and
  (unless `--skip-media-check`) decoded size 720×1280 or patch rect size and
  duration vs QA frames for every clip.
* D1 split: `verdict_gate.check_manifest` on both `manifest.json` and
  `manifest_plus.json`; all split files copied byte-for-byte, no overlap files.
* Unit tests (`tests/test_pack_v2.py`): whitelist rules, base/plus split rules,
  manifest lineage/counts (418 entries / 408 enabled / 10 disabled), patch
  application.

## Layout

* `build_pack.py` — CLI entry point.
* `config/mikki.json` — paths, render/gate thresholds, phases/plates, rects,
  edge-affected list, split rules (matching FreeSet.kt), pack id.
* `paths.py` — repo-root/work-dir resolution (env `PACK_V2_WORK_DIR`).
* `workers.py`, `setup.py` — process-pool stages and deterministic mask/rect/
  registration preparation.
* `manifest.py`, `verdict_gate.py` — pure manifest/split/whitelist logic.
* `cf4_common.py`, `e4b2_common.py`, `canon.py`, `colourfix2_common.py`,
  `ramp_gate.py`, `rebuild_join.py`, `rebuild_exact.py`, `rebuild_global.py`,
  `refine_global.py`, `s5_spec.py`, `s5_common.py`, `s5b_common.py`,
  `s5c_common.py`, `s6_spec.py`, `s6_common.py`, `edge_fix.py`,
  `edge_lib.py`, `h16_build.py` — algorithms preserved from the original
  one-off scripts (restructured for relative paths and runtime configuration
  only).
* `data/` — committed metadata/mask snapshots and the APP_SPEC template.
