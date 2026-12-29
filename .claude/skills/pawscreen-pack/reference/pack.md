# Pack v2 (E4b from raw)

Reference build: `out/exp/e4b_raw_v2/mikki_room_v2/` (`manifest.json`, `APP_SPEC.md`, `QA.json`, `clips/`, `bg_*.png`). Builder: `scripts/pack_v2/` (`python scripts/pack_v2/build_pack.py --animal mikki --out build/pack_v2_repro`; config `scripts/pack_v2/config/mikki.json`, spec `scripts/pack_v2/data/APP_SPEC.md`, tests `python -m unittest discover -s scripts/pack_v2/tests`). Read `APP_SPEC.md` before changing anything - the app implements it exactly.

Zoom note: the one zoom rule is in the skill (after Seedance's 1.021 zoom the room must match the target pack plate; `scripts/anchors/prepare_input.py` prepares new inputs). The pack builder's calibrated per-take de-zoom + registration (0.979 + (7, 13) for Mikki) **stays as the final safety net** for raw takes and does not replace input preparation.

Resampling (24 Dec, v2.2.4): `scripts/pack_v2/resample.py` is the shared output resampler: Lanczos 8 taps (Lanczos-4), same pixel convention, separable, clipped 0..255. `config/mikki.json -> "resample": "lanczos"` selects it; `"bilinear"` (or env `PACK_V2_RESAMPLE=bilinear`) reproduces v2.2.3. Registration, masks, gates that measure and rect/mask detection keep the old bilinear path (setup, h16 measurement, edge_lib raw sampling), so transforms/masks/rectangles stay identical. Build v2.2.4: `python scripts/pack_v2/build_pack.py --animal mikki --out build/pack_v2_2_4 --split-out build/pack_v2_2_4_split` (checks in `<out>/checks/`). Identity clips are byte-identical to v2.2.3; rebuild only resampled clips.

## Format
- 720x1280, 24 fps, H.264 yuv420p, CRF 20, BT.709 limited range (tags must match the data).
- `bg_morning.png`, `bg_day.png`, `bg_evening.png`, `bg_night.png`: full frames at the calibrated room alignment (Mikki: affine 0.979 + (7, 13) vs the raw Seedance frame). Never rescale, crop or re-grade them in the app.
- `mode: patch` - the mp4 is only the rectangle around the animal's motion; composite `out = plate*(1-a) + patch*a`, `a` = smoothstep feather 32 px on interior rectangle edges only (edges on the frame border are opaque).
- `mode: fullframe` - a complete frame, for clips whose motion does not fit a patch or that fail the patch gates; one global per-phase level offset to the phase plate.
- `exposure_ramp: 16` - the first/last 16 frames are offset per frame so the static room stays level with the clip body (Seedance's bright end blocks). The app adds no colour, gain or ramp of its own.
- Manifest flags: `mode`, `hardJoin`, `avoidNext`, `disabled` + `disabledReason`, `trimmed`, `hiddenOnly` (new poses entered only while the screen is off), `place`. Per-clip fields the app parses: `id`, `file`, `phase`, `kind`, `trigger`, `poseStart`, `poseEnd`, `durationSec`, `weight`, `cooldownMin`, `family`, `lookAtViewer`, `energy`. Keep field names stable.
- Mikki v2: 273 enabled / 14 disabled entries, 194 patch / 79 fullframe, ~127 MiB.

## Build rules
1. Inputs are the raw Seedance takes only (plus the plates). One step, no intermediate processed clips. Morning/evening versions come from the raw day takes in the same step.
2. One colour correction per frame, global (whole frame or whole patch, including the animal). No local or spatial fields.
3. **Verdict gate is an ALLOWLIST:** only takes with an accepted library verdict (`годен` / `с оговоркой`, or explicitly legacy-approved) may be enabled; any `брак` / `не берём` / rejected or missing verdict fails the build. Everything else is excluded and listed; keep pack `verdicts.json` in sync; cross-check csv in the build folder.
4. **Graph gate:** every enabled clip has a continuation and a path back to the main idle; no dead ends, no islands. Disabling a clip re-runs the gate.
   **Pose gate (28 Dec):** `python scripts/qa/check_pose_pictures.py <pack>` must report 0 ends on another picture. A take made from another picture of an anchor gets the pose `<anchor>_b` (`s5_spec.SECOND_PICTURE`).
5. Metrics over all frames, measured against raw too: seam level step, room level drift, residual vs plate, patch edge, ramp hump. Report the worst 10 with clip ids.
6. Never trim actions to fix a seam; disable the clip and put it on the regenerate list instead.
7. `validate_pack.py` (file sizes vs rects, plates 720x1280, every file exists) must pass.
8. **Edge fill after de-zoom uses the per-frame dog mask** (pack v2.2.3 / 6c-6d): fill the no-source border band (+8 px feather) with plate, but blend the raw dog last with a per-frame mask (temporal background-median deviation >35 or stationary residual >150, dilate 4, temporal max +/-1, Gaussian sigma=3). Plate-only fill caused block shifts; dog-mask fill fixed 22 clips (18-19 Dec).

## Blind phone check before the app
Sequences per phase (day, morning, evening, night, day with a surprise) and single loops, raw vs built, key outside the folder (see `qa.md`). Pavel's "practically perfect" is the bar.

## Before the hand-off
Rows 1-6 of `final-checks.md`, and the light and weather kit of the room (`light-weather.md`). Every day clip of the pack must be in the kit.

## Hand-off to the app (stage 8, other repo)
- `C:\MyProjects\petanimation-android\tools\import_pack_v2.py` copies the pack into the install-time asset pack module (`mikkicontent/` for Mikki) and validates it. A new animal needs its own pack id and delivery decision (another asset pack module, on-demand/fast-follow, or download) - Pavel decides; Play asset pack size limits apply.
- The app session runs in that repo with its own `CLAUDE.md`; this repo is only read from there.
