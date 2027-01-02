# State of the tools

History and limits of the scripts. Read it when a tool behaves strangely or before you change one; it is not needed for a normal run.

## Clean room tools (made and tested 2 Jan 2027)
`clean_take.py`, `mask_tracks.py`, `clip_gate.py`, `preview_chain.py`, `ledger.py`, cleaned input in `simple_profile.py` and `update_pack.py`. Tested on six finished takes of Mikki, small model `sam2.1_t.pt` at 640 (S-67 with the body from `sam2.1_b.pt` at 1024), no point set by hand:

| Take | What is hard | Gate before | Gate after | The dog at twelve moments (looked at) |
|---|---|---|---|---|
| MK-S-69_b | lies down at the door, boards and chair leg | RED 3127 | 0 | whole; some of his shadow at the bowls belongs to the silhouette |
| MK-V-10 | turns on the cushion | RED | 0 | whole |
| MK-V-12 | spins fast, plaid behind him | RED 4359 | 0 | whole in 11; in frame 87 the blurred tail is torn in two |
| MK-G-08 | 12 s, turns round twice | RED 1545 | 0 | whole (before the last correction an ear and the tail were missing) |
| MK-E-04_t2 | runs out of the picture and back | RED 9287 | 0 | whole; `lost` 2501 at frame 140 is his deep shadow on the sunny rug |
| MK-S-67_a | night, curls up | RED | 0 | whole (the tail needed its own pass) |

- **The gate was green also when an ear or the tail was missing.** `look`, `lost` and the sheet are the only protection against that. Five of the six takes are marked `look=True`: the limits are careful, open the sheet.
- One take went the whole way raw -> clean -> `simple_profile.py` -> gate (MK-S-69_b, day, morning, evening): 0 changing pixels in all three lights, room level within 0.5 of the plate, frame-to-frame step 0.1 (the old way: up to 2.0 and 0.9).
- `clip_gate.py --self-test`: 8 known faults red, their repairs green (one hand-made repair keeps 10 % of the fault).
- Not tested yet: another animal, long fur, a white or cream animal, the armchair and the windowsill as the place (`places` in the passport), a take on a Windows computer.
- Found by the gate in Mikki's accepted pack and left as it is: a soft patch of light on the floor left of the cushion still moves a little in G-08, V-12 and about ten more day clips (S-65, S-57, V-13, E-01, E-06 ...), and the lowest 10-12 rows of the floor are smeared in V-12, V-13 and E-01. To be repaired with `clean_take.py` in the next update of the pack.

## Zoom rule (one rule, 24 Dec)
Fact: Seedance 2.0 enlarges every 720x1280 input by 1.021. **After Seedance's zoom the room must match the TARGET PACK PLATE of that animal.**
- anchor room is at the same scale as the pack plate -> pre-shrink it (A2 case);
- anchor room is already 1/1.021 of the pack plate (Mikki anchors in `out/room-v2/bases`) -> send as is;
- anything else -> stop with an error.

`python scripts/anchors/prepare_input.py --anchor <png> --animal <id> --phase <phase> --run <tag>` measures the static room (animal masked out) against the animal's pack plate, picks the case, writes `<out>/<run>/inputs/<anchor>_prepared.png` + JSON (measured scale, shift, case, sha256). The Seedance model is the mean of the 45 takes in `out/quality-q1/zoom_fact.json` (f0+f60), not the single A2 take. `generate.mjs` and `seedance_fallback.mjs` call it for new runs, upload the prepared start/end frames, keep the original anchor paths in the library entry and log both. Old takes/entries are untouched. The final per-take pack registration/de-zoom in `scripts/pack_v2/` stays as a safety net.


## Resolution (Pavel's verdict, 24 Dec)
- Pavel's verdict: SeedVR2 1080p looked best, 720p with sharper resampling + sharpening in the app second, the current pack third.
- **Decision: 720p stays.** Rebuild with sharp resampling (Lanczos) and add sharpening in the app. SeedVR2 for the whole pack is decided later, after a 5-clip test inside the wallpaper.
- Do not record a 1080p winner before that 5-clip test.


## Stage 0 - tooling (done 24-25 Dec 2026)
**Done (part 1, 24 Dec 2026):**
- `animals/<id>/animal.json` passport: extended template (`templates/animal.json`), validator `scripts/animals/validate_passport.py`, `animals/mikki/animal.json` (existing data only; nulls reported), `animals/daisy/animal.json` (template + wiki card; cushion ~70%; prefix DS proposed).
- Zoom rule: `scripts/anchors/prepare_input.py` measures the room against the pack plate and picks pre-shrink / send-as-is / error; wired into `scripts/prompts/generate.mjs` and `scripts/providers/seedance_fallback.mjs` for new runs; offline test on 3 anchors of each kind under `out/stage0-zoom-test/inputs/` + `build/stage0/zoom_test_table.json`.
- Prompt tools are animal-aware (`--animal <id>` or `PAWSCREEN_ANIMAL`, default `mikki`): `scripts/prompts/lib.mjs`, `new.mjs`, `lint.mjs`, `generate.mjs`, `stats.mjs`. Tails are templates in `prompts/tail_templates.json` rendered from the passport; Mikki renders byte-identical to `prompts/suffixes.json` (all 28 tails templated). Lint uses species/passport rules (forbidden words/phrases/features, rule 25 wording, rule 26 breath warning for new entries); rule 26 added to `prompts/rules.md`.
- Motion library: `prompts/motions/<motion>.json` from accepted Mikki entries + `_avoid.json`; `scripts/prompts/new.mjs --animal <id> --motion <motion>` creates entries with status `тест`, rendered action, right tail and `why`.
- Anchor tools promoted to `scripts/anchors/`: `anchor3d.py`, `rematte.py`, `matte_fal.mjs` (paid matting behind `--cap`), `matte_color.py`, `anchor_tools.py` (matte, clean, scale, seat, composite, check, size-sheet, edges-sheet), `prepare_input.py`; `scripts/qa/scale_anchor.mjs` takes plates from the passport. Regression rebuild of loops-20 `MK-S-61`/`MK-S-62` from mattes on disk: max abs diff 0 vs approved files.
- Pack v2 builder lives in `scripts/pack_v2/` (config `scripts/pack_v2/config/mikki.json`, spec `scripts/pack_v2/data/APP_SPEC.md`, tests `python -m unittest discover -s scripts/pack_v2/tests`).
- Tests added for zoom rule, passport validator, tail rendering, motion rendering in `scripts/pack_v2/tests/test_stage0_tools.py`.

**Done (part 2, 25 Dec 2026):**
- Pack v2.2.4 finished: per-clip gate allowance in `config/mikki.json` (`clip_allowances`: MK-S-29 `near_max` 1.25, MK-V-10__evening `edge_max` 0.86 with reasons, global thresholds unchanged); only those two clips rebuilt in patch mode; manifest matches v2.2.3 except id/name/description; 323 other clip files byte-identical to the v2.2.4 candidate; copied to `out/exp/e4b_raw_v2/mikki_room_v2_2_4` + split; Mikki passport plates (byte-identical) and `packId` point to it.
- `scripts/pack_v2/graph_gate.py` (manifest graph gate: dead ends, unreachable, no return, islands) wired into full build and update mode.
- `scripts/anchors/anchor_tools.py` animal mask fixed: stronger threshold, clean-up, component at the place contact point, error if the box covers >40% of the frame or does not touch its place; edges sheet checks every crop has both animal and background pixels; labels wrap/shrink. Size/edges sheets rebuilt for MK-S-61, MK-S-57, MK-S-59b.
- `scripts/qa/check_takes.py` (green/yellow/red sorting only): framing, ends, snaps, size, night, character, extras hints; `checks.json` + per-take sheet (5 frames 1:1, first/last 2x, motion curve, reasons) worst first; review page shows auto colour/reasons via `checks.json` without changing verdict saving. Calibrated with 5-fold CV on 143 accepted / 20 rejected usable Mikki raw takes (`build/stage0_part2/check_calib/cv_report.json`): overall 16/20 rejected flagged (80%), 20/143 accepted flagged (14.0%); character check (MobileNetV2-7; CLIP ViT-B/32 also tried) fails to detect the realistic-dachshund defect; head-box growth measurement is noisy and size thresholds are calibrated wide (see report).
- Update mode in `build_pack.py --update-from <accepted pack> --ids ...`: rebuilds only requested takes/phases, copies other files byte-identical, re-creates removed known entries from the lineage catalog, writes `contentVersion` for new entries, verdict + graph + media gates, split. Proof: 4 takes removed from a v2.2.4 copy and added back -> all 330 pack files byte-identical, manifest differs only by `contentVersion` on the 13 re-added entries.
- Simple profile `scripts/pack_v2/simple_profile.py` (raw takes + passport + plates: registration identity/measured, Lanczos, patch/fullframe gates, global per-frame exposure ramp, phases, split; no Mikki history/names/paths). Proof under fake animal id `proof8`: 8 Mikki clips of different types, 6/8 same mode (2 patch -> fullframe fallback because the simple profile has no spatial field), mean abs diff 3.8-5.4 on matching fullframe clips, sharpness ratios 0.98-1.01, crops in `build/stage0_part2/proof8_crops/`.
- Fixes 25 Dec 2026 (stage 0 part 2 follow-up): simple profile per-channel room target, smooth exposure fade (no step at ramp end), loop self-bookend and colour-matched canon (no bookend colour/local step), phase copies via the same blurred ratio plate(phase)/plate(day) as the full builder (morning/evening/bedtime; window/light/room match the phase plate), encoded-file decode bt709 and raw decode smpte170m like the full builder, near_blotch implemented, patch gate falls back to fullframe via room gate. Passport anchors now carry `packPose` and `pack` metadata (`byKind` / `byFamily`: hiddenOnly, place, energy, trigger, weight, cooldown, lookAtViewer, greetingOnly) filled from the real v2.2.4 manifest; update mode new entries use them and fail on missing `packPose`, missing transition end anchor or missing metadata. New room gates (`scripts/pack_v2/room_gate.py`, fail both simple profile and update mode): finished clip decoded bt709 vs phase plate on static room pixels: signed room error per channel per frame <= 2, frame-to-frame room mean change <= 0.9 (calibrated above accepted worst 0.85; requested 0.6), loop first vs last <= 0.6, local room error (41 px blur) p99 <= 7.6, window area reported separately (<= 50, accepted worst 49.647). `scripts/qa/proof8_compare.py` uses bt709; `check_takes.py` keeps smpte170m because it only decodes raw takes (matches the full builder). `check_takes.py` cannot tell a realistic dog from the cartoon one, so every take is still viewed by a human.
- Monthly update recipe: `reference/monthly-update.md`; tests added for allowance, mask guard, update mode, check_takes synthetic defects.
- Free local additions (no paid calls): OpenCV DNN (already installed) + MobileNetV2-7 ONNX (14 MB, `build/models/mobilenetv2-7.onnx`, used by character check); trial-only CLIP ViT-B/32 vision (352 MB + text 65 MB) and YOLOv8n ONNX (13 MB) under `build/models/`, not used in the default path; total ~444 MB.

**Still open / known limits:**
- Character check cannot separate the realistic dachshund takes (4 rejected) from approved Mikki with MobileNetV2-7 or CLIP similarity; other checks flag those takes by motion/size, but a pure character drift may be missed. Needs a better free local identity/style model or manual look. `check_takes.py` cannot tell a realistic dog from the cartoon one, so every take is still viewed by a human.
- Head box measurement on non-frontal poses is noisy; size/growth thresholds are wide (calibrated >100% / >2000%) and size check misses small/floor dog defects; report head boxes as n/a and look by eye.
- Breath/steam, new objects and tag text are hints only (breath/tag heuristics did not fire on rated data; new object hint only overlaps onboarding green-screen flags).
- Night check has no rejected night takes in the calibration set; synthetic test covers brightness only.
- Simple profile was proven on 8 Mikki takes under a fake id, not on a second real animal; patch gate with global-only colour falls back to fullframe on clips that need a spatial field.

