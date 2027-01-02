---
name: pawscreen-pack
description: Use for any PawScreen animal-pack work in pet-benchmark - a new animal (character, room, pose anchors, clip list, Seedance prompts and generation, QA, pack v2 build, blind phone check) or new clips for an existing animal. Holds the stages, Pavel's review gates, budgets and every rule learned on Mikki.
---

# PawScreen animal pack

A pack is one animal living in its own room as an Android live wallpaper: a static room picture per phase (morning, day, evening, night) plus short Seedance 2.0 clips of the animal (loops, transitions, reactions, episodes, places, surprises). Mikki (black-and-tan dachshund) is the finished reference. Daisy (dark-chocolate long-haired house cat) is the first new animal.

Every animal-specific value lives in `animals/<id>/animal.json` (the passport: identity, species, idPrefix, pronoun, reference files, character, plates per phase, cushion, places with contact points, safe zone, roomNouns, head-width canon per place with tolerance, anchors with approval status, species rules, budgets, packId). The validator is `python scripts/animals/validate_passport.py --all`. Tails are rendered from `prompts/tail_templates.json` + the passport; existing texts in `prompts/suffixes.json` stay byte-identical for Mikki. Reusable motions live in `prompts/motions/<motion>.json` (accepted Mikki wording; `_avoid.json` lists rejected-only entries; MK-O green screen is skipped).

The goal of this skill is fewer retakes: every defect we already paid for is written down as a rule in `reference/lessons.md`. `reference/lessons.md` is the only place for dated rules; other reference files link to it and must not contradict it. Follow those rules before spending money, and look at your own output before Pavel sees it.

## New animal in 8 steps

Pilot is always **5 clips** before any batch. Four decision gates for Pavel: **character + room**, **anchors**, **5-clip pilot**, **phone check**. Never start a step whose gate is open.

| # | Step | Command / tool | Output | Gate / stop |
|---|---|---|---|---|
| 1 | Character | Seedream edit of the named reference (see `reference/prompts.md`); write `animals/<id>/character.md` and the wiki card | blank-tag app reference, `character.md`, wiki card | G1 with step 2: Pavel approves character and room |
| 2 | Room | Pavel's room plates + `animals/<id>/animal.json`; `python scripts/animals/validate_passport.py --all` | day/morning/evening/night + empty plates, cushion centre/ellipse/height, places + contact points, roomNouns, canon targets | **G1: character + room** (plates, layout, cushion height, places) |
| 3 | Anchors | `python scripts/anchors/anchor_tools.py ...` (matte/clean/scale/seat/composite/check/size-sheet/edges-sheet), `python scripts/anchors/anchor3d.py --animal <id> --jobs <jobs.json> --out <dir>`; audit with `node scripts/qa/scale_anchor.mjs --animal <id>`; set approval status in the passport | approved pose anchors (day + night), size_sheet, edges_sheet, head-width canon per place in pack-plate coordinates | **G2: anchors** - Pavel approves every anchor before any clip; nothing is generated from an unapproved anchor |
| 4 | Clip list + prompts | `node scripts/prompts/new.mjs --animal <id> [--motion <motion>] ...`; `node scripts/prompts/lint.mjs --animal <id>`; `node scripts/prompts/generate.mjs --animal <id> --ids ... --dry-run` | library entries with status `тест`, lint 0, dry-run cost; at least 1 loop per 2 other clips and loops in every pose/place | Stop with the list, prompts and budget for Pavel before the pilot (part of G3) |
| 5 | Pilot (always 5 clips) | `node scripts/prompts/generate.mjs --animal <id> --ids <5 ids> --cap <usd> --run pilot --costs <csv>`; review page `node scripts/review/server.mjs <batch>` | 5 takes covering loop, transition, episode, night, a place; review page | **G3: 5-clip pilot** - Pavel's verdicts; update rules/wiki card before any batch |
| 6 | Batches | `node scripts/prompts/generate.mjs --animal <id> ... --cap <usd>` or `node scripts/providers/seedance_fallback.mjs --animal <id> --jobs <jobs.json> --cap <usd>`; `prepare_input.py` prepares every new start/end frame; QA per `reference/qa.md` | takes + frame strips + review page, batches <= 16 clips, `costs.csv` | Stop after every batch for verdicts; a defect repeating in 2 takes is a prompt problem -> show Pavel prompt+take+rewrite |
| 7 | Pack v2 | `python scripts/pack_v2/build_pack.py --animal <id> --out build/pack_<id>` (or update mode `--update-from <accepted pack> --ids A,B,C`; simple profile for a new animal `scripts/pack_v2/simple_profile.py`); verdict gate, graph gate, media gate, split; automatic checks `python scripts/qa/check_takes.py --animal <id> --run <batch>` | raw-built pack (`manifest.json`, `bg_*.png`, `clips/`), QA.json, checks.json + sheets, blind A/B set + key outside | **G4: phone check** - Pavel's blind phone verdicts (decode key after) |
| 7b | Light and weather | glass mask, window silhouettes, room without sun, sun tracks, weather views: `reference/light-weather.md`; then `python -m light_kit.check_sun` | light kit of this room, check sheets | Pavel looks at the worst frames of every clip; paid weather pictures need his budget |
| 7c | Final checks | `reference/clip-review.md` on every clip, then rows 1-6 and 2a-2c of `reference/final-checks.md` | table done / found / fixed in the report | nothing goes to the app before all rows are done |
| 8 | App import | separate session in `C:\MyProjects\petanimation-android` (its own `CLAUDE.md`) | imported pack module / delivery decision | phone test in the app |

## Read before you start a session
1. `CLAUDE.md` in the repo root (standing rules: no commits, keys, phone, reports).
2. `reference/lessons.md` - the section for the stage you are about to run. Re-read it before every paid step.
3. The animal passport `animals/<id>/animal.json` and its `character.md` (created in stage 1); validate with `python scripts/animals/validate_passport.py --all`.
4. The latest report `C:\MyProjects\_reports\pet-benchmark-<animal>-*.md` and the wiki card `C:\MyProjects\PetAnimation-Wiki\Животные\<card>.md`.
5. For Mikki history only: wiki «20 Конвейер пака», «14 Решения», «12 Пресет Mikki».

## Roles
- **You (Claude Code):** all work between gates. You generate, cut, measure, look at every sheet and frame strip yourself, fix what is clearly broken, write the report, then stop at the gate.
- **Pavel:** decides at gates (`годен` / `брак` / `с оговоркой`), sets budgets, commits. His eye is the final judge. Metrics, VLM checks (GPT-4o etc.) and your own judgement are hints that sort the work; they never accept a clip.
- Talk to Pavel in Russian, short, problems first. Seedance and Seedream prompts are in English.
- **If the agent running the skill cannot view images** (no image input in the model): say so in plain words in the report, never claim a visual check that was not done, and list the exact files (sheets, frame strips, crops, pairs) a human or Claude in chat must open and check.

## Zoom rule (one rule, 24 Dec)
Fact: Seedance 2.0 enlarges every 720x1280 input by 1.021. **After Seedance's zoom the room must match the TARGET PACK PLATE of that animal.**
- anchor room is at the same scale as the pack plate -> pre-shrink it (A2 case);
- anchor room is already 1/1.021 of the pack plate (Mikki anchors in `out/room-v2/bases`) -> send as is;
- anything else -> stop with an error.

`python scripts/anchors/prepare_input.py --anchor <png> --animal <id> --phase <phase> --run <tag>` measures the static room (animal masked out) against the animal's pack plate, picks the case, writes `<out>/<run>/inputs/<anchor>_prepared.png` + JSON (measured scale, shift, case, sha256). The Seedance model is the mean of the 45 takes in `out/quality-q1/zoom_fact.json` (f0+f60), not the single A2 take. `generate.mjs` and `seedance_fallback.mjs` call it for new runs, upload the prepared start/end frames, keep the original anchor paths in the library entry and log both. Old takes/entries are untouched. The final per-take pack registration/de-zoom in `scripts/pack_v2/` stays as a safety net.

## Size measurements
**All size measurements (head-width canon, bbox, area) are always done in pack-plate coordinates** (the animal + plate scale, never on a Seedance-zoomed frame or an unprepared input). Measure the head box per place against that place's canon, tolerance ±5% per place (`animal.json -> headWidthCanon`); report unreliable head boxes as n/a, not fail. Body length and visible area are pose-dependent hints only.

## Resolution (Pavel's verdict, 24 Dec)
- Pavel's verdict: SeedVR2 1080p looked best, 720p with sharper resampling + sharpening in the app second, the current pack third.
- **Decision: 720p stays.** Rebuild with sharp resampling (Lanczos) and add sharpening in the app. SeedVR2 for the whole pack is decided later, after a 5-clip test inside the wallpaper.
- Do not record a 1080p winner before that 5-clip test.

## Stages and gates

| # | Stage | Output | Gate (Pavel) | Typical cost |
|---|---|---|---|---|
| 0 | Tooling (once, before the first new animal) | animal passport + validator, zoom rule + prepare_input wired into generation, animal-aware prompts/tails/motions, promoted anchor tools, pack v2 in `scripts/pack_v2/`, Mikki regression unchanged | reviews diff, commits | $0 |
| 1 | Character | blank-tag reference, `character.md`, wiki card | G1 (with stage 2) | < $1 |
| 2 | Room | day / morning / evening / night / empty plates, places, cushion geometry, `animal.json` | G1: character + room | ~$2-5 |
| 3 | Pose anchors | standing / sitting / lying / sleeping, day + night, size canon | G2: approves `size_sheet` + `edges_sheet` | ~$1-3 |
| 4 | Clip list + prompts | registry rows, library entries, lint 0, dry-run cost | approves list and budget before the pilot | $0 |
| 5 | Pilot | always 5 clips: loop, transition, episode, night, one place | G3: verdicts; rules updated | ~$5-10 |
| 6 | Batches | <= 16 clips per batch, review page | verdicts per clip | ~$1 per 5 s clip |
| 7 | Pack v2 | pack from raw takes, gates, blind phone-check set | G4: blind check on the phone | $0 |
| 8 | App import | separate session in `petanimation-android` | phone test | $0 |

Never run two stages at once, and never start a stage whose gate is open. One agent per repository.

### Stage 0 - tooling (once)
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

### Stage 1 - character
- Make the blank-tag reference from the named one (`inputs/cats/closeup/house_cat_daisy.jpg` -> `inputs/cats/app/house_cat_daisy.jpg`): edit only the tag text, nothing else. Check the result at 1:1 yourself (tag blank, chain, eyes, fur unchanged).
- Write `animals/<id>/character.md`: one fixed paragraph in the style of `out/taksa2-base/character.md` (coat colour with hex, fur length, eyes, nose, ears, tail, collar and blank tag, proportions, render style). It is pasted into every image prompt.
- Wiki card: the animal's page in `Животные/` from `_Шаблон животного.md` (Daisy: `Животные/Кошка Daisy.md`). Add what Seedance is likely to break for this animal (see lessons -> "Animal-specific" and `animal.json -> speciesRules.featuresSeedanceBreaks`).
- Gate G1 is after stage 2: character + room together.

### Stage 2 - room
- Own interior, same layout as Mikki's room v2 where the technology needs it: cushion position and ellipse, places (window/windowsill, door, bowls, armchair; for cats also a wide windowsill and a shelf), the empty room. Upper third empty for the clock; everything important inside x 80-640 (20:9 phones crop the sides).
- Pavel usually edits the room pictures himself (Nano Banana). You check coordinates, layout and phases, and write `animals/<id>/animal.json` (template: `templates/animal.json`), then run `python scripts/animals/validate_passport.py --all`.
- Cushion height: Mikki's cushion sits at 86% of the frame; **Daisy's cushion is decided at about 70%** (Pavel, 15 Dec). Other new animals: default 70%, Pavel confirms at G1.
- Phases: day plate first; morning / evening / night are edits of the day plate with the same camera. Measure that static furniture does not move between phases.
- Gate G1: Pavel approves character + plates and layout (cushion height, places, contact points).

### Stage 3 - pose anchors
Recipe and checks: `reference/anchors.md`. Scripts: `scripts/anchors/anchor_tools.py`, `matte_fal.mjs`, `anchor3d.py`, `prepare_input.py`, `scripts/qa/scale_anchor.mjs --animal <id>`. In short: generate the animal in the pose, matte it from the original generation with a soft matting model, clean/clamp alpha, scale with premultiplied Lanczos to the one size canon in pack-plate coordinates, seat it on the cushion or floor contact point from the passport, composite on the exact passport plate. Then:
- `size_sheet` (anchor next to the size canon, identical crop windows, 1:1, labelled) and `edges_sheet` (3x crops on the outline).
- Look at both sheets yourself, fix what you see, record approval status in `animal.json -> anchors`, then stop.
- Gate G2: Pavel approves every anchor. Nothing is generated from an anchor he has not approved.

### Stage 4 - clip list and prompts
- Plan: `reference/clip-plan.md` (Mikki's base pack as the template, cat adaptations, the visits engine needs). Plan **at least 1 loop for every 2 other clips; every pose and place needs loops**. Pavel picks the list.
- Every entry: library JSON in `prompts/library/<animal>/<ID>.json`, action text + the right tail rendered from the passport (`prompts/tail_templates.json`), `why` field. Start from `prompts/motions/<motion>.json` with `node scripts/prompts/new.mjs --animal <id> --motion <motion> ...` where an accepted motion fits; otherwise write `new motion` explicitly. Rules: `reference/prompts.md` and `prompts/rules.md` (including rule 26: sniffing/breathing/panting/yawning adds `No visible breath, steam or mist in the air.`).
- `node scripts/prompts/lint.mjs --animal <id>` (0 errors) and `node scripts/prompts/generate.mjs --animal <id> --ids ... --dry-run` for the cost.
- Stop for Pavel's approval of list, prompts and budget before the pilot (part of G3).

### Stage 5 - pilot
- **Always 5 clips** (never more before Pavel's verdicts), one take each, covering the clip types you will mass-produce: sitting/standing loop, night sleep loop, a transition, an 8 s episode/habit, one place loop. This is where Seedance shows what it breaks for this animal.
- Look at every take (see `reference/qa.md`), put them on the review page, stop. After Pavel's verdicts (G3), add new rules to `prompts/rules.md`, `reference/lessons.md` and the wiki card before stage 6.

### Stage 6 - batches
- Batches of <= 16 clips, one take each, budget cap in the command (`--cap`), `costs.csv` in the batch folder.
- Provider: Replicate primary with fal fallback after 15 min (`scripts/providers/seedance_fallback.mjs --animal <id>`); details in `reference/providers.md`. New runs prepare start/end frames with `prepare_input.py`; both original and prepared paths are logged; library entries keep the original anchor paths.
- After each batch: drift gate, frame strips, first/last-frame check, your own look at every clip; review page; stop.
- Before a take is shown to Pavel and again after every repair: the frame check of `reference/clip-review.md` (room against the plate, outline at 3x, cushion, shadow, joins).
- A random defect (one-frame snap, extra limb) may get one automatic retake inside the batch budget. A defect that repeats in 2 takes is a prompt problem: show Pavel the prompt, the take, what broke (with numbers) and 1-2 rewritten prompts. Never mark an entry "не берём" yourself.

### Stage 7 - pack v2
- Build only from raw Seedance takes, in one step, with the verdict gate (no `брак`, no missing verdict), graph gate, one global colour correction per frame, all metrics over all frames. Details: `reference/pack.md`. Builder: `python scripts/pack_v2/build_pack.py --animal <id> --out <dir>`.
- Blind phone-check set: raw is always one of the variants, the key csv lives outside the check folder and is never shown in reports. Stop. Claude in chat or you decode the key only after Pavel's verdicts (G4).

### Stage 7b - light and weather
Made per room; `reference/light-weather.md`. The tools still carry Mikki's constants: moving them into the passport is the first task (no change in Mikki's kit).

### Stage 7c - final checks
First `reference/clip-review.md` on every clip of the pack, then the table below.
`reference/final-checks.md`: every error that Pavel found on the phone after Mikki's pack had passed its gates (26-29 Dec). Rows marked N are repeated for each new or repaired clip.

### Stage 8 - app import
Separate session started in `C:\MyProjects\petanimation-android` (its own `CLAUDE.md`). Not in this repo.
Then rows 7-16 of `reference/final-checks.md` (album, user test, weak phones, update).

## Before every gate - your own look
Pavel only sees what you send him. Before you stop:
- Open every sheet you made with the Read tool and look at it at full size, in parts if it is tall. A sheet you did not look at is not ready.
- If the agent cannot view images: say so in the report, never claim a visual check, and list the exact files for a human / Claude in chat to view.
- For clips: frame strips (f0, quarter, middle, three quarters, last) of the animal crop at 1:1, the first and last frame at 2x, and the motion curve. See `reference/qa.md` for commands and the defect checklist.
- Write what you saw in the report in plain words (e.g. "62: toy restored, belly now on the cushion; 57: source cushion stripes visible left of the back -> fixed in 3e"). Numbers are welcome, but never "no visual claims".

## Money
- Caps per stage come from Pavel; put them in the command, not only in the plan. Log every paid call in `costs.csv` (date, entry, provider, model, usd, request id, status, file, note). Never exceed the cap; stop and ask.
- Prices (Dec 2026): Seedance 2.0 720p - Replicate $0.18/s ($0.90 per 5 s), fal $0.3034/s ($1.517 per 5 s); Seedream v4 edit on fal $0.03 per image; BiRefNet ~$0.002; Grounded SAM ~$0.0x. Paid matting is always behind `--cap`.

## Reports
`C:\MyProjects\_reports\pet-benchmark-<animal>-<stage>.md`, template `templates/report.md`. Russian summary first (what is ready, what Pavel must look at and where, decisions needed), then the technical part. Append, do not overwrite, when a stage has several rounds.

## Reference files
- `reference/lessons.md` - every defect and the rule it produced (start here; only place for dated rules).
- `reference/prompts.md` - Seedance prompt structure, tails/templates, rules, cat specifics, Seedream rules.
- `reference/anchors.md` - pose anchors: generation, matting, scaling, seating, size and edge sheets, passport values.
- `reference/qa.md` - what to check at each stage, frame-strip commands, review page, verdicts, blind phone check.
- `reference/clip-review.md` - frame check of every finished clip: room, torn edges, cushion, shadow, joins; how each fault is repaired.
- `reference/providers.md` - Replicate / fal parameters, costs, fallback, keys.
- `reference/pack.md` - pack v2 (E4b from raw) format, gates, encoding, app hand-off.
- `reference/light-weather.md` - light and weather of a new room: order, tools, checks.
- `reference/final-checks.md` - the last list before the app and before a release, with commands and who decides.
- `reference/monthly-update.md` - one-page recipe for a monthly update (motion choice -> prompts -> anchors -> generation with cap -> check_takes -> Pavel verdicts -> update build -> phone check -> Android hand-off).
- `reference/clip-plan.md` - base pack structure, loop ratio, cat adaptation, resolution note.
- `templates/animal.json`, `templates/report.md`.
- `scripts/prompts/` (animal-aware), `scripts/anchors/`, `scripts/pack_v2/`, `prompts/motions/`.
