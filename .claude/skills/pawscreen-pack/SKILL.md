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
| 7 | Pack v2 | `python scripts/pack_v2/build_pack.py --animal <id> --out build/pack_<id>`; verdict gate, graph gate, metrics; blind phone-check set | raw-built pack (`manifest.json`, `bg_*.png`, `clips/`), QA.json, blind A/B set + key outside | **G4: phone check** - Pavel's blind phone verdicts (decode key after) |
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

**Still open (separate task, do not start here):**
- Automatic take checks calibrated on the rated takes (QA hints for new takes).
- Simple pack builder for a new animal (stage 0 part 2).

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
- A random defect (one-frame snap, extra limb) may get one automatic retake inside the batch budget. A defect that repeats in 2 takes is a prompt problem: show Pavel the prompt, the take, what broke (with numbers) and 1-2 rewritten prompts. Never mark an entry "не берём" yourself.

### Stage 7 - pack v2
- Build only from raw Seedance takes, in one step, with the verdict gate (no `брак`, no missing verdict), graph gate, one global colour correction per frame, all metrics over all frames. Details: `reference/pack.md`. Builder: `python scripts/pack_v2/build_pack.py --animal <id> --out <dir>`.
- Blind phone-check set: raw is always one of the variants, the key csv lives outside the check folder and is never shown in reports. Stop. Claude in chat or you decode the key only after Pavel's verdicts (G4).

### Stage 8 - app import
Separate session started in `C:\MyProjects\petanimation-android` (its own `CLAUDE.md`). Not in this repo.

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
- `reference/providers.md` - Replicate / fal parameters, costs, fallback, keys.
- `reference/pack.md` - pack v2 (E4b from raw) format, gates, encoding, app hand-off.
- `reference/clip-plan.md` - base pack structure, loop ratio, cat adaptation, resolution note.
- `templates/animal.json`, `templates/report.md`.
- `scripts/prompts/` (animal-aware), `scripts/anchors/`, `scripts/pack_v2/`, `prompts/motions/`.
