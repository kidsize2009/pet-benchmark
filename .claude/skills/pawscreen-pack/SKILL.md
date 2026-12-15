---
name: pawscreen-pack
description: Use for any PawScreen animal-pack work in pet-benchmark - a new animal (character, room, pose anchors, clip list, Seedance prompts and generation, QA, pack v2 build, blind phone check) or new clips for an existing animal. Holds the stages, Pavel's review gates, budgets and every rule learned on Mikki.
---

# PawScreen animal pack

A pack is one animal living in its own room as an Android live wallpaper: a static room picture per phase (morning, day, evening, night) plus short Seedance 2.0 clips of the animal (loops, transitions, reactions, episodes, places, surprises). Mikki (black-and-tan dachshund) is the finished reference. Daisy (dark-chocolate long-haired house cat) is the first new animal.

The goal of this skill is fewer retakes: every defect we already paid for is written down as a rule in `reference/lessons.md`. Follow those rules before spending money, and look at your own output before Pavel sees it.

## Read before you start a session
1. `CLAUDE.md` in the repo root (standing rules: no commits, keys, phone, reports).
2. `reference/lessons.md` - the section for the stage you are about to run. Re-read it before every paid step.
3. The animal config `animals/<id>/animal.json` and its `character.md` (created in stages 0-1).
4. The latest report `C:\MyProjects\_reports\pet-benchmark-<animal>-*.md` and the wiki card `C:\MyProjects\PetAnimation-Wiki\Животные\<card>.md`.
5. For Mikki history only: wiki «20 Конвейер пака», «14 Решения», «12 Пресет Mikki».

## Roles
- **You (Claude Code):** all work between gates. You generate, cut, measure, look at every sheet and frame strip yourself, fix what is clearly broken, write the report, then stop at the gate.
- **Pavel:** decides at gates (`годен` / `брак` / `с оговоркой`), sets budgets, commits. His eye is the final judge. Metrics, VLM checks (GPT-4o etc.) and your own judgement are hints that sort the work; they never accept a clip.
- Talk to Pavel in Russian, short, problems first. Seedance and Seedream prompts are in English.

## Stages and gates

| # | Stage | Output | Gate (Pavel) | Typical cost |
|---|---|---|---|---|
| 0 | Tooling (once, before the first new animal) | animal-aware scripts, pack v2 builder and matting moved into `scripts/`, Mikki regression unchanged | reviews diff, commits | $0 |
| 1 | Character | blank-tag reference, `character.md`, wiki card | approves reference + description | < $1 |
| 2 | Room | day / morning / evening / night / empty plates, places, cushion geometry, `animal.json` | approves plates and layout | ~$2-5 |
| 3 | Pose anchors | standing / sitting / lying / sleeping, day + night, size canon | approves `size_sheet` + `edges_sheet` | ~$1-3 |
| 4 | Clip list + prompts | registry rows, library entries, lint 0, dry-run cost | approves list and budget | $0 |
| 5 | Pilot | 4-6 clips covering each clip type + night | verdicts; rules updated | ~$5-10 |
| 6 | Batches | <= 16 clips per batch, review page | verdicts per clip | ~$1 per 5 s clip |
| 7 | Pack v2 | pack from raw takes, gates, blind phone-check set | blind check on the phone | $0 |
| 8 | App import | separate session in `petanimation-android` | phone test | $0 |

Never run two stages at once, and never start a stage whose gate is open. One agent per repository.

### Stage 0 - tooling (once)
The Mikki pipeline is partly hard-coded and partly in untracked folders. Before the first new animal:
- `scripts/prompts/lib.mjs`: `LIBRARY_DIR` is fixed to `prompts/library/mikki`. Make the animal a parameter (`--animal <id>` or `PAWSCREEN_ANIMAL`), default `mikki` so nothing changes for Mikki.
- `prompts/suffixes.json`: every tail names Mikki's room by its look ("blue-and-white striped cushion, armchair, plaid blanket"). Lesson: stillness works only when objects are named by their look. Make tails templates with per-animal nouns from `animal.json` (`roomNouns`), or a per-animal suffix file. Keep existing ids and texts for Mikki byte-identical.
- The pack v2 builder lives in `out/exp/_work/e4b_raw_v2/` (gitignored, ad hoc): `e4b2_common.py`, `rebuild_*.py`, `finalize_*.py`, `verdict_gate.py`, `graph_gate.py`, `validate_pack.py`, `junction_audit.py`, `make_phone_*.py`. Move the final versions into `scripts/pack_v2/` with an animal config; spec stays `out/exp/e4b_raw_v2/mikki_room_v2/APP_SPEC.md` (copy it to `scripts/pack_v2/APP_SPEC.md`).
- The anchor matting from loops-20 stage 3d lives in `build/` (`anchor3d.py`, `matte_fal.mjs`, `matte_color.py`): promote to `scripts/anchors/` (see `reference/anchors.md`).
- `scripts/qa/dog_size.mjs`, `scale_anchor.mjs`, `size_sheet.mjs`: rename the animal-specific bits; add an edges sheet (3x Lanczos crops centred on the outline).
- Regression: rebuild 3 Mikki clips and one sequence with the moved builder and compare with the shipped pack (bit-identical or max abs diff <= 1). Report it.

### Stage 1 - character
- Make the blank-tag reference from the named one (`inputs/cats/closeup/house_cat_daisy.jpg` -> `inputs/cats/app/house_cat_daisy.jpg`): edit only the tag text, nothing else. Check the result at 1:1 yourself (tag blank, chain, eyes, fur unchanged).
- Write `animals/<id>/character.md`: one fixed paragraph in the style of `out/taksa2-base/character.md` (coat colour with hex, fur length, eyes, nose, ears, tail, collar and blank tag, proportions, render style). It is pasted into every image prompt.
- Wiki card: the animal's page in `Животные/` from `_Шаблон животного.md` (Daisy: `Животные/Кошка Daisy.md`). Add what Seedance is likely to break for this animal (see lessons -> "Animal-specific").
- Gate 1.

### Stage 2 - room
- Own interior, same layout as Mikki's room v2 where the technology needs it: cushion position and ellipse, places (window/windowsill, door, bowls, armchair; for cats also a wide windowsill and a shelf), the empty room. Upper third empty for the clock; everything important inside x 80-640 (20:9 phones crop the sides).
- Pavel usually edits the room pictures himself (Nano Banana). You check coordinates, layout and phases, and write `animals/<id>/animal.json` (template: `templates/animal.json`).
- Decision for Pavel at this gate: keep Mikki's cushion height (86% of the frame - under the bottom row of home-screen icons) or move it to ~70%.
- Phases: day plate first; morning / evening / night are edits of the day plate with the same camera. Measure that static furniture does not move between phases.
- Gate 2.

### Stage 3 - pose anchors
Recipe and checks: `reference/anchors.md`. In short: generate the animal in the pose, matte it from the original generation with a soft matting model, scale with premultiplied Lanczos to the one size canon, seat it on the cushion or floor, composite on the exact plate. Then:
- `size_sheet` (anchor next to the size canon, identical crop windows, 1:1, labelled) and `edges_sheet` (3x crops on the outline).
- Look at both sheets yourself, fix what you see, then stop.
- Gate 3: Pavel approves every anchor. Nothing is generated from an anchor he has not approved.

### Stage 4 - clip list and prompts
- Plan: `reference/clip-plan.md` (Mikki's base pack as the template, cat adaptations, the visits engine needs). Pavel picks the list.
- Every entry: library JSON in `prompts/library/<animal>/<ID>.json`, action text + the right tail, `why` field. Rules: `reference/prompts.md` and `prompts/rules.md`.
- `node scripts/prompts/lint.mjs` (0 errors) and `node scripts/prompts/generate.mjs --ids ... --dry-run` for the cost.
- Gate 4: list, prompts and budget.

### Stage 5 - pilot
- One take each of 4-6 entries that cover the clip types you will mass-produce (loop, transition, episode or reaction, night, one place). This is where Seedance shows what it breaks for this animal.
- Look at every take (see `reference/qa.md`), put them on the review page, stop. After Pavel's verdicts, add new rules to `prompts/rules.md`, the lessons file and the wiki card before stage 6.

### Stage 6 - batches
- Batches of <= 16 clips, one take each, budget cap in the command (`--cap`), `costs.csv` in the batch folder.
- Provider: Replicate primary with fal fallback after 15 min (`scripts/providers/seedance_fallback.mjs`); details in `reference/providers.md`.
- After each batch: drift gate, frame strips, first/last-frame check, your own look at every clip; review page; stop.
- A random defect (one-frame snap, extra limb) may get one automatic retake inside the batch budget. A defect that repeats in 2 takes is a prompt problem: show Pavel the prompt, the take, what broke (with numbers) and 1-2 rewritten prompts. Never mark an entry "не берём" yourself.

### Stage 7 - pack v2
- Build only from raw Seedance takes, in one step, with the verdict gate (no `брак`, no missing verdict), graph gate, one global colour correction per frame, all metrics over all frames. Details: `reference/pack.md`.
- Blind phone-check set: raw is always one of the variants, the key csv lives outside the check folder and is never shown in reports. Stop. Claude in chat or you decode the key only after Pavel's verdicts.

### Stage 8 - app import
Separate session started in `C:\MyProjects\petanimation-android` (its own `CLAUDE.md`). Not in this repo.

## Before every gate - your own look
Pavel only sees what you send him. Before you stop:
- Open every sheet you made with the Read tool and look at it at full size, in parts if it is tall. A sheet you did not look at is not ready.
- For clips: frame strips (f0, quarter, middle, three quarters, last) of the animal crop at 1:1, the first and last frame at 2x, and the motion curve. See `reference/qa.md` for commands and the defect checklist.
- Write what you saw in the report in plain words (e.g. "62: toy restored, belly now on the cushion; 57: source cushion stripes visible left of the back -> fixed in 3e"). Numbers are welcome, but never "no visual claims".

## Money
- Caps per stage come from Pavel; put them in the command, not only in the plan. Log every paid call in `costs.csv` (date, entry, provider, model, usd, request id, status, file, note). Never exceed the cap; stop and ask.
- Prices (Dec 2026): Seedance 2.0 720p - Replicate $0.18/s ($0.90 per 5 s), fal $0.3034/s ($1.517 per 5 s); Seedream v4 edit on fal $0.03 per image; BiRefNet ~$0.002; Grounded SAM ~$0.0x.

## Reports
`C:\MyProjects\_reports\pet-benchmark-<animal>-<stage>.md`, template `templates/report.md`. Russian summary first (what is ready, what Pavel must look at and where, decisions needed), then the technical part. Append, do not overwrite, when a stage has several rounds.

## Reference files
- `reference/lessons.md` - every defect and the rule it produced (start here).
- `reference/prompts.md` - Seedance prompt structure, tails, rules, cat specifics, Seedream rules.
- `reference/anchors.md` - pose anchors: generation, matting, scaling, seating, size and edge sheets.
- `reference/qa.md` - what to check at each stage, frame-strip commands, review page, verdicts, blind phone check.
- `reference/providers.md` - Replicate / fal parameters, costs, fallback, keys.
- `reference/pack.md` - pack v2 (E4b from raw) format, gates, encoding, app hand-off.
- `reference/clip-plan.md` - base pack structure and the cat adaptation.
- `templates/animal.json`, `templates/report.md`.
