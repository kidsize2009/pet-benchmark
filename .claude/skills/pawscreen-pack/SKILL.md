---
name: pawscreen-pack
description: Use for any PawScreen animal-pack work in pet-benchmark - a new animal (character, room, pose anchors, clip list, Seedance prompts and generation, clean room, QA, pack v2 build, phone check), new clips for an existing animal, or a fault that Pavel found in a clip. Holds the assembly line, the gates, budgets and every rule learned on Mikki.
---

# PawScreen animal pack

A pack is one animal living in its own room as an Android live wallpaper: a still room picture per phase (morning, day, evening, night) plus short Seedance 2.0 clips of the animal. Mikki (black-and-tan dachshund) is the finished reference. Daisy (dark-chocolate long-haired house cat) is the first new animal.

Every animal-specific value lives in `animals/<id>/animal.json` (the passport; validator `python scripts/animals/validate_passport.py --all`). No number of Mikki's room is ever typed into a script.

## The one idea
Mikki's clips cost about $350 and were mostly right at the first try. What cost five weeks were the rounds afterwards: a fault was found late, repaired in one place, and the things made from that clip (pack, weather, album, other lights) were wrong again. So:

1. **Repair before you build.** The room behind the animal is cleaned right after the raw take, before Pavel, pack, weather and album.
2. **A machine looks at every frame, people look at what a machine cannot see.** Red stops the line.
3. **Five clips go the whole way to the phone before the sixth is ordered.**
4. **A fault is a class, not a clip.** Find all of them, repair them with one tool, teach the gate.

The five rules every clip must keep (details and history: `reference/error-map.md`):

| | Rule | Who checks |
|---|---|---|
| 1 | The room is the plate in every frame, outside the animal and its shadow | `clip_gate.py` |
| 2 | One animal: one mother frame, one head size per place, its face in a keyframe, nothing extra or missing | `lint.mjs`, anchor sheet, then eyes |
| 3 | One pose, one picture, one join, in every light | `check_pose_pictures.py`, `join_out` |
| 4 | One silhouette per take, used by weather, sun, size and album | `<take>_mask.npz` |
| 5 | Nothing is older than its clip | `ledger.py` |

## Before you start a session
1. `CLAUDE.md` in the repo root (no commits, keys, phone, reports).
2. `reference/error-map.md` once per animal; `reference/lessons.md`, the section of the step you are about to run, before every paid step.
3. The passport and `character.md` of the animal; the wiki card `C:\MyProjects\PetAnimation-Wiki\Животные\<card>.md`; the last report `C:\MyProjects\_reports\pet-benchmark-<animal>-*.md`.
4. `python scripts/qa/clip_gate.py --animal mikki --self-test` must pass. A checker that lets a known fault through is not used.
5. `python scripts/qa/ledger.py --animal <id> status <pack>`: what is still open from last time.

## Roles
- **You (Claude Code):** everything between gates. You generate, clean, measure, open every sheet yourself, write in plain words what you saw, stop at the gate.
- **Pavel:** decides at gates (`годен` / `брак` / `с оговоркой`), sets budgets, commits. His eye is final. No number, VLM or opinion of yours accepts a clip.
- Talk to Pavel in Russian, short, problems first, one decision at a time. Prompts for the models are in English.
- **No image input in the model?** Say so in the report, never claim a visual check, list the exact files a person or Claude in chat must open.

## The steps
| # | Step | Result | Gate |
|---|---|---|---|
| 1 | Character | blank-tag reference, `character.md`, wiki card | |
| 2 | Room | 4 plates on one camera, passport with places, `clean` block, sun patches, glass | **G1** character + room |
| 3 | Mother frame and births | one approved picture; every other pose born from it by a clip | **G2** every pose picture |
| 4 | List and prompts | library entries, lint 0, dry-run cost | list + budget |
| 5 | **Five clips to the phone** | the five HARDEST kinds of clip, through every step below, installed on the phone in all lights and with rain | **G3** on the phone |
| 6 | Batches of at most 16 | each take goes down the line below | verdict per clip, on a cleaned preview |
| 7 | Pack, light, weather | pack + light kit from the same masks, ledger 0 open | **G4** phone |
| 8 | App | separate session in `C:\MyProjects\petanimation-android` | phone test in the app |

Never start a step whose gate is open. One agent per repository. Never two steps at once.

### 1 Character
Edit only the tag text of the named reference (blank tag), check at 1:1. `character.md`: one fixed paragraph (coat with hex, fur length, eyes, nose, ears, tail, collar, blank tag, proportions, render style), pasted into every picture prompt. In the wiki card: what Seedance is likely to break for this animal, and its **pale and grey parts** (tag, eyes, chest, paws): weather and sun break there first.

### 2 Room
- Same layout as Mikki's room v2 where the technology needs it; cats also need a wide windowsill and a shelf. Upper third empty for the clock, everything important inside x 80-640. Cushion at about 70 % of the height (Mikki's 86 % is under the icons).
- Day plate first, other phases are edits of it; measure that no furniture moves between phases.
- **Write down in the passport now, not after the first fault:** cushion ellipse, contact points, where a shadow can fall and where it cannot, patches of direct sun, glass box (`reference/room-clean.md`, `reference/light-weather.md`).
- Gate G1: Pavel approves character, plates, layout.

### 3 Mother frame and births
`reference/anchors.md`. One approved full frame. Every other pose: a birth clip with only a first frame; it is cleaned, and its last frame (`<take>_last.png`) becomes the pose picture on the exact plate. Nothing is pasted, nothing is scaled, no transition is forced to end on a picture that was drawn separately. Count tails, paws and ears at large size, measure the head, then **G2**.

### 4 List and prompts
`reference/clip-plan.md`, `reference/prompts.md`, `prompts/rules.md`. At least one loop for every two other clips, loops in every pose and place. Start from `prompts/motions/`. Every loop names its motion. `lint.mjs` 0 errors, `generate.mjs --dry-run`. Stop for list and budget.

### 5 Five clips to the phone
Not the five easiest. One of each kind that broke on Mikki:
1. a loop on the cushion with a fast tail or ear;
2. a clip where the animal **leaves the cushion and crosses the sun patch**;
3. a loop **in front of the window**;
4. a **night** birth (lies down, curls up);
5. the loop of that new pose.

They go through cleaning, gate, sheets, joins, pack, light kit, app, and are seen by Pavel on the phone: morning, day, evening, before bed, night, rain. Only then is the technology frozen and the batch ordered. A fault found here costs five clips; on Mikki the same faults cost 129.

### 6 The line: one take, from file to verdict
Stop at the first red. Never do a later step to "see how it looks".
| | Do | Red means |
|---|---|---|
| a | `check_takes.py` and your own look at the strip: our animal, whole, one size, no jump, returns to its pose | take again (one free retake); twice the same = the prompt or the anchor is wrong, show Pavel |
| b | `clean_take.py` (`room-clean.md`); open `<take>_clean.jpg` | correct the silhouette, not the clip |
| c | build a small pack from `jobs_clean.json`, then `clip_gate.py` on it, every light | back to b |
| d | `clip_review.py`: open both sheets at full size, one by one (`clip-review.md`) | back to b, or take again |
| e | `check_pose_pictures.py`, `join_out` against every neighbour in every light | one outline per pose |
| f | `preview_chain.py --slow`: neighbour > clip > loop, each light. **This film is what Pavel judges**, never the raw take | |
| g | verdict into the library the same day, `ledger.py mark` | |

A room fault is never a reason for a retake, and a wrong animal is never a reason for a repair.

### 7 Pack, light, weather
`reference/pack.md`, `reference/light-weather.md`, `reference/final-checks.md`. The builder takes the cleaned takes. Sun tracks and window silhouettes come from the same masks (`mask_tracks.py`). `ledger.py status` must say 0 open before the phone. The accepted pack is one folder in the lab; the app gets a copy of it, never the other way round.

### 8 App
Its own session and `CLAUDE.md`. Rows 7-16 of `reference/final-checks.md`. A check build needs a growing version number, otherwise the phone plays yesterday's clips.

## When something is wrong
Follow "When Pavel finds something" in `reference/error-map.md`: find it in the file, name the rule, make the gate red, run it over ALL clips, tell Pavel the number, repair all with one tool, one film. **After two rounds of the same kind stop and question the method.**

## Money
Caps come from Pavel and stand in the command (`--cap`). Every paid call in `costs.csv`. Replicate $0.18/s ($0.90 per 5 s), fal $0.3034/s as fallback after 15 minutes, Seedream $0.03 per picture (`reference/providers.md`). Free of charge are cleaning, gate, sheets, pack, light: there is no reason to skip them. Mikki's rejected takes: 23 of 28 could have been known before paying (pose picture, missing face, our own processing).

## Reports
`C:\MyProjects\_reports\pet-benchmark-<animal>-<step>.md`, template `templates/report.md`. Russian summary first: ready / look at / decide / money. Then a table with the exact number of clips and frames checked. A check that was not run is written as "not run". Words that are not allowed stand at the end of `error-map.md`.

## Reference files
- `error-map.md` - why we went in circles, five rules, procedure for a fault. `lessons.md` - every dated rule (the only place for them).
- `room-clean.md` - the clean room step, passport block `clean`. `clip-review.md` - how to look at a finished clip. `qa.md` - takes, review page, blind check, phone rules. `final-checks.md` - last list before app and release.
- `anchors.md`, `prompts.md`, `clip-plan.md`, `providers.md`, `pack.md`, `light-weather.md`, `monthly-update.md`.
- `tooling-state.md` - history and limits of the scripts, zoom rule, resolution.
- `templates/animal.json`, `templates/report.md`.
