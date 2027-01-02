# pet-benchmark - PawScreen video lab

Repo: `C:\MyProjects\petmotion\tools\pet-benchmark`. Generation and processing of the PawScreen animal packs (Seedance clips, room plates, pose anchors, pack v2 builds, review pages). Owner: Pavel. The Android app is a separate repo (`C:\MyProjects\petanimation-android`), the wiki is `C:\MyProjects\PetAnimation-Wiki`.

For any pack work load the skill **pawscreen-pack** (`.claude/skills/pawscreen-pack/`) and read `reference/error-map.md` once per animal and `reference/lessons.md` for the stage you run.

## Talking to Pavel
- Russian, short, problems first, one decision at a time. Seedance/Seedream prompts in English.
- Pavel decides at gates: `годен` / `брак` / `с оговоркой`. His eye is final. Metrics and VLM checks are hints.
- Before showing anything, look at it yourself (open sheets and frame strips with Read) and say in words what you saw.
- If something Pavel said later contradicts an earlier plan, the later decision wins; restate it at the top of the report.

## Hard rules
- **Do NOT commit, push, stage or reset.** Pavel commits. Do not run git commands that write the index (`add`, `commit`, `reset`, `checkout`, `stash`, `restore`, `rm`, `merge`, `rebase`); for status use `git --no-optional-locks status` / `git diff`.
- **Keys:** scripts read `REPLICATE_API_TOKEN` and `FAL_KEY` from the environment or `.env`. Never open `.env`, never print, log or copy a key. Missing key -> stop and say which variable.
- **Money:** every paid run has `--cap <usd>` from Pavel and logs to `costs.csv`. Stop before the cap. Prices: `.claude/skills/pawscreen-pack/reference/providers.md`.
- **Temporary files only under `build/`** in this repo. Results go under `out/<run>/`. Never write into another repo.
- **Never delete.** Move unwanted files to a `_to_delete/` folder next to them and list them in the report.
- **One agent per repo.** Do not start work if another agent session is running here; ask Pavel.
- **Test phone (Xiaomi on USB):** our app only - `adb install -r`, launch, screenshots, screen recordings, logcat; may wake the screen and go home. Never uninstall, never change system or developer settings, never touch other apps, never reboot.
- **Raw -> clean -> pack, nothing else.** Every raw take goes through `scripts/room_clean/clean_take.py` (the room behind the animal is our plate again) BEFORE anybody looks at the room, before pack, weather and album. Never process processed output. One global colour correction per frame; no local/spatial colour fields. Metrics over all frames, also against raw.
- **Red stops the line.** `scripts/qa/clip_gate.py` looks at every frame; its self-test must pass first. A red clip is not shown to Pavel and not packed. `scripts/qa/ledger.py status` = 0 open before phone and app.
- **A fault is a class.** Found one: make the gate red on it, run it over all clips, repair all with one tool (`error-map.md`). Two rounds of the same kind: stop and question the method.
- **Five hardest clips to the phone before any batch** (gate G3 of the skill).
- **Verdicts:** Pavel judges the cleaned clip in its chain (`scripts/qa/preview_chain.py --slow`), not the raw take; copy his verdict into the library the same day. Never write `review/verdicts.json`; read it. Builds include only `годен` / `с оговоркой`.
- **Size:** the animal is the same size in every anchor and clip (same-scale sheet vs the size canon) and does not grow/shrink inside a clip (drift hint +/-7%).

## Stop and report
- Stop at every gate of the skill, when a cap would be exceeded, when a provider hangs past the fallback, or when a defect repeats in 2 takes (show Pavel prompt + take + what broke + 1-2 rewrites).
- Report: `C:\MyProjects\_reports\pet-benchmark-<animal>-<stage>.md` (template in the skill). Russian summary first: what is ready, what to look at and where, decisions needed, money spent.

## Layout
- `prompts/` - library (`library/<animal>/<ID>.json`), `rules.md`, `suffixes.json` (Mikki texts byte-identical), `tail_templates.json` (tails rendered from the animal passport), `motions/<motion>.json` (reusable accepted motions; `_avoid.json` rejected-only list), `STATS.md`.
- `scripts/prompts/` - `lib.mjs`, new (`--animal <id> --motion <motion>`), lint, generate (`--dry-run`, `--cap`; prepares start/end inputs on new runs), stats; all take `--animal <id>` or `PAWSCREEN_ANIMAL` (default `mikki`). `scripts/providers/` - `seedance_fallback.mjs` (Replicate -> fal after 15 min; prepares inputs on new runs), `fal_seedance.mjs`. `scripts/review/` - build_review, server (http://127.0.0.1:5178), apply_verdicts. `scripts/qa/` - `clip_gate.py` (every frame against the plate, `known_faults/`), `clip_review.py` (sheets for eyes), `check_pose_pictures.py`, `preview_chain.py` (film for Pavel), `ledger.py` (what is stale), size sheet, scale anchor (plates from the passport), drift. `scripts/room_clean/` - `clean_take.py` (the clean room step), `mask_tracks.py` (sun track and window silhouette from the same mask); the other files there are hand-made examples of 1-2 Jan 2027. `scripts/anchors/` - animal-aware anchor tools: `prepare_input.py` (one zoom rule), `anchor3d.py`, `rematte.py`, `matte_fal.mjs` (paid matting behind `--cap`), `matte_color.py`, `anchor_tools.py` (matte/clean/scale/seat/composite/check/size-sheet/edges-sheet). `scripts/animals/validate_passport.py` validates passports. `scripts/pack/` - Mikki v1 pack tools (bookend, grade, export).
- Pack v2 builder: `scripts/pack_v2/` (`build_pack.py --animal mikki --out build/pack_v2_repro`, config `config/mikki.json`, spec `data/APP_SPEC.md`, tests `python -m unittest discover -s scripts/pack_v2/tests`).
- Animals: `animals/<id>/animal.json` (single source for every animal-specific value: identity, plates, `acceptedPack`, `clean` zones, cushion, places, roomNouns, head-width canon, anchors, species rules, budgets, packId) + `character.md` (from stage 1). References: `inputs/breeds/`, `inputs/cats/` (`closeup/` named tag, `app/` blank tag). Tail templates are rendered from the passport.
- Mikki: wiki «20 Конвейер пака», «12 Пресет Mikki», «14 Решения»; loops-20 in `out/loops-20/`. Daisy: `animals/daisy/animal.json` (template + wiki card; prefix DS proposed; cushion ~70%).

## Tools on this machine
Windows, PowerShell; Node (sharp, @fal-ai/client, dotenv), Python 3 (numpy, PIL, OpenCV), ffmpeg/ffprobe. Draw sheet labels with PIL and `C:\Windows\Fonts\arial.ttf` (sharp's SVG text rendered blank).

## Tasks from Claude chat (handoff file)
Pavel plans and reviews with Claude in the claude.ai chat; that Claude writes the next task into `C:\MyProjects\_reports\_next.md`.
- When Pavel writes **"задание"** (or "task"), read `C:\MyProjects\_reports\_next.md` and do exactly that task. Check its first line `Repo:` - if it names another repo, stop and tell Pavel.
- The file is the instruction; a later message from Pavel in this panel overrides it.
- Do not edit or delete `_next.md`. When done (or stopped at a gate), write the report the task names; the chat Claude reads reports and files directly from disk.
- If something is unclear or a decision is needed mid-task, stop and ask Pavel in this panel in Russian, in one short message.
