# QA - what to check, how to look, how Pavel reviews

**Before a pack goes into the app, run `final-checks.md`: every error that was found on the phone after Mikki's pack was "ready".**

**Order for every take (steps a-g in `SKILL.md`): this page for the raw take -> `room-clean.md` -> `clip_gate.py` -> `clip-review.md` -> joins -> preview film -> Pavel. On the raw take only the ANIMAL is judged; the room behind it is always wrong somewhere and is not a reason to reject.**

## How you look at a raw take (before it is cleaned)
Write helper scripts in `scripts/qa/` (or `build/` for one-offs), output into the batch folder. If the agent cannot view images, say so in the report and list the exact files (strips, crops, pairs) for a human or Claude in chat; never claim a visual check that was not done.
1. **Animal crop strip:** frames 0, 30, 48, 60, 72, 90, last (121 frames at 24 fps for 5 s) cropped around the animal at 1:1, one row per take. Open it with Read. For two providers or two versions: one row each, same crop.
2. **Seam frames:** frame 0 and the last frame at 2x around the animal outline (halo or edge defects show here and blink at every loop restart).
3. **Motion curve:** count of pixels that changed > 18 vs frame 0 (after removing the frame's median shift), every 8 frames. Expect: near 0 at the start, the action in the middle, near 0 at the end. Action only in the last 8 frames, or a jump between two samples of > 2x, means a snap.
4. **Drift gate:** visible-area of the animal vs frame 0, every 6th frame, hard hint at +/-7%; for anchor/clip size per place measure the head box (GroundedSAM `head`, max side) against that place's canon, tolerance +/-5% per place (after 15 Dec). **All size measurements are in pack-plate coordinates.** If it fails, look at the strip: growth vs a pose change (uncurling, standing up) - report which; area/body length are hints only.
5. **Exposure curve:** mean luma of the frame vs frame 0. Seedance's first/last block is brighter; the pack builder handles it. Report only if one provider or take differs from the others.
6. Write one line per take: what happens, where, anything wrong (in words).

ffmpeg basics (Windows paths fine):
```
ffmpeg -v error -i raw/<clip>.mp4 -f rawvideo -pix_fmt rgb24 -   # all frames to numpy
ffmpeg -v error -ss 2.5 -i raw/<clip>.mp4 -frames:v 1 build/f60.png   # one still (-ss before -i)
ffprobe -v error -show_streams -of json raw/<clip>.mp4               # size, fps, frames, colour tags
```

## Defect checklist (clips)
- Not our character (realistic animal, other breed, colour change, text on the tag).
- Size grows/shrinks inside the clip; the animal differs in size from the anchor.
- Snaps, teleports, one-frame jerks, slow motion.
- Extra or missing limbs, paws in the air off the support, tail/fur changes (fluffy/thin).
- The cushion turns or the window view changes. (Plaid, armchair, door and floor behind the animal are repaired by `clean_take.py`: note them, do not reject for them.)
- Night brighter than the night plate.
- Seam: frame 0 / last frame differ from the anchor (halo, edge, pose).
- People, hands, objects from off-screen.
- Ends not in the start pose (loops/episodes) or not in pose B (transitions).
- Rule 25: awake face must be visible in at least one keyframe (sleep/closed-eye or empty start+end that wakes/looks/walks in needs an awake-face keyframe) - 21 Dec, MK-V-14; wording uses the passport name.
- Rule 26 (24 Dec): sniffing/breathing/panting/yawning actions say `No visible breath, steam or mist in the air.` (new prompts only; lint warns for entries dated 2026-12-24+).
- Resolution (Pavel's verdict, 24 Dec): SeedVR2 1080p looked best, 720p with sharper resampling + sharpening in the app second, the current pack third. Decision: 720p stays; rebuild with sharp resampling and add sharpening in the app; SeedVR2 for the whole pack is decided later, after a 5-clip test inside the wallpaper.

## Defect checklist (anchors) - see `anchors.md` section 5.

## Review page (Pavel's verdicts)
- **Pavel judges the cleaned clip in its chain** (`python scripts/qa/preview_chain.py <pack> --animal <id> --ids <ids> --slow --out <folder>`: neighbour > clip > loop in every light, joins at a quarter of the speed), not the raw take. A verdict on a raw take says nothing about what the phone will show.
- Only clips with a green gate and looked-at sheets are shown. Say in one line per clip what you saw.
- Build: `scripts/review/build_review.mjs` (per batch; loops-20 used `out/exp/_work/build_review_loops20.mjs`). Each entry: the clip at phone size, the seam looped, zooms, your hints (drift, notes).
- Serve: `cd C:\MyProjects\petmotion\tools\pet-benchmark` then `node scripts/review/server.mjs <batch folder>` -> http://127.0.0.1:5178. If the port is busy, a server is already running: tell Pavel to open the URL and press Ctrl+F5.
- Keys: 1 годен / 2 брак / 3 с оговоркой (+ comment). Saved to `<batch>/review/verdicts.json` (+ csv). Never write or edit `verdicts.json` yourself. Read it after Pavel says he is done, copy verdicts into the library takes **the same day** (the build reads only the library), act on comments.
- Mark obsolete or backup takes on the page with a hint (e.g. "backup: replaced by the clip from the re-sized anchor") instead of hiding them.

## Blind phone check (pack candidates)
- Folder `out/<run>/phone_check_<name>/` with pairs or sets `p1_A.mp4`, `p1_B.mp4`, ...; metadata stripped (`-map_metadata -1 -c copy`); raw is always one of the variants for processing questions.
- Random A/B per pair; key in `out/<run>/_keys/<name>_key.csv` - outside the check folder, never printed, never in a report.
- `README.md` in Russian: what to compare and how to answer (A / B / одинаково, + comment).
- Pavel watches on his phone. Decode the key only after his verdicts and write the decoded result in the report.

## Phone (pack and app tests)
TEST phone only (Xiaomi, connected to the PC): our app only - `adb install -r`, launch, screenshots, screen recordings, logcat. Never uninstall, never change system or developer settings, never touch other apps, never reboot. Waking the screen and going to the home screen is allowed. MIUI may block USB installs ("Install via USB" off) - that is Pavel's choice; report it, do not change it.
