# Lessons: defect -> rule

Every line here cost money or a review round on Mikki (Nov-Dec 2026). Format: **rule** - what happened (date, clip id). Sources: wiki «14 Решения», «20 Конвейер пака», «21 Бриф — цвет и стыки», `prompts/rules.md`, reports in `C:\MyProjects\_reports`.

## Not in circles (2 Jan 2027, from the whole history of Mikki)
The story and the numbers are in `error-map.md`; these are the rules that came out of it.
- **The room is cleaned right after the raw take,** before Pavel sees the clip and before pack, weather and album are made from it. On Mikki it was done last: 197 accepted files were repaired within two days and everything made from them again.
- **Five clips go the whole way to the phone first, and they are the five hardest,** not the five easiest. Mikki's first pilot was easy and passed; every later fault was in a kind of clip the pilot did not contain.
- **A fault is a class.** After a find: make the gate red on it, run the gate over all clips, repair all of them with one tool. Three clips repaired because Pavel named three clips meant a next evening with two more.
- **One question per check, asked of every frame.** A check at three, five or twelve moments found what stood there and nothing between them.
- **A checker is tested on known faults before it is believed** (`clip_gate.py --self-test`). Twice "all clips are checked" was written although the check could not see the fault.
- **Repair from the raw take, once.** Steps that repaired the output of earlier steps (colour 28 Nov - 12 Dec) never ended.
- **One silhouette per take.** Five silhouettes of one dog by five methods gave five sets of scraps.
- **Two rounds of the same kind, then the method is changed,** not its settings.
- **What Pavel sees on the phone is compared with the file first.** Twice the phone played the old clips.

## Process and review
- **Pavel's verdict is the only acceptance.** Metrics and VLM sort; they never accept. A VLM (GPT-4o) passed a mosaic plaid (S-55/56), a wrong pose (S-50) and a dog floating over the armchair (64a, 3c) - 14 Dec.
- **Look at every sheet and frame strip yourself before the gate.** A free agent with no image preview reported "0 fringe px" while a dark stair-step outline was visible on every anchor (3c, 14 Dec). Numbers that were not looked at are not a result.
- **Contact sheets must show the animal large.** A 21-clip sheet with tiny thumbnails hid the fact that four clips had a realistic dachshund (R-05/06/09/10). Use animal-crop sheets at 1:1 - 13 Dec.
- **Sheets need visible labels.** `size_sheet_3b.jpg` rendered SVG text through sharp/librsvg as nothing - blank bands, Pavel could not tell anchor from preset. Draw text with PIL and an explicit TTF (`C:\Windows\Fonts\arial.ttf`), then open the sheet and check - 14 Dec.
- **Crops must be centred on what you check.** The 3c edge sheet's "back" crops showed the plaid, not the dog's back - 14 Dec.
- **Verify a new metric on a known case first.** An end-luma metric claimed the last frame darkens 2x; it was a bug - 13 Dec.
- **Every metric over all frames,** including the first/last ramp frames. colourfix4's blotch lived only in the ramp frames and a "middle of the clip" metric missed it - 11 Dec.
- **A failed prompt is shown to Pavel before it is dropped:** prompt, take, what broke with numbers, 1-2 rewrites. Pavel often rewrites prompts himself and his wording becomes a rule (E3d turn, 29 Nov).
- **Pavel's decisions in later messages override earlier prompt text.** In loops-20 the agent ran the first version of a prompt instead of the corrected one (3c); always work from the latest decision and restate it at the top of the report.
- **Build gates must read Pavel's verdicts.** R-06 had been rejected but entered the pack because the build ignored verdicts. `verdict_gate.py` is now part of every build - 13 Dec.
- **Verdict gate is an ALLOWLIST, not a denylist** (after 15 Dec, pack v2.2.1). Every enabled clip must have an accepted library take verdict (`годен` / `с оговоркой`, or an explicitly legacy-approved one); any `брак` / `не берём` / rejected or missing verdict fails the build. Keep pack `verdicts.json` in sync with the verdict store; do not add a clip just because no reject row exists.
- **Never delete files; move them to `_to_delete/`** and tell Pavel.

## Resolution (Pavel's verdict, 24 Dec)
- SeedVR2 1080p looked best on the phone, 720p with sharper resampling + sharpening in the app second, the current pack third. Decision: 720p stays; rebuild with sharp resampling (Lanczos) and add sharpening in the app. SeedVR2 for the whole pack is decided later, after a 5-clip test inside the wallpaper.

## Character and IP
- **Original character, no lookalikes.** Seedance error E005 ("looks like a known character") rejected the first long-haired black dachshund; change the character, never argue with the filter - 25 Nov.
- **Blank tag, no clothing, no text** in every app video. Named tags only for site/close-ups. Keep two references: `inputs/<species>/app/` (blank) and `.../closeup/` (named) - 30 Nov.
- **The animal must be in at least one anchor frame of every generation.** Empty room -> empty room made Seedance invent a realistic dachshund (R-06/09/10). For empty-room clips generate a round trip (animal on cushion -> leaves -> empty -> action -> empty -> returns) and cut the middle (rule 24, 7 Dec).
- **No people or body parts,** no objects handed in from off-screen; for cats never "like a dog" (rule 8, cat habit table).

## Prompts (Seedance 2.0)
- **Seedance 2.0 only,** 720p, 9:16, no audio, first + last frame. Kling (freezes when start = end, breaks seams when mixed), Seedance Fast and Seedance 2.5 were rejected - 28 Nov.
- **Every prompt = action + tail.** Never a bare action (rule 3). Tails come from `prompts/suffixes.json` by clip type.
- **Name still objects by their look and state stillness positively:** "Static tripod shot. The blue-and-white striped cushion, armchair, plaid blanket and room remain completely frozen, rigid, and locked in position." A negative "does not rotate" let the cushion rotate (E3/E3b/E3c, 29 Nov). New room = new nouns in every tail.
- **Describe body mechanics** for big moves ("steps in place with all four paws to turn around in one complete circle") (rule 6).
- **Every loop prompt names the motion.** A pose-only description ("lies asleep curled in a ring") lets Seedance invent one: MK-S-59 uncurled fully and curled back within ~1 s (+12% area) - 14 Dec. Name the small motion and forbid the big one ("the body stays curled the whole time; does not stretch, uncurl or lift its head").
- **Put the action in the middle of the clip:** "The action unfolds slowly in the middle of the clip, and in the last second the animal is back in exactly the starting pose" (loops-20, 13 Dec).
- **Idle-only wording never goes into episodes.** "Subtle, keeps looking at the viewer" fought the action (E3, 29 Nov).
- **Held poses become slow motion.** Say "holds it for about one second" and "natural real-time pace, not slow motion"; prefer 8 s episodes (rule 18, H-09).
- **Breed features Seedance breaks get a rule.** Dachshund: "ears up" gave erect Doberman ears (G-11) -> "long floppy ears lift slightly at the base ... His ears never stand upright" (rule 22). A fast wag made the tail fluffy (H-16) -> "tail stays thin and smooth" (rule 19). For each new animal, record its own in the card after the pilot.
- **Over-strong breathing actions get toned down.** S-51 "puffs up" was rejected; v2 "takes a small breath" was accepted - 14 Dec.
- **Off-cushion places need their own tail** (`place@1`, `loop_floor@1`, `loop_window@1`): "all four paws stay on the cushion" is wrong there (rule 15).
- **Night prompts say the room stays dark;** bright night takes are rejected (rule 11, `night@1`).
- **Props appear visibly** (from behind the cushion), never "appear in the mouth"; no prop in the first/last frame unless the anchor has it (rule 10).
- **Exit/enter/empty tails name the empty frame** (`exit@1`, `enter@1`, `empty@1`, `roundtrip@1`) (rule 16).
- **Rule 25 - Mikki's awake face must be visible in at least one keyframe** (21 Dec, MK-V-14 rejected as a realistic dachshund). If start/end are closed-eye sleep or an empty room and the clip wakes him, opens his eyes, looks at the viewer or walks in, add an awake-face Mikki keyframe or change the start/end pose. Lint warns on sleep/empty start+end with an awake action. For a new animal the same rule uses that animal's name and `speciesRules.rule25Enabled`.
- **Rule 26 - sniffing/breathing/panting/yawning adds `No visible breath, steam or mist in the air.`** (24 Dec, native 1080p take of MK-S-45 drew steam from the nose). Lint warns for NEW entries only (latest version date 2026-12-24 or later) whose action has sniff/breath/pant/yawn and lacks the sentence; old entries are not rewritten.

## Pose anchors and size
*(Rules about matte, haze, scaling, seating and pasted pieces belong to the old way of pasting a cut-out animal. New poses are born from a clip (`anchors.md` 2) and never pasted; these lines stay only for old anchors.)*
- **Same size everywhere.** The animal is the same size in every anchor and every clip, and does not grow or shrink inside a clip (Pavel, 14 Dec). Across poses judge with a same-scale sheet: anchor next to the size canon, identical crop windows, 1:1, no rescaling, cushion/door as the ruler. Cross-pose area numbers are hints only.
- **Measure size on the HEAD: +/-5% per place** (after 15 Dec). Use the GroundedSAM `head` box (head width = max bbox side) against that place's own canon: cushion median 151 px, door 101 px, window 133 px, armchair 108 px; floor places use the perspective fit on contact Y. Body length and dog-mask area are pose-dependent hints only (loops-20 showed -44%..+31% area on valid poses) - never a cross-pose verdict. Head boxes must be checked for sanity on tilted/tucked poses (belly-up, donut, lowered head -> n/a, not a fail).
- **In-clip drift gate: <= +/-7% visible-area change** vs frame 0 (every 6th frame). It is a hint: a pose change (uncurling) also moves the area; look at the strip before calling it a size problem.
- **Anchors approved by Pavel before any clip.** Nothing is generated from an unapproved anchor.
- **Never feed a Seedance frame back as a start frame** - the scale accumulates (~2% per hop) (Konveier step 3).
- **Matte from the original generation with a soft matting model** (BiRefNet matting), not by eroding a hard binary mask. Hard masks gave a light dotted halo (60, 50a/b, 59b) and, after erosion, a dark stair-step outline (3c). BiRefNet matting fixed the edges (3d) - 14 Dec.
- **Clamp the matte to the animal (+ prop).** The matte of the original generation carried pieces of the source cushion; its stripes did not match the room cushion (57, 63b, 3d). Clamp alpha to the animal/prop silhouette (dilated ~3 px) and keep the room's own pixels.
- **Drop low-alpha haze.** Semi-transparent background from the generation stayed next to the neck (64a c1). Alpha < 0.6 farther than ~3 px from the alpha > 0.9 core -> 0.
- **Resample premultiplied colour and alpha with Lanczos,** composite `out = plate*(1-a) + fg*a` on the exact plate; outside the animal + shadow, exact plate pixels.
- **Check the frame edge after scaling.** A source animal cut by the frame edge kept a straight cut line that moved into the room after scaling (64a: muzzle cut at x~658; 61: rug strip at x 711-719). Either the whole animal is inside the frame or the cut stays exactly on the frame edge.
- **Seat the animal on its support.** After shrinking around the bottom contact point the dog hovered over the cushion's centre dip (62, 63b). Re-seat so the belly overlaps the cushion top; no light seam between body and cushion.
- **Props stay whole.** A toy half outside the mask became a translucent ghost (62, 3b).
- **Placement constraints are hard rules.** A dog placed "beside the bowls" was put over the armchair seat and legs, floating (64a, 3c). Generate the animal on the real room plate so the model chooses a plausible spot, then check: contact line on the floor/cushion, no overlap with furniture it cannot be in front of, may cover the bowls only if its contact line is lower (closer).
- **Keep the animal inside x 80-640** for anything important: 20:9 phones crop the sides, and Seedance distorts the outer 5-10 px when an animal leaves the frame.
- **Size canon for Mikki:** standing 230 px = 18% of frame height (S18); cushion centre (219, 1099.5), ellipse 148 x 62.5. Pavel found an earlier bigger dog "огромный, неорганичный" (28 Nov). Each new animal gets its own canon at stage 3. **All size measurements (head-width canon, bbox, area) are always done in pack-plate coordinates** (never on a Seedance-zoomed frame or an unprepared input).

## Generation and providers
- **Replicate can hang for hours.** Replicate is primary (cheaper); if a prediction has no output after 15 min, cancel once and generate the same clip on fal; never resubmit to Replicate; a late Replicate output is downloaded once as an extra take. Replicate's cancel returned 404 for a stuck prediction (S-50, 14 Dec).
- **Write the prediction/request id to a pending file before polling,** so a crash can resume without paying twice.
- **fal Seedance defaults to audio on:** always `generate_audio: false` (14 Dec).
- **fal and Replicate takes are equivalent** for our use (same 720x1280, 24 fps, 121 frames, same alignment; fal bitrate ~15-25% lower). Pavel rated both providers' takes good in 4 of 4 pairs - 14 Dec.
- **Seedance's first/last frame block exposure is handled by the pack builder** (16-frame ramp; the loops-20 "ends darker" reading was a metric bug - verify luma on decoded frames).
- **The ~1.021 zoom is ALWAYS there, not a "since 4 Dec" quirk.** Seedance 2.0 enlarges every 720x1280 input by 1.021 around the centre (shift about -7.2, -13.4 px), on both Replicate and fal, frame 0 and every later frame: measured anchor -> raw on all 45 loops-20 takes, frames 0 and 60, scale 1.0206..1.0214, shift -6.8..-7.4 / -13.3..-14.0 px. **One zoom rule (24 Dec): after Seedance's zoom the room must match the TARGET PACK PLATE of that animal.** An anchor at the pack-plate scale (room-v2 base -> `anchors*` / b6 canon are already +1.021 relative to bases) is pre-shrunk by 1/1.0210 (A2 wins: scale 1.00004 vs A1 1.0207); an anchor already at 1/1.021 of the plate (Mikki `out/room-v2/bases`) is sent as is. Anything else is an error. `scripts/anchors/prepare_input.py` measures the room against the plate, picks the case and uses the mean of the 45 takes in `out/quality-q1/zoom_fact.json` for the shift; `generate.mjs` / `seedance_fallback.mjs` call it for new runs (original anchor paths stay in the library entry, both logged). The pack builder's per-take de-zoom + registration stays as the final safety net; do not hand-fix per clip.
- **One take per entry by default;** a provider rejection gets one retry.

## Processing, colour and the pack
- **Everything is built from the raw Seedance takes in one step** (since 2 Jan 2027: raw take -> `clean_take.py` -> pack builder, nothing else between). Never process already processed output. The colourfix chain created the blotch around Mikki; the raw clips had none (10 Dec).
- **One colour correction per frame, global.** A local/spatial colour field (sigma-72) brightened R-06's head by +20..58 and darkened the cushion (S-16c/17c). Full-frame clips get one global per-phase level offset; patch clips a 16-frame exposure ramp (13 Dec).
- **Raw is always a variant in blind checks,** metrics are measured against raw too ("did we harm it?"), and a processing step stays only if it clearly helps against raw on Pavel's phone (10 Dec).
- **Pack v2 = static room plate + video patch around the animal** (E4b from raw): "practically perfect" seams and colour in Pavel's blind checks, pack 128 MB instead of 259 (12-13 Dec).
- **No RIFE bridges, no per-frame registration, no trimming.** ("No background lock" stood here too; since 1 Jan 2027 the room behind the animal IS replaced by the plate, by `clean_take.py`, without touching the animal.) v3c bridges warped the room and changed the dog's size; Pavel rejected all 9 (28 Nov). Trimming H-09 to 2 s cut out the action (13 Dec).
- **Every clip needs a way on and a way back.** `avoidNext` flags created dead ends and an island (H-09, S-16b/17b). The graph gate (no dead ends, no islands, path back to the main idle) runs in every build (13 Dec).
- **BT.709 tags must match the data.** BT.601 data under BT.709 tags gave a warm cast (8 Dec). The Android emulator decodes BT.601; judge colour on a real phone.
- **Look at the loop seam on the phone.** A halo in the anchor shows on frames 0 and last and disappears mid-clip, so it blinks at every loop restart (60 v2, 14 Dec).
- **Edge fill after de-zoom uses the per-frame dog mask** (pack v2.2.3, 6c/6d, 18-19 Dec). Aligning raw (~1.021 zoom) to the plate leaves a no-source border band; filling that band (+8 px feather) with plate alone caused block shifts/ghosts on 22 clips. Build a per-frame raw dog mask (temporal deviation from raw background median >35 or stationary residual >150; dilate 4 px; temporal max +/-1 frame; Gaussian sigma=3), fill the band with plate, then blend raw dog last (`out = plate*feather + f*(1-feather)`, then `out = out*(1-dog) + f*dog`). 22 affected clips rebuilt clean in v2.2.3; edge replicate fill can stay.

## Light and weather (26-29 Dec)
- **Taking the sun off is judged per clip, on the worst frame, not on one nice frame.** With weather on, Mikki running over the rug had white scraps of sunny rug around him (MK-R-04 and 9 more of 99 day clips). Pavel found it on the phone on 29 Dec; the check on 26 Dec had looked at a few calm frames.
- **Colour alone cannot tell a cream rug from an animal.** In a large sun patch the silhouette is computed beforehand (`sun_tracks.py`); the colour rule stays only for small spots beside it, where it was the more exact one.
- **The tag, the eyes and pale or grey fur have the colour of the sunny or shaded rug.** A silhouette from the difference with the empty room loses them: the tag went brown or transparent in MK-S-16, E-05, E-06 and the shining hip had holes in E-04 (found by `check_sun.py` after the first fix, 29 Dec). `sun_tracks.py` now looks for such a grey spot next to the fur by itself; in very fast frames a pixel or two can still flicker. White or cream animals need this most.
- **Between ear, neck, paws and in the loops of a toy there is room, not animal.** Filling every hole of the silhouette leaves scraps there.
- **A track must stand being one frame off.** The player reports a time, not a frame number. "Surely animal" and "surely room" hold for the frames before and after; two frames were too many.
- **An outline mask is soft, never 1 bit, and covers the window bars too.** Hard masks gave a yellow-green hem and thin lines over the dog at the window (26 Dec).
- **One spot, one rule for all lights.** The sun patch leaves in dusk, lamp, night and every weather but clear; test all of them (stripes on the dog, 26 Dec).
- **A clip whose sun is painted a little differently from the plate keeps a pale spot** (MK-H-03). Compare the empty floor of each take with the plate before accepting it.
- **Every new or repaired day clip gets its window silhouette and sun track in the same step** as the pack build. Without them the app falls back to colours.

## Joins and poses (28 Dec)
- **One pose in the manifest = one picture.** Six loops-20 takes were made from another picture of the same anchor and kept the pose name; the dog changed size at the join, 237 times in 240 simulated days. Another picture gets its own pose (`<anchor>_b`, `s5_spec.SECOND_PICTURE`). `scripts/qa/check_pose_pictures.py` must say 0.
- **Better: do not make a second picture.** Order retakes from the anchor that is already in the pack.
- **Check a join in the wallpaper, not only in the files.** The app stretched the picture by a fraction of a pixel because the decoder's texture is trimmed; the files were right. Fixed in the engine for all animals (0.1.37).

## Edges after the pack (26-27 Dec)
- **When an anchor is enlarged, cut the animal out again at the new size.** MK-S-60 was scaled 1.63x together with its sharpened edge: a jagged light line at the start and end of every loop. Never scale a sharpened edge.
- **A frame that cuts the animal has no source for the last 8 columns after de-zoom.** MK-S-61 had stripes at the right border -> `edge_stretch`. Better: the whole animal inside the picture.
- **Transparent clips are looked at on white, black and the theme colours at 3x.** The first screen needed four releases: missing cushion stripe behind the tail, flicker of the first frames, orange crumb between ear and neck, purple-green rim, floor shadow by the paws (27 Dec).

## Room and edges inside the clip (1 Jan 2027)
- **A frame edge has no source after the de-zoom.** The lowest 10-12 rows of some of Mikki's clips show the boards smeared downwards (V-12, V-13, E-01; seen 2 Jan 2027 while the gate was tested). Where the raw frame has no pixels the plate is used, never a stretched border; `clean_take.py` does it.
- **Check the room and the outline, not only brightness and joins.** Seven new clips passed every number; on the phone Pavel saw the room bend around Mikki: a post on the skirting board, a cut plaid, other door planks, and everything jumping back in the last frames (S-67, S-68, S-69, S-59, S-64). Since then `scripts/qa/clip_review.py` shows the difference from the plate x5 and the outline at 3x, and every sheet is looked at.
- **A check that looks for one fault does not find the next one.** The audit of 127 clips for a redrawn room called S-50b clean; its torn cut-out edge was seen by Pavel the next morning. Look at the 3x outline of every clip, not at small pictures.
- **Behind the animal is the plate, not what the generator drew.** Animal and shadow stay from the clip, the rest is replaced ("clean room"). This replaces the old rule "no background lock" of 28 Nov: that rule was about warped bridges, here the dog himself is not touched. It is the first step after the raw take, not a repair (`room-clean.md`).
- **A pasted animal stays torn for ever.** S-50, S-50b, S-60 and S-63 started from a cut-out dog pasted into the room, and Seedance copied the dotted edge into all 121 frames. Poses are born from a clip now.
- **A cushion glued from two renders is seen at once** when its stripes do not meet (day_rest, day_window, night_rest: 29 files repaired).
- **Ask of every phone recording: which clip, which frame, is it in the file?** Match the recording with the pack first; only then decide between file, join and app.

## App around the clips (27-29 Dec)
- **The card picture is cut from the accepted take, and the caption is written after watching it.** 6 of 48 pictures came from other clips and 12 captions told something that does not happen (28 Dec). After any retake look at the row again (`scripts/qa/album_sheet.py`).
- **The album preview plays the whole clip,** so its first and last seconds are seen too.
- **Numbers in texts ("25 habits") come from the manifest** and are checked in the app, on the site and in the store pictures.
- **No promise of new clips every month** in any text.
- **Weak phones are part of the check.** A shader that a PowerVR driver cannot compile took the wallpaper down (Samsung A12); sharpening was too slow on Mi A2 Lite. The app now leaves out such a shader and measures the speed, but a new effect must still be tried on both.
- **"It is the emulator" is a guess until the log shows it.** An agent blamed the emulator for a frozen picture; the log had 15 frozen screen-ons of 27, from a late SCREEN_OFF message. It was a real bug (29 Dec).
- **A fix is checked by a tool that did not make it.** The first repair of the rug scraps looked right on the frames it was tuned on; an independent check of all clips found the tag (29 Dec).

## Animal-specific (fill per animal after the pilot)
- Dachshund (Mikki): no "ears up" (rule 22); thin smooth tail (rule 19).
- For every new animal write down its **pale and grey parts** (tag, eyes, chest, paws, light fur), its **props and their colours** and the **places where it crosses a sun patch or the window**: these are the spots where light and weather break.
- Daisy (cat, expected risks - confirm in the pilot): long fluffy fur makes the matte edge harder (use matting, check edges at 3x) and lets Seedance change fur volume (looks like a size change: check the strip, not only the area number); dark-chocolate coat close to black disappears on the night plate (check night readability); the fluffy tail must stay fluffy as in the reference; green eyes may glow - keep them as in the reference; no "like a dog" wording.
- Daisy, light and weather: she sits on the windowsill and the shelf, so most window clips need a soft silhouette; long fur makes it half transparent; dark-chocolate fur next to a dark night window needs its own look.
