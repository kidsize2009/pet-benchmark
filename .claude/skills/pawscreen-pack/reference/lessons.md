# Lessons: defect -> rule

Every line here cost money or a review round on Mikki (Nov-Dec 2026). Format: **rule** - what happened (date, clip id). Sources: wiki «14 Решения», «20 Конвейер пака», «21 Бриф — цвет и стыки», `prompts/rules.md`, reports in `C:\MyProjects\_reports`.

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
- **Everything is built from the raw Seedance takes in one step.** Never process already processed output. The colourfix chain created the blotch around Mikki; the raw clips had none (10 Dec).
- **One colour correction per frame, global.** A local/spatial colour field (sigma-72) brightened R-06's head by +20..58 and darkened the cushion (S-16c/17c). Full-frame clips get one global per-phase level offset; patch clips a 16-frame exposure ramp (13 Dec).
- **Raw is always a variant in blind checks,** metrics are measured against raw too ("did we harm it?"), and a processing step stays only if it clearly helps against raw on Pavel's phone (10 Dec).
- **Pack v2 = static room plate + video patch around the animal** (E4b from raw): "practically perfect" seams and colour in Pavel's blind checks, pack 128 MB instead of 259 (12-13 Dec).
- **No RIFE bridges, no per-frame registration, no background lock, no trimming.** v3c bridges warped the room and changed the dog's size; Pavel rejected all 9 (28 Nov). Trimming H-09 to 2 s cut out the action (13 Dec).
- **Every clip needs a way on and a way back.** `avoidNext` flags created dead ends and an island (H-09, S-16b/17b). The graph gate (no dead ends, no islands, path back to the main idle) runs in every build (13 Dec).
- **BT.709 tags must match the data.** BT.601 data under BT.709 tags gave a warm cast (8 Dec). The Android emulator decodes BT.601; judge colour on a real phone.
- **Look at the loop seam on the phone.** A halo in the anchor shows on frames 0 and last and disappears mid-clip, so it blinks at every loop restart (60 v2, 14 Dec).
- **Edge fill after de-zoom uses the per-frame dog mask** (pack v2.2.3, 6c/6d, 18-19 Dec). Aligning raw (~1.021 zoom) to the plate leaves a no-source border band; filling that band (+8 px feather) with plate alone caused block shifts/ghosts on 22 clips. Build a per-frame raw dog mask (temporal deviation from raw background median >35 or stationary residual >150; dilate 4 px; temporal max +/-1 frame; Gaussian sigma=3), fill the band with plate, then blend raw dog last (`out = plate*feather + f*(1-feather)`, then `out = out*(1-dog) + f*dog`). 22 affected clips rebuilt clean in v2.2.3; edge replicate fill can stay.

## Animal-specific (fill per animal after the pilot)
- Dachshund (Mikki): no "ears up" (rule 22); thin smooth tail (rule 19).
- Daisy (cat, expected risks - confirm in the pilot): long fluffy fur makes the matte edge harder (use matting, check edges at 3x) and lets Seedance change fur volume (looks like a size change: check the strip, not only the area number); dark-chocolate coat close to black disappears on the night plate (check night readability); the fluffy tail must stay fluffy as in the reference; green eyes may glow - keep them as in the reference; no "like a dog" wording.
