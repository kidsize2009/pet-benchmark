# Pose anchors

An anchor is a full 720x1280 frame: the exact room plate with the animal in one pose. Loops and episodes start and end on it, so any defect in the anchor shows at every loop restart. Pavel approves every anchor before a clip is made from it.

## 1. Size canon (once per animal)
- Pick the day standing (or sitting, for a cat) pose on the cushion as the canon. Record in `animal.json -> sizeCanon`: file, pose, standing height in px, mask area.
- Mikki: standing 230 px = 18% of frame height (S18), cushion centre (219, 1099.5), ellipse 148 x 62.5. A cat is usually smaller than a dachshund's length but similar in height; Pavel picks the size on a sheet of 2-3 candidate scales next to the cushion.
- Every other pose is judged against the canon on a same-scale sheet. Places farther from the camera (door, windowsill) are smaller: use the place's own canon (Mikki: `out/base-pack/b6/bookend/canon/day_door.png`).
- **All size measurements (head-width canon, bbox, area) are always done in pack-plate coordinates** - never on a Seedance-zoomed frame or an unprepared input. Plates, cushion geometry, contact points and canon come from `animals/<id>/animal.json`; there are no absolute paths and no hard-coded Mikki plate in the tools.

## 2. Get the animal in the pose
**Main way (Pavel, 31 Dec 2026): one mother frame, every other pose is born from it.** Paste nothing.
1. Make and approve ONE full frame: the animal standing (or sitting) on its cushion. This is the only still picture we draw.
2. Birth clip: Seedance from an accepted frame, first frame only (`no_last_frame: true`, tail `pose_birth@1`, 5-8 s). The animal takes the pose itself: lies down, curls up, walks to the sun patch or the door and lies down there. Ask for two still seconds at the end. Size, face, paws and the shadow stay real; at a far place perspective makes it smaller by itself.
3. Clean the birth clip (`room-clean.md`) and take `<take>_last.png`: the still animal and its shadow on the exact plate. This is the new anchor (since 2 Jan 2027; `scripts/anchors/anchor_from_birth.py` on the raw take kept pieces of the redrawn room in the zone around him and is only for a take that cannot be cleaned). Do not feed the raw Seedance frame back: its zoom (1.021) and colour would add up.
4. The loop is a separate 5 s generation, first = last = the new anchor. A loop cannot be cut from the middle of a long clip: its first and last frames would differ.
5. The birth clip is not waste: it is the transition into the pose and goes into the pack too.
6. Never force a transition to end on a ready picture made separately: if its body is drawn smaller, Seedance squeezes the animal on the way (MK-S-37, about one second).
7. Do not stack births deeper than two steps from the mother frame. Measure the size on every birth clip against its first frame; more than 5 % off (after perspective) = retake before any loop is made from it.
8. A pose picture is looked at large before generation: count tails, paws and ears. MK-S-62 had two tails in the anchor and gave two rejected clips.

If a birth fails twice: change the start pose or ask for the pose in two steps, show Pavel both takes, and let him decide. **A cut-out animal is not pasted into the room any more,** also not "only for this pose": S-50, S-50b, S-60, S-63 carried the torn edge through every frame, S-62 two tails. The next lines and sections 3 and 4 are kept for the old anchors of Mikki:
- Seedream v4 edit on the real room plate + blank-tag reference + `character.md` (see `prompts.md`). 3-4 candidates.
- New poses that cannot be generated well as stills (side sleep, rest): Seedance with only the first frame, then take the last frame (Mikki b4/b6 method). Never chain a Seedance frame into the next generation as a start frame.
- Reject now: wrong pose, extra limbs, text on the tag, different character, the animal over/through furniture, paws in the air.

## 3. Matte (old anchors only)
- Soft matte from the ORIGINAL generation with a matting model (BiRefNet `Matting` on fal, ~$0.002). Never erode a hard binary mask; never matte the composite.
- Clamp alpha to the animal (+ its prop) silhouette dilated ~3 px - otherwise the source cushion/floor comes along (57, 63b).
- Remove haze: alpha < 0.6 farther than ~3 px from the alpha > 0.9 core -> 0 (64a c1).
- Keep a soft contact shadow (from the generation, low opacity) or none - never a flat grey ellipse.
- Tools in `scripts/anchors/`: `matte_fal.mjs` (paid BiRefNet, always behind `--cap`), `rematte.py` (fill/dilate/clean helpers), `matte_color.py` (colour/alpha stats), `anchor_tools.py` (commands `matte`, `clean`, `scale`, `seat`, `composite`, `check`, `size-sheet`, `edges-sheet`), `anchor3d.py` (jobs from JSON, plates/contacts from the passport). Originals in `build/` stay untouched.

## 4. Scale and place (old anchors only; placement rules hold for births too)
- Scale factor from the canon (same-scale sheet, Pavel's verdict), around the contact point (paws/belly bottom centre) from the passport place contact point. `scripts/qa/scale_anchor.mjs --animal <id>` takes its plates from the passport.
- Resample premultiplied colour and alpha with Lanczos; composite `out = plate*(1-a) + fg*a` on the exact phase plate from the passport.
- Seat it: belly/paws overlap the support (cushion top, floor, windowsill); no gap or light seam; no centre dip of the cushion visible under the body.
- Frame edge: the whole animal inside the frame, or a cut exactly on the frame edge. A cut line may never end up inside the frame after scaling (64a, 61).
- Important parts inside x 80-640; nothing in the top third (clock).
- Outside the animal + shadow: exact plate pixels (`outsideMax = 0`).

## 5. Checks before the gate (numbers + your own look)
Numbers (write them in the report):
- mask area and bbox vs the canon / previous version;
- outside max diff vs plate = 0;
- mask pixels in the first/last frame column or row (frame-edge cut);
- light-fringe count (1 px ring lighter than the plate) and lighter-than-plate pixels inside alpha (haze);
- source-support leak: pixels of the support's colours inside alpha that differ from the plate (e.g. cushion stripes: B > R+25, B > 90, alpha > 40, |anchor - plate| > 25 -> target 0).
- size measured on the head: GroundedSAM `head` box width (max bbox side) vs that place's canon in `animal.json -> headWidthCanon`, tolerance +/-5% per place; **always measured in pack-plate coordinates** (Mikki: cushion median 151 px, door 101, window 133, armchair 108; floor via perspective fit on contact Y; Daisy canon is filled at her stage 3). Body length/area are hints only; report unreliable head boxes as n/a, not fail (after 15 Dec).

Sheets (open both and look; if the agent cannot view images, say so in the report and list these exact files for a human or Claude in chat):
- `size_sheet_<stage>.jpg`: per row the anchor and the size canon for the same place, identical crop window, 1:1, no rescaling, labels drawn with PIL + `C:\Windows\Fonts\arial.ttf` (ID, place, phase, factor, "ANCHOR | PRESET").
- `edges_sheet_<stage>.jpg`: per anchor 4 crops centred on the outline (ears, head, back, contact), 3x Lanczos, previous above new.
- Look for: halo or dark stair-steps on the outline, haze, pasted pieces of another cushion/floor, the animal hovering, cut lines, toys cut in half, wrong pose, tag text.

## 6. Night anchors
Night anchors are their own composites on the night plate (never a darkened day anchor). Check that a dark animal is still readable on the night plate; Pavel decides.
