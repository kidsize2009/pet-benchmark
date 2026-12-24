# Pose anchors

An anchor is a full 720x1280 frame: the exact room plate with the animal in one pose. Loops and episodes start and end on it, so any defect in the anchor shows at every loop restart. Pavel approves every anchor before a clip is made from it.

## 1. Size canon (once per animal)
- Pick the day standing (or sitting, for a cat) pose on the cushion as the canon. Record in `animal.json -> sizeCanon`: file, pose, standing height in px, mask area.
- Mikki: standing 230 px = 18% of frame height (S18), cushion centre (219, 1099.5), ellipse 148 x 62.5. A cat is usually smaller than a dachshund's length but similar in height; Pavel picks the size on a sheet of 2-3 candidate scales next to the cushion.
- Every other pose is judged against the canon on a same-scale sheet. Places farther from the camera (door, windowsill) are smaller: use the place's own canon (Mikki: `out/base-pack/b6/bookend/canon/day_door.png`).
- **All size measurements (head-width canon, bbox, area) are always done in pack-plate coordinates** - never on a Seedance-zoomed frame or an unprepared input. Plates, cushion geometry, contact points and canon come from `animals/<id>/animal.json`; there are no absolute paths and no hard-coded Mikki plate in the tools.

## 2. Get the animal in the pose
- Seedream v4 edit on the real room plate + blank-tag reference + `character.md` (see `prompts.md`). 3-4 candidates.
- New poses that cannot be generated well as stills (side sleep, rest): Seedance with only the first frame, then take the last frame (Mikki b4/b6 method). Never chain a Seedance frame into the next generation as a start frame.
- Reject now: wrong pose, extra limbs, text on the tag, different character, the animal over/through furniture, paws in the air.

## 3. Matte (cut the animal out)
- Soft matte from the ORIGINAL generation with a matting model (BiRefNet `Matting` on fal, ~$0.002). Never erode a hard binary mask; never matte the composite.
- Clamp alpha to the animal (+ its prop) silhouette dilated ~3 px - otherwise the source cushion/floor comes along (57, 63b).
- Remove haze: alpha < 0.6 farther than ~3 px from the alpha > 0.9 core -> 0 (64a c1).
- Keep a soft contact shadow (from the generation, low opacity) or none - never a flat grey ellipse.
- Tools in `scripts/anchors/`: `matte_fal.mjs` (paid BiRefNet, always behind `--cap`), `rematte.py` (fill/dilate/clean helpers), `matte_color.py` (colour/alpha stats), `anchor_tools.py` (commands `matte`, `clean`, `scale`, `seat`, `composite`, `check`, `size-sheet`, `edges-sheet`), `anchor3d.py` (jobs from JSON, plates/contacts from the passport). Originals in `build/` stay untouched.

## 4. Scale and place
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
