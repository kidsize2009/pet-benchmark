# mikki_room_v2 — E4b-raw v2 patch pack (exact-affine rebuild, exposure ramp)

Rebuilt from the raw Seedance generations with the exact pipeline affine
(`cf4_common.raw_aligned_frames` / `warp_frame`). The previous fast-PIL-affine pack
is kept next to this one as `mikki_room_v2_fastaffine` for comparison.

## Pack format

* Frame size 720 x 1280, 24 fps, H.264 yuv420p, CRF 20, BT.709 limited range (`tv`).
* Backgrounds are full frames: `bg_morning.png`, `bg_day.png`, `bg_evening.png`, `bg_night.png`.
  They are already at the calibrated 0.979 room alignment. Do **not** rescale, crop or re-grade them.
* Every clip file is named after the source stem: `clips/<id>.mp4`.
* `mode` in the manifest:
  * `patch` — the mp4 is only the patch rectangle, not a full frame.
  * `fullframe` — the mp4 is a complete 720 x 1280 frame (census FULL clips, morning
    plate-window mismatches and per-clip QA fallbacks).
* Clips that failed both the patch and the full-frame gates are not shipped. The list
  is in `out\exp\_work\e4b_raw_v2\rebuild_summary.json`.

## Compositing rule (mode = patch)

For a clip with

```json
"patch": {
  "rect": [x0, y0, x1, y1],
  "feather": 32,
  "plate": "bg_night.png",
  "field": "grid3_edge4",
  "exposure_ramp": 16
}
```

do this for every frame:

1. Decode the clip with the BT.709 matrix into RGB. Its size is `x1-x0` by `y1-y0`.
2. Start from the phase plate named by `patch.plate` (720 x 1280).
3. Compute a per-pixel alpha inside the patch rectangle:

```
dx0 = x - x0             if x0 > 0        else +inf
dx1 = (x1 - 1) - x       if x1 < 720      else +inf
dy0 = y - y0             if y0 > 0        else +inf
dy1 = (y1 - 1) - y       if y1 < 1280     else +inf
d   = min(dx0, dx1, dy0, dy1)
t   = clamp(d / feather, 0, 1)
a   = t*t*(3 - 2*t)                       # smoothstep
```

Only **interior** rectangle edges are feathered. Edges that coincide with the
frame border (left/bottom, and the right edge of R2/R3) are fully opaque, so no
seam is introduced at the frame border.
4. Composite with `out = plate * (1 - a) + patch * a`.
5. Draw `out` full frame.

The patch already contains the colour correction and the 16-frame per-frame exposure
match. Do not apply any further colour, gain, gamma or per-frame correction in the app.

## Exposure ramp

`exposure_ramp: 16` means the whole patch (or the whole full frame) was offset over
the first and last 16 frames so the static-room level equals the clip body level.
The offset is measured per frame, so the room level is continuous: there is no
brightness step after frame 4 or before the last 4 frames. Where the generation
itself has a sharp end-block change, the correction mirrors it so the visible
output stays flat. The app must not add another bookend/exposure ramp.

## Fullframe entries

For `mode = fullframe` (no `patch` object) draw the decoded 720 x 1280 clip as-is.
These are the census clips that cannot fit a static patch, the morning clips whose
plate window does not match the generation, and clips whose patch QA fell back.
They are built from the same exact aligned raw and carry the same 16-frame
whole-frame exposure match.

`hardJoin: true` means the clip's first and last frames keep their own raw ends
(no canon blend). The engine should cut into such a clip (or enter it at screen-on)
instead of looping/ramp-blending it. Hard-join clips are not gated on loop wrap or
blend ghost, because the dog keeps its own start/end pose.

## Global level match (replaces the spatial field)

Every full-frame clip is built in one step from the raw generation with **one
global per-channel level offset** matched to the phase plate's static room. The
gain is 1.0 (offset only). There is no spatial or blurred field: the applied
field spread is 0 levels, so no local colour blotch can be introduced. The dog
mask and the near-dog area (dog dilated 48 px) therefore shift by exactly the
same amount as the static room.

The 16-frame per-frame exposure match is unchanged and still brings both ends to
the clip body/plate level. Patch clips are unchanged (their 3x3 patch field is
inside the rectangle and already passes the loop/edge gates).

## Graph safety and disabled clips

A clip may carry `"disabled": true` with a `disabledReason`. The scheduler must
skip disabled clips entirely (no idle, no transition, no entry, no successor).

A trimmed clip carries `"trimmed": true`, `"trimFrames": N` and an updated
`durationSec`. It is still built in one step from the raw; only the end frame is
earlier.

Manifest graph gate (checked on the enabled graph, `avoidNext` respected):

* every enabled clip has at least one allowed successor (an idle may repeat);
* every ordinary clip is reachable from the phase's main idle (`idle_standing`)
  and can return to it;
* empty-room clips use the surprise entry/exit path: a standing -> empty exit
  clip (`MK-S-16`) and an empty -> standing enter clip (`MK-S-17`);
* place, hidden-only and night clips use the documented hidden/surprise/night
  cut paths (same exemptions as the scheduler pack lint);
* 0 dead ends, 0 islands.

## avoidNext (pose-mismatch cuts)

`avoidNext` may appear on a clip. It lists clip ids that the engine must not choose
as the **next** clip after this one, even when `poseEnd == next.poseStart`. The pack
fills it for every hard-join A -> B pair whose decoded last/first dog MAE is above
12: the pose labels match but the dog does not (for example `MK-H-09`'s end versus
the sitting clips, and the `MK-S-16*` / `MK-S-17*` retake splices). When scheduling,
exclude every id in `avoidNext`; if the whole next pose is listed, end the episode
or enter the clip at screen-on instead. The junction gate below is measured after
these exclusions. The app must never make an avoided cut.

## Playback

* Loops are shown as 3 consecutive plays.
  * `patch` clips: the first/last 16 frames carry only the whole-frame exposure
    match, so the patch rectangle matches the clip's own body level; no cross-fade.
  * non-hard `fullframe` loops: both ends blend to the clip's own first frame
    (self-canon), again with the exposure match.
* `hardJoin` clips are hard cuts and are not expected to loop cleanly.
* Transitions are instant; the plate is static for the whole pack.

## Night

Night clips use `bg_night.png` (calibrated separately). The patch correction is
computed against that night plate; do not reuse the day plate for night clips.
Manifest aliases keep the plate of the clip they point to.

## Build / QA gates

Measured over all frames against the exact aligned raw:

* patch edge: signed step 32–36 px inside the opaque edge, target <= 0.8;
* loop: mean static-room level last vs first frame, target <= 0.6;
* loop wrap: last vs first static-room level <= 0.2 (loops only);
* exposure step: max frame-to-frame static-room luma step in the first/last 16
  frames <= 2 x body median step + 0.15. Measured on a 5-frame average to reject
  one-frame codec brightness spikes; the raw max is recorded too;
* flicker: p95 temporal std of static-zone means, candidate vs the once-encoded
  raw, target <= raw + 0.15;
* near-dog: in-patch ring-vs-far contrast change vs the once-encoded raw, target
  0.5 (second-encode floor), hard cap 1.2;
* ramp: fade (endpoint dog area < 90 % of body), dark-fur fraction and ghost are
  gated where the ends blend to a different canon; ghost/double exposure is gated
  on patch and self-canon clips. Raw-end hard joins are gated only on exposure.

Junction gate (decoded last frame of A vs first frame of B, all frames):

* static-room level (`room_diff`): p95 <= 1.0 and max <= 2.0 per phase, after
  excluding `avoidNext` pairs;
* dog area: hardJoin `dog_mae` <= 12 for every allowed junction.

Full-frame room level is matched to the phase plate's static room with one global
per-channel offset (gain 1.0); patch clips are already plate-aligned inside their
rectangle. The achieved values are in
`out\exp\e4b_raw_v2\junction_audit_summary.json` (per phase, PASS: room p95 0.540,
max 1.006, hardJoin dog max 11.811 over the allowed junctions).

Local-blotch gate (all frames, all clips): after removing the global per-channel
shift, every 32x32 block stays within 3 levels of the once-encoded raw trial and
of `join_before`, and the dog / near-dog (dilate 48) mean shift equals the room
shift within 2 levels. The raw trial is the aligned raw through the same encoder
with the same canon bookends and no colour field; literal raw pixels are not on
the encoder's 24 fps frame timeline.

Result of this rebuild: 221 unique clip files -> 135 patch,
86 fullframe, 0 excluded. Manifest: 287 entries, of which **280 enabled**,
**7 disabled** (`MK-R-06__day` and the six retake clips whose end cannot match a
normal empty/standing first frame) and 4 trimmed entries (the four `MK-H-09`
phases). Files: 221 clip files, 128.2 MB of clips, 132.0 MB total.

| phase | patch | fullframe | excluded | disabled | trimmed |
|---|---|---|---|---|---|
| day | 63 | 17 | 0 | 7 | 1 |
| evening | 60 | 5 | 0 | 0 | 1 |
| morning | 0 | 64 | 0 | 0 | 1 |
| night | 14 | 0 | 0 | 0 | 0 |
| bedtime | 59 | 5 | 0 | 0 | 1 |

---

# v2.1 delta (loops-20)

`mikki_room_v2_1` = `mikki_room_v2` unchanged + the accepted loops-20 takes.
The app contract above is unchanged; only fields already listed are used.

* Added takes (36): cushion loops MK-S-45/45_fal/46/47/48/49/50_fal/50b/50b_fal/
  51_v2/52/53/62/62_3d/63/63_3f, night cushion MK-S-53__night/59/59_fal,
  window MK-S-54, rug MK-S-60_v2/60_v2_fal/61_v2/61_v3draft (61 = morning),
  door lying MK-S-64_c1/64_c3, belly-up transitions MK-S-65_t1/t2 (day),
  MK-S-66_t1/t2 (night), belly-up loops MK-S-57_t1/t2/57b_t1 (day),
  MK-S-58_t1/t2/58b_t1 (night).
* Not added (Pavel's брак / superseded): MK-S-51, MK-S-60, MK-S-64 (old takes),
  MK-S-57, MK-S-58, MK-S-61 (old takes), MK-S-57_3f, MK-S-58_3d, MK-S-61_3d
  (с оговоркой / not in the accepted list).
* Way back: four reversed transitions MK-S-65_t1r/t2r, MK-S-66_t1r/t2r
  (belly-up -> lying), built from the same raw in one step. They are marked
  `caveat` and are a test on the review page; the graph currently needs them.
* Two belly-up poses per phase: `day_belly_up` / `night_belly_up` (loops 57/58,
  end of 65_t2/66_t2) and `day_belly_up_b` / `night_belly_up_b` (loops 57b/58b,
  end of 65_t1/66_t1).
* Build: one step from the loops-20 raw (no intermediate clip), one global
  per-channel level offset (gain 1.0, no spatial field) plus the existing
  16-frame per-frame exposure match. All new clips are full-frame: a
  constant-offset patch cannot meet the 0.8 edge gate because the new room
  render differs from the plate at textured edges (measured 1.4 and 5.2 on
  54 and 45), and v2.1 forbids spatial fields. Day takes also publish morning
  and evening copies (morning is full-frame per the v2 morning rule); night
  takes are night only; 61 is morning only (manifest_draft phase).
* hiddenOnly: new poses with no visible transition in or out -
  day_chin_on_paws (50_fal/50b/50b_fal), day_guard_toy (62/62_3d),
  day_chew_toy (63/63_3f), day_frog_sploot (60_v2/60_v2_fal), day_sun_spot
  (61_v2/61_v3draft), day_door_lying (64_c1/64_c3). MK-S-54 links to the
  existing day_window_sill place pose and is a `place` clip.
* Graph: every enabled clip has a continuation and a path back to the main idle;
  graph gate PASS. The belly-up chain is reachable through 65/66 and returns
  through the reversed test transitions.
* Junction note: the forward transition end and the belly-up loop first frame
  differ in dog size (the loops use the size-corrected 4e/4f anchors), so the
  30 graph-critical hardJoin pairs (65/66 -> 57/58 and 57/58 -> 65r/66r across
  phases) have dog MAE 20-30, above the 12 limit. They are removed from
  `avoidNext` only because the graph needs the path; this is the main open item
  for Pavel's verdict on the reversed transitions.
* Result: 317 clip files (221 old + 96 new), 183.8 MiB of clips, 187.7 MiB total.
  Manifest: 411 entries, **397 enabled**, **14 disabled** (unchanged v2).
  194 patch / 203 fullframe entries (133 patch / 171 fullframe unique files), 0 excluded.

---

# v2.2 delta (accepted locomotion A1 takes)

`mikki_room_v2_2` = `mikki_room_v2_1b` unchanged + the 5 accepted locomotion A1
takes. The app contract above is unchanged; only fields already listed are used.

* Added takes (5): `MK-E-04_t2` (zoomies), `MK-E-05_t1` / `MK-E-05_t2`
  (rug_sniff), `MK-E-06_t1` / `MK-E-06_t2` (door_dash). Not added:
  `MK-E-04_t1` (Pavel: брак, runs off the right edge). `MK-E-06_t1` ends by
  hopping onto the cushion backwards; Pavel accepted it and it is kept on
  purpose.
* Phases: each take is published for **day, morning and evening** (15 entries,
  the same day-copy rule as the other active day episodes). There is
  deliberately no night/bedtime copy: running at bedtime contradicts the calm
  night logic.
* Both ends blend to the pack **sitting bookend canon**
  (`out/base-pack/b1/bookend/canon/day_sitting.png`, phase-graded for
  morning/evening) over 4 frames, exactly like the belly-up canon seams in
  v2.1b. `hardJoin` is false and the joins go to the sitting idles.
* Registration: the A1 raw was generated from that same canon, so the per-take
  isotropic fit on the static room measured identity for all five takes (max
  displacement 0.02-0.25 px, room MAE 1.21-1.57 before and after). No warp and
  therefore no 5c edge fill was applied.
* One global per-channel level offset (gain 1.0, no spatial field) plus the
  16-frame per-frame exposure match, same as v2.1b. Patch mode only where the
  stage-5 patch gate passed: `MK-E-05_t2__day` (R2, 720 x 520). All other 14
  files are full frame (stage-5/6 patch edge and ramp gates failed, as in
  v2.1b).
* Metadata: kind `episode`, energy `active` (the top manifest value; there is no
  "high"), cooldown 10 min like the other energetic floor episodes
  (`bowls_eat`, `toy_play`), weight 1, no `place`, no `hiddenOnly`. Families
  zoomies / rug_sniff / door_dash are **Mikki+**; they are not in the free set.
* Clip QA: 11 of 15 files pass every clip gate; 4 carry a warning but are kept
  (same policy as v2.1b's 9 warned clips): day `MK-E-04_t2` wrap 0.20 /
  rampstep 0.21, day `MK-E-05_t1` rampstep 0.27, morning `MK-E-05_t1` ghost 6.1,
  day `MK-E-06_t1` wrap 0.48. All are within 0.5 level or 0.1 over the ghost
  cap. The day `MK-E-06` copies also sit ~1 red level above the sitting idle at
  both ends (under the junction max 2.0).
* Results: 332 clip files (+15), 211.5 MiB of clips (+25.5), 215.4 MiB total
  (+25.5). Manifest: 426 entries, **412 enabled**, 14 disabled; 195 patch /
  217 fullframe entries. Gates: verdict PASS (139 new records, 0 bad), graph
  PASS (0 dead ends / unreachable / islands in all 5 phases), validate PASS
  (332 files, 0 bad), junction PASS (4427 allowed pairs, room p95 0.727 /
  max 1.471, hardJoin dog max 5.664, 0 over). Junction rows against the sitting
  idle MK-S-03: room 0.137-1.13, dog 2.07-3.27 over the full swept mask. In the
  phone-check chains (sitting dog box) the two joins measure dog MAE 0.89-1.63
  and room 0.0-1.02.




---

# v2.2.1 delta (17 Dec 2026)

Pack v2.2.1 = pack v2.2 with the rejected empty-room clips removed:
MK-R-05__day, MK-R-06__day, MK-R-09__day, MK-R-10__day (verdict брак /
не берём, library 13 Dec 2026: real dachshund, not Mikki; R-06/09/10
also a wider room framing with the ceiling visible, R-06 head ~3x).
Their manifest entries, clip files and QA records are gone (QA marks
the four stems `excluded`). `avoidNext` references to MK-R-06__day were
dropped. Everything else, the app contract and the playback rules are
unchanged. `verdicts.json` next to the manifest lists the verdict,
reviewer and date of every take used by the pack so the import can
re-check it.


---

# v2.2.2 delta (17 Dec 2026, Stage 6c)

* MK-H-16 replaced by the b3-fix retake-v2 raw: original b3 = брак, retake-v2 = годен (Pavel, 17 Dec 2026). Built with the v2.2 raw-based pipeline: per-take registration (identity, 0.097 px), standing-canon bookend, morning/day/evening phases, global level offset + 16-frame exposure match; patch gate failed (edge 1.55) so it is fullframe. Family wiggle and Free/Mikki+ placement unchanged.
* Edge artifacts: every measured-transform clip has a ~1.02 zoom whose warped canvas leaves a no-source band (top ~14, bottom ~13, left 7-8, right 8-9 rows/cols). Legacy plate fill (hard / 8 px feathered 5c) covered that band with the phase plate even when the dog was there, cutting the dog and showing a room strip. The fill now keeps the clamped source pixels where the dog is and uses the plate only for static room. 22 affected clips were rebuilt from raw; audit in out/exp/e4b_raw_v2/edge_audit_v222/.
* Verdict gate reads prompts/library/mikki only; prompts/library/_legacy_approved.json is archived history (empty).
* Junction day p95 1.001 vs limit 1.0 is an explicit exception (20 blended E-04/05/06 <-> S-45/S-47 pairs, accepted by Pavel 17 Dec, documented in junction_audit.py); the global limit stays 1.0.


---

# v2.2.3 delta (18 Dec 2026, Stage 6d)

* Edge fill fix: v2.2.2 kept the clamped source in the no-source band wherever the swept dog union or a per-pixel residual vs the phase plate fired; room pixels differing from the plate because of shadows/light changes became hard-edged blocks and smears that changed every frame (MK-V-13 bottom 16-89, MK-E-01, MK-H-02, MK-V-10/12). The fill zone now uses the clamped source only for the dog via a per-frame raw dog mask (temporal background deviation plus a very high stationary-dog residual >150), dilated 4 px, temporally max-ed over +/-1 frame and Gaussian-feathered 3 px; every other pixel in the band and its 5c-style 8 px feather is the phase plate with the clip's existing global per-frame correction only. The seam feather never paints over the dog. 22 affected clips were rebuilt from raw into v2.2.3; audit in out/exp/e4b_raw_v2/edge_audit_v223/.
