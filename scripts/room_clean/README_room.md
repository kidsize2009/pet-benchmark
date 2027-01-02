# The room behind him, every clip (1 Jan 2027, third part)

Pavel found on the phone that the arm of the chair grows back at night (S-67) and that the plaid hangs another way while he moves.
The cause is the same in every clip where he leaves his place: the generator has no source for what he covered and invents it.

1. `rprep.py` cuts his area out of the pack clips and writes `build/room/info.json` (box, light, poses, files).
2. `rpts.py <ids>` starts the tracker (`sam.py`, SAM 2.1 tiny, 640 px, CPU, about 1.3 s per frame) with a few points per pose; dark
   clips are brightened for the tracker only (gamma 0.45).
3. `room.py <ids>` puts the plate back everywhere outside him above the cushion; the cushion stays from the clip because it bends
   under him, except in the episodes while he is away from it (`AWAY`, frames). `room.py view <id> 0,40,80 1.5` shows before, after
   and the mask without writing anything.
4. `rchk.py <id>` writes a before / after sheet of 16 moments and counts dark pixels taken from him and old room left over.
5. `jroom.py day,morning,evening,night` compares the joins with every neighbour, new against old.

What decides over a pixel: the tracker; dark fur that touches him; by day also everything that differs both from the plate and from
his own room (the median of the clip where he is not): that is what saves a fast tail and a blurred ear. Beside the armchair the
clip's room is the plate, there even a faint blur counts.

Learned here:
- Filling a part that the tracker drops for a frame (OR of the neighbours) draws patches of the old room when he shakes: night only.
- Right beside him, where the room was never seen without him, his own room is unknown. Only the tracker decides there, otherwise
  the old armchair stays as a crumb on his head.
- At night the outline of the head is opened with a 15 px disc, otherwise light crumbs of the old armrest stick to it.
- At the ends of standing, sitting and lying by day the room is the plate already: the repair fades in and out over 12 frames, so the
  joins stay as they were. Poses whose clips are all repaired (on his back, toy in the mouth) share one outline (`CANON`).
- Saved with CRF 20: the pack stays the size it was; CRF 18 made it a quarter bigger without a visible gain.
- The tail in front of the cushion belongs to the mask even if the cushion itself is not replaced, or its tip is cut off.

Kept as run in the cloud: change the paths at the top of each file before a new run.

Result on 1 Jan 2027: 48 clips, 110 files (94 -> 101 MB), eight album pictures cut again from the same frames.

## In front of the window (2 Jan 2027)
`glass_outline.py` (with `wsill.py`) makes the silhouette tracks for the weather outside the window again: smooth outline, no bites in the chin,
no dots at the collar. Nine clips, tracks 0.70 -> 0.48 MB. After a repair of a day clip near the window run it too, and copy the tracks into
both kits (app and `out/light_kit/mikki_v1`).

## The place he leaves (2 Jan 2027)
Pavel found two more changes on the phone, both outside the dog: S-68 (the sun patch behind the cushion, while he walks away) and S-69
(a dark mark at the chair leg that vanished in the last three frames). Both came from the clean-room scripts, not from the generator alone:
the shadow mask was allowed to reach under the armchair and behind the cushion.
- `c68.py`: the real morning room from the first frame, the cushion is a tight ellipse, and when he steps off its stripes **move** to where the
  room has them (optical flow, frames 55-74) instead of a cross-fade of two patterns.
- `c69.py`, `loops.py`: `zones()` - on the rug his sunlit shadow comes from the clip; on the boards between wall and rug only a darkening close to
  him; left of x 422 (armchair) nothing. S-64 loops were built again with the same zones, so the pose and its loops match.
- S-61 morning loops: above y 945 the plate.
- `floor_patch.py`: G-08, a patch of sun crawled over the floor left of the cushion.
- `quiet_room.py` + `diffrm.py`: the check that shows such changes for all clips at once. All 127 tiles looked at on 2 Jan 2027; what is still
  bright there is his own shadow, his reflection on the floor or the cushion under his paws.
