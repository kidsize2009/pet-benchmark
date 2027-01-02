# Frame check of every clip (1 Jan 2027)

Run it on every finished clip (new, repaired or rebuilt) **before** it goes into the pack and again before the app. It exists because the older checks (brightness, size, one picture per pose) passed clips in which Pavel then saw distortions around Mikki on his phone. The first full run of this check led, together with Pavel's finds, to the repair of 72 files, and was declared complete too early: it looked at three to five moments per clip and waved small steps through. Pavel found the next faults on the phone the same day, and a second run with twelve moments per clip led to 110 more files. Numbers only sort; the sheets are looked at at full size, one by one. An agent that cannot see pictures makes the sheets, writes "not looked at" and lists the files.

## 0. First the gate, then eyes (since 2 Jan 2027)
```
python scripts/qa/clip_gate.py --animal <id> --self-test
python scripts/qa/clip_gate.py --animal <id> --masks <folder with *_mask.npz> --out build/gate/<batch> <pack folder> [<second half>]
```
The gate answers rows 0, 1, 2 and 2a of the table below for every frame: does the room equal the plate outside the animal? Red goes back to `room-clean.md`; nobody writes "the number is a bit high". Green means the room is right and **nothing else**: a hole in the animal, a torn edge, a second tail are green, because there the plate shows through. The sheets are for those.

## 1. Make the sheets
```
cd C:\MyProjects\petmotion\tools\pet-benchmark
python scripts/qa/clip_review.py <pack folder> [<second half of the split>] --out build/review/<batch> [--ids MK-S-67_a,MK-S-68_a]
python scripts/qa/check_pose_pictures.py <pack folder> [<second half>] --out build/review/<batch>/poses.jpg
```
Two sheets per clip. `<id>.jpg`: on top the difference from the room plate x5 at five moments, below the whole outline at 3x in the first, middle and last frame. `<id>_things.jpg`: the armchair and the plaid at **twelve** moments, each with its difference from the plate; outside the animal it must be black in every one of them. `review.csv` lists the worst clips first.

## 2. Look, in this order
| # | Look for | Where | It was found in |
|---|---|---|---|
| 0 | **The furniture around him in twelve moments.** The plaid hangs the same way, the arm of the chair keeps its width and its strip of sun, the cushion keeps its pattern while he is away from it. A step that "is nearly invisible in the dark" is a fault, not a remark | `<id>_things.jpg` | the arm of the chair in S-35, S-36, S-67; the plaid in G-02, G-03, G-04, G-08, V-10, V-12, R-03 and all episodes E-04 ... E-06 |
| 1 | **The room is still the room.** Flat grey everywhere except the animal and his shadow. Posts, extra chair legs, a cut plaid, other door planks, a halo = the generator has redrawn the room | top row, all five moments | S-67, S-68, S-69; the plaid turned tartan behind him in H-06 and was draped another way in H-05 and S-49; a step in the sun patch on the armrest in every day_rest and day_window clip |
| 2 | **The room does not snap back at the end.** A redrawn room that returns to the plate in the last 4-5 frames is seen as a jump | `tail_jump`, top row right. **Every clip with `tail_jump` above 10 is opened at its last six frames**, the number is never only noted down | S-67, S-59; S-69 (29.2 stood in the table, nobody opened the clip, Pavel saw it on the phone) |
| 2a | **The place he leaves is quiet.** While he walks away and after it, the floor, the sun patches, the chair legs and the cushion do not change; his shadow falls only where the light can throw it. Look at the whole clip against the plate over time, not at single moments | `scripts/room_clean/quiet_room.py` (one tile per clip), then `diffrm.py` for every bright tile | S-68 (the sun patch behind the cushion came back late), S-69 (a dark mark at the chair leg), G-08 (a patch of light crawled over the floor) |
| 3 | **No torn cut-out edge.** Light dots, dashes or stair-steps along the back, tail, ears, collar, paws; a dotted line between muzzle and toy | bottom row, all three pictures | S-50, S-50b, S-60, S-63 |
| 4 | **The support is one object.** Stripes of the cushion run on without a break, also under the paws and at its lower half | bottom row | day_rest, day_window, night_rest |
| 5 | **The shadow is soft.** No ellipse with a hard border under him, no shadow that flickers | bottom row, then the clip itself | S-50b |
| 6 | **He is whole.** Two ears, one tail with its tip, four paws, the tag, the collar with its spikes in every frame; nothing fades in or out | bottom row; go through the clip frame by frame at the fast moments and through the last five frames | S-62 (two tails), S-60 (the tail melted away in the last 3 frames). First open the clips with `look=True` in `clean.csv`, at the frame `lost_at` |
| 7 | **The joins hold.** First and last frame are the picture of the pose; compare with what may play before and after | `join_out` (Mikki: 9-17 in the resting poses, up to 26 in standing and sitting; look at the spot of everything higher), `check_pose_pictures.py` = 0 | S-68 -> S-61 in the morning |
| 8 | **The size does not change** inside the clip and against the pose before it | `qa.md` point 4 | S-37, S-62 |
| 8a | **He is whole in front of the glass in every weather.** Ragged chin, dots at the collar, a cut nose, a pale wedge between ear and collar come from the silhouette track, not from the clip: the clip itself is clean | render rain at dusk, snow and fog (`light_kit.render --clip ... --weather rain --look dusk --clips <app clips>`), zoom 2x on the head, every 4th frame | S-41, S-54, H-03 (found by Pavel); repaired with `scripts/room_clean/glass_outline.py` |
| 9 | **The same in every light.** `__morning` and `__evening` files have their own plate; a clip made for one light is joined with its real neighbours in that light | sheets of those files too | S-68 |

A clip that the phone shows wrong although its sheet is clean is a fault of the app or of the join: compare a frame of the phone recording with the same frame of the file before repairing the file. First check that the phone has the new file at all: on 1 Jan 2027 it still played the old Mikki+ clips, because the check build had the same version number. The developer screen says "from this build" or "OLD Mikki+ clips" above the list.

## 3. Repair
**Always first the common tool:** `scripts/room_clean/clean_take.py` from the raw take (`room-clean.md`); correct the silhouette, the zones or the model size there. The hand-made scripts in the table are the tools of 1-2 Jan; use one only when the common tool was tried and the reason is in the report. Never generate again for a room fault. Work from the raw take where it exists, otherwise from the pack file once (CRF 20), never twice.
| Fault | Method | Tool |
|---|---|---|
| 1, 2 redrawn room | **clean room:** align the raw frames to the plate, track the animal (SAM 2.1), keep animal + shadow, everything else is the exact plate. The first ~20 frames dissolve from the old room so that the join with the clip before stays | `scripts/room_clean/` (`prep.py`, `sam.py`, `c67b.py`, `c68.py`, `c69.py`, `loops.py`) |
| 3 torn edge | **new outline:** the animal is taken out once more. His border is where a pixel is nearer to his own inner colour than to the plate; the contour is smoothed at 3x, light crumbs in the last 3 px take the colour from inside, behind him is the plate | `scripts/room_clean/emask.py`, `edge2.py` |
| 0, 1 plaid, armchair, wall or the empty cushion | the plate comes back above the cushion wherever he is not. At ends that join untouched clips it fades in over 12 frames | `scripts/room_clean/room.py` (`README_room.md`; the older `plaid.py` does the same for the resting poses) |
| 2a a mark or a light on the floor | the floor from the plate in that corner; his shadow is kept only on the side away from the window | `c68.py`, `c69.py` (`zones`), `floor_patch.py` |
| 4 cushion glued from two renders | the lower part is shifted sideways per frame until the stripes meet | `scripts/room_clean/cushion_fix.py`, `cfall.py` |
| 5 hard shadow | the shadow is kept only as a blurred darkening of the plate | `shade()` in `edge2.py` |
| 7 join in one light | blend to the real plate of that light outside the next clip's rectangle | `c68.py` |

After a repair: the sheet again, a before / after video at 2-3x (`review.py`), the joins with every neighbour, flicker along the edge (`flick.py`, not higher than before), same number of frames, same size and colour tags as the old file. The tracker loses the tip of the tail, the tag and the far eye: look for them first.

Learned while repairing (each of these was wrong in the first version):
- **One pose, one outline.** All clips of a pose use the same mask in their first and last frames (`ends()` in `edge2.py`), otherwise the edge jumps at every join.
- **A fast tail is not noise.** Smoothing the mask over three frames bites a wagging tail to pieces; only small specks may be voted out.
- **Start from few points in the tracker,** one or two per big part. Many points give a mask full of holes. 1024 px for small animals on a rug of his colour, 640 px is enough on the cushion.
- **The repaired clip must not lose white things:** spikes, eyes, teeth, the tag. Compare dog-coloured pixels before and after (`lost dog px`).
- **The album picture comes from the clip.** After a repair cut it again from the same frame.

## 4. On the phone
The check build needs a growing version number (`build/CHECK_....bat` does it), otherwise the phone keeps the Mikki+ clips it has already unpacked.

Settings -> Developer -> "Show a clip now" plays one clip at once (add its id to `DebugClips`). Pavel watches the repaired clips there, joins included, once with weather on and once off. His word is the verdict.

## 5. Where the faults come from
- Torn edges: the pose picture was made by pasting a cut-out animal into the room. The generator copies the torn edge into every frame. New poses are **born from a clip** (`anchors.md`, section 2); nothing is pasted.
- Redrawn room: the model has no source for what the animal covered. Expect it in every clip where he moves away from his place; plan the clean room step for such clips from the start.
