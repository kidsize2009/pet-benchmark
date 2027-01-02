# The clean room step (first step after a raw take)

The video model has no source for what the animal covered. Whenever it moves it invents the room behind: another plaid, a post on the skirting board, other door planks, a patch of sun that crawls. It happened in about half of Mikki's 129 clips and in **every** clip where he leaves his place. So it is not a repair, it is a normal step, done before anybody looks at the room.

```
python scripts/room_clean/clean_take.py --animal <id> --jobs <jobs.json> --out build/clean/<batch>
python scripts/qa/clip_gate.py --animal <id> --self-test
python scripts/qa/clip_gate.py --animal <id> --masks build/clean/<batch> --out build/gate/<batch> <pack folder>
```
Order: clean -> build the pack from `build/clean/<batch>/jobs_clean.json` -> gate on the built pack.
```
python scripts/pack_v2/simple_profile.py --animal <id> --jobs build/clean/<batch>/jobs_clean.json --out build/pack_<batch>
```
Per take: `<take>.mp4` and `<take>__morning.mp4`, `<take>__evening.mp4` (full frames on the plate of their own light), `<take>_mask.npz` (the one silhouette), `<take>_first.png` and `<take>_last.png` (the two ends on the exact plate), `<take>_clean.jpg` (open it), one line in `clean.csv`, and `jobs_clean.json`: the jobs with these files in `"clean"`. Put the same `"clean": {"day": ..., "morning": ...}` into the take of the library; `build_pack.py --update-from` refuses a take without it.

First time on a computer: `pip install ultralytics` (brings torch), the model `sam2.1_t.pt` is downloaded by itself; keep it in `build/models/`. About 1.5 s per frame and pass on two CPU cores: a 5 s clip takes 8-10 minutes, so a batch of 16 runs over night (`DEVICE=cuda` if there is a graphics card). Money: none.

**The picture of a new pose is `<take>_last.png` of its cleaned birth clip,** not a frame of the raw take and not `anchor_from_birth.py` on the raw take. Then the room and the shadow are the same in the birth, in every loop of the pose and at every join. (Tested on S-69: with the old anchor the last frame jumped by 2123 pixels, because the boards behind him were still the model's; with `<take>_last.png` the gate shows 0 in all lights.)

## How it works
1. The raw frames are aligned to the plate (the calibrated zoom of the pack builder).
2. SAM 2.1 follows the animal from the first anchor forwards and from the last anchor backwards. The anchor is the plate plus the animal, so the first outline is exact and nobody sets points by hand. `"first"` and `"last"` in the job are the approved anchor files. Where the two tracks disagree (`agree_min` < 0.93) the frame needs eyes.
   At night a raised tail is dark on dark and the tracker drops it. So every thin part of an anchor (tail, stretched paw) gets its own pass with its own points; found on S-67, where the tail was missing in the first 50 frames and the gate was green.
3. The plate is laid behind. His shadow makes the plate darker, it never brings its own floor; the cushion stays from the clip while it carries him and moves back to the plate's stripes after he has left.

## The passport block `clean` (fill it at stage 2, with the room)
```json
"clean": {
  "support": [217, 1116, 161, 72],
  "reach": 260,
  "shadow": [
    {"name": "rug and floor", "polygon": [[345,1012],[720,1002],[720,1280],[58,1280],[58,1185],[345,1185]], "sigma": 2},
    {"name": "door, wall, boards", "polygon": [[424,560],[720,560],[720,1008],[424,1018]], "sigma": 6}
  ],
  "places": {"window": {"shadow": []}}
}
```
- `support`: centre and half axes of the thing that bends under the animal. Measure the cushion itself, not the floor behind it: in S-68 an ellipse that was too large kept the model's floor and the patch of sun came back late.
- `shadow`: only where the light of this room can throw a shadow. With the window on the left nothing left of the animal can be darker; in S-69 a zone that reached under the armchair kept a dark mark there. `sigma` is the softness: 2 on a sunlit rug, 6 on a wall.
- `places`: other zones for a place where he sits in the armchair or at the window.

## What needs eyes afterwards
Tail tip, tag, whiskers and the far ear are what a tracker loses first; a toy in the mouth belongs to the silhouette; at night the picture is lifted before tracking (done by the tool) and the bigger model is worth its time: `--model sam2.1_b.pt --size 1024` (4 times slower). `lost` in `clean.csv` is the largest part that is neither plate nor shadow nor silhouette. A wrong silhouette is corrected in the array `A` of `<take>_mask.npz` (0-255, one layer per frame), then `clean_take.py ... --keep-mask` makes clip, lights and pictures again from it; never repair the finished clip.

## What it cannot repair (take again, or reject)
Wrong animal, extra limbs, a body that changes its size, a jump inside the motion, an animal cut by the border of the picture.

## Known state of the tool
Tested on six hard takes of Mikki; table and open points in `tooling-state.md`. The older hand-made scripts of 1-2 Jan (`c67b.py` ... `room.py`, `README*.md` in the same folder) stay as examples for a clip that the common tool cannot do.
