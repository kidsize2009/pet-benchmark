# Clean room

**Use `clean_take.py` (any animal, any take) and `mask_tracks.py`.** How, and the passport block `clean`: skill `pawscreen-pack`, `reference/room-clean.md`. Then `scripts/qa/clip_gate.py`.

Everything else in this folder was written by hand on 1-2 Jan 2027 for single clips of Mikki. It stays as an example for a clip that the common tool cannot do; do not copy a script of this kind for a new clip without trying `clean_take.py` first and writing down why it failed.

---

# Clean room for finished clips (1 Jan 2027, app 0.1.38)

Seedance redraws the room behind the dog: a post on the skirting board, a cut plaid, other door planks.
At the end of the clip the real room comes back and the picture jumps. Here the dog and his shadow stay
from the clip, and everything else is replaced with the room plate.

1. `prep.py` aligns the raw frames to the plate, `sam.py` / `runsam.sh` track the dog (SAM 2.1, CPU, about 5-7 s per frame).
2. `c67b.py` (curl-up), `c69.py` (lies down at the door), `c68.py` (walks into the sun), `loops.py` (S-59, S-64 and their anchors).
   The first ~20 frames dissolve from the old room, so the join with the previous clip stays.
3. `mkclean.py` writes `out/retakes-0138/clean/*.mp4`; `scripts/pack_v2/data/jobs_0138.json` builds the pack from them.
4. `cushion_fix.py` + `cfall.py`: in the poses day_rest, night_rest and day_window the cushion was glued from two renders
   (row 1155 / 1163 / 1156), the stripes were shifted there. 29 pack files are repaired directly.
5. Checks: `flick.py` (flicker at the edge), `joins.py` (joins between clips), `review.py` (before / after video).

The scripts are kept as they were run in the cloud: paths at the top of each file must be changed before a new run.
