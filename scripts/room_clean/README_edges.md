# Torn edges, plaid and armrest (1 Jan 2027, second part)

1. `eprep.py` cuts the dog's area out of the pack clips, `runsam_edges.sh` / `sam.py` track him (SAM 2.1, CPU).
2. `edge2.py` (uses `emask.py`): new outline, clean room behind, soft shadow. Clips S-50, S-50b, S-60, S-63 and their twins.
3. `plaid.py`: the real plaid, armchair and wall come back behind him. H-05, H-06, S-49 and all day_rest / day_window clips
   (S-25 ... S-30, G-09, G-10, G-11).
4. `efl.py` flicker at the edge, `jall.py` joins with every neighbour in every light, `review.py` before / after video.

57 pack files were repaired directly. Kept as run in the cloud: change the paths at the top of each file before a new run.
The step on the armrest in the night_rest clips (S-35, S-36 and the start of S-67) was left here as "nearly invisible in the dark"; Pavel saw it on the phone at once. Repaired in the third part, see `README_room.md`.
