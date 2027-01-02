# Error map: why Mikki went round in circles, and what ends each circle

Written on 2 Jan 2027 from the whole history (28 Nov - 2 Jan): the prompt library, the wiki decisions, the lab reports, Pavel's phone recordings. Rounds are counted from those papers and are approximate. Read it once before a new animal and again whenever something "comes back".

## The numbers
- 198 takes, about $353. Accepted or accepted with a remark: 154. Rejected: 28 takes, $55. **Money was never the problem, rounds were.**
- Why the 28 takes were rejected: 9 a bad pose picture (pasted, wrong size, two tails), 8 no face of the animal in a keyframe (a realistic dachshund came instead), 6 damaged by our own processing, **only 5 because of the motion in the prompt**. 23 of 28 could have been known before paying.
- After everything was "accepted", 197 clip files were repaired again within two days (72 + 110 + 15), 14 album pictures were cut again and 9 window silhouettes made again. All of them had the same one fault: the room behind the animal was not our room.

## The circles
| # | Circle | Rounds | Real cause | What ends it now |
|---|---|---|---|---|
| 1 | Colour, the "blotch" around the dog (28 Nov - 13 Dec) | 8: bridges and background lock, bookends, three gradings, colourfix 1-4, E4b | every step repaired the output of the step before; numbers were taken from the middle of the clip; the raw take was not in the comparison | one step from the raw take; every number over every frame; raw always among the variants |
| 2 | Size (28 Nov - 31 Dec) | 10: stages 3, 3b, 3c, 3d, 3e, 3f, 4c, 4d, 4e, second pictures | every pose was drawn as a separate picture, so each had its own scale; silhouettes of different poses were compared | one mother frame, all other poses are born from it (`anchors.md` 2); size is measured on the head |
| 3 | Torn edges (14 Dec - 1 Jan) | 7 | animals cut out and pasted into the room; the generator copies a torn edge into every frame | nothing is pasted |
| 4 | The room behind him (1 - 2 Jan) | 3 rounds in 24 hours | the generator invents what the animal covered. We cleaned it LAST, after verdicts, pack, weather and album, one hand-made script per clip, looking at 3-12 moments | cleaning is the FIRST step after the raw take, one tool for all clips (`room-clean.md`), and a gate looks at every frame (`clip_gate.py`) |
| 5 | White scraps, lost tag, ragged chin in weather (26 Dec - 2 Jan) | 4 | the same dog was cut out five times by five methods | one silhouette per take; the sun track and the window silhouette are made from it (`mask_tracks.py`) |
| 6 | Repaired here, stale there: album pictures, silhouettes, test references, morning and evening copies, old files on the phone | 5 | nobody knew what had been made from which file | `ledger.py`: when a file changes, all its checks are open again |
| 7 | Rejected clips came back into the pack (R-06), a wrong face stayed for 15 days (V-14) | 2 | a verdict lived in a chat or the wiki | verdicts only in the library, the same day; the build reads them |
| 8 | "All clips are checked" and they were not (1 Jan, twice) | 2 | the check knew yesterday's fault; a high number (S-69: 29.2) was written down and the clip was not opened | red means stop, there is no list to interpret; the checker itself is tested on known faulty clips (`--self-test`) |

## Five rules that replace most of the others
A clip that keeps all five cannot have any of the faults Pavel found in December and January.
1. **The room is the plate.** In every frame, outside the animal and its shadow, the picture equals the plate. Machine: `clip_gate.py`.
2. **One animal.** One mother frame, one head size per place, its face in at least one keyframe, two ears, one tail. Before paying: `lint.mjs`, the anchor sheet. After: eyes.
3. **One pose, one picture, one join.** All clips of a pose begin and end on the same picture in every light. Machine: `check_pose_pictures.py`, `join_out`.
4. **One silhouette.** Made once per take, used by everything. If it is wrong, it is corrected there and everything is made again from it.
5. **Nothing is older than its clip.** Machine: `ledger.py status` says 0 open.

## When Pavel finds something: the procedure
Do not repair first. In this order, in one go:
1. **Find it in the file.** Which clip, which frame, is it in the file, at the join, or only in the app? (Is the phone playing the new file at all?)
2. **Name the rule** of the five that was broken. None fits = a new kind of fault, goes to the top of the report.
3. **Ask why the gate was green.** Save the faulty clip as a pair in `scripts/qa/known_faults/`, make the gate red on it, run `--self-test`.
4. **Run the corrected gate over ALL clips** before repairing one. The list of red clips is the real size of the job; tell Pavel this number.
5. **Repair all of them with the common tool.** A script for one clip is allowed only when the common tool was tried and the reason is written down.
6. Gate, sheets, joins, ledger. Then one film for Pavel.
**Two rounds are the limit.** If the same kind of fault comes back a third time, stop: the method is wrong, not its settings. Write half a page "what we do, why it cannot work, what else there is" and let Pavel choose. (Circle 1 ended that way, circles 2 and 3 should have ended a week earlier.)

## Words that must not be written in a report
"Nearly invisible", "only in the dark", "probably the emulator", "checked all" without the number of clips and frames, "the number is a bit high". Each of them stood in front of a fault that Pavel saw on the phone within a day.
