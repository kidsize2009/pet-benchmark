# Final checks: every error found after the pack was "ready"

All of these reached Pavel's phone with Mikki in December, after the pack had passed its gates. **For a new animal the whole list is run twice: first on the five pilot clips (gate G3), then on the finished pack.** The first run is the important one: on Mikki these faults were found after 129 clips, and each was in all of them. The marked rows (N) are run after any new or repaired clip. Put the results into the report as a table: done / found / fixed. A row that was not run is written as "not run", never left out.

## In this repo
| # | N | Check | How | Who decides |
|---|---|---|---|---|
| 0 | N | The room is the plate in every frame of every clip and every light | `python scripts/qa/clip_gate.py --animal <id> --self-test`, then the same tool on the whole pack: 0 red, 0 without a mask | tool |
| 0a | N | Nothing is older than its clip: sheets, joins, verdict, sun track, window silhouette, album picture belong to this very file | `python scripts/qa/ledger.py --animal <id> status <pack>` -> 0 open | tool |
| 1 | N | One picture per pose: the size does not jump where clips join | `python scripts/qa/check_pose_pictures.py <pack or base + plus> --out <sheet.jpg>` -> 0 ends on another picture | tool |
| 2 | N | Outline of every settled pose at 3x (light line, steps, dark notch) | first and last frame of each anchor on the room plate | Claude, then Pavel |
| 2a | N | Room behind the animal is the plate in every frame, nothing invented, nothing snaps back in the last frames | `python scripts/qa/clip_review.py <pack> [<plus>] --out <folder>`; top row of every sheet (`clip-review.md`) | Claude, then Pavel |
| 2b | N | No torn cut-out edge anywhere around the animal, also in the middle of the clip; soft shadow; stripes of the cushion without a break | bottom row of the same sheets, at full size | Claude, then Pavel |
| 2c | N | Joins with every clip that may play before and after, in every light | `join_out` in `review.csv`; look at everything above 17 | Claude |
| 3 | N | Border of the picture: stripes where the raw frame cuts the animal | last 40 columns and rows of every clip that reaches the border, at 3x; also the lowest 12 rows of the floor (smeared boards in V-12, V-13, E-01) | Claude |
| 4 | N | Sun removed without scraps and dark patches | `python -m light_kit.check_sun ...` (`light-weather.md`) | Claude, then Pavel |
| 5 | N | It is our character in every frame (not a realistic animal) | animal crop strip of every take; `check_takes.py` does NOT see this | Claude, then Pavel |
| 6 |   | Transparent first-screen clips: clean first frames, no crumbs between ear and neck, no colour rim, no stripe of the cushion missing, no floor shadow by the paws | on white, on black and on the theme colours, at 3x | Claude, then Pavel |

An agent that cannot see pictures does rows 2-6 only up to the sheets and writes which files must be opened.

## In the app repo (`petanimation-android`)
| # | N | Check | How | Who decides |
|---|---|---|---|---|
| 7 | N | Album: the card picture is a moment of this clip, the caption says what really happens | `python scripts/qa/album_sheet.py --app C:\MyProjects\petanimation-android --out <folder>`; read every row | Claude, then Pavel |
| 8 | N | Every clip can be reached, seen and left (show plan, album counters, texts with numbers) | unit tests of the scheduler and `UserScenarioMatrixTest` | tests |
| 9 | N | Light in the app equals the lab | `LightMathReferenceTest` with a reference frame of a clip that crosses the sun patch | tests |
| 10 |   | Whole-app user test on emulators (install, plans, clock, reboot, update) | `tools/usertest/run.py`; read the log, not only the summary | Claude |
| 11 |   | Quick screen off and on, 20 times: no frozen picture | part of `run.py`; look for a clip that stays on one frame longer than its length | Claude |
| 12 |   | Small screens, largest font, both themes | screenshot tests | Claude |

## On phones (only the TEST phone rules in `qa.md`)
| # | N | Check | Who |
|---|---|---|---|
| 13 | N | The new clips asked for from the album: joins, size, edges; once with weather on and once off | Pavel |
| 14 |   | One weak phone with PowerVR and one with an old Adreno (Samsung A12, Xiaomi Mi A2 Lite): starts, sharpening does not slow it down, weather on | Pavel + agent |
| 15 |   | Update over the previous version keeps the wallpaper, purchase and progress | Pavel + agent |
| 16 |   | The minified build (`:app:bundleRepro`) starts on a phone, before every upload | Pavel + agent |
