# Light and weather of a new room (stage 7b)

What the phone draws by itself: evening, dusk, lamp, night weather, clouds, rain, snow, fog, thunder outside the window. The app takes the **day clips**, removes the direct sun and recolours them. Everything here is made per room, so a new animal with its own room needs all of it. Background and Pavel's verdicts: wiki «24 Свет и погода». Exact math: `SHADER.md` inside the kit.

**State of the tools (29 Dec 2026):** `scripts/light_kit/` works, but it is written for Mikki. Paths, the glass box, the rug box and the clip lists are constants (`common.py`: `PACK`, `KIT_DIR`, `GLASS_BOX`; `render.py`: `OFF_RUG_X`, `OFF_RUG_Y`, `FUR_RING`; `sun_tracks.py`: `BOX`; `glass_matte.py`: clip list). First task of this stage for a new animal: move them into `animals/<id>/animal.json` and prove that Mikki's kit is still built byte for byte.

**One silhouette (2 Jan 2027).** The silhouette comes from `<take>_mask.npz` of the clean room step. `python scripts/room_clean/mask_tracks.py --animal <id> --masks <folder> ...` writes the sun track and the window silhouette from it, so steps 2 and 4 below are no longer cut out separately for new clips. Against Mikki's shipped tracks it disagrees in 0-0.9 % of the "surely" pixels; the window outline covers the same dog with an overlap of .94. If a silhouette is wrong in the weather, correct the mask and make clip, sun track and window silhouette again.

## Order
1. **Glass mask** of the window, drawn as vectors along the frame (`glass_mask_v2.py`), and a clean frame without a hem of the old sky (`window_edge.py`).
2. **Soft silhouettes at the window** (`glass_matte.py`) for EVERY day clip where the animal overlaps the glass. `scan_occlusion.py` finds them. Cats sit on the windowsill: expect far more of them than Mikki's 10.
3. **Room without direct sun** (`room_nosun_math.py`, `room_light.py`). The yarn method only fits a rug with two yarns. An image model left the sun patch in the room twice, even when asked to remove it.
4. **Sun tracks** (`python -m light_kit.sun_tracks --model u2net.onnx`): where the animal is inside the large sun patch, for every day clip.
5. **Weather views** (`weather_rooms.mjs`, `weather_loop_gen.mjs`, `weather_views.py`): Pavel's method - our whole room -> nano banana changes the weather -> Seedance makes the loop -> only the glass is cut out. Painting a crop of the window was rejected (blurred). Paid: $2.68 for Mikki.
6. **Build** (`build_kit.py`), then all the checks below.

## Checks (all of them, also after ONE new or repaired day clip)
| Check | Command | What to look for |
|---|---|---|
| Edges of the animal in every weather | `cd scripts` then `python -m light_kit.check_sun --out ../build/light_kit/check_sun.jpg` | white scraps at the outline and between ears, neck and paws; the tag, eyes or chest turning brown or transparent; loops of a toy |
| Looks | `python -m light_kit.make_review` | day, morning, evening, dusk, lamp, night; a different clip each time |
| Window | render a clip at the window in rain, snow and at night | no yellow-green hem, no bright rim on the ears |
| Same picture in the app | Android test `LightMathReferenceTest` | difference 0; the real shader within 1 level |

**Look at the worst frames of every clip, never at one frame of a few clips.** The tables sort the clips; they do not accept them.

## Rules that must not be learnt again
See `lessons.md`, section "Light and weather".
