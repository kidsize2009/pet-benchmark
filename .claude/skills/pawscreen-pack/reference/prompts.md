# Prompts

## Where things live
- Library: `prompts/library/<animal>/<ID>.json` (one file per entry: versions with `action`, `suffix_ids`, `full_prompt`, `why`; takes with file, provider, request id, cost, drift, Pavel's verdict).
- Numbered rules: `prompts/rules.md` (1-24 from Mikki). Tails: `prompts/suffixes.json` (ids with `@version`, never edited in place - add a new version).
- Tools: `scripts/prompts/new.mjs` (new entry), `lint.mjs` (must be 0 errors), `generate.mjs --ids A,B --dry-run` (prompt + cost, no spend), `generate.mjs --ids ... --cap <usd> --run <tag> --costs <csv>` (real run), `stats.mjs`.
- Registry of IDs and statuses: wiki page of the animal + the clip registry table.

## IDs
`<PREFIX>-<group>-<nn>`; the prefix comes from `animal.json` (Mikki `MK`; Daisy proposed `DS`, Pavel confirms at stage 4). Groups: S base (loops, poses, transitions, sleep), G general habits shared across the species, H breed/character habits, V looks at the viewer, R empty-room surprises, A approaches to places, E stories. Numbers never change; an unwanted entry gets status `не берём`. Variants of one entry: `a/b` anchors or `v2` prompt versions, takes per provider (`_fal`).

## Clip types
| Type | Length | Frames | Notes |
|---|---|---|---|
| loop (idle) | 5 s | first = last = anchor | the most-seen clip: every visit ends in a loop |
| transition | 5-6 s | pose A -> pose B | joins two anchors |
| episode | 8-12 s | first = last = anchor | prefer 8 s (held poses go slow-motion) |
| reaction (viewer) | 5-6 s | first = last = anchor | `fast@1` for quick lively beats |
| story | 12 s | one way | morning wake, evening to bed |
| exit / enter | 5 s | pose -> empty / empty -> pose | round trip for empty -> empty (rule 24) |
| sleep / night | 5 s | night anchors | night lock sentence |
| place | 5 s | anchor at the place | entered/left by a cut while the screen is off |

## Prompt = action + tail
Action: 1-3 sentences, verbs and order of movements, the body mechanics of anything large, the motion in the middle of the clip. Tail: from `suffixes.json` by type and place. Full prompt is stored per version (`full_prompt`).

Loop action template (worked for loops-20):
"<The animal> <pose as in the anchor>. <One small named action: e.g. slowly licks a front paw twice, then puts it down>. The action unfolds slowly in the middle of the clip, and in the last second <the animal> is back in exactly the starting pose."
+ `loop_viewer@1` / `loop_calm@1` / `loop_floor@1` / `loop_night@1` / `loop_window@1`.

Sleep loop: name the small motion and forbid the big one: "Slow, deep breathing: the ribcage rises and falls; one ear twitches once; the tip of the tail flicks once. The body stays curled the whole time and the head stays tucked; <the animal> does not stretch, uncurl or lift its head."

Episode: "<The animal> <action 1>, then <action 2>, then <returns> and stops in exactly the starting pose. Only <the animal> moves." + `shared@3` (or `paws_free@1` when paws leave the surface). Never `idle@1` in an episode.

Held pose: "holds it for about one second", "natural real-time pace, not slow motion".

## Tails for a new room
Mikki's tails name his room ("blue-and-white striped cushion, armchair, plaid blanket, rug, door"). For a new animal create tails with the new room's nouns by look ("the round mint-green cushion, wicker chair, knitted grey throw ..."), from `animal.json -> roomNouns`, same structure and same ids with an animal suffix or a per-animal suffix file (stage 0 decides the mechanism). Keep:
- `Static tripod shot.` + the objects by look + `remain completely frozen, rigid, and locked in position.` + `The window view stays exactly the same.`
- the support sentence (`All four paws stay on the cushion.` / floor / windowsill) matching the place;
- `Movements are slow, smooth and natural, no sudden snaps.` (or the `fast@1` wording);
- `The <animal> begins in the exact pose of the first frame and settles smoothly into the exact pose of the final frame.`
- Night: `The room stays dark with the same night lighting; nothing gets brighter.` first.

## Rules that apply to every animal
1. Seedance 2.0 only, 720p, 9:16, no audio, first + last frame.
2. Loops and episodes start and end on the same approved anchor; transitions A -> B; exits/enters one way.
3. Every prompt has a tail. 4. Idle wording only in loops.
5. Stillness stated positively with objects named by look. 6. Body mechanics for big moves.
8. No people, hands, legs, shoulder, objects from off-screen.
9. Blank tag, nothing worn beyond the character description.
10. Props appear visibly; plaid/blanket static unless it is the action.
11. Night takes brighter than the night plate are rejected.
18. Held poses short, real-time pace.
24. The animal is in at least one anchor frame of every generation; empty -> empty only as a cut from a round trip.
- Loop prompts always name the motion and forbid large pose changes (14 Dec).
- Breed/species features Seedance breaks get their own numbered rule after the pilot (like 19 and 22 for the dachshund).

## Cats (Daisy) - starting rules, confirm in the pilot
- From the cat habit table: no viewer's hand/legs/shoulder, nothing held out from off-screen, never "like a dog".
- Fur: "long fluffy dark-chocolate fur stays exactly as in the image" - long fur is where Seedance drifts (volume, colour).
- Tail: "the long fluffy tail stays fluffy and dark exactly as in the image".
- Eyes: "yellow-green eyes as in the image" (no glow).
- Collar: "thin gold chain with a plain round silver tag with no text".
- Cat motions that read well and are cheap: slow blink, kneading (paws on the cushion or plaid), grooming a paw, tail-tip flick, ear swivel, yawn, stretch, curling up, looking at something unseen. Cat supports: cushion, wide windowsill, shelf, floor.
- Night: a dark coat on a dark plate - check readability at stage 3 (night anchor) before writing night prompts.

## Seedream (anchors, room edits)
- `fal-ai/bytedance/seedream/v4/edit`, $0.03 per image; references: the room plate (image 1) + the blank-tag character reference (image 2) + `character.md` text.
- Short edit prompts ("add / remove / move"), one change per call. Take only the area you need from the result; the room outside the animal is always the exact plate.
- Generate on the real room plate when the position matters, so the model chooses a plausible spot; then check contact and overlaps yourself.
- 3-4 candidates per anchor; reject wrong pose, extra limbs, wrong colour, text on the tag, a different character.
