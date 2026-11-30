# Prompt rules

1. **Seedance 2.0 only** (2026-11-28, loop-test). No Kling, no Fast, no Seedance 2.5. The library stores Seedance takes; Kling rows stay in the old run ledgers.
2. **Start and end poses** (2026-11-28, loop-test/seam-test). `idle` and `episode` start and end on the same anchor base. `transition` goes A -> B. `exit` and `enter` are one-way.
3. **Use a shared tail on every prompt** (2026-11-29, E3/E3d). New entries use `shared@3`. `shared@2` is kept for the earlier runs and `shared@1` for history. Never write a bare action prompt.
4. **`idle@1` is idle-only** (2026-11-28, E3). The "subtle, keeps looking at the viewer" text conflicts with episode actions, so episodes never use it.
5. **State stillness positively and name the object by its look** (2026-11-29, E3d). Say `Static tripod shot.` and name `The blue-and-white striped cushion, armchair, plaid blanket, and room remain completely frozen, rigid, and locked in position.` A negative "do not rotate" alone did not stop the cushion in E3/E3b/E3c.
6. **Describe body mechanics** (2026-11-29, E3d). Say how the dog moves, e.g. `The dog slowly steps in place with all four paws to turn around in one complete 360-degree circle on the striped cushion`. A full turn is allowed when the mechanics are explicit and the cushion stays locked.
7. **Show a failing prompt to Pavel before "не берём"** (2026-11-29, E3d). If a clip fails because of Seedance rather than the prompt, Pavel sees the prompt and the take before the entry is rejected. E3/E3b/E3c are history with the note `cushion rotated`; E3d is `тест`.
8. **No people or body parts** (2026-11-28, loop-test pack). No humans, hands, legs, shoulder, or objects entering from off-screen. Dog paws and hind legs are allowed when they are part of the action.
9. **Blank tag, no clothing** (2026-11-28, loop-test). The collar tag stays blank and the dog wears nothing.
10. **Props appear visibly from behind the cushion** (2026-11-28, loop-test part B). No object at the first or last frame; the plaid stays static.
11. **Reject bright night takes** (2026-11-28, loop-test night A1). A night render that is much brighter than the night plate is rejected even if the loop closes.
12. **Processing is `bookend.mjs` only** (2026-11-29, episode-test). Four-frame canon bookends. No RIFE bridges, registration, colour work, background lock, trim or second encode.
13. **Pavel's verdict is the acceptance gate** (2026-11-28, REVIEW.md). A clip is accepted only with a current `годен` or `с оговоркой`. `брак`, `не смотрел`, `тест` and a missing verdict are not accepted.
14. **Cushion-motion hint threshold is 10** (2026-11-29, E3d). Static clips sit near 2; E3d reads 6.9 from paws stepping over the band; a rotating cushion reads about 40. The review tool flags above 10.
15. **Off-cushion places use `place@1`** (2026-11-30, room v2 base pack). When the dog is not on the cushion (for example the armchair), `shared@3`'s "All four paws stay on the cushion" is wrong. Use `place@1`: same stillness lock, but the dog stays in its own spot and does not walk anywhere.
16. **Exit and enter tails name the empty room as the other frame** (2026-11-30, room v2 base pack). `exit` uses `exit@1` (first frame pose, empty final frame); `enter` uses `enter@1` (empty first frame, final frame pose). Never use `shared@3` on a one-way walk.
17. **Paws leaving the cushion surface use `paws_free@1`** (2026-11-30, room v2 base pack). Rolling over, begging or any action that lifts the paws off the cushion cannot keep "All four paws stay on the cushion"; `paws_free@1` keeps the dog on the cushion without pinning the paws.
18. **Keep held poses short and ask for real-time pace** (2026-11-30, Pavel batch-3 verdict MK-H-09 "получилась замедленная съёмка"). A long hold comes out as slow motion. Say `holds it for about one second`, say `natural real-time pace, not slow motion`, and prefer an 8 s episode.
19. **A fast tail wag makes Seedance draw a fluffy tail** (2026-11-30, Pavel batch-3 verdict MK-H-16 "хвост распушился"). Do not say "so fast". Describe the tail as `thin, smooth, short-haired` and add `The tail stays thin and smooth exactly as in the image and never looks fluffy.`
