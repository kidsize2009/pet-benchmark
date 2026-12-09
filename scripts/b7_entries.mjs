#!/usr/bin/env node
// Batch 7 stage B library entries. Empty-room surprises plus fast reactions.
// No verdicts. R clips use enter/exit/empty tails, never idle.
import path from "node:path";
import {
  LIBRARY_DIR,
  composePrompt,
  loadSuffixes,
  resolveRepoPath,
  today,
  writeEntryFile,
  exists,
} from "./prompts/lib.mjs";

const CANON = "out/base-pack/b7/bookend/canon";
const TOY_READY = await exists(resolveRepoPath(`${CANON}/day_standing_toy.png`));

const ROOM =
  "The floor, rug, armchair, plaid blanket, wooden door, hanging leash, two bowls and blue-and-white striped cushion stay completely still and locked in place. Nothing new appears in the room: no people, no hands, no extra objects, and no changes to the furniture, door, leash, bowls or cushion.";

const DOG =
  "Keep the dog exactly the same dog as in the first image: a small long-bodied black-and-tan dachshund with a black spiked collar and a plain blank round silver tag. The tag stays completely blank, with no text, letters, numbers or logo. His long floppy ears stay soft and hang down, and his ears never stand upright. His tail stays thin and smooth and never looks fluffy. He wears no clothing, harness or other accessory.";

const ENTRIES = [
  {
    id: "MK-R-06",
    type: "episode",
    anchor: "day_empty",
    start: "day_empty",
    end: "day_empty",
    duration: 6,
    family: "empty_peek",
    place: "room",
    suffixes: ["empty@1"],
    action:
      `The action starts immediately, in the first second. Mikki's head peeks in from the right edge of the frame at floor level: first his nose and long floppy ears appear past the right edge, then his whole head, while his body stays outside the frame. He looks around the room from left to right, then notices the viewer, tilts his head slightly, and quickly ducks back out past the right edge. He never fully enters the room, and nothing else enters. ${DOG} ${ROOM}`,
    why: "Batch 7 empty-room surprise: floor-level peek from the right edge, looks around, notices the viewer, ducks back out; empty at both ends.",
  },
  {
    id: "MK-R-09",
    type: "episode",
    anchor: "day_empty",
    start: "day_empty",
    end: "day_empty",
    duration: 6,
    family: "empty_lap",
    place: "room",
    suffixes: ["empty@1"],
    action:
      `The action starts immediately, in the first second. Mikki runs in from the right edge of the frame at floor level, does one fast happy lap around the blue-and-white striped rug in the middle of the room with his thin smooth tail streaming behind him, and runs straight back out past the right edge. His whole body enters and then leaves through the right edge only. He does not jump on the armchair or the cushion. Nothing else enters the room. ${DOG} ${ROOM}`,
    why: "Batch 7 empty-room surprise: fast happy lap around the rug, exit right; empty at both ends.",
  },
  {
    id: "MK-R-05",
    type: "episode",
    anchor: "day_empty",
    start: "day_empty",
    end: "day_empty",
    duration: 6,
    family: "empty_ball",
    place: "room",
    suffixes: ["empty@1"],
    action:
      `The action starts immediately, in the first second. A small red ball rolls in from the right edge of the frame across the blue-and-white striped rug, clearly visible and moving on its own. Mikki dashes in from the right edge right after it, catches up, grabs the ball in his mouth and runs straight back out past the right edge with the ball in his mouth. The ball enters visibly from the right edge with the dog following it and leaves with him; it never appears from nowhere and nothing stays on the rug at the end. ${DOG} ${ROOM}`,
    why: "Batch 7 empty-room surprise: red ball rolls in from the right, dog chases, grabs it, exits right with it; empty at both ends.",
  },
  {
    id: "MK-R-10",
    type: "episode",
    anchor: "day_empty",
    start: "day_empty",
    end: "day_empty",
    duration: 8,
    family: "empty_slipper",
    place: "room",
    suffixes: ["empty@1"],
    action:
      `The action starts immediately, in the first second. Mikki trots in from the right edge with a soft beige house slipper clearly held in his mouth, the slipper visible in his mouth as he enters. He walks to the blue-and-white striped rug, drops the slipper on the rug, sniffs it once, picks it up again in his mouth and trots back out past the right edge with it. The slipper enters visibly with him in his mouth and leaves with him; it never appears from nowhere and nothing stays on the rug at the end. ${DOG} ${ROOM}`,
    why: "Batch 7 empty-room surprise: slipper carried in, dropped, sniffed, picked up, carried out right; empty at both ends.",
  },
  {
    id: "MK-R-02",
    type: "enter",
    anchor: "day_standing_toy",
    start: "day_empty",
    end: "day_standing_toy",
    duration: 8,
    family: "enter_toy_cushion",
    place: "cushion",
    suffixes: ["enter@1"],
    action:
      `The action starts immediately, in the first second. Mikki runs in from the right edge of the frame at floor level with a small red rope toy clearly held in his mouth. He runs to the blue-and-white striped cushion, hops up onto it, turns to face the viewer and stands on the cushion holding the red rope toy in his mouth, looking at the viewer. The rope toy enters visibly with him in his mouth and never appears from nowhere; he ends standing on the cushion in the same pose as the last image. ${DOG} ${ROOM}`,
    why: "Batch 7 enter: rope toy carried in from the right, hop onto the cushion, end in the day_standing_toy canon.",
  },
  {
    id: "MK-R-03",
    type: "episode",
    anchor: "day_standing_toy",
    start: "day_standing_toy",
    end: "day_standing_toy",
    duration: 8,
    family: "toy_play_cushion",
    place: "cushion",
    suffixes: ["fast@1"],
    action:
      `The action starts immediately, in the first second. Mikki stands on the blue-and-white striped cushion holding the small red rope toy in his mouth. He shakes the toy playfully from side to side with quick happy head motions, drops it on the cushion in front of his paws, looks down at it, then picks it up again in his mouth and stands looking at the viewer. The toy stays on the cushion when dropped and is picked up again; it never disappears or appears from nowhere. He stays on the cushion the whole time. ${DOG} ${ROOM}`,
    why: "Batch 7 on-cushion toy play: shake, drop on the cushion, sniff, pick up, end in the day_standing_toy canon.",
  },
  {
    id: "MK-R-04",
    type: "exit",
    anchor: "day_standing_toy",
    start: "day_standing_toy",
    end: "day_empty",
    duration: 6,
    family: "exit_toy_right",
    place: "cushion",
    suffixes: ["exit@1"],
    action:
      `The action starts immediately, in the first second. Mikki stands on the blue-and-white striped cushion holding the small red rope toy in his mouth. He hops down off the cushion onto the floor and runs straight out past the right edge of the frame with the toy still in his mouth. The toy leaves with him and nothing stays in the room at the end. ${DOG} ${ROOM}`,
    why: "Batch 7 exit: hop off the cushion, run out right with the rope toy; ends on the empty plate.",
  },
  {
    id: "MK-V-10",
    type: "reaction",
    anchor: "day_standing",
    start: "day_standing",
    end: "day_standing",
    duration: 5,
    family: "happy_hop",
    place: "cushion",
    suffixes: ["fast@1"],
    action:
      `The action starts immediately, in the first second. Mikki stands on the blue-and-white striped cushion looking at the viewer. He does two quick happy hops on his front paws with his hind paws staying on the cushion, gives a big happy tail wag with his thin smooth tail, then settles back into the exact starting pose looking at the viewer. His whole body stays on the cushion. ${DOG}`,
    why: "Batch 7 fast reaction: two quick front-paw hops and a big tail wag, settles in the day_standing canon.",
  },
  {
    id: "MK-V-11",
    type: "reaction",
    anchor: "day_sitting",
    start: "day_sitting",
    end: "day_sitting",
    duration: 5,
    family: "offer_paw",
    place: "cushion",
    suffixes: ["fast@1"],
    action:
      `The action starts immediately, in the first second. Mikki sits on the blue-and-white striped cushion looking at the viewer. He lifts one front paw toward the viewer as if offering a paw, holds it for a moment, puts it back down, and gives a happy smile, ending in the exact starting sitting pose. His whole body stays on the cushion. ${DOG}`,
    why: "Batch 7 fast reaction: offers one front paw, puts it down, smiles, settles in the day_sitting canon.",
  },
  {
    id: "MK-V-12",
    type: "reaction",
    anchor: "day_standing",
    start: "day_standing",
    end: "day_standing",
    duration: 5,
    family: "spin_in_place",
    place: "cushion",
    suffixes: ["fast@1"],
    action:
      `The action starts immediately, in the first second. Mikki stands on the blue-and-white striped cushion looking at the viewer. He does one quick spin in place on the cushion, stepping around with all four paws, and stops facing the viewer in the exact starting pose. His whole body stays on the cushion, and the cushion does not rotate or move. ${DOG}`,
    why: "Batch 7 fast reaction: one quick spin in place on the cushion, stops in the day_standing canon.",
  },
  {
    id: "MK-V-13",
    type: "reaction",
    anchor: "day_lying",
    start: "day_lying",
    end: "day_lying",
    duration: 5,
    family: "wiggle_head_roll",
    place: "cushion",
    suffixes: ["fast@1"],
    action:
      `The action starts immediately, in the first second. Mikki lies on the blue-and-white striped cushion. He wiggles his body on the cushion, rolls his head from side to side, then looks at the viewer and settles back into the exact starting lying pose. He stays on the cushion the whole time. ${DOG}`,
    why: "Batch 7 fast reaction: body wiggle and head roll on the cushion, then looks at the viewer, settles in the day_lying canon.",
  },
  {
    id: "MK-V-14",
    type: "reaction",
    anchor: "day_sleeping",
    start: "day_sleeping",
    end: "day_sleeping",
    duration: 5,
    family: "wake_tail_thump",
    place: "cushion",
    suffixes: ["fast@1"],
    action:
      `The action starts immediately, in the first second. Mikki sleeps curled on the blue-and-white striped cushion with his eyes closed. He opens his eyes, lifts his head slightly, looks at the viewer, thumps his thin smooth tail twice on the cushion, then closes his eyes again and settles back into the exact starting sleeping pose. He stays on the cushion the whole time. ${DOG}`,
    why: "Batch 7 fast reaction: opens eyes, looks at the viewer, two tail thumps, closes eyes, settles in the day_sleeping canon.",
  },
  {
    id: "MK-V-15",
    type: "reaction",
    anchor: "day_sitting",
    start: "day_sitting",
    end: "day_sitting",
    duration: 5,
    family: "head_shake",
    place: "cushion",
    suffixes: ["fast@1"],
    action:
      `The action starts immediately, in the first second. Mikki sits on the blue-and-white striped cushion looking at the viewer. He gives a quick head shake so his long floppy ears flap softly and stay hanging down, licks his nose once, then looks back at the viewer and settles into the exact starting sitting pose. His ears never stand upright. He stays on the cushion the whole time. ${DOG}`,
    why: "Batch 7 fast reaction: quick head shake with soft ear flap, licks the nose, settles in the day_sitting canon.",
  },
];

const suffixes = await loadSuffixes();
let written = 0;
for (const item of ENTRIES) {
  if ((item.start === "day_standing_toy" || item.end === "day_standing_toy") && !TOY_READY) {
    console.log(`${item.id}: skipped, day_standing_toy canon missing`);
    continue;
  }
  const file = path.join(LIBRARY_DIR, `${item.id}.json`);

  for (const id of item.suffixes) {
    if (!suffixes[id]) throw new Error(`${item.id}: unknown suffix ${id}`);
  }
  const start = `${CANON}/${item.start}.png`;
  const end = `${CANON}/${item.end}.png`;
  for (const [key, value] of [["start", start], ["end", end]]) {
    if (!(await exists(resolveRepoPath(value)))) throw new Error(`${item.id}: missing ${key} ${value}`);
  }
  const entry = {
    id: item.id,
    animal: "mikki",
    type: item.type,
    anchor: item.anchor,
    start,
    end,
    duration: item.duration,
    family: item.family,
    status: "С‚РµСЃС‚",
    registry: null,
    place: item.place,
    versions: [
      {
        v: 1,
        date: today(),
        action: item.action.trim(),
        suffix_ids: item.suffixes,
        full_prompt: composePrompt(item.action, item.suffixes, suffixes),
        why: item.why,
      },
    ],
    takes: [],
  };
  await writeEntryFile(file, entry);
  written += 1;
  console.log(`${item.id}: ${item.type} ${item.duration}s ${item.start} -> ${item.end}`);
}
console.log(`wrote ${written} entries`);
