#!/usr/bin/env node
// Batch 6 stage B library entries. No verdicts. Off-cushion room places use
// place@1; idle entries add an idle tail, episodes do not.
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

const CANON = "out/base-pack/b6/bookend/canon";

const ENTRIES = [
  {
    id: "MK-S-41",
    type: "idle",
    anchor: "day_window_sill",
    canon: "day_window_sill",
    duration: 5,
    family: "window_watch",
    place: "window",
    suffixes: ["idle_noviewer@1", "place@1"],
    action:
      "The dog stands at the window with his front paws on the windowsill, looking out through the glass. He stays in the same spot and only breathes slowly, with one small ear twitch and a slow sweep of his thin, smooth tail. His long floppy ears stay soft and hang down, and his ears never stand upright. The collar tag stays plain and blank. The window, the sill, the wooden door, the hanging leash and the two bowls stay completely still and locked in place.",
    why: "Batch 6 stage B idle at the approved window-sill pose; no viewer, because the dog looks outside.",
  },
  {
    id: "MK-S-42",
    type: "idle",
    anchor: "day_door_wait",
    canon: "day_door_wait",
    duration: 5,
    family: "door_wait",
    place: "door",
    suffixes: ["idle_noviewer@2", "place@1"],
    action:
      "Subtle, natural motion: the dog sits facing the wooden door with his back to the viewer, waiting to go out. He stays in the same spot and waits, makes one small head turn to the side and a slow sweep of his thin, smooth tail, then looks back at the door. His long floppy ears stay soft and hang down, and his ears never stand upright. The collar tag stays plain and blank. The door, the hanging leash, the two bowls and the striped cushion stay completely still and locked in place.",
    why: "Batch 6 stage B idle at the approved door-wait pose; the dog faces the door, so no viewer idle tail.",
  },
  {
    id: "MK-S-43",
    type: "idle",
    anchor: "day_door",
    canon: "day_door",
    duration: 5,
    family: "door_sit",
    place: "door",
    suffixes: ["idle@1", "place@1"],
    action:
      "The dog sits beside the wooden door, turned toward the viewer. He stays in the same spot and only breathes slowly, with one small ear twitch and a slight shift of his thin, smooth tail. His long floppy ears stay soft and hang down, and his ears never stand upright. The collar tag stays plain and blank. The door, the hanging leash, the two bowls and the striped cushion stay completely still and locked in place.",
    why: "Batch 6 stage B idle at the approved door-side pose; the dog looks at the viewer.",
  },
  {
    id: "MK-S-44",
    type: "idle",
    anchor: "day_bowls",
    canon: "day_bowls",
    duration: 5,
    family: "bowl_wait",
    place: "bowls",
    suffixes: ["idle@1", "place@1"],
    action:
      "The dog sits beside the two bowls, looking up at the viewer hopefully. He stays in the same spot and only breathes slowly, then shifts one front paw slightly on the floor. His long floppy ears stay soft and hang down, and his ears never stand upright. The collar tag stays plain and blank. The two bowls, the wooden door, the hanging leash and the striped cushion stay completely still and locked in place.",
    why: "Batch 6 stage B idle at the approved bowls pose; small paw shift and viewer look.",
  },
  {
    id: "MK-H-03",
    type: "episode",
    anchor: "day_window_sill",
    canon: "day_window_sill",
    duration: 10,
    family: "window_bark",
    place: "window",
    suffixes: ["place@1"],
    action:
      "The dog stands at the window with his front paws on the windowsill, looking out. He notices something outside, lifts his head slightly and barks silently twice, with his mouth opening and his body jolting slightly at each bark. Then he calms down, lowers his head and settles back into the same pose looking out. The barks are silent, with no sound. At natural real-time pace, not slow motion. His long floppy ears stay soft and hang down, and his ears never stand upright. The collar tag stays plain and blank. The window, the sill, the wooden door, the hanging leash and the two bowls stay completely still and locked in place. Nothing new appears in the room: no extra objects and no changes to the furniture, window, door, leash, bowls or cushion.",
    why: "Batch 6 stage B window episode: notices something, two silent barks, calms, returns to the sill pose.",
  },
  {
    id: "MK-E-03",
    type: "episode",
    anchor: "day_door_wait",
    canon: "day_door_wait",
    duration: 10,
    family: "door_glance",
    place: "door",
    suffixes: ["place@1"],
    action:
      "The dog sits facing the wooden door with his back to the viewer, waiting. He waits, then turns his head back toward the viewer once, sighs, and turns his head back to the door. He ends in the same pose facing the door. At natural real-time pace, not slow motion. His long floppy ears stay soft and hang down, and his ears never stand upright. The collar tag stays plain and blank. The door, the hanging leash, the two bowls and the striped cushion stay completely still and locked in place. Nothing new appears in the room: no extra objects and no changes to the furniture, door, leash, bowls or cushion.",
    why: "Batch 6 stage B door-wait episode: one glance back at the viewer, a sigh, then back to the door.",
  },
  {
    id: "MK-G-14",
    type: "episode",
    anchor: "day_bowls_eat",
    canon: "day_bowls_eat",
    duration: 8,
    family: "bowl_eat",
    place: "bowls",
    suffixes: ["place@1"],
    action:
      "The dog stands at the two bowls with his head down, eating from the left bowl. He eats for a moment, lifts his head, licks his nose once, then lowers his head and goes back to eating from the left bowl. He ends in the same eating pose. His front paws stay on the floor around the bowls; he does not step into either bowl. At natural real-time pace, not slow motion. His long floppy ears stay soft and hang down, and his ears never stand upright. The collar tag stays plain and blank. The two bowls, the wooden door, the hanging leash and the striped cushion stay completely still and locked in place. Nothing new appears in the room: no extra objects and no changes to the bowls, door, leash or cushion.",
    why: "Batch 6 stage B eating episode at the retaken left-bowl pose: eat, lift head, lick nose, eat again.",
  },
];

const suffixes = await loadSuffixes();
for (const item of ENTRIES) {
  const file = path.join(LIBRARY_DIR, `${item.id}.json`);
  if (await exists(file)) throw new Error(`${item.id}: entry already exists`);
  for (const id of item.suffixes) {
    if (!suffixes[id]) throw new Error(`${item.id}: unknown suffix ${id}`);
  }
  const start = `${CANON}/${item.canon}.png`;
  const end = start;
  if (!(await exists(resolveRepoPath(start)))) throw new Error(`${item.id}: missing canon ${start}`);
  const entry = {
    id: item.id,
    animal: "mikki",
    type: item.type,
    anchor: item.anchor,
    start,
    end,
    duration: item.duration,
    family: item.family,
    status: "тест",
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
  console.log(`${item.id}: ${item.type} ${item.duration}s ${item.place} -> ${item.canon}`);
}
