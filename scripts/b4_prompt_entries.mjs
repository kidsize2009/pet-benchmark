#!/usr/bin/env node
import { mkdir } from "node:fs/promises";
import path from "node:path";
import {
  LIBRARY_DIR,
  composePrompt,
  exists,
  latestVersion,
  loadSuffixes,
  readEntryFile,
  writeEntryFile,
} from "./prompts/lib.mjs";

const suffixes = await loadSuffixes();
const B1 = "out/base-pack/b1/bookend/canon";
const B4 = "out/base-pack/b4/canon";

const CANON = {
  day_lying: `${B1}/day_lying.png`,
  day_sitting: `${B1}/day_sitting.png`,
  day_standing: `${B1}/day_standing.png`,
  day_sleeping: `${B1}/day_sleeping.png`,
  night_sleeping: `${B1}/night_sleeping.png`,
  day_rest: `${B4}/day_rest.png`,
  day_window: `${B4}/day_window.png`,
  night_rest: `${B4}/night_rest.png`,
  day_sleep_side: `${B4}/day_sleep_side.png`,
  night_sleep_side: `${B4}/night_sleep_side.png`,
};

const IDLE = ["idle_noviewer@1", "shared@3"];
const NIGHT_IDLE = ["night@1", ...IDLE];
const TRANSITION = ["shared@3"];
const NIGHT_TRANSITION = ["night@1", ...TRANSITION];
const EPISODE = ["shared@3"];

const ROWS = [
  {
    id: "MK-S-25", type: "idle", anchor: "day_rest", start: CANON.day_rest, end: CANON.day_rest, duration: 5,
    family: "rest_window_idle",
    action: "The dog rests lying on the cushion with his head up, eyes half-closed, gazing calmly toward the window. Subtle, natural motion: slow breathing, one slow blink, a small ear twitch. He does not look at the viewer.",
    suffixes: IDLE,
    why: "Calm group A: resting loop with the gaze toward the window, so idle_noviewer@1 avoids the viewer sentence.",
  },
  {
    id: "MK-S-26", type: "transition", anchor: "day_lying", start: CANON.day_lying, end: CANON.day_rest, duration: 5,
    family: "lying_to_rest",
    action: "The dog lies on the cushion looking at the viewer, then calmly turns his head toward the window and his eyes become half-closed as he settles into a relaxed rest.",
    suffixes: TRANSITION,
    why: "Calm group A: lying-to-rest transition; shared@3 locks the room and both poses.",
  },
  {
    id: "MK-S-27", type: "transition", anchor: "day_rest", start: CANON.day_rest, end: CANON.day_lying, duration: 5,
    family: "rest_to_lying",
    action: "The resting dog twitches an ear, opens his eyes and turns his head from the window to look at the viewer.",
    suffixes: TRANSITION,
    why: "Calm group A: rest-to-lying transition back to the viewer.",
  },
  {
    id: "MK-S-28", type: "idle", anchor: "day_window", start: CANON.day_window, end: CANON.day_window, duration: 5,
    family: "window_idle",
    action: "The dog sits half-turned on the cushion, calmly watching something outside the window. Subtle, natural motion: slow breathing, his ears move slightly, the tail sweeps slowly on the cushion. He keeps looking out of the window, not at the viewer.",
    suffixes: IDLE,
    why: "Calm group A: window-watching loop; the dog stays on the window and idle_noviewer@1 keeps the viewer sentence out.",
  },
  {
    id: "MK-S-29", type: "transition", anchor: "day_sitting", start: CANON.day_sitting, end: CANON.day_window, duration: 5,
    family: "sitting_to_window",
    action: "The sitting dog turns his head and upper body from the viewer toward the window, ears forward, and watches outside.",
    suffixes: TRANSITION,
    why: "Calm group A: sitting-to-window transition; the head and upper body turn away from the viewer.",
  },
  {
    id: "MK-S-30", type: "transition", anchor: "day_window", start: CANON.day_window, end: CANON.day_sitting, duration: 5,
    family: "window_to_sitting",
    action: "The dog watching the window turns his head and upper body back toward the viewer.",
    suffixes: TRANSITION,
    why: "Calm group A: window-to-sitting transition back to the viewer.",
  },
  {
    id: "MK-S-31", type: "idle", anchor: "day_sleep_side", start: CANON.day_sleep_side, end: CANON.day_sleep_side, duration: 5,
    family: "side_sleep_idle",
    action: "The dog sleeps on his side on the cushion with his legs stretched out, eyes closed. Subtle, natural motion: his side rises and falls with slow breathing, one paw twitches slightly in his sleep.",
    suffixes: IDLE,
    why: "Calm group A: side-sleep loop; eyes closed and idle_noviewer@1 removes the viewer sentence.",
  },
  {
    id: "MK-S-32", type: "transition", anchor: "day_sleeping", start: CANON.day_sleeping, end: CANON.day_sleep_side, duration: 6,
    family: "sleep_to_side_sleep",
    action: "The dog sleeping curled up slowly stretches in his sleep, extends his legs and rolls onto his side, then lies on his side with his legs stretched out, eyes closed, and sighs.",
    suffixes: TRANSITION,
    why: "Calm group A: sleeping-to-side-sleep transition using the new b4 side-sleep canon as the last frame; replaces the earlier no-last-frame take, which stays in history.",
  },
  {
    id: "MK-G-09", type: "episode", anchor: "day_rest", start: CANON.day_rest, end: CANON.day_rest, duration: 8,
    family: "fly_follow",
    action: "The resting dog's eyes and eyebrows follow an invisible fly moving around, his ear twitches, then he sighs and looks back toward the window. No fly or insect is visible. Only the dog moves.",
    suffixes: EPISODE,
    why: "Calm group A: fly-following episode; shared@3 alone because episodes never use idle@1 or the viewer sentence.",
  },
  {
    id: "MK-G-10", type: "episode", anchor: "day_rest", start: CANON.day_rest, end: CANON.day_rest, duration: 8,
    family: "doze",
    action: "The resting dog's eyes slowly close and he dozes off, his head dips slightly and his ear twitches, then he slowly opens his eyes again and gazes toward the window. Only the dog moves.",
    suffixes: EPISODE,
    why: "Calm group A: dozing episode; shared@3 alone because episodes never use idle@1 or the viewer sentence.",
  },
  {
    id: "MK-G-11", type: "episode", anchor: "day_window", start: CANON.day_window, end: CANON.day_window, duration: 8,
    family: "window_alert",
    action: "The dog watching the window suddenly becomes alert, ears up, and follows something outside from left to right with his head, wags his tail, then calms down and keeps watching the window. Nothing appears inside the room and the view outside the window does not change. Only the dog moves.",
    suffixes: EPISODE,
    why: "Calm group A: alert-at-window episode; shared@3 alone, with no change to the room or the outside view.",
  },
  {
    id: "MK-E-01", type: "story", anchor: "day_sleeping", start: CANON.day_sleeping, end: CANON.day_standing, duration: 12,
    family: "sleep_to_stand",
    action: "The dog sleeping curled up lifts his head as if he hears something, gives a big wide yawn, stretches his front legs forward, then stands up on the cushion and looks at the viewer. No objects appear. Only the dog moves.",
    suffixes: EPISODE,
    why: "Calm group A story: sleeping-to-standing episode; shared@3 alone because episodes never use idle@1 or the viewer sentence.",
  },
  {
    id: "MK-E-02", type: "story", anchor: "day_standing", start: CANON.day_standing, end: CANON.day_sleeping, duration: 12,
    family: "stand_to_sleep",
    action: "The standing dog turns around on the cushion one and a half times, lies down, curls up into a ball and slowly closes his eyes. Only the dog moves.",
    suffixes: EPISODE,
    why: "Calm group A story: standing-to-sleeping episode; shared@3 alone because episodes never use idle@1 or the viewer sentence.",
  },
  {
    id: "MK-S-40", type: "transition", anchor: "day_sitting", start: CANON.day_sitting, end: CANON.day_lying, duration: 5,
    family: "sit_to_lying",
    action: "The sitting dog stretches his front legs forward and lowers himself onto his belly, ending lying with his head up, looking at the viewer.",
    suffixes: TRANSITION,
    why: "Calm group A: sitting-to-lying transition; shared@3 locks the ending head-up pose.",
  },
  {
    id: "MK-S-38", type: "idle", anchor: "night_sleep_side", start: CANON.night_sleep_side, end: CANON.night_sleep_side, duration: 5,
    family: "night_side_sleep_idle",
    action: "The dog sleeps on his side on the cushion with his legs stretched out, eyes closed. Subtle, natural motion: his side rises and falls with slow breathing, one paw twitches slightly in his sleep.",
    suffixes: NIGHT_IDLE,
    why: "Calm group A night: side-sleep loop with night@1 and idle_noviewer@1; no viewer sentence.",
  },
  {
    id: "MK-S-39", type: "transition", anchor: "night_sleeping", start: CANON.night_sleeping, end: CANON.night_sleep_side, duration: 6,
    family: "night_sleep_to_side_sleep",
    action: "The dog sleeping curled up slowly stretches in his sleep, extends his legs and rolls onto his side, then lies on his side with his legs stretched out, eyes closed, and sighs.",
    suffixes: NIGHT_TRANSITION,
    why: "Calm group A night: sleeping-to-side-sleep transition using the new night side-sleep canon; replaces the earlier no-last-frame take, which stays in history.",
  },
];

await mkdir(LIBRARY_DIR, { recursive: true });
for (const row of ROWS) {
  const file = path.join(LIBRARY_DIR, `${row.id}.json`);
  const newest = { v: 1, date: "2026-12-04", action: row.action, suffix_ids: row.suffixes, full_prompt: composePrompt(row.action, row.suffixes, suffixes), why: row.why };
  let entry;
  if (await exists(file)) {
    entry = await readEntryFile(file);
    const duplicate = entry.versions.find((v) => v.action === row.action && JSON.stringify(v.suffix_ids) === JSON.stringify(row.suffixes));
    if (!duplicate) {
      const last = latestVersion(entry);
      newest.v = (last?.v ?? 0) + 1;
      entry.versions.push(newest);
    }
    entry.type = row.type;
    entry.anchor = row.anchor;
    entry.start = row.start;
    entry.end = row.end;
    entry.duration = row.duration;
    entry.family = row.family;
    delete entry.no_last_frame;
  } else {
    entry = {
      id: row.id,
      animal: "mikki",
      type: row.type,
      anchor: row.anchor,
      start: row.start,
      end: row.end,
      duration: row.duration,
      family: row.family,
      status: "С‚РµСЃС‚",
      registry: null,
      place: "cushion",
      versions: [newest],
      takes: [],
    };
  }
  await writeEntryFile(file, entry);
  console.log(`${row.id}: v${newest.v} ${row.type} ${row.duration}s -> ${row.suffixes.join(", ")}`);
}
