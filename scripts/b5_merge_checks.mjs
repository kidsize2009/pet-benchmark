#!/usr/bin/env node
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadEntries, writeEntryFile } from "./prompts/lib.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OUT = path.join(ROOT, "out", "base-pack", "b5");
const IDS = new Set([
  "MK-S-33", "MK-S-34", "MK-S-35", "MK-S-36", "MK-S-37",
  "MK-H-02", "MK-H-05", "MK-H-06", "MK-G-04", "MK-G-13",
]);

const index = JSON.parse(await readFile(path.join(OUT, "review", "index.json"), "utf8"));
const byId = new Map(index.clips.filter((clip) => !clip.raw).map((clip) => [clip.id, clip]));
const vision = new Map();
for (const id of IDS) {
  try {
    const raw = JSON.parse(await readFile(path.join(OUT, "vision", `${id}.json`), "utf8"));
    vision.set(id, raw.parsed);
  } catch {
    vision.set(id, null);
  }
}

let updated = 0;
for (const { file, entry } of await loadEntries()) {
  if (!IDS.has(entry.id)) continue;
  const take = (entry.takes || []).filter((item) => item.run?.includes("base-pack/b5/")).at(-1);
  if (!take) continue;
  const review = byId.get(entry.id);
  const v = vision.get(entry.id);
  take.flags = {
    ...(take.flags || {}),
    jerks: review?.metrics?.dog_max ?? take.flags?.jerks ?? null,
    jerks_count: review?.metrics?.jerk_count ?? null,
    cushion_motion_max: review?.metrics?.cushion_max ?? null,
    cushion_motion_flag: Boolean(review?.metrics?.cushion_flag),
    return_to_anchor: v?.last_frame_matches_expected_end ?? take.flags?.return_to_anchor ?? null,
    ears_erect: v?.ears_erect_any_frame ?? null,
    prop_visible_first: v?.prop_visible_first ?? null,
    prop_visible_last: v?.prop_visible_last ?? null,
    prop_visible_middle: v?.prop_visible_middle ?? null,
    cushion_unchanged_vlm: v ? !v.cushion_moved_or_deformed : null,
    night: v?.room_is_night ?? null,
  };
  take.vision = v;
  take.note = String(take.note || "")
    .replace("bookend dezoom+gain", "bookend dezoom+gain+ramp")
    + "; GPT-4o: ears floppy, cushion unchanged"
    + (v?.prop_visible_middle ? ", prop only mid-clip" : "");
  take.verdict = null;
  take.defects = [];
  await writeEntryFile(file, entry);
  updated += 1;
  console.log(`${entry.id}: flags merged`);
}
console.log(`Updated ${updated} takes.`);
