#!/usr/bin/env node
// Write batch 6 stage B processed paths, metrics, flags and VLM answers into
// the library takes. No verdicts are written.
import { readFile } from "node:fs/promises";
import path from "node:path";
import { ROOT, latestVersion, loadEntries, writeEntryFile } from "./prompts/lib.mjs";

const OUT = path.join(ROOT, "out", "base-pack", "b6");
const METRICS = path.join(OUT, "post_metrics.json");
const BOOKEND = path.join(OUT, "bookend");
const IDS = new Set([
  "MK-S-41", "MK-S-42", "MK-S-43", "MK-S-44",
  "MK-H-03", "MK-E-03", "MK-G-14",
]);

const metrics = JSON.parse(await readFile(METRICS, "utf8"));
const byId = new Map(metrics.records.map((record) => [record.id, record]));
let updated = 0;

for (const { file, entry } of await loadEntries()) {
  if (!IDS.has(entry.id)) continue;
  const record = byId.get(entry.id);
  if (!record) continue;
  const version = latestVersion(entry);
  const take = (entry.takes || []).filter((item) => Number(item.v) === Number(version.v)).at(-1);
  if (!take) continue;
  const processed = path.join(BOOKEND, "clips", `${entry.id}.mp4`);
  take.processed = path.relative(ROOT, processed).replaceAll("\\", "/");
  take.metrics = {
    jerk_max: record.jerk.max,
    jerk_at_frame: record.jerk.at,
    jerk_spikes: record.jerk.spikes,
    room_mae: record.room.mae,
    room_max: record.room.max,
    zoom_ecc_scale: record.zoom.scale,
    zoom_cc: record.zoom.cc,
    zoom_ok: record.zoom.ok,
    ramp_head_max: record.ramp.headMax,
    ramp_tail_max: record.ramp.tailMax,
    ramp_max: record.ramp.max,
    ramp_outside_max: record.ramp.outsideMax,
  };
  take.flags = {
    jerks: record.flags.jerks,
    jerks_count: record.flags.jerks_count,
    return_to_anchor: record.flags.return_to_anchor,
    objects_moving: record.flags.objects_moving,
    dog_leaves_frame: record.flags.dog_leaves_frame,
    window_intact: record.flags.window_intact,
    door_intact: record.flags.door_intact,
    bowls_intact: record.flags.bowls_intact,
    leash_intact: record.flags.leash_intact,
    cushion_intact: record.flags.cushion_intact,
    furniture_moved: record.flags.furniture_moved,
    new_objects_visible: record.flags.new_objects_visible,
    ears_erect: record.flags.ears_erect,
    tag_blank: record.flags.tag_blank,
    action_visible: record.flags.action_visible,
    room_mae: record.flags.room_mae,
    room_max: record.flags.room_max,
    zoom_scale: record.flags.zoom_scale,
  };
  take.vision = record.vision ?? null;
  take.note = `${take.note || ""}; bookend dezoom+gain+ramp; jerk ${record.flags.jerks} (${record.flags.jerks_count} spikes); zoom ${record.flags.zoom_scale}; room ${record.flags.room_mae}/${record.flags.room_max}`.replace(/^; /, "");
  take.verdict = null;
  take.defects = [];
  await writeEntryFile(file, entry);
  updated += 1;
  console.log(`${entry.id}: v${version.v} take updated (${take.processed})`);
}
console.log(`Updated ${updated} takes.`);
