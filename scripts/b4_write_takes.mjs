#!/usr/bin/env node
import { readFile } from "node:fs/promises";
import path from "node:path";
import {
  ROOT,
  latestVersion,
  loadEntries,
  writeEntryFile,
} from "./prompts/lib.mjs";

const METRICS = path.join(ROOT, "out", "base-pack", "b4", "post_metrics.json");
const BOOKEND = path.join(ROOT, "out", "base-pack", "b4", "bookend");
const metrics = JSON.parse(await readFile(METRICS, "utf8"));
const byId = new Map(metrics.records.map((record) => [record.id, record]));
const entries = await loadEntries();
let updated = 0;
for (const { file, entry } of entries) {
  const record = byId.get(entry.id);
  if (!record) continue;
  const version = latestVersion(entry);
  const take = (entry.takes || []).filter((item) => Number(item.v) === Number(version.v)).at(-1);
  if (!take) continue;
  take.processed = record.processed;
  take.metrics = {
    seam_start_luma: record.seam.start_luma,
    seam_end_luma: record.seam.end_luma,
    seam_loop_luma: record.seam.loop_luma,
    room_mae_mean: record.room.mae_mean,
    room_mae_max: record.room.mae_max,
    jerk_max: record.jerk.max,
    jerk_at_frame: record.jerk.at_frame,
    contact_outside_columns: record.contact.outside_columns,
    contact_worst_r: record.contact.worst_r,
    contact_pixels_below_bed: record.contact.pixels_below_bed,
    zoom_ecc_scale: record.zoom.ecc_scale,
    zoom_ok: record.zoom.pass,
    rep_frame: record.rep_frame,
    mask: record.mask,
  };
  take.flags = {
    jerks: record.jerk.max,
    ramp: null,
    cushion: record.contact.worst_r,
    return_to_anchor: record.zoom.pass,
    seam_luma: record.seam.start_luma,
    room_mae: record.room.mae_mean,
    paws_outside_columns: record.contact.outside_columns,
    zoom_scale: record.zoom.ecc_scale,
    zoom_ok: record.zoom.pass,
  };
  take.note = `${take.note || ""}; bookend dezoom+gain; seam ${record.seam.start_luma}/${record.seam.end_luma} luma; room ${record.room.mae_mean}; zoom ${record.zoom.ecc_scale}`.replace(/^; /, "");
  await writeEntryFile(file, entry);
  updated += 1;
  console.log(`${entry.id}: v${version.v} take updated (${record.processed})`);
}
console.log(`Updated ${updated} takes.`);
