#!/usr/bin/env node
import { copyFile, mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import {
  ROOT,
  exists,
  latestVersion,
  loadEntries,
  resolveRepoPath,
  toRepoPath,
} from "./prompts/lib.mjs";

const IDS = new Set([
  "MK-S-25", "MK-S-26", "MK-S-27", "MK-S-28", "MK-S-29", "MK-S-30", "MK-S-31", "MK-S-32",
  "MK-G-09", "MK-G-10", "MK-G-11", "MK-E-01", "MK-E-02", "MK-S-40", "MK-S-38", "MK-S-39",
]);
const OUT = path.join(ROOT, "out", "base-pack", "b4");
const MANIFEST = path.join(OUT, "bookend-input.json");
const CANON = path.join(OUT, "bookend-canon");
const B1 = path.join(ROOT, "out", "base-pack", "b1", "bookend", "canon");
const B4 = path.join(OUT, "canon");

const SOURCES = new Map([
  ["day_lying", path.join(B1, "day_lying.png")],
  ["day_sitting", path.join(B1, "day_sitting.png")],
  ["day_standing", path.join(B1, "day_standing.png")],
  ["day_sleeping", path.join(B1, "day_sleeping.png")],
  ["night_sleeping", path.join(B1, "night_sleeping.png")],
  ["day_rest", path.join(B4, "day_rest.png")],
  ["day_window", path.join(B4, "day_window.png")],
  ["night_rest", path.join(B4, "night_rest.png")],
  ["day_sleep_side", path.join(B4, "day_sleep_side.png")],
  ["night_sleep_side", path.join(B4, "night_sleep_side.png")],
]);

await mkdir(CANON, { recursive: true });
for (const [id, src] of SOURCES) {
  await copyFile(src, path.join(CANON, `${id}.png`));
}

const entries = await loadEntries();
const clips = [];
for (const { entry } of entries) {
  if (!IDS.has(entry.id)) continue;
  const version = latestVersion(entry);
  const take = (entry.takes || []).filter((item) => Number(item.v) === Number(version.v)).at(-1);
  if (!take) throw new Error(`${entry.id}: no take for v${version.v}`);
  if (!(await exists(resolveRepoPath(take.file)))) throw new Error(`${entry.id}: missing ${take.file}`);
  clips.push({
    id: entry.id,
    file: toRepoPath(resolveRepoPath(take.file)),
    start: path.basename(entry.start, path.extname(entry.start)),
    end: path.basename(entry.end, path.extname(entry.end)),
  });
}

clips.sort((a, b) => a.id.localeCompare(b.id));
const manifest = {
  canvas: { width: 720, height: 1280, fps: 24 },
  clips,
  chains: [],
};
await writeFile(MANIFEST, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
console.log(`Wrote ${toRepoPath(MANIFEST)} with ${clips.length} clips`);
for (const clip of clips) console.log(`${clip.id}: ${clip.start} -> ${clip.end}  ${clip.file}`);
