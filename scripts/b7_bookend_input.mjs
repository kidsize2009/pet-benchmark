#!/usr/bin/env node
// Batch 7 stage B bookend manifest from the library takes. R clips may have
// different start and end canons (empty plate and day_standing_toy).
import { mkdir, writeFile } from "node:fs/promises";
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
  "MK-R-06", "MK-R-09", "MK-R-05", "MK-R-10",
  "MK-R-02", "MK-R-03", "MK-R-04",
  "MK-V-10", "MK-V-11", "MK-V-12", "MK-V-13", "MK-V-14", "MK-V-15",
]);
const OUT = path.join(ROOT, "out", "base-pack", "b7");
const MANIFEST = path.join(OUT, "bookend-input.json");
const CANON = path.join(OUT, "bookend", "canon");

await mkdir(CANON, { recursive: true });

const entries = await loadEntries();
const clips = [];
for (const { entry } of entries) {
  if (!IDS.has(entry.id)) continue;
  const version = latestVersion(entry);
  const take = (entry.takes || []).filter((item) => Number(item.v) === Number(version.v)).at(-1);
  if (!take) throw new Error(`${entry.id}: no take for v${version.v}`);
  if (!(await exists(resolveRepoPath(take.file)))) throw new Error(`${entry.id}: missing ${take.file}`);
  const start = path.basename(entry.start, path.extname(entry.start));
  const end = path.basename(entry.end, path.extname(entry.end));
  clips.push({
    id: entry.id,
    file: toRepoPath(resolveRepoPath(take.file)),
    start,
    end,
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
