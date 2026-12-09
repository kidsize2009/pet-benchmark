#!/usr/bin/env node
// Batch 6 stage B bookend manifest from the library takes.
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
  "MK-S-41", "MK-S-42", "MK-S-43", "MK-S-44",
  "MK-H-03", "MK-E-03", "MK-G-14",
]);
const OUT = path.join(ROOT, "out", "base-pack", "b6");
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
  if (start !== end) throw new Error(`${entry.id}: expected a loop anchor`);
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
for (const clip of clips) console.log(`${clip.id}: ${clip.start}  ${clip.file}`);
