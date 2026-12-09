#!/usr/bin/env node
// Builds a short morning/evening switching chain for Pavel's phone check.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const PACK = path.join(ROOT, "out/packs/mikki_room_v2");
const OUT = path.join(PACK, "phone-check");
const require = createRequire(import.meta.url);
const ffmpeg = process.env.FFMPEG_BIN || require("ffmpeg-static");

const CHAIN = [
  ["MK-S-01__morning", "standing idle"],
  ["MK-S-10__morning", "standing -> sitting"],
  ["MK-S-03__morning", "sitting idle"],
  ["MK-S-11__evening", "sitting -> standing"],
  ["MK-S-01__evening", "standing idle"],
  ["MK-S-10__evening", "standing -> sitting"],
  ["MK-S-03__evening", "sitting idle"],
  ["MK-S-11__morning", "sitting -> standing"],
];

function run() {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, [
      "-y", "-hide_banner", "-loglevel", "error",
      "-f", "concat", "-safe", "0", "-i", path.join(OUT, "chain.txt"),
      "-c", "copy", "-movflags", "+faststart",
      path.join(OUT, "morning_evening_chain.mp4"),
    ], { windowsHide: true });
    let stderr = "";
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve();
      else reject(new Error(`ffmpeg concat exited ${code}: ${stderr.slice(-1500)}`));
    });
  });
}

await mkdir(OUT, { recursive: true });
const manifest = JSON.parse(await readFile(path.join(PACK, "manifest.json"), "utf8"));
const files = new Set(manifest.clips.map((clip) => clip.file));
const list = [];
const rows = [];
for (const [id, action] of CHAIN) {
  const rel = `clips/${id}.mp4`;
  if (!files.has(rel)) throw new Error(`chain clip not in manifest: ${rel}`);
  list.push(`file '${path.join(PACK, rel).replaceAll("\\", "/")}'`);
  rows.push(`| ${rows.length + 1} | ${id}.mp4 | ${action} |`);
}
await writeFile(path.join(OUT, "chain.txt"), `${list.join("\n")}\n`, "utf8");
await writeFile(path.join(OUT, "CHAIN.md"), [
  "# Phone check chain",
  "",
  "Eight clips, seven switches, morning and evening interleaved. Every switch keeps the pose (standing or sitting).",
  "",
  "| # | file | action |",
  "|---:|---|---|",
  ...rows,
  "",
  "Play `morning_evening_chain.mp4` on the phone and watch the seams for a brightness pulse.",
  "",
].join("\n"), "utf8");
await run();
console.log(`wrote ${path.relative(ROOT, path.join(OUT, "morning_evening_chain.mp4"))}`);
