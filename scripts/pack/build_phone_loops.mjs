#!/usr/bin/env node
// Rebuilds Pavel's phone-check chain as 30 s morning/evening loops of the two
// idle clips used for the rule-23 light-map check.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const PACK = path.join(ROOT, "out/packs/mikki_room_v2");
const OUT = path.join(PACK, "phone-check");
const require = createRequire(import.meta.url);
const ffmpeg = process.env.FFMPEG_BIN || require("ffmpeg-static");

const SEGMENTS = [
  ["MK-S-01__morning", "MK-S-01 morning standing loop", "standing"],
  ["MK-S-03__morning", "MK-S-03 morning sitting loop", "sitting"],
  ["MK-S-01__evening", "MK-S-01 evening standing loop", "standing"],
  ["MK-S-03__evening", "MK-S-03 evening sitting loop", "sitting"],
];

function run(argv) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, argv, { windowsHide: true });
    let stderr = "";
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve();
      else reject(new Error(`ffmpeg exited ${code}: ${stderr.slice(-1500)}`));
    });
  });
}

await mkdir(OUT, { recursive: true });
const segmentFiles = [];
const rows = [];
for (let i = 0; i < SEGMENTS.length; i += 1) {
  const [id, action, pose] = SEGMENTS[i];
  const input = path.join(PACK, "clips", `${id}.mp4`);
  const output = path.join(OUT, `loop_${id}.mp4`);
  // Six whole loop passes; the last frame is the same canon pose as frame 0.
  await run([
    "-y", "-hide_banner", "-loglevel", "error",
    "-stream_loop", "5", "-i", input,
    "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
    "-c:v", "libx264", "-preset", "slow", "-crf", "18",
    "-g", "9999", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    "-movflags", "+faststart", "-an", output,
  ]);
  segmentFiles.push(output);
  rows.push(`| ${i + 1} | loop_${id}.mp4 | ${action} (${pose}) | 30.25 s |`);
  console.log(`wrote ${path.relative(ROOT, output)}`);
}

const chain = path.join(OUT, "chain.txt");
await writeFile(chain, `${segmentFiles.map((file) => `file '${file.replaceAll("\\", "/")}'`).join("\n")}\n`, "utf8");
const chainOut = path.join(OUT, "morning_evening_chain.mp4");
await run([
  "-y", "-hide_banner", "-loglevel", "error",
  "-f", "concat", "-safe", "0", "-i", chain,
  "-c", "copy", "-movflags", "+faststart", chainOut,
]);
await writeFile(path.join(OUT, "CHAIN.md"), [
  "# Phone check chain — rule-23 light map",
  "",
  "Four 30 s loops, morning and evening, MK-S-01 standing and MK-S-03 sitting.",
  "Each loop is six whole passes of the bookended clip, so it starts and ends on the same canon pose.",
  "",
  "| # | file | action | duration |",
  "|---:|---|---|---:|",
  ...rows,
  "",
  `Combined chain: \`${path.relative(PACK, chainOut).replaceAll("\\", "/")}\` (about 2 min).`,
  "",
  "Play it on the phone and watch the room above the dog, the armchair and the wall at every loop/switch.",
  "",
].join("\n"), "utf8");
console.log(`wrote ${path.relative(ROOT, chainOut)}`);
