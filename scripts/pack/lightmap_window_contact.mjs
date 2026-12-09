#!/usr/bin/env node
// Rule-23 follow-up contact sheet: the lower window area at 3x, before (the
// previous pack) and after (the glass gain-map build).
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { mkdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const require = createRequire(import.meta.url);
const ffmpeg = require("ffmpeg-static");
const ffprobe = require("ffprobe-static").path;
const W = 720, H = 1280, FB = W * H * 3;
const PACK = path.join(ROOT, "out/packs/mikki_room_v2");
const BEFORE = path.join(ROOT, "out/packs/mikki_room_v2_prev5");
const OUT = path.join(PACK, "lightmap-window-contact.png");
const CROP = { left: 0, top: 540, width: 200, height: 440 };
const SCALE = 3;
const TILE_W = CROP.width * SCALE;
const TILE_H = CROP.height * SCALE;
const LABEL_H = 40;
const CLIPS = [
  ["MK-S-01", "MK-S-01 day"],
  ["MK-S-01__morning", "MK-S-01 morning"],
  ["MK-S-01__evening", "MK-S-01 evening"],
  ["MK-S-03", "MK-S-03 day"],
  ["MK-S-03__morning", "MK-S-03 morning"],
  ["MK-S-03__evening", "MK-S-03 evening"],
];

function run(bin, argv, binary = false) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, argv, { windowsHide: true });
    const chunks = [];
    let stderr = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) reject(new Error(`${path.basename(bin)} exited ${code}: ${stderr.slice(-1000)}`));
      else resolve(binary ? Buffer.concat(chunks) : Buffer.concat(chunks).toString("utf8"));
    });
  });
}

async function probeFrames(file) {
  const out = await run(ffprobe, ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,duration,r_frame_rate", "-of", "json", file]);
  const stream = JSON.parse(out).streams?.[0] ?? {};
  const [num, den] = String(stream.r_frame_rate || "0/1").split("/").map(Number);
  const fps = den ? num / den : num;
  return Number(stream.nb_frames) || Math.round(Number(stream.duration) * fps);
}

async function bodyFrame(file) {
  const frames = await probeFrames(file);
  const index = Math.max(4, Math.min(frames - 5, Math.floor(frames / 2)));
  const data = await run(ffmpeg, ["-v", "error", "-i", file, "-vf", `select=eq(n\\,${index})`, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], true);
  if (data.length < FB) throw new Error(`${file}: short frame`);
  return data.subarray(0, FB);
}

async function tile(raw, label, sublabel) {
  const img = await sharp(raw, { raw: { width: W, height: H, channels: 3 } })
    .extract(CROP)
    .resize(TILE_W, TILE_H, { kernel: "nearest" })
    .png()
    .toBuffer();
  const svg = Buffer.from(`<svg width="${TILE_W}" height="${TILE_H + LABEL_H}" xmlns="http://www.w3.org/2000/svg">
    <rect x="0" y="0" width="${TILE_W}" height="${LABEL_H}" fill="rgba(0,0,0,0.78)"/>
    <text x="10" y="27" font-family="Arial" font-size="21" fill="white">${label}</text>
    <text x="${TILE_W - 10}" y="27" text-anchor="end" font-family="Arial" font-size="19" fill="#ffd34d">${sublabel}</text>
  </svg>`);
  return sharp({ create: { width: TILE_W, height: TILE_H + LABEL_H, channels: 3, background: "#101010" } })
    .composite([{ input: img, left: 0, top: LABEL_H }, { input: svg }])
    .png()
    .toBuffer();
}

async function main() {
  await mkdir(path.dirname(OUT), { recursive: true });
  const tiles = [];
  for (const [id, label] of CLIPS) {
    const before = await bodyFrame(path.join(BEFORE, "clips", `${id}.mp4`));
    const after = await bodyFrame(path.join(PACK, "clips", `${id}.mp4`));
    tiles.push(await tile(before, label, "before (prev5)"));
    tiles.push(await tile(after, "", "after"));
  }
  const gap = 8;
  const width = TILE_W * 2 + gap;
  const height = (TILE_H + LABEL_H) * CLIPS.length + gap * (CLIPS.length - 1);
  const composite = [];
  for (let row = 0; row < CLIPS.length; row += 1) {
    for (let col = 0; col < 2; col += 1) {
      composite.push({
        input: tiles[row * 2 + col],
        left: col * (TILE_W + gap),
        top: row * (TILE_H + LABEL_H + gap),
      });
    }
  }
  await sharp({ create: { width, height, channels: 3, background: "#000000" } })
    .composite(composite)
    .png({ compressionLevel: 6 })
    .toFile(OUT);
  console.log(`wrote ${path.relative(ROOT, OUT)} (${width}x${height})`);
}

await main();
