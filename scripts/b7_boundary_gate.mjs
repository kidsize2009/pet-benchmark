#!/usr/bin/env node
/**
 * Dezoom border boundary-step gate.
 *
 * At every 6th decoded frame, compares the mean luma of the fill shore with the
 * adjacent content shore, side by side, and subtracts the same step measured on
 * the start canon. The delivered fill should follow the canon's local gradient
 * and the clip's light drift, so |delta| <= 2 levels on all four sides.
 *
 * Usage:
 *   node scripts/b7_boundary_gate.mjs [--label before|after] [--out <json>]
 */
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { W, H, distanceToSeed, readRgb, validMaskForAffine } from "./lib_ecc.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const require = createRequire(import.meta.url);
const ffmpeg = require("ffmpeg-static") || "ffmpeg";
const ffprobe = (() => {
  try {
    return require("ffprobe-static").path;
  } catch {
    return "ffprobe";
  }
})();
const argBookend = process.argv.indexOf("--bookend");
const OUT_DIR = path.join(ROOT, "out", "base-pack", "b7");
const BOOKEND = argBookend >= 0 ? path.resolve(ROOT, process.argv[argBookend + 1]) : path.join(OUT_DIR, "bookend");
const CLIPS = path.join(BOOKEND, "clips");
const CANON = path.join(BOOKEND, "canon");
const MANIFEST = path.join(BOOKEND, "manifest.json");
const argVerify = process.argv.indexOf("--verify");
const VERIFY = argVerify >= 0 ? path.resolve(ROOT, process.argv[argVerify + 1]) : path.join(BOOKEND, "verify.json");
const argLabel = process.argv.indexOf("--label");
const LABEL = argLabel >= 0 ? process.argv[argLabel + 1] : "after";
const argOut = process.argv.indexOf("--out");
const OUT = path.resolve(ROOT, argOut >= 0 ? process.argv[argOut + 1] : `out/base-pack/b7/boundary_${LABEL}.json`);

const FRAME_BYTES = W * H * 3;
const FILL_BAND = 6;      // invalid pixels within 6 px of valid content
const CONTENT_BAND = 12;  // valid pixels 4..12 px inside (outside the 3 px feather)
const FEATHER = 3;
const GATE = 2;
const MARGIN = 24;        // exclude corners where two fill sides meet

function runProcess(bin, argv) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, argv, { windowsHide: true });
    let stderr = "";
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve();
      else reject(new Error(`${path.basename(bin)} exited ${code}: ${stderr.slice(-1000)}`));
    });
  });
}

function luma(frame, p) {
  const o = p * 3;
  return 0.2126 * frame[o] + 0.7152 * frame[o + 1] + 0.0722 * frame[o + 2];
}

function mean(list, frame) {
  if (!list.length) return null;
  let sum = 0;
  for (const p of list) sum += luma(frame, p);
  return sum / list.length;
}

async function probeFrames(file) {
  const { code, stdout, stderr } = await new Promise((resolve, reject) => {
    const child = spawn(ffprobe, [
      "-v", "error", "-select_streams", "v:0",
      "-show_entries", "stream=nb_frames,duration,r_frame_rate", "-of", "json", file,
    ], { windowsHide: true });
    let out = "", err = "";
    child.stdout.on("data", (chunk) => (out += chunk));
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", (code2) => resolve({ code: code2, stdout: out, stderr: err }));
  });
  if (code !== 0) throw new Error(`ffprobe ${file}: ${stderr}`);
  const stream = JSON.parse(stdout).streams?.[0] ?? {};
  const [num, den] = String(stream.r_frame_rate || "0/1").split("/").map(Number);
  const fps = den ? num / den : num;
  return Number(stream.nb_frames) || Math.round(Number(stream.duration) * fps);
}

function sideRegions() {
  const top = { fill: [], content: [] };
  const bottom = { fill: [], content: [] };
  const left = { fill: [], content: [] };
  const right = { fill: [], content: [] };
  for (let y = 0; y < H; y += 1) {
    for (let x = 0; x < W; x += 1) {
      const p = y * W + x;
      let side = null;
      if (y < H / 2 && x >= MARGIN && x < W - MARGIN) side = top;
      else if (y >= H / 2 && x >= MARGIN && x < W - MARGIN) side = bottom;
      else if (x < W / 2 && y >= MARGIN && y < H - MARGIN) side = left;
      else if (x >= W / 2 && y >= MARGIN && y < H - MARGIN) side = right;
      if (!side) continue;
      side.coords = side.coords ?? [];
      side.coords.push({ p, x, y });
    }
  }
  return { top, bottom, left, right };
}

async function main() {
  await mkdir(path.dirname(OUT), { recursive: true });
  const manifest = JSON.parse(await readFile(MANIFEST, "utf8"));
  const verify = JSON.parse(await readFile(VERIFY, "utf8"));
  const affineById = new Map(verify.clips.map((clip) => [clip.id, clip.dezoom?.affine ?? null]));
  const regions = sideRegions();
  const records = [];
  for (const clip of manifest.clips) {
    const file = path.join(CLIPS, `${clip.id}.mp4`);
    const affine = affineById.get(clip.id);
    if (!affine) throw new Error(`${clip.id}: no dezoom affine in verify.json`);
    const valid = validMaskForAffine(affine, W, H);
    const invalid = new Uint8Array(W * H);
    for (let p = 0; p < invalid.length; p += 1) invalid[p] = valid[p] ? 0 : 1;
    const dist = distanceToSeed(invalid, W, H);
    const startCanon = await readRgb(path.join(CANON, `${clip.start}.png`));
    const framePixels = {};
    for (const [sideName, region] of Object.entries(regions)) {
      const fill = [];
      const content = [];
      for (const { p } of region.coords) {
        if (invalid[p] && dist[p] <= FILL_BAND) fill.push(p);
        else if (valid[p] && dist[p] > FEATHER && dist[p] <= CONTENT_BAND) content.push(p);
      }
      framePixels[sideName] = { fill, content };
    }
    const expected = await probeFrames(file);
    const sampled = [];
    let index = 0;
    await new Promise((resolve, reject) => {
      const child = spawn(ffmpeg, ["-v", "error", "-i", file, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { windowsHide: true });
      let pending = Buffer.alloc(0);
      let stderr = "";
      child.stderr.on("data", (chunk) => (stderr += chunk));
      child.stdout.on("data", (chunk) => {
        pending = pending.length ? Buffer.concat([pending, chunk]) : chunk;
        while (pending.length >= FRAME_BYTES) {
          const frame = pending.subarray(0, FRAME_BYTES);
          if (index % 6 === 0) {
            const sides = {};
            for (const [sideName, { fill, content }] of Object.entries(framePixels)) {
              const fillMean = mean(fill, frame);
              const contentMean = mean(content, frame);
              const canonFill = mean(fill, startCanon.data);
              const canonContent = mean(content, startCanon.data);
              const delta = (fillMean - contentMean) - (canonFill - canonContent);
              sides[sideName] = {
                fill: Number(fillMean.toFixed(4)),
                content: Number(contentMean.toFixed(4)),
                canon_fill: Number(canonFill.toFixed(4)),
                canon_content: Number(canonContent.toFixed(4)),
                delta: Number(delta.toFixed(4)),
                abs: Number(Math.abs(delta).toFixed(4)),
              };
            }
            sampled.push({ frame: index, sides });
          }
          index += 1;
          pending = pending.subarray(FRAME_BYTES);
        }
      });
      child.on("error", reject);
      child.on("close", (code) => {
        if (code !== 0) reject(new Error(`ffmpeg ${file}: ${stderr.slice(-1000)}`));
        else resolve();
      });
    });
    if (index !== expected) console.warn(`  ! ${clip.id}: decoded ${index}, probed ${expected}`);
    const summary = {};
    let worst = { abs: -1 };
    for (const sideName of Object.keys(regions)) {
      let max = 0;
      let at = null;
      for (const row of sampled) {
        const abs = row.sides[sideName].abs;
        if (abs > max) { max = abs; at = row.frame; }
      }
      summary[sideName] = { max: Number(max.toFixed(4)), at };
      if (max > worst.abs) worst = { abs: max, side: sideName, at };
    }
    const rec = {
      id: clip.id,
      frames: index,
      sampled: sampled.length,
      summary: { ...summary, worst: Number(worst.abs.toFixed(4)), worst_side: worst.side, worst_frame: worst.at, gate: worst.abs <= GATE },
      rows: sampled,
    };
    records.push(rec);
    console.log(`[${clip.id}] worst ${rec.summary.worst_side} ${rec.summary.worst.toFixed(3)} @${rec.summary.worst_frame} ${rec.summary.gate ? "PASS" : "FAIL"}`);
  }
  const failing = records.filter((record) => !record.summary.gate);
  await writeFile(OUT, `${JSON.stringify({ generated_at: new Date().toISOString(), label: LABEL, gate: GATE, fill_band: FILL_BAND, content_band: CONTENT_BAND, feather: FEATHER, margin: MARGIN, records }, null, 2)}\n`, "utf8");
  console.log(`wrote ${path.relative(ROOT, OUT)}: ${records.length} clips, ${failing.length} over ${GATE}`);
}

await main();

