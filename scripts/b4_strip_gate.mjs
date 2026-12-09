#!/usr/bin/env node
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import { W, H, readRgb } from "./lib_ecc.mjs";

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
const OUT = path.join(ROOT, "out", "base-pack", "b4");
const BOOKEND = path.join(OUT, "bookend");
const WORK = path.join(BOOKEND, "work", "strip-gate");
const CROPS = path.join(OUT, "review", "crops");
const label = process.argv[2] || "before";
const CLIPS_DIR = path.resolve(process.argv[3] || path.join(BOOKEND, "clips"));
const METRICS = path.join(OUT, `strip_metrics_${label}.json`);

const STRIPS = {
  bottom: { x0: 0, y0: H - 16, x1: W, y1: H, innerY0: H - 36, innerY1: H - 16 },
  top: { x0: 0, y0: 0, x1: W, y1: 15, innerY0: 15, innerY1: 35 },
  left: { x0: 0, y0: 0, x1: 9, y1: H, innerX0: 9, innerX1: 29 },
  right: { x0: W - 11, y0: 0, x1: W, y1: H, innerX0: W - 31, innerX1: W - 11 },
};

function runProcess(bin, argv) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, argv, { windowsHide: true });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve({ stdout, stderr });
      else reject(new Error(`${path.basename(bin)} exited ${code}: ${stderr.slice(-1500)}`));
    });
  });
}

async function probeInfo(file) {
  const { stdout } = await runProcess(ffprobe, [
    "-v", "error", "-select_streams", "v:0",
    "-show_entries", "stream=nb_frames,duration,r_frame_rate",
    "-of", "json", file,
  ]);
  const stream = JSON.parse(stdout).streams?.[0];
  const [num, den] = String(stream.r_frame_rate || "0/1").split("/").map(Number);
  const fps = den ? num / den : num;
  return { frames: Number(stream.nb_frames) || Math.round(Number(stream.duration) * fps) };
}

async function extractFrame(file, index, outFile) {
  await mkdir(path.dirname(outFile), { recursive: true });
  await runProcess(ffmpeg, [
    "-y", "-v", "error", "-i", file,
    "-vf", `select=eq(n\\,${index})`,
    "-vframes", "1", outFile,
  ]);
}

function maeRegion(frame, canon, x0, y0, x1, y1) {
  let sum = 0;
  let n = 0;
  let max = 0;
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      const o = (y * W + x) * 3;
      let d = 0;
      for (let c = 0; c < 3; c += 1) d += Math.abs(frame[o + c] - canon[o + c]);
      d /= 3;
      sum += d;
      if (d > max) max = d;
      n += 1;
    }
  }
  return { mae: sum / Math.max(1, n), max, pixels: n };
}

function measureStrips(frame, canon) {
  const result = {};
  for (const [side, s] of Object.entries(STRIPS)) {
    const strip = maeRegion(frame, canon, s.x0, s.y0, s.x1, s.y1);
    const inner = side === "bottom" || side === "top"
      ? maeRegion(frame, canon, s.x0, s.innerY0, s.x1, s.innerY1)
      : maeRegion(frame, canon, s.innerX0, s.y0, s.innerX1, s.y1);
    result[side] = {
      strip_mae: Number(strip.mae.toFixed(4)),
      inner_mae: Number(inner.mae.toFixed(4)),
      ratio: Number((strip.mae / Math.max(1e-6, inner.mae)).toFixed(4)),
      strip_max: Number(strip.max.toFixed(2)),
      inner_max: Number(inner.max.toFixed(2)),
      strip_pixels: strip.pixels,
      inner_pixels: inner.pixels,
    };
  }
  return result;
}

async function main() {
  await mkdir(WORK, { recursive: true });
  await mkdir(CROPS, { recursive: true });
  const manifest = JSON.parse(await readFile(path.join(BOOKEND, "manifest.json"), "utf8"));
  const records = [];
  for (const clip of manifest.clips) {
    const file = path.resolve(CLIPS_DIR, `${clip.id}.mp4`);
    const canon = await readRgb(path.join(BOOKEND, "canon", `${clip.start}.png`));
    const info = await probeInfo(file);
    const frameCount = Number(clip.frames) || info.frames;
    const indices = [...new Set([4, Math.floor(frameCount / 2), frameCount - 5])].sort((a, b) => a - b);
    const frames = [];
    for (const index of indices) {
      const png = path.join(WORK, `${clip.id}_${index}_${label}.png`);
      await extractFrame(file, index, png);
      const rgb = await readRgb(png);
      frames.push({ index, strips: measureStrips(rgb.data, canon.data) });
      if (clip.id === "MK-S-25" && index === 4) {
        const crop = path.join(CROPS, `MK-S-25_bottom_left_${label}_4x.jpg`);
        await sharp(png)
          .extract({ left: 0, top: H - 200, width: 200, height: 200 })
          .resize(800, 800, { kernel: "lanczos3" })
          .jpeg({ quality: 94 })
          .toFile(crop);
        frames[frames.length - 1].crop4x = path.relative(ROOT, crop).replaceAll("\\", "/");
      }
    }
    const worst = { ratio: -1 };
    for (const frame of frames) {
      for (const [side, values] of Object.entries(frame.strips)) {
        if (values.ratio > worst.ratio) {
          worst.ratio = values.ratio;
          worst.side = side;
          worst.frame = frame.index;
          worst.strip_mae = values.strip_mae;
          worst.inner_mae = values.inner_mae;
        }
      }
    }
    const bottom = frames.map((frame) => frame.strips.bottom.strip_mae);
    const top = frames.map((frame) => frame.strips.top.strip_mae);
    const left = frames.map((frame) => frame.strips.left.strip_mae);
    const right = frames.map((frame) => frame.strips.right.strip_mae);
    const bottomInner = frames.map((frame) => frame.strips.bottom.inner_mae);
    const topInner = frames.map((frame) => frame.strips.top.inner_mae);
    const leftInner = frames.map((frame) => frame.strips.left.inner_mae);
    const rightInner = frames.map((frame) => frame.strips.right.inner_mae);
    const pass = worst.ratio <= 1.0001;
    const rec = {
      id: clip.id,
      file: path.relative(ROOT, file).replaceAll("\\", "/"),
      frames,
      summary: {
        worst_ratio: Number(worst.ratio.toFixed(4)),
        worst_side: worst.side,
        worst_frame: worst.frame,
        worst_strip_mae: worst.strip_mae,
        worst_inner_mae: worst.inner_mae,
        pass,
        bottom_strip_max: Number(Math.max(...bottom).toFixed(4)),
        bottom_inner_min: Number(Math.min(...bottomInner).toFixed(4)),
        top_strip_max: Number(Math.max(...top).toFixed(4)),
        top_inner_min: Number(Math.min(...topInner).toFixed(4)),
        left_strip_max: Number(Math.max(...left).toFixed(4)),
        left_inner_min: Number(Math.min(...leftInner).toFixed(4)),
        right_strip_max: Number(Math.max(...right).toFixed(4)),
        right_inner_min: Number(Math.min(...rightInner).toFixed(4)),
      },
    };
    records.push(rec);
    console.log(`[${clip.id}] worst ${rec.summary.worst_side} ${rec.summary.worst_ratio}x at frame ${rec.summary.worst_frame} (strip ${rec.summary.worst_strip_mae} / inner ${rec.summary.worst_inner_mae}) ${pass ? "PASS" : "FAIL"}`);
  }
  await writeFile(METRICS, `${JSON.stringify({ label, generated_at: new Date().toISOString(), strips: { bottom: 16, top: 15, left: 9, right: 11 }, inner_band: 20, records }, null, 2)}\n`, "utf8");
  console.log(`wrote ${path.relative(ROOT, METRICS)}`);
}

await main();
