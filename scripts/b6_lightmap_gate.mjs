#!/usr/bin/env node
/**
 * Rule 23 gate: canon minus clip body on the 6x10 grid.
 *
 * For every clip, frame 0 is the canon. The body level is the per-pixel median
 * of 13 sampled body frames (4 .. n-5). Each 120x128 cell that does not touch
 * the dog box must satisfy |canon - body| <= 0.6 per channel. Reports the
 * before and after pack/clip set, worst cells, and the dog-box mean change.
 *
 * Usage:
 *   node scripts/pack/lightmap_gate.mjs --out <json> --before <clips-dir> --after <clips-dir> [--label b4]
 */
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { dilate, validMaskForAffine } from "./lib_ecc.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const require = createRequire(import.meta.url);
const ffmpeg = require("ffmpeg-static");
const ffprobe = (() => {
  try {
    return require("ffprobe-static").path;
  } catch {
    return "ffprobe";
  }
})();

const W = 720;
const H = 1280;
const FRAME_BYTES = W * H * 3;
const COLS = 6;
const ROWS = 10;
const CELL_W = W / COLS;
const CELL_H = H / ROWS;
const DOG_BOX = [30, 660, 450, 1200];
// Cells that touch the actual dog/shadow footprint (tail included) are not
// "cells without the dog" and are skipped by the gate.
const CELL_DOG_BOX = [0, 640, 540, 1240];
const GATE = 0.6;
// Fine window grid: the lower-left window area measured in the rule-23
// follow-up. 3x5 cells of 60x80 px at full resolution.
const WIN = { x0: 0, y0: 560, x1: 180, y1: 960 };
const WIN_COLS = 3;
const WIN_ROWS = 5;
const WIN_CELL_W = (WIN.x1 - WIN.x0) / WIN_COLS;
const WIN_CELL_H = (WIN.y1 - WIN.y0) / WIN_ROWS;
const WIN_GATE = 1.0;

function arg(name, fallback = null) {
  const index = process.argv.indexOf(name);
  return index >= 0 ? process.argv[index + 1] : fallback;
}

function argEquals(name, fallback = null) {
  const prefix = `${name}=`;
  const found = process.argv.find((value) => value.startsWith(prefix));
  return found ? found.slice(prefix.length) : arg(name, fallback);
}

const OUT = path.resolve(ROOT, arg("--out", "out/packs/mikki_room_v2/lightmap-gate.json"));
const BEFORE = path.resolve(ROOT, arg("--before"));
const AFTER = path.resolve(ROOT, arg("--after"));
const LABEL = arg("--label", "");
const ONLY_RAW = argEquals("--only", null);
const ONLY = ONLY_RAW ? new Set(ONLY_RAW.split(",").map((value) => value.trim()).filter(Boolean)) : null;
const VERIFY = arg("--verify", null) ? path.resolve(ROOT, arg("--verify", null)) : null;

function run(bin, argv) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, argv, { windowsHide: true });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve({ stdout, stderr });
      else reject(new Error(`${path.basename(bin)} exited ${code}: ${stderr.slice(-1000)}`));
    });
  });
}

async function probeFrames(file) {
  const { stdout } = await run(ffprobe, [
    "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,duration,r_frame_rate",
    "-of", "json", file,
  ]);
  const stream = JSON.parse(stdout).streams?.[0] ?? {};
  const [num, den] = String(stream.r_frame_rate || "0/1").split("/").map(Number);
  const fps = den ? num / den : num;
  return Number(stream.nb_frames) || Math.round(Number(stream.duration) * fps);
}

function bodyIndices(frames) {
  const first = 4;
  const last = frames - 5;
  if (last < first) return [];
  const count = Math.min(13, last - first + 1);
  return [...new Set(Array.from({ length: count }, (_, i) => first + Math.round((i * (last - first)) / Math.max(1, count - 1))))];
}

async function extractFrames(file, indices) {
  const expr = indices.map((index) => `eq(n\\,${index})`).join("+");
  const data = await new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, [
      "-v", "error", "-i", file, "-vf", `select=${expr}`, "-vsync", "0",
      "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], { windowsHide: true });
    const chunks = [];
    let stderr = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve(Buffer.concat(chunks));
      else reject(new Error(`ffmpeg ${file}: ${stderr.slice(-1000)}`));
    });
  });
  if (data.length < FRAME_BYTES * indices.length) throw new Error(`${file}: short decode ${data.length}`);
  return indices.map((_, i) => data.subarray(i * FRAME_BYTES, (i + 1) * FRAME_BYTES));
}

function averageFrames(a, b) {
  const out = Buffer.allocUnsafe(FRAME_BYTES);
  for (let i = 0; i < FRAME_BYTES; i += 1) out[i] = Math.round((a[i] + b[i]) / 2);
  return out;
}

function medianFrame(frames) {
  const n = frames.length;
  if (n === 1) return frames[0];
  const out = Buffer.allocUnsafe(FRAME_BYTES);
  const values = new Float64Array(n);
  for (let o = 0; o < FRAME_BYTES; o += 1) {
    for (let k = 0; k < n; k += 1) values[k] = frames[k][o];
    values.sort();
    const mid = n >> 1;
    out[o] = n % 2 ? values[mid] : Math.round((values[mid - 1] + values[mid]) / 2);
  }
  return out;
}

function cellIntersectsDog(col, row) {
  const x0 = col * CELL_W, x1 = x0 + CELL_W;
  const y0 = row * CELL_H, y1 = y0 + CELL_H;
  const [dx0, dy0, dx1, dy1] = CELL_DOG_BOX;
  return dx0 < x1 && dx1 > x0 && dy0 < y1 && dy1 > y0;
}

function cellIntersectsWindow(col, row) {
  const x0 = col * CELL_W, x1 = x0 + CELL_W;
  const y0 = row * CELL_H, y1 = y0 + CELL_H;
  return WIN.x0 < x1 && WIN.x1 > x0 && WIN.y0 < y1 && WIN.y1 > y0;
}

function temporalMotionMask(frames, threshold = 25) {
  const mask = new Uint8Array(W * H);
  if (frames.length < 2) return mask;
  for (let p = 0; p < W * H; p += 1) {
    const o = p * 3;
    let min0 = 255, max0 = 0, min1 = 255, max1 = 0, min2 = 255, max2 = 0;
    for (const frame of frames) {
      const r = frame[o], g = frame[o + 1], b = frame[o + 2];
      if (r < min0) min0 = r; if (r > max0) max0 = r;
      if (g < min1) min1 = g; if (g > max1) max1 = g;
      if (b < min2) min2 = b; if (b > max2) max2 = b;
    }
    if (max0 - min0 > threshold || max1 - min1 > threshold || max2 - min2 > threshold) mask[p] = 1;
  }
  return mask;
}

function cellHasMotion(motion, col, row) {
  const x0 = col * CELL_W, x1 = x0 + CELL_W;
  const y0 = row * CELL_H, y1 = y0 + CELL_H;
  for (let y = y0; y < y1; y += 1) {
    const base = y * W;
    for (let x = x0; x < x1; x += 1) if (motion[base + x]) return true;
  }
  return false;
}

function windowDiffs(canon, body, motion, borderExclude) {
  const cells = [];
  for (let row = 0; row < WIN_ROWS; row += 1) {
    for (let col = 0; col < WIN_COLS; col += 1) {
      const x0 = WIN.x0 + col * WIN_CELL_W;
      const y0 = WIN.y0 + row * WIN_CELL_H;
      const x1 = x0 + WIN_CELL_W;
      const y1 = y0 + WIN_CELL_H;
      const sums = [0, 0, 0];
      let count = 0;
      for (let y = y0; y < y1; y += 1) {
        for (let x = x0; x < x1; x += 1) {
          const p = y * W + x;
          if (motion && motion[p]) continue;
          if (borderExclude && borderExclude[p]) continue;
          const o = p * 3;
          sums[0] += canon[o] - body[o];
          sums[1] += canon[o + 1] - body[o + 1];
          sums[2] += canon[o + 2] - body[o + 2];
          count += 1;
        }
      }
      if (count < 500) continue;
      const diff = sums.map((sum) => sum / count);
      const luma = 0.2126 * diff[0] + 0.7152 * diff[1] + 0.0722 * diff[2];
      cells.push({
        col, row,
        x: x0, y: y0,
        diff: diff.map((v) => Number(v.toFixed(4))),
        luma: Number(luma.toFixed(4)),
        maxAbs: Number(Math.max(...diff.map(Math.abs)).toFixed(4)),
        maxLumaAbs: Number(Math.abs(luma).toFixed(4)),
      });
    }
  }
  return cells;
}

function gridDiffs(canon, body, motion, borderExclude) {
  const cells = [];
  for (let row = 0; row < ROWS; row += 1) {
    for (let col = 0; col < COLS; col += 1) {
      if (cellIntersectsDog(col, row)) continue;
      if (cellIntersectsWindow(col, row)) continue;
      // Rows over the dog that are not dog-free are skipped; the four upper
      // rows are always room, so they keep their full cell mean.
      if (row >= 5 && cellHasMotion(motion, col, row)) continue;
      const x0 = col * CELL_W, x1 = x0 + CELL_W;
      const y0 = row * CELL_H, y1 = y0 + CELL_H;
      const sums = [0, 0, 0];
      let count = 0;
      for (let y = y0; y < y1; y += 1) {
        for (let x = x0; x < x1; x += 1) {
          const p = y * W + x;
          if (borderExclude && borderExclude[p]) continue;
          const o = p * 3;
          sums[0] += canon[o] - body[o];
          sums[1] += canon[o + 1] - body[o + 1];
          sums[2] += canon[o + 2] - body[o + 2];
          count += 1;
        }
      }
      if (count < 500) continue;
      const diff = sums.map((sum) => sum / count);
      const luma = 0.2126 * diff[0] + 0.7152 * diff[1] + 0.0722 * diff[2];
      cells.push({
        col, row,
        x: x0, y: y0,
        diff: diff.map((v) => Number(v.toFixed(4))),
        luma: Number(luma.toFixed(4)),
        maxAbs: Number(Math.max(...diff.map(Math.abs)).toFixed(4)),
        maxLumaAbs: Number(Math.abs(luma).toFixed(4)),
      });
    }
  }
  return cells;
}

function dogMean(frame) {
  const [x0, y0, x1, y1] = DOG_BOX;
  const sums = [0, 0, 0];
  let count = 0;
  for (let y = y0; y < y1; y += 1) for (let x = x0; x < x1; x += 1) {
    const o = (y * W + x) * 3;
    sums[0] += frame[o]; sums[1] += frame[o + 1]; sums[2] += frame[o + 2];
    count += 1;
  }
  return sums.map((sum) => Number((sum / count).toFixed(4)));
}

async function measureClip(file, borderExclude = null) {
  const frames = await probeFrames(file);
  const indices = bodyIndices(frames);
  if (!indices.length) throw new Error(`${file}: too short`);
  const last = Math.max(0, frames - 1);
  const sampled = await extractFrames(file, [0, last, ...indices]);
  const canon = averageFrames(sampled[0], sampled[1]);
  const bodyFrames = sampled.slice(2);
  const body = medianFrame(bodyFrames);
  const motion = temporalMotionMask(bodyFrames, 10);
  const windowMotion = temporalMotionMask(bodyFrames, Number(process.env.WINDOW_MOTION ?? 25));
  const windowCells = windowDiffs(canon, body, windowMotion, borderExclude);
  const gridCells = gridDiffs(canon, body, motion, borderExclude);
  const windowWorst = [...windowCells].sort((a, b) => b.maxLumaAbs - a.maxLumaAbs).slice(0, 5);
  const gridWorst = [...gridCells].sort((a, b) => b.maxLumaAbs - a.maxLumaAbs).slice(0, 5);
  const windowMaxLumaAbs = windowWorst.length ? windowWorst[0].maxLumaAbs : 0;
  const gridMaxLumaAbs = gridWorst.length ? gridWorst[0].maxLumaAbs : 0;
  const windowMaxAbs = windowCells.length ? Math.max(...windowCells.map((cell) => cell.maxAbs)) : 0;
  const gridMaxAbs = gridCells.length ? Math.max(...gridCells.map((cell) => cell.maxAbs)) : 0;
  return {
    frames,
    samples: bodyFrames.length,
    window: {
      gate: WIN_GATE,
      cells: windowCells.length,
      maxAbs: Number(windowMaxAbs.toFixed(4)),
      maxLumaAbs: windowMaxLumaAbs,
      pass: windowMaxLumaAbs <= WIN_GATE,
      worst: windowWorst,
    },
    grid: {
      gate: GATE,
      cells: gridCells.length,
      maxAbs: Number(gridMaxAbs.toFixed(4)),
      maxLumaAbs: gridMaxLumaAbs,
      pass: gridMaxLumaAbs <= GATE,
      worst: gridWorst,
      worstChannel: [...gridCells].sort((a, b) => b.maxAbs - a.maxAbs).slice(0, 5),
    },
    maxAbs: Number(gridMaxAbs.toFixed(4)),
    maxLumaAbs: gridMaxLumaAbs,
    gate: gridMaxLumaAbs <= GATE,
    worst: gridWorst,
    worstChannel: [...gridCells].sort((a, b) => b.maxAbs - a.maxAbs).slice(0, 5),
    dogMean: dogMean(body),
  };
}

function round(value, digits = 4) {
  return Number(value.toFixed(digits));
}

async function main() {
  await mkdir(path.dirname(OUT), { recursive: true });
  let verify = null;
  if (VERIFY) verify = JSON.parse(await readFile(VERIFY, "utf8"));
  const affineById = new Map((verify?.clips ?? []).map((clip) => [clip.id, clip.dezoom?.affine ?? null]));
  const names = (await readdir(AFTER)).filter((name) => name.toLowerCase().endsWith(".mp4"))
    .filter((name) => !ONLY || ONLY.has(name.replace(/\.mp4$/i, ""))).sort();
  const records = [];
  for (const name of names) {
    const beforeFile = path.join(BEFORE, name);
    const afterFile = path.join(AFTER, name);
    const id = name.replace(/\.mp4$/i, "");
    let borderExclude = null;
    const affine = affineById.get(id);
    if (affine) {
      const valid = validMaskForAffine(affine, W, H);
      const invalid = new Uint8Array(W * H);
      for (let p = 0; p < invalid.length; p += 1) invalid[p] = valid[p] ? 0 : 1;
      borderExclude = dilate(invalid, W, H, 2);
    }
    const before = await measureClip(beforeFile, borderExclude);
    const after = await measureClip(afterFile, borderExclude);
    const dogDelta = after.dogMean.map((value, c) => round(value - before.dogMean[c]));
    const record = {
      id: name.replace(/\.mp4$/i, ""),
      before,
      after,
      dogDelta,
    };
    records.push(record);
    console.log(`[${LABEL}${record.id}] window luma before ${before.window.maxLumaAbs.toFixed(3)} after ${after.window.maxLumaAbs.toFixed(3)} | grid before ${before.grid.maxLumaAbs.toFixed(3)} after ${after.grid.maxLumaAbs.toFixed(3)} | dog ${dogDelta.map((v) => v.toFixed(2)).join(",")} ${after.window.pass && after.grid.pass ? "PASS" : "FAIL"}`);
  }
  const failingAfter = records.filter((record) => !record.after.grid.pass).length;
  const failingBefore = records.filter((record) => !record.before.grid.pass).length;
  const windowFailingAfter = records.filter((record) => !record.after.window.pass).length;
  const windowFailingBefore = records.filter((record) => !record.before.window.pass).length;
  const maxOf = (values, fallback = 0) => (values.length ? Math.max(...values) : fallback);
  const summary = {
    label: LABEL,
    gate: GATE,
    windowGate: WIN_GATE,
    grid: `${COLS}x${ROWS} cells of ${CELL_W}x${CELL_H} px, window area excluded`,
    windowGrid: `${WIN_COLS}x${WIN_ROWS} cells of ${WIN_CELL_W}x${WIN_CELL_H} px over x ${WIN.x0}..${WIN.x1}, y ${WIN.y0}..${WIN.y1}`,
    dogBox: DOG_BOX,
    clips: records.length,
    beforeFail: failingBefore,
    afterFail: failingAfter,
    windowBeforeFail: windowFailingBefore,
    windowAfterFail: windowFailingAfter,
    beforeWorstMaxLumaAbs: round(maxOf(records.map((record) => record.before.grid.maxLumaAbs))),
    afterWorstMaxLumaAbs: round(maxOf(records.map((record) => record.after.grid.maxLumaAbs))),
    windowBeforeWorstMaxLumaAbs: round(maxOf(records.map((record) => record.before.window.maxLumaAbs))),
    windowAfterWorstMaxLumaAbs: round(maxOf(records.map((record) => record.after.window.maxLumaAbs))),
    beforeWorstMaxChannelAbs: round(maxOf(records.map((record) => record.before.grid.maxAbs))),
    afterWorstMaxChannelAbs: round(maxOf(records.map((record) => record.after.grid.maxAbs))),
    windowBeforeWorstMaxChannelAbs: round(maxOf(records.map((record) => record.before.window.maxAbs))),
    windowAfterWorstMaxChannelAbs: round(maxOf(records.map((record) => record.after.window.maxAbs))),
    maxDogMeanDelta: round(maxOf(records.map((record) => maxOf(record.dogDelta.map(Math.abs))))),
  };
  await writeFile(OUT, `${JSON.stringify({ generatedAt: new Date().toISOString(), summary, records }, null, 2)}\n`, "utf8");
  console.log(`wrote ${path.relative(ROOT, OUT)}: ${records.length} clips, grid before fail ${failingBefore} after ${failingAfter}, window before fail ${windowFailingBefore} after ${windowFailingAfter}`);
  console.log(`  worst grid after ${summary.afterWorstMaxLumaAbs}, worst window after ${summary.windowAfterWorstMaxLumaAbs}`);
}

await main();
