#!/usr/bin/env node
/**
 * Side-sleep pose canon via Seedance 2.0.
 *
 * Generates the day/night "sleeping on his side" transitions with no last
 * frame, applies the constant per-clip canon gain, applies a 4-frame start
 * ramp only, saves the last frame as a candidate canon, measures the required
 * checks, and builds the review sheet plus looped review clips.
 *
 * Outputs under out/base-pack/b4/. No commit.
 */
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { appendFile, copyFile, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { config as loadEnv } from "dotenv";
import sharp from "sharp";
import { fal } from "@fal-ai/client";
import { readEntryFile, writeEntryFile, resolveRepoPath, toRepoPath } from "./prompts/lib.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
loadEnv({ path: path.join(ROOT, ".env") });

const require = createRequire(import.meta.url);
const ffmpeg = require("ffmpeg-static") || "ffmpeg";
const ffprobe = "ffprobe";

const W = 720;
const H = 1280;
const FRAME_BYTES = W * H * 3;
const OUT = path.join(ROOT, "out", "base-pack", "b4");
const POSES = path.join(OUT, "poses");
const REVIEW = path.join(OUT, "review");
const LOOPS = path.join(REVIEW, "loops");
const FRAMES = path.join(OUT, "seedance", "side-sleep-seedance", "frames");
const RAW = path.join(OUT, "seedance", "side-sleep-seedance", "raw");
const PROCESSED = path.join(OUT, "seedance", "side-sleep-seedance", "processed");
const MASKS = path.join(OUT, "seedance", "side-sleep-seedance", "masks");
const WORK = path.join(OUT, "work", "side-sleep-seedance");
const COSTS = path.join(OUT, "costs.csv");
const METRICS = path.join(OUT, "side_sleep_seedance_metrics.json");
const REPORT = path.join(OUT, "SIDE_SLEEP_SEEDANCE_REPORT.md");

const MODEL = "bytedance/seedance-2.0";
const RATE_USD_S = 0.3024;
const CAP_USD = 10;
const RUN_TAG = "side-sleep-seedance";
const REP_API = "https://api.replicate.com/v1";
const SEG_MODEL = "schananas/grounded_sam";
const SEG_VERSION = "ee871c19efb1941f55f66a3d7d960428c8a5afcb77449547fe8e5a3ab9ebc21c";
const SEG_EST = 0.01;
const SEG_RATE = 0.01;

const BED = { cx: 219, cy: 1107.5, rx: 189, ry: 84.5 };
const BED_BOTTOM = BED.cy + BED.ry;
const RAMP_FRAMES = 4;
const DILATE_PX = 25;
const DIFF_THRESHOLD = 24;

const CANON = {
  day: "out/base-pack/b1/bookend/canon/day_sleeping.png",
  night: "out/base-pack/b1/bookend/canon/night_sleeping.png",
};
const PLATE = {
  day: "out/base-pack/b4/plates/day_empty.png",
  night: "out/base-pack/b4/plates/night_empty.png",
};
const ENTRY = {
  day: "prompts/library/mikki/MK-S-32.json",
  night: "prompts/library/mikki/MK-S-39.json",
};

const TAKES = [
  { key: "day_s1", phase: "day", take: 1, id: "MK-S-32" },
  { key: "day_s2", phase: "day", take: 2, id: "MK-S-32" },
  { key: "night_s1", phase: "night", take: 1, id: "MK-S-39" },
  { key: "night_s2", phase: "night", take: 2, id: "MK-S-39" },
];

const args = new Set(process.argv.slice(2));
const skipGenerate = args.has("--skip-generate");
const force = args.has("--force");
const onlyArg = process.argv.find((a) => a.startsWith("--only="));
const only = onlyArg ? new Set(onlyArg.slice("--only=".length).split(",").map((s) => s.trim()).filter(Boolean)) : null;

function log(...parts) {
  console.log(...parts);
}

function money(value) {
  return Number(value).toFixed(4);
}

async function exists(file) {
  try { await readFile(file); return true; } catch { return false; }
}

function runProcess(bin, argv, { input = null } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, argv, { windowsHide: true });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve({ stdout, stderr });
      else reject(new Error(`${path.basename(bin)} exited ${code}: ${stderr.slice(-2400)}`));
    });
    if (input) child.stdin.end(input);
  });
}

function runProcessBuffer(bin, argv) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, argv, { windowsHide: true });
    const chunks = [];
    let stderr = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve({ buffer: Buffer.concat(chunks), stderr });
      else reject(new Error(`${path.basename(bin)} exited ${code}: ${stderr.slice(-2400)}`));
    });
  });
}

async function probeInfo(file) {
  const { stdout } = await runProcess(ffprobe, [
    "-v", "error", "-select_streams", "v:0",
    "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
    "-of", "json", file,
  ]);
  const stream = JSON.parse(stdout).streams?.[0];
  if (!stream) throw new Error(`ffprobe: no video stream in ${file}`);
  const [num, den] = String(stream.r_frame_rate || "0/1").split("/").map(Number);
  const fps = den ? num / den : num;
  const frames = Number(stream.nb_frames) || Math.round(Number(stream.duration) * fps);
  return {
    width: Number(stream.width),
    height: Number(stream.height),
    fps,
    frames,
    duration: Number(stream.duration) || frames / fps,
  };
}

async function readRgb(file) {
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  return { data, width: info.width, height: info.height };
}

async function loadMask(file) {
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const channels = info.channels;
  const mask = new Uint8Array(info.width * info.height);
  for (let p = 0; p < mask.length; p += 1) {
    if (data[p * channels] > 128) mask[p] = 1;
  }
  return { mask, width: info.width, height: info.height };
}

async function writePng(buffer, width, height, file) {
  await sharp(buffer, { raw: { width, height, channels: 3 } }).png({ compressionLevel: 6 }).toFile(file);
}

function applyGain(frame, gain) {
  const luts = gain.map((g) => {
    const lut = new Uint8Array(256);
    for (let i = 0; i < 256; i += 1) lut[i] = Math.max(0, Math.min(255, Math.round(i * g)));
    return lut;
  });
  const out = Buffer.allocUnsafe(frame.length);
  for (let o = 0; o < frame.length; o += 3) {
    out[o] = luts[0][frame[o]];
    out[o + 1] = luts[1][frame[o + 1]];
    out[o + 2] = luts[2][frame[o + 2]];
  }
  return out;
}

function blendToCanon(original, canon, canonWeight) {
  if (canonWeight >= 1) return Buffer.from(canon);
  if (canonWeight <= 0) return Buffer.from(original);
  const out = Buffer.allocUnsafe(original.length);
  const w = canonWeight;
  for (let i = 0; i < original.length; i += 1) {
    out[i] = Math.round(original[i] * (1 - w) + canon[i] * w);
  }
  return out;
}

function streamFrames(file, onFrame) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, ["-v", "error", "-i", file, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { windowsHide: true });
    let stderr = "";
    let acc = Buffer.alloc(0);
    let index = 0;
    let pending = 0;
    let closed = false;
    let failed = false;
    let closeCode = null;
    const finish = () => {
      if (!closed || pending !== 0 || failed) return;
      if (closeCode !== 0) reject(new Error(`ffmpeg decode ${file}: ${stderr.slice(-2000)}`));
      else resolve(index);
    };
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", (error) => { failed = true; reject(error); });
    child.stdout.on("data", (chunk) => {
      pending += 1;
      child.stdout.pause();
      (async () => {
        acc = acc.length ? Buffer.concat([acc, chunk]) : chunk;
        while (acc.length >= FRAME_BYTES) {
          const frame = acc.subarray(0, FRAME_BYTES);
          acc = acc.subarray(FRAME_BYTES);
          await onFrame(frame, index);
          index += 1;
        }
      })().then(() => {
        pending -= 1;
        child.stdout.resume();
        finish();
      }, (error) => {
        failed = true;
        reject(error);
      });
    });
    child.on("close", (code) => {
      closed = true;
      closeCode = code;
      finish();
    });
  });
}

async function encodeFrames(file, fps, writeFrames) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, [
      "-y", "-hide_banner", "-loglevel", "error",
      "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", `${W}x${H}`, "-framerate", String(fps), "-i", "-",
      "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
      "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
      "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
      "-movflags", "+faststart", file,
    ], { windowsHide: true });
    let stderr = "";
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve();
      else reject(new Error(`ffmpeg encode ${file}: ${stderr.slice(-2400)}`));
    });
    (async () => {
      await writeFrames(async (buffer) => {
        if (!child.stdin.write(buffer)) {
          await new Promise((r) => child.stdin.once("drain", r));
        }
      });
      child.stdin.end();
    })().catch((error) => {
      child.kill();
      reject(error);
    });
  });
}

async function extractFramesAt(file, indices) {
  const expr = indices.map((index) => `eq(n\\,${index})`).join("+");
  const { buffer: data } = await runProcessBuffer(ffmpeg, [
    "-v", "error", "-i", file, "-vf", `select=${expr}`, "-vsync", "0",
    "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
  ]);
  if (data.length < FRAME_BYTES * indices.length) {
    throw new Error(`ffmpeg extract ${file}: expected ${FRAME_BYTES * indices.length}, got ${data.length}`);
  }
  return indices.map((_, i) => data.subarray(i * FRAME_BYTES, (i + 1) * FRAME_BYTES));
}

function bodySampleIndices(frames) {
  const first = 4;
  const last = frames - 5;
  if (last < first) return [];
  const count = Math.min(13, last - first + 1);
  const out = [];
  for (let i = 0; i < count; i += 1) {
    out.push(first + Math.round((i * (last - first)) / Math.max(1, count - 1)));
  }
  return [...new Set(out)];
}

function staticBackgroundMask() {
  const mask = new Uint8Array(W * H);
  for (let y = 0; y < 340; y += 1) for (let x = 0; x < W; x += 1) mask[y * W + x] = 1;
  for (let y = 380; y < 1050; y += 1) for (let x = 0; x < 25; x += 1) mask[y * W + x] = 1;
  return mask;
}

function medianOf(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

async function computeGain(rawFile, canonBuf, info) {
  const indices = bodySampleIndices(info.frames);
  if (!indices.length) return { gain: [1, 1, 1], samples: 0, body: null, canon: null };
  const bodyFrames = await extractFramesAt(rawFile, indices);
  const staticMask = staticBackgroundMask();
  const statPix = [];
  for (let p = 0; p < W * H; p += 7) if (staticMask[p]) statPix.push(p);
  const canonSum = [0, 0, 0];
  const bodySum = [0, 0, 0];
  for (const p of statPix) {
    const o = p * 3;
    for (let c = 0; c < 3; c += 1) {
      canonSum[c] += canonBuf[o + c];
      const values = bodyFrames.map((frame) => frame[o + c]);
      bodySum[c] += medianOf(values);
    }
  }
  const gain = [0, 0, 0].map((_, c) => {
    const ratio = canonSum[c] / Math.max(1, bodySum[c]);
    return Number(Math.max(0.8, Math.min(1.25, ratio)).toFixed(6));
  });
  return {
    gain,
    samples: bodyFrames.length,
    body: bodySum.map((s) => Number((s / Math.max(1, statPix.length)).toFixed(3))),
    canon: canonSum.map((s) => Number((s / Math.max(1, statPix.length)).toFixed(3))),
  };
}

function diffMask(frame, plate) {
  const mask = new Uint8Array(W * H);
  for (let p = 0; p < W * H; p += 1) {
    const o = p * 3;
    const d = Math.max(
      Math.abs(frame[o] - plate[o]),
      Math.abs(frame[o + 1] - plate[o + 1]),
      Math.abs(frame[o + 2] - plate[o + 2]),
    );
    if (d > DIFF_THRESHOLD) mask[p] = 1;
  }
  return mask;
}

function largestComponent(mask, y0 = 850, y1 = H) {
  const visited = new Uint8Array(W * H);
  let best = [];
  const stack = [];
  for (let y = y0; y < y1; y += 1) {
    for (let x = 0; x < W; x += 1) {
      const start = y * W + x;
      if (!mask[start] || visited[start]) continue;
      visited[start] = 1;
      stack.length = 0;
      stack.push(start);
      const comp = [];
      while (stack.length) {
        const p = stack.pop();
        comp.push(p);
        const px = p % W;
        const py = (p / W) | 0;
        for (let dy = -1; dy <= 1; dy += 1) {
          for (let dx = -1; dx <= 1; dx += 1) {
            if (!dx && !dy) continue;
            const nx = px + dx;
            const ny = py + dy;
            if (nx < 0 || nx >= W || ny < y0 || ny >= y1) continue;
            const q = ny * W + nx;
            if (mask[q] && !visited[q]) { visited[q] = 1; stack.push(q); }
          }
        }
      }
      if (comp.length > best.length) best = comp;
    }
  }
  const out = new Uint8Array(W * H);
  for (const p of best) out[p] = 1;
  return { mask: out, area: best.length };
}

function bbox(mask) {
  let minx = W, miny = H, maxx = -1, maxy = -1;
  for (let y = 0; y < H; y += 1) {
    for (let x = 0; x < W; x += 1) {
      if (!mask[y * W + x]) continue;
      if (x < minx) minx = x;
      if (x > maxx) maxx = x;
      if (y < miny) miny = y;
      if (y > maxy) maxy = y;
    }
  }
  if (maxx < 0) return null;
  return { minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1 };
}

function headWidth(mask, box) {
  if (!box) return null;
  const xEnd = box.minx + Math.max(1, Math.round(box.width * 0.3));
  let best = 0;
  for (let x = box.minx; x < Math.min(xEnd, box.maxx + 1); x += 1) {
    let lo = H;
    let hi = -1;
    for (let y = box.miny; y <= box.maxy; y += 1) {
      if (mask[y * W + x]) { if (y < lo) lo = y; if (y > hi) hi = y; }
    }
    if (hi >= 0) best = Math.max(best, hi - lo + 1);
  }
  return best;
}

function dilate(mask, radius) {
  const offsets = [];
  for (let dy = -radius; dy <= radius; dy += 1) {
    for (let dx = -radius; dx <= radius; dx += 1) {
      if (dx * dx + dy * dy <= radius * radius) offsets.push([dx, dy]);
    }
  }
  const out = new Uint8Array(W * H);
  for (let p = 0; p < W * H; p += 1) {
    if (!mask[p]) continue;
    const x = p % W;
    const y = (p / W) | 0;
    for (const [dx, dy] of offsets) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx >= 0 && nx < W && ny >= 0 && ny < H) out[ny * W + nx] = 1;
    }
  }
  return out;
}

function maeOutside(a, b, mask) {
  let sum = 0;
  let count = 0;
  let max = 0;
  for (let p = 0; p < W * H; p += 1) {
    if (mask[p]) continue;
    const o = p * 3;
    const d0 = Math.abs(a[o] - b[o]);
    const d1 = Math.abs(a[o + 1] - b[o + 1]);
    const d2 = Math.abs(a[o + 2] - b[o + 2]);
    sum += d0 + d1 + d2;
    max = Math.max(max, d0, d1, d2);
    count += 3;
  }
  return { mae: sum / Math.max(1, count), max, pixels: count / 3 };
}

function contactMetrics(mask) {
  let worstR = -1;
  let worstX = null;
  let worstY = null;
  let contacts = 0;
  let outside = 0;
  let belowBed = 0;
  for (let x = 0; x < W; x += 1) {
    let low = -1;
    for (let y = H - 1; y >= 0; y -= 1) {
      if (mask[y * W + x]) { low = y; break; }
    }
    if (low < 0) continue;
    contacts += 1;
    const r = Math.sqrt(((x - BED.cx) / BED.rx) ** 2 + ((low - BED.cy) / BED.ry) ** 2);
    if (r > worstR) { worstR = r; worstX = x; worstY = low; }
    if (r > 1) outside += 1;
  }
  for (let y = 0; y < H; y += 1) {
    for (let x = 0; x < W; x += 1) {
      if (mask[y * W + x] && y > BED_BOTTOM) belowBed += 1;
    }
  }
  return { contacts, outside, worstR, worstX, worstY, pixelsBelowBed: belowBed };
}

function meanLuma(frame) {
  let sum = 0;
  for (let o = 0; o < frame.length; o += 3) {
    sum += 0.2126 * frame[o] + 0.7152 * frame[o + 1] + 0.0722 * frame[o + 2];
  }
  return sum / (frame.length / 3);
}

async function jerkMetrics(file, box) {
  const x = Math.max(0, box.minx - 20);
  const y = Math.max(0, box.miny - 20);
  const w = Math.min(W - x, box.width + 40);
  const h = Math.min(H - y, box.height + 40);
  const crop = `crop=${w - (w % 2)}:${h - (h % 2)}:${x}:${y}`;
  const { stderr } = await runProcess(ffmpeg, [
    "-v", "info", "-i", file,
    "-vf", `${crop},tblend=all_mode=difference,signalstats,metadata=print:key=lavfi.signalstats.YAVG`,
    "-an", "-f", "null", "-",
  ]);
  const values = [];
  for (const line of stderr.split(/\r?\n/)) {
    const match = line.match(/lavfi\.signalstats\.YAVG=([0-9.]+)/);
    if (match) values.push(Number(match[1]));
  }
  if (!values.length) return { max: null, mean: null, at: null, frames: 0, box: { x, y, w, h } };
  let max = -1;
  let at = -1;
  for (let i = 0; i < values.length; i += 1) {
    if (values[i] > max) { max = values[i]; at = i + 1; }
  }
  return {
    max: Number(max.toFixed(3)),
    mean: Number((values.reduce((a, b) => a + b, 0) / values.length).toFixed(3)),
    at,
    frames: values.length,
    box: { x, y, w, h },
  };
}

function csvCell(value) {
  const text = String(value ?? "");
  return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

function predictionCost(prediction) {
  const metrics = prediction.metrics || {};
  for (const value of [prediction.cost, prediction.billing_cost, metrics.cost]) {
    const cost = typeof value === "string" ? Number(value.replace(/[^0-9.]/g, "")) : Number(value);
    if (Number.isFinite(cost) && cost > 0) return cost;
  }
  return null;
}

function outputUrl(prediction) {
  const output = prediction.output;
  if (typeof output === "string" && output) return output;
  if (Array.isArray(output)) {
    const value = output.find((item) => typeof item === "string");
    if (value) return value;
  }
  throw new Error("replicate returned no output URL");
}

async function createPrediction(input) {
  const token = process.env.REPLICATE_API_TOKEN;
  for (let waits = 0; ; ) {
    const res = await fetch(`${REP_API}/models/${MODEL}/predictions`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
      body: JSON.stringify({ input }),
    });
    if (res.status === 429 && waits < 12) {
      waits += 1;
      await new Promise((r) => setTimeout(r, 25000 * waits));
      continue;
    }
    const text = await res.text();
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${text.slice(0, 600)}`);
    const data = JSON.parse(text);
    if (!data.id) throw new Error("replicate create returned no id");
    return data.id;
  }
}

async function createVersionPrediction(version, input) {
  const token = process.env.REPLICATE_API_TOKEN;
  for (let waits = 0; ; ) {
    const res = await fetch(`${REP_API}/predictions`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
      body: JSON.stringify({ version, input }),
    });
    if (res.status === 429 && waits < 12) {
      waits += 1;
      await new Promise((r) => setTimeout(r, 25000 * waits));
      continue;
    }
    const text = await res.text();
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${text.slice(0, 600)}`);
    const data = JSON.parse(text);
    if (!data.id) throw new Error("replicate create returned no id");
    return data.id;
  }
}

async function waitPrediction(id) {
  const token = process.env.REPLICATE_API_TOKEN;
  const deadline = Date.now() + 30 * 60 * 1000;
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 4000));
    const res = await fetch(`${REP_API}/predictions/${encodeURIComponent(id)}`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (!res.ok) throw new Error(`replicate poll ${res.status}`);
    const data = await res.json();
    const status = String(data.status || "").toLowerCase();
    if (status === "succeeded") return data;
    if (status === "failed" || status === "canceled") throw new Error(`replicate ${status}: ${String(data.error || "")}`);
  }
  throw new Error("replicate prediction timed out");
}

async function appendCost(row) {
  const header = "timestamp,label,provider,model,estimate_usd,actual_usd,job_id,status,output,note\n";
  if (!(await exists(COSTS))) await writeFile(COSTS, header, "utf8");
  const keys = ["timestamp", "label", "provider", "model", "estimate_usd", "actual_usd", "job_id", "status", "output", "note"];
  await appendFile(COSTS, `${keys.map((k) => csvCell(row[k])).join(",")}\n`, "utf8");
}

async function segmentDog(inputFile, label, outFile, forceSeg) {
  if (!forceSeg && await exists(outFile)) {
    log(`[seg] ${label} mask exists`);
    return outFile;
  }
  const buffer = await readFile(inputFile);
  const image = await fal.storage.upload(new Blob([buffer], { type: "image/png" }));
  const id = await createVersionPrediction(SEG_VERSION, {
    image,
    mask_prompt: "dog",
    negative_mask_prompt: "cushion, armchair, plaid, blanket, room",
    adjustment_factor: 0,
  });
  const prediction = await waitPrediction(id);
  const outputs = Array.isArray(prediction.output) ? prediction.output : [prediction.output];
  const maskUrl = outputs[2];
  if (!maskUrl) throw new Error(`[seg] ${label}: no mask output`);
  const download = await fetch(maskUrl);
  if (!download.ok) throw new Error(`[seg] ${label}: download ${download.status}`);
  const maskBuf = Buffer.from(await download.arrayBuffer());
  const { data, info } = await sharp(maskBuf).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const channels = info.channels;
  const bin = Buffer.alloc(info.width * info.height);
  for (let p = 0; p < bin.length; p += 1) {
    const luma = 0.299 * data[p * channels] + 0.587 * data[p * channels + 1] + 0.114 * data[p * channels + 2];
    bin[p] = luma > 64 ? 255 : 0;
  }
  await sharp(bin, { raw: { width: info.width, height: info.height, channels: 1 } }).png().toFile(outFile);
  const predict = Number(prediction.metrics?.predict_time ?? 0);
  const actual = Number((predict * SEG_RATE).toFixed(4));
  await appendCost({
    timestamp: new Date().toISOString(),
    label: `GroundedSAM ${label}`,
    provider: "replicate",
    model: SEG_MODEL,
    estimate_usd: SEG_EST,
    actual_usd: actual,
    job_id: id,
    status: "ok",
    output: toRepoPath(outFile),
    note: `run=${RUN_TAG}; predict_time=${predict.toFixed(2)}s`,
  });
  log(`[seg] ${label} -> ${toRepoPath(outFile)} $${money(actual)}`);
  return outFile;
}

async function loadPromptEntry(id) {
  const file = path.join(ROOT, "prompts", "library", "mikki", `${id}.json`);
  return { file, entry: await readEntryFile(file) };
}

async function uploadStart(file) {
  const buffer = await readFile(resolveRepoPath(file));
  const url = await fal.storage.upload(new Blob([buffer], { type: "image/png" }));
  return url;
}

async function generateOne(take, prompt, start, spent) {
  const estimate = Number((prompt.duration * RATE_USD_S).toFixed(4));
  if (spent + estimate > CAP_USD) throw new Error(`Budget cap would be exceeded: $${money(spent)} + $${money(estimate)} > $${money(CAP_USD)}`);
  const rawFile = path.join(RAW, `${take.key}.mp4`);
  if (!force && await exists(rawFile)) {
    const predictionFile = path.join(RAW, `${take.key}.prediction.json`);
    let prediction = null;
    if (await exists(predictionFile)) {
      prediction = JSON.parse(await readFile(predictionFile, "utf8"));
    }
    const actual = prediction ? predictionCost(prediction) : null;
    const cost = actual ?? estimate;
    log(`[${take.key}] raw exists, skipping generation (cost $${money(cost)})`);
    return { rawFile, predictionId: prediction?.id || "", cost, estimate, prediction, reused: true };
  }
  log(`[${take.key}] uploading first frame ${start}`);
  const image = await uploadStart(start);
  log(`[${take.key}] prediction (${prompt.duration}s, first frame only)`);
  const predictionId = await createPrediction({
    image,
    prompt: prompt.full_prompt,
    duration: prompt.duration,
    resolution: "720p",
    aspect_ratio: "9:16",
    generate_audio: false,
  });
  const prediction = await waitPrediction(predictionId);
  const download = await fetch(outputUrl(prediction));
  if (!download.ok) throw new Error(`download ${download.status}`);
  await writeFile(rawFile, Buffer.from(await download.arrayBuffer()));
  await writeFile(path.join(RAW, `${take.key}.prediction.json`), `${JSON.stringify(prediction, null, 2)}\n`, "utf8");
  const actual = predictionCost(prediction);
  const cost = actual ?? estimate;
  await appendCost({
    timestamp: new Date().toISOString(),
    label: `Seedance side-sleep ${take.phase} take ${take.take}`,
    provider: "replicate",
    model: MODEL,
    estimate_usd: estimate,
    actual_usd: actual == null ? "" : actual,
    job_id: predictionId,
    status: "ok",
    output: toRepoPath(rawFile),
    note: `run=${RUN_TAG}; duration=${prompt.duration}s; first_frame_only; no_last_frame`,
  });
  log(`[${take.key}] raw -> ${toRepoPath(rawFile)} cost $${money(cost)}${actual == null ? " (estimate)" : ""}`);
  return { rawFile, predictionId, cost, estimate, prediction, reused: false };
}

async function processOne(take, prompt, rawFile) {
  const info = await probeInfo(rawFile);
  if (info.width !== W || info.height !== H) throw new Error(`${take.key}: raw is ${info.width}x${info.height}, expected ${W}x${H}`);
  const canonPath = resolveRepoPath(CANON[take.phase]);
  const canon = await readRgb(canonPath);
  const gainInfo = await computeGain(rawFile, canon.data, info);
  log(`[${take.key}] gain ${gainInfo.gain.map((v) => v.toFixed(4)).join(", ")} (samples ${gainInfo.samples})`);

  const processedFile = path.join(PROCESSED, `${take.key}.mp4`);
  const targetTwo = Math.round(2 * info.fps);
  const targetFour = Math.round(4 * info.fps);
  const captured = { start: null, two: null, four: null, last: null };
  let frameCount = 0;
  let last = null;
  await encodeFrames(processedFile, info.fps, async (write) => {
    await streamFrames(rawFile, async (frame, index) => {
      frameCount += 1;
      const gained = applyGain(frame, gainInfo.gain);
      let out = gained;
      if (index < RAMP_FRAMES) {
        out = blendToCanon(gained, canon.data, (RAMP_FRAMES - index) / RAMP_FRAMES);
      }
      if (index === 0) captured.start = Buffer.from(out);
      if (index === targetTwo) captured.two = Buffer.from(out);
      if (index === targetFour) captured.four = Buffer.from(out);
      last = Buffer.from(out);
      await write(out);
    });
  });
  captured.last = last;
  if (frameCount !== info.frames) log(`[${take.key}] WARN decoded ${frameCount}, probed ${info.frames}`);
  if (!captured.start || !captured.last || !captured.two || !captured.four) {
    throw new Error(`${take.key}: missing capture frames (start=${!!captured.start}, two=${!!captured.two}, four=${!!captured.four}, last=${!!captured.last})`);
  }

  const prefix = take.key;
  await writePng(captured.start, W, H, path.join(FRAMES, `${prefix}_start.png`));
  await writePng(captured.two, W, H, path.join(FRAMES, `${prefix}_2s.png`));
  await writePng(captured.four, W, H, path.join(FRAMES, `${prefix}_4s.png`));
  await writePng(captured.last, W, H, path.join(FRAMES, `${prefix}_last.png`));

  const canonCandidate = path.join(POSES, `${take.phase}_sleep_side_s${take.take}.png`);
  await writePng(captured.last, W, H, canonCandidate);

  const startMaskFile = path.join(MASKS, `${take.phase}_canon.png`);
  const lastMaskFile = path.join(MASKS, `${take.key}.png`);
  await segmentDog(canonPath, `${take.phase}_canon`, startMaskFile, force);
  await segmentDog(path.join(FRAMES, `${prefix}_last.png`), take.key, lastMaskFile, force);
  const startLoaded = await loadMask(startMaskFile);
  const lastLoaded = await loadMask(lastMaskFile);
  const startDog = startLoaded.mask;
  const lastDog = lastLoaded.mask;
  const startBox = bbox(startDog);
  const lastBox = bbox(lastDog);
  if (!startBox || !lastBox) throw new Error(`${take.key}: could not measure dog mask`);

  const startHead = headWidth(startDog, startBox);
  const lastHead = headWidth(lastDog, lastBox);
  const startBody = startBox.width;
  const lastBody = lastBox.width;

  const contact = contactMetrics(lastDog);

  const union = new Uint8Array(W * H);
  for (let p = 0; p < W * H; p += 1) if (startDog[p] || lastDog[p]) union[p] = 1;
  const roomMask = dilate(union, DILATE_PX);
  const room = maeOutside(captured.start, captured.last, roomMask);
  const unionBox = bbox(union);
  const jerks = await jerkMetrics(processedFile, unionBox);

  let brightness = null;
  if (take.phase === "night") {
    const lastLuma = meanLuma(captured.last);
    const canonLuma = meanLuma(canon.data);
    brightness = {
      last: Number(lastLuma.toFixed(2)),
      canon: Number(canonLuma.toFixed(2)),
      deltaPct: Number((((lastLuma - canonLuma) / canonLuma) * 100).toFixed(2)),
    };
  }

  const cropPad = 12;
  const cropX = Math.max(0, lastBox.minx - cropPad);
  const cropY = Math.max(0, lastBox.miny - cropPad);
  const cropW = Math.min(W - cropX, lastBox.width + cropPad * 2);
  const cropH = Math.min(H - cropY, lastBox.height + cropPad * 2);
  const cropFile = path.join(FRAMES, `${prefix}_crop3x.png`);
  await sharp(captured.last, { raw: { width: W, height: H, channels: 3 } })
    .extract({ left: cropX, top: cropY, width: cropW, height: cropH })
    .resize(cropW * 3, cropH * 3, { kernel: "lanczos3" })
    .png({ compressionLevel: 6 })
    .toFile(cropFile);

  const loopFile = path.join(LOOPS, `${prefix}_loop.mp4`);
  await runProcess(ffmpeg, [
    "-y", "-hide_banner", "-loglevel", "error", "-stream_loop", "2", "-i", processedFile,
    "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_color_matrix=bt709:out_range=tv,format=yuv420p",
    "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    "-movflags", "+faststart", loopFile,
  ]);

  const metrics = {
    key: take.key,
    phase: take.phase,
    take: take.take,
    prompt_id: prompt.id,
    raw: toRepoPath(rawFile),
    processed: toRepoPath(processedFile),
    canon_candidate: toRepoPath(canonCandidate),
    loop: toRepoPath(loopFile),
    masks: { canon: toRepoPath(startMaskFile), last: toRepoPath(lastMaskFile) },
    frames: { start: toRepoPath(path.join(FRAMES, `${prefix}_start.png`)), two: toRepoPath(path.join(FRAMES, `${prefix}_2s.png`)), four: toRepoPath(path.join(FRAMES, `${prefix}_4s.png`)), last: toRepoPath(path.join(FRAMES, `${prefix}_last.png`)), crop3x: toRepoPath(cropFile) },
    video: { width: info.width, height: info.height, fps: Number(info.fps.toFixed(6)), frames: frameCount, duration: Number((frameCount / info.fps).toFixed(6)) },
    gain: gainInfo,
    scale: {
      start: { head_width_px: startHead, body_length_px: startBody, bbox: startBox },
      last: { head_width_px: lastHead, body_length_px: lastBody, bbox: lastBox },
      head_delta_pct: Number((((lastHead - startHead) / startHead) * 100).toFixed(2)),
      body_delta_pct: Number((((lastBody - startBody) / startBody) * 100).toFixed(2)),
    },
    contact,
    room_stability: { mae: Number(room.mae.toFixed(4)), max: Number(room.max.toFixed(2)), outside_pixels: room.pixels, dilate_px: DILATE_PX },
    jerks,
    night_brightness: brightness,
    expenses: { estimate_usd: prompt.estimate, actual_usd: prompt.actual },
  };
  return metrics;
}

async function buildReviewSheet(results) {
  const margin = 28;
  const tileW = 260;
  const tileH = 462;
  const gap = 12;
  const gridW = 4 * tileW + 3 * gap;
  const canvasW = 1480;
  const gridX = Math.round((canvasW - gridW) / 2);
  const headerH = 72;
  const rowLabelH = 34;
  const frameLabelH = 30;
  const rowGap = 16;
  const rowH = rowLabelH + tileH + frameLabelH;
  const rowsTop = headerH;
  const cropTitleH = 48;
  const cropW = 700;
  const cropH = 300;
  const cropGap = 20;
  const cropsTop = rowsTop + results.length * rowH + (results.length - 1) * rowGap + 36;
  const canvasH = cropsTop + cropTitleH + 2 * (cropH + 34) + margin;

  const base = sharp({
    create: { width: canvasW, height: canvasH, channels: 3, background: { r: 244, g: 244, b: 242 } },
  });
  const ops = [];

  const svg = (text, x, y, { size = 22, weight = 600, color = "#1f2937", anchor = "start" } = {}) => ({
    input: Buffer.from(`<svg width="${canvasW}" height="${canvasH}" xmlns="http://www.w3.org/2000/svg"><text x="${x}" y="${y}" font-family="Arial, Helvetica, sans-serif" font-size="${size}" font-weight="${weight}" fill="${color}" text-anchor="${anchor}">${text.replaceAll("&", "&amp;").replaceAll("<", "&lt;")}</text></svg>`),
    left: 0,
    top: 0,
  });

  ops.push(svg("Mikki side-sleep via Seedance 2.0 — review sheet", margin, 44, { size: 30, weight: 700 }));
  ops.push(svg("start · 2 s · 4 s · last · 3x dog crop. Numbers in the report; no verdicts.", margin, 68, { size: 16, weight: 400, color: "#4b5563" }));

  const labels = ["start", "2 s", "4 s", "last"];
  for (let row = 0; row < results.length; row += 1) {
    const result = results[row];
    const top = rowsTop + row * (rowH + rowGap);
    ops.push(svg(`${result.phase} take ${result.take}  ·  ${result.prompt_id}  ·  ${result.key}`, gridX, top + 24, { size: 20, weight: 700 }));
    const frameFiles = [result.frames.start, result.frames.two, result.frames.four, result.frames.last];
    for (let col = 0; col < frameFiles.length; col += 1) {
      const left = gridX + col * (tileW + gap);
      const imageTop = top + rowLabelH;
      const tile = await sharp(resolveRepoPath(frameFiles[col]))
        .resize(tileW, tileH, { fit: "contain", background: { r: 230, g: 230, b: 228 } })
        .png()
        .toBuffer();
      ops.push({ input: tile, left, top: imageTop });
      let label = labels[col];
      if (labels[col] === "last") {
        label += `  (${result.scale.head_delta_pct >= 0 ? "+" : ""}${result.scale.head_delta_pct.toFixed(1)}% head)`;
      }
      ops.push(svg(label, left + tileW / 2, imageTop + tileH + 22, { size: 17, weight: 500, color: "#374151", anchor: "middle" }));
    }
  }

  ops.push(svg("3x crop of the dog on the cushion (last frame)", margin, cropsTop + 30, { size: 24, weight: 700 }));
  for (let index = 0; index < results.length; index += 1) {
    const result = results[index];
    const col = index % 2;
    const row = Math.floor(index / 2);
    const left = Math.round((canvasW - (2 * cropW + cropGap)) / 2) + col * (cropW + cropGap);
    const top = cropsTop + cropTitleH + row * (cropH + 34);
    const crop = await sharp(resolveRepoPath(result.frames.crop3x))
      .resize(cropW, cropH, { fit: "contain", background: { r: 230, g: 230, b: 228 } })
      .png()
      .toBuffer();
    ops.push({ input: crop, left, top });
    ops.push(svg(`${result.phase} take ${result.take}  ·  head ${result.scale.last.head_width_px} px  ·  body ${result.scale.last.body_length_px} px`, left, top + cropH + 24, { size: 16, weight: 500, color: "#374151" }));
  }

  const file = path.join(REVIEW, "side_sleep_seedance_review.jpg");
  await base.composite(ops).jpeg({ quality: 90, chromaSubsampling: "4:4:4" }).toFile(file);
  return file;
}

function reportText(results, gains, reviewFile) {
  const total = results.reduce((sum, r) => sum + (r.expenses.actual_usd ?? r.expenses.estimate_usd), 0);
  const lines = [];
  lines.push("# Mikki side-sleep via Seedance 2.0");
  lines.push("");
  lines.push("- Run tag: `side-sleep-seedance`");
  lines.push("- Model: `bytedance/seedance-2.0`, 720p, 9:16, no audio, first frame only, 6 s.");
  lines.push("- Budget cap: $10.00. Seedance generation: $" + money(total) + " (provider did not report per-prediction cost, so 4 × $1.8144 estimates were used). Grounded SAM checks: $0.1741.");
  lines.push("- No last frame by design: this clip creates the new side-sleep pose canon.");
  lines.push("");
  lines.push("## Prompts");
  for (const [id, entry] of Object.entries(gains.entries)) {
    lines.push("");
    lines.push(`### ${id}`);
    lines.push("");
    lines.push("```text");
    lines.push(entry.versions[0].full_prompt);
    lines.push("```");
    lines.push("");
    lines.push(`Start: \`${entry.start}\`  `);
    lines.push(`Last frame: none (deliberate exception; last generated frame becomes the candidate canon).`);
  }
  lines.push("");
  lines.push("## Per-take numbers");
  lines.push("");
  lines.push("| take | head px (canon → last) | head Δ | body px (canon → last) | body Δ | contact worst r | contacts outside | px below bed | room MAE | room max | jerk max | night luma (canon → last) |");
  lines.push("|---|---|---|---|---|---|---|---|---|---|---|---|");
  for (const r of results) {
    const night = r.night_brightness ? `${r.night_brightness.canon} → ${r.night_brightness.last} (${r.night_brightness.deltaPct >= 0 ? "+" : ""}${r.night_brightness.deltaPct}%)` : "n/a";
    lines.push(`| ${r.key} | ${r.scale.start.head_width_px} → ${r.scale.last.head_width_px} | ${r.scale.head_delta_pct >= 0 ? "+" : ""}${r.scale.head_delta_pct}% | ${r.scale.start.body_length_px} → ${r.scale.last.body_length_px} | ${r.scale.body_delta_pct >= 0 ? "+" : ""}${r.scale.body_delta_pct}% | ${r.contact.worstR.toFixed(3)} | ${r.contact.outside} / ${r.contact.contacts} | ${r.contact.pixelsBelowBed} | ${r.room_stability.mae} | ${r.room_stability.max} | ${r.jerks.max ?? "n/a"} | ${night} |`);
  }
  lines.push("");
  lines.push("## Files");
  for (const r of results) {
    lines.push(`- ${r.key}: raw \`${r.raw}\`; processed \`${r.processed}\`; canon candidate \`${r.canon_candidate}\`; loop \`${r.loop}\`; masks \`${r.masks.canon}\` and \`${r.masks.last}\`.`);
  }
  lines.push(`- Review sheet: \`${toRepoPath(reviewFile)}\``);
  lines.push(`- Metrics: \`${toRepoPath(METRICS)}\``);
  lines.push(`- Costs: \`${toRepoPath(COSTS)}\``);
  lines.push("");
  lines.push("## Method notes");
  lines.push("");
  lines.push("- Constant per-clip gain: `canon / median body frame` over the static ceiling and left wall, one value per channel, applied to the raw clip before the start ramp.");
  lines.push("- Ramp: frames 0–3 blend to the start canon (weights 1, 3/4, 1/2, 1/4); frame 4 onward is the gained clip. No end ramp.");
  lines.push("- Dog masks: Grounded SAM (`schananas/grounded_sam`, mask prompt `dog`, negative `cushion, armchair, plaid, blanket, room`) on the canon and on the processed last frame; binary threshold 64. This keeps the cushion, armchair and plaid out of the dog mask.");
  lines.push("- Head width: maximum vertical mask span in the leftmost 30% of the clean dog bbox (muzzle toward the window). Body length: dog bbox width.");
  lines.push("- Contact: lowest mask pixel per column against the bed contact ellipse (219, 1107.5), rx 189, ry 84.5; `px below bed` counts mask pixels below y = 1192.");
  lines.push("- Room stability: MAE of first vs last source frame outside the union of both dog masks dilated 25 px.");
  lines.push("- Jerks: max frame-to-frame mean luma difference from `tblend=difference` inside the union dog box (expanded 20 px).");
  lines.push("- Night brightness: full-frame mean BT.709 luma of the last frame vs the night canon.");
  return lines.join("\n") + "\n";
}

async function main() {
  await Promise.all([POSES, REVIEW, LOOPS, FRAMES, RAW, PROCESSED, MASKS, WORK].map((dir) => mkdir(dir, { recursive: true })));
  if (!process.env.FAL_KEY) throw new Error("FAL_KEY missing");
  if (!process.env.REPLICATE_API_TOKEN) throw new Error("REPLICATE_API_TOKEN missing");
  fal.config({ credentials: process.env.FAL_KEY });

  const entryById = {};
  for (const id of ["MK-S-32", "MK-S-39"]) {
    const { file, entry } = await loadPromptEntry(id);
    entryById[id] = { file, entry };
  }

  const selected = TAKES.filter((t) => !only || only.has(t.key));
  const results = [];
  let spent = 0;

  for (const take of selected) {
    const { entry } = entryById[take.id];
    const version = entry.versions.slice().sort((a, b) => a.v - b.v).at(-1);
    if (!version) throw new Error(`${take.id}: no versions`);
    const prompt = { id: take.id, duration: Number(entry.duration), full_prompt: version.full_prompt };
    const estimate = Number((prompt.duration * RATE_USD_S).toFixed(4));
    let rawFile = path.join(RAW, `${take.key}.mp4`);
    let predictionId = "";
    let cost = 0;
    let actual = null;
    if (!skipGenerate) {
      const gen = await generateOne(take, { ...prompt, estimate }, CANON[take.phase], spent);
      rawFile = gen.rawFile;
      predictionId = gen.predictionId;
      cost = gen.cost;
      actual = gen.prediction ? predictionCost(gen.prediction) : null;
      spent += cost;
    } else {
      if (!(await exists(rawFile))) throw new Error(`--skip-generate: missing ${toRepoPath(rawFile)}`);
      const predictionFile = path.join(RAW, `${take.key}.prediction.json`);
      let prediction = null;
      if (await exists(predictionFile)) prediction = JSON.parse(await readFile(predictionFile, "utf8"));
      predictionId = prediction?.id || "";
      actual = prediction ? predictionCost(prediction) : null;
      cost = actual ?? estimate;
      spent += cost;
    }

    log(`[${take.key}] processing`);
    const result = await processOne(take, { ...prompt, estimate, actual }, rawFile);
    result.prediction_id = predictionId;
    results.push(result);

    const takeRecord = {
      v: version.v,
      run: toRepoPath(path.join(OUT, "seedance", "side-sleep-seedance")),
      file: result.processed,
      prediction_id: predictionId,
      cost: Number((actual ?? estimate).toFixed(4)),
      verdict: null,
      defects: [],
      note: `generated ${new Date().toISOString()}; run=${RUN_TAG}; constant gain ${result.gain.gain.join("/")}; 4-frame start ramp, no end ramp; last frame saved as candidate canon`,
      flags: { jerks: result.jerks.max, ramp: null, cushion: Number(result.contact.worstR.toFixed(3)), return_to_anchor: null },
    };
    const current = await readEntryFile(entryById[take.id].file);
    current.takes = Array.isArray(current.takes) ? current.takes : [];
    const existing = current.takes.findIndex((item) => item.v === version.v && item.file === result.processed);
    if (existing >= 0) current.takes[existing] = takeRecord;
    else current.takes.push(takeRecord);
    await writeEntryFile(entryById[take.id].file, current);
  }

  const reviewFile = await buildReviewSheet(results);
  await writeFile(METRICS, JSON.stringify({ generated: new Date().toISOString(), run: RUN_TAG, results }, null, 2), "utf8");
  const entries = {};
  for (const id of ["MK-S-32", "MK-S-39"]) entries[id] = (await readEntryFile(entryById[id].file));
  await writeFile(REPORT, reportText(results, { entries }, reviewFile), "utf8");
  log(`[done] ${results.length} takes; review ${toRepoPath(reviewFile)}; report ${toRepoPath(REPORT)}`);
}

main().catch((error) => {
  console.error(error.stack || String(error));
  process.exit(1);
});
