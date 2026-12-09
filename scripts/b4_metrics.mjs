#!/usr/bin/env node
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { appendFile, mkdir, readFile, writeFile, access } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import sharp from "sharp";
import {
  W,
  H,
  affineScale,
  ellipseMask,
  fitAffineEcc,
  gray,
  readRgb,
} from "./lib_ecc.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
loadEnv({ path: path.join(ROOT, ".env") });
const require = createRequire(import.meta.url);
const ffmpeg = require("ffmpeg-static") || "ffmpeg";
const ffprobe = (() => {
  try {
    return require("ffprobe-static").path;
  } catch {
    return "ffprobe";
  }
})();
fal.config({ credentials: process.env.FAL_KEY ?? "" });

const OUT = path.join(ROOT, "out", "base-pack", "b4");
const BOOKEND = path.join(OUT, "bookend");
const WORK = path.join(BOOKEND, "work", "metrics");
const MASKS = path.join(WORK, "masks");
const COSTS = path.join(OUT, "costs.csv");
const METRICS = path.join(OUT, "post_metrics.json");
const CSV = path.join(OUT, "post_metrics.csv");
const REP_API = "https://api.replicate.com/v1";
const SEG_MODEL = "schananas/grounded_sam";
const SEG_VERSION = "ee871c19efb1941f55f66a3d7d960428c8a5afcb77449547fe8e5a3ab9ebc21c";
const SEG_EST = 0.01;
const SEG_RATE = 0.01;
const BED = { cx: 219, cy: 1107.5, rx: 200, ry: 95 };
const DOG_BOX = [30, 660, 450, 1200];
const RUN_TAG = "b4-metrics";

const IDS = [
  "MK-E-01", "MK-E-02", "MK-G-09", "MK-G-10", "MK-G-11", "MK-S-25", "MK-S-26", "MK-S-27",
  "MK-S-28", "MK-S-29", "MK-S-30", "MK-S-31", "MK-S-32", "MK-S-38", "MK-S-39", "MK-S-40",
];

async function exists(file) {
  try {
    await access(file);
    return true;
  } catch {
    return false;
  }
}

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
      else reject(new Error(`${path.basename(bin)} exited ${code}: ${stderr.slice(-2000)}`));
    });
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
      else reject(new Error(`${path.basename(bin)} exited ${code}: ${stderr.slice(-2000)}`));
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
  return { width: Number(stream.width), height: Number(stream.height), fps, frames };
}

async function extractFrame(file, index, outFile) {
  await mkdir(path.dirname(outFile), { recursive: true });
  await runProcess(ffmpeg, [
    "-y", "-v", "error", "-i", file,
    "-vf", `select=eq(n\\,${index})`,
    "-vframes", "1", outFile,
  ]);
}

function lumaStats(a, b) {
  let sum = 0;
  let max = 0;
  let n = 0;
  for (let p = 0; p < W * H; p += 1) {
    const o = p * 3;
    const la = 0.2126 * a[o] + 0.7152 * a[o + 1] + 0.0722 * a[o + 2];
    const lb = 0.2126 * b[o] + 0.7152 * b[o + 1] + 0.0722 * b[o + 2];
    const d = Math.abs(la - lb);
    sum += d;
    if (d > max) max = d;
    n += 1;
  }
  return { mean: sum / Math.max(1, n), max, pixels: n };
}

function rectMask(x0, y0, x1, y1) {
  const mask = new Uint8Array(W * H);
  for (let y = Math.max(0, y0); y < Math.min(H, y1); y += 1) {
    for (let x = Math.max(0, x0); x < Math.min(W, x1); x += 1) mask[y * W + x] = 1;
  }
  return mask;
}

function eccStaticMask() {
  const mask = new Uint8Array(W * H);
  const bed = ellipseMask(BED.cx, BED.cy, BED.rx + 55, BED.ry + 55);
  const box = rectMask(DOG_BOX[0] - 20, DOG_BOX[1] - 20, DOG_BOX[2] + 20, DOG_BOX[3] + 20);
  for (let y = 140; y < H - 40; y += 1) {
    for (let x = 10; x < W - 10; x += 1) {
      const p = y * W + x;
      if (!bed[p] && !box[p]) mask[p] = 1;
    }
  }
  return mask;
}

function roomMae(frame, canon, exclude) {
  let sum = 0;
  let max = 0;
  let n = 0;
  for (let p = 0; p < W * H; p += 1) {
    if (exclude[p]) continue;
    const o = p * 3;
    let d = 0;
    for (let c = 0; c < 3; c += 1) d += Math.abs(frame[o + c] - canon[o + c]);
    d /= 3;
    sum += d;
    if (d > max) max = d;
    n += 1;
  }
  return { mae: sum / Math.max(1, n), max, pixels: n };
}

async function jerkMetrics(file) {
  const [x0, y0, x1, y1] = DOG_BOX;
  const width = x1 - x0;
  const height = y1 - y0;
  const { buffer } = await runProcessBuffer(ffmpeg, [
    "-v", "error", "-i", file,
    "-vf", `crop=${width}:${height}:${x0}:${y0}`,
    "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
  ]);
  const frameSize = width * height * 3;
  const frames = Math.floor(buffer.length / frameSize);
  const diffs = [];
  for (let i = 0; i < frames - 1; i += 1) {
    const a = i * frameSize;
    const b = (i + 1) * frameSize;
    let sum = 0;
    for (let p = 0; p < frameSize; p += 3) {
      sum += Math.abs(buffer[a + p] - buffer[b + p])
        + Math.abs(buffer[a + p + 1] - buffer[b + p + 1])
        + Math.abs(buffer[a + p + 2] - buffer[b + p + 2]);
    }
    diffs.push(sum / frameSize);
  }
  let max = 0;
  let at = null;
  for (let i = 0; i < diffs.length; i += 1) {
    if (diffs[i] > max) {
      max = diffs[i];
      at = i + 1;
    }
  }
  const sorted = [...diffs].sort((a, b) => a - b);
  return { max, at, median: sorted[(sorted.length - 1) >> 1] ?? 0, frames };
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
    if (!res.ok) throw new Error(`replicate create ${res.status}: ${text.slice(0, 500)}`);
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

function csvCell(value) {
  const text = String(value ?? "");
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

async function appendCost(row) {
  const header = "timestamp,label,provider,model,estimate_usd,actual_usd,job_id,status,output,note\n";
  if (!(await exists(COSTS))) await writeFile(COSTS, header, "utf8");
  const keys = ["timestamp", "label", "provider", "model", "estimate_usd", "actual_usd", "job_id", "status", "output", "note"];
  await appendFile(COSTS, `${keys.map((k) => csvCell(row[k])).join(",")}\n`, "utf8");
}

async function segmentDog(inputFile, label, outFile, force = false) {
  if (!force && await exists(outFile)) return outFile;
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
  const bin = Buffer.alloc(info.width * info.height);
  for (let p = 0; p < bin.length; p += 1) {
    const o = p * info.channels;
    const luma = 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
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
    output: path.relative(ROOT, outFile).replaceAll("\\", "/"),
    note: `run=${RUN_TAG}; predict_time=${predict.toFixed(2)}s`,
  });
  return outFile;
}

async function loadMask(file) {
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const mask = new Uint8Array(W * H);
  for (let p = 0; p < mask.length; p += 1) {
    const o = p * info.channels;
    mask[p] = data[o] > 128 ? 1 : 0;
  }
  return mask;
}

function contactMetrics(mask) {
  let worstR = -1;
  let worstX = null;
  let worstY = null;
  let columns = 0;
  let outsideColumns = 0;
  let pixelsOutside = 0;
  let pixels = 0;
  let belowBed = 0;
  const bottom = BED.cy + BED.ry;
  for (let x = 0; x < W; x += 1) {
    let low = -1;
    for (let y = H - 1; y >= 0; y -= 1) {
      if (mask[y * W + x]) {
        low = y;
        break;
      }
    }
    if (low < 0) continue;
    columns += 1;
    const r = Math.sqrt(((x - BED.cx) / BED.rx) ** 2 + ((low - BED.cy) / BED.ry) ** 2);
    if (r > worstR) {
      worstR = r;
      worstX = x;
      worstY = low;
    }
    if (r > 1) outsideColumns += 1;
  }
  for (let p = 0; p < mask.length; p += 1) {
    if (!mask[p]) continue;
    pixels += 1;
    const x = p % W;
    const y = (p / W) | 0;
    if (y > bottom) belowBed += 1;
    const r = Math.sqrt(((x - BED.cx) / BED.rx) ** 2 + ((y - BED.cy) / BED.ry) ** 2);
    if (r > 1) pixelsOutside += 1;
  }
  return {
    contacts: columns,
    outside_columns: outsideColumns,
    worst_r: worstR < 0 ? null : Number(worstR.toFixed(4)),
    worst_x: worstX,
    worst_y: worstY,
    pixels,
    pixels_outside_ellipse: pixelsOutside,
    pixels_below_bed: belowBed,
  };
}

function sampleIndices(frames) {
  const first = 4;
  const last = frames - 5;
  if (last < first) return [Math.floor(frames / 2)];
  const count = Math.min(13, last - first + 1);
  return [...new Set(Array.from({ length: count }, (_, i) => first + Math.round((i * (last - first)) / Math.max(1, count - 1))))];
}

async function main() {
  await mkdir(WORK, { recursive: true });
  await mkdir(MASKS, { recursive: true });
  const manifest = JSON.parse(await readFile(path.join(BOOKEND, "manifest.json"), "utf8"));
  const input = JSON.parse(await readFile(path.join(OUT, "bookend-input.json"), "utf8"));
  const byId = new Map(input.clips.map((clip) => [clip.id, clip]));
  const records = [];
  const staticMask = eccStaticMask();
  for (const clip of manifest.clips) {
    if (!IDS.includes(clip.id)) continue;
    const source = byId.get(clip.id);
    const rawFile = path.resolve(OUT, "bookend", "raw", `${clip.id}.mp4`);
    const processed = path.resolve(BOOKEND, "clips", `${clip.id}.mp4`);
    const startBase = clip.start;
    const endBase = clip.end;
    const startCanon = await readRgb(path.join(OUT, "bookend-canon", `${startBase}.png`));
    const endCanon = await readRgb(path.join(OUT, "bookend-canon", `${endBase}.png`));
    const info = await probeInfo(rawFile);
    const repIndex = startBase === endBase ? Math.floor(info.frames / 2) : Math.max(0, info.frames - 7);
    const firstRawFile = path.join(WORK, `${clip.id}_first_raw.png`);
    const repFile = path.join(WORK, `${clip.id}_rep.png`);
    await extractFrame(rawFile, 0, firstRawFile);
    await extractFrame(rawFile, repIndex, repFile);
    const firstRaw = await readRgb(firstRawFile);
    const zoomFile = path.join(WORK, `${clip.id}_zoom.png`);
    await extractFrame(processed, 4, zoomFile);
    const zoomRgb = await readRgb(zoomFile);
    const zoomFit = fitAffineEcc(gray(startCanon.data, W, H), gray(zoomRgb.data, W, H), staticMask, { levels: 4, maxIter: 90 });
    const zoomScale = affineScale(zoomFit.p);
    const firstProcFile = path.join(WORK, `${clip.id}_first_proc.png`);
    const lastProcFile = path.join(WORK, `${clip.id}_last_proc.png`);
    await extractFrame(processed, 0, firstProcFile);
    await extractFrame(processed, info.frames - 1, lastProcFile);
    const firstProc = await readRgb(firstProcFile);
    const lastProc = await readRgb(lastProcFile);
    const seamStart = lumaStats(firstProc.data, startCanon.data);
    const seamEnd = lumaStats(lastProc.data, endCanon.data);
    const loopSeam = startBase === endBase ? lumaStats(lastProc.data, firstProc.data) : null;
    const jerks = await jerkMetrics(processed);
    const exclude = rectMask(DOG_BOX[0] - 10, DOG_BOX[1] - 10, DOG_BOX[2] + 10, DOG_BOX[3] + 10);
    const roomValues = [];
    for (const index of sampleIndices(info.frames)) {
      const file = path.join(WORK, `${clip.id}_sample_${index}.png`);
      await extractFrame(processed, index, file);
      const rgb = await readRgb(file);
      roomValues.push(roomMae(rgb.data, startCanon.data, exclude).mae);
    }
    const roomMean = roomValues.reduce((a, b) => a + b, 0) / Math.max(1, roomValues.length);
    const roomMax = Math.max(...roomValues);
    const maskFile = path.join(MASKS, `${clip.id}_rep.png`);
    await segmentDog(repFile, `${clip.id} rep`, maskFile);
    const dogMask = await loadMask(maskFile);
    const contact = contactMetrics(dogMask);
    const rec = {
      id: clip.id,
      type: source.start === source.end ? "loop" : "transition",
      start: startBase,
      end: endBase,
      raw: path.relative(ROOT, rawFile).replaceAll("\\", "/"),
      processed: path.relative(ROOT, processed).replaceAll("\\", "/"),
      rep_frame: repIndex,
      mask: path.relative(ROOT, maskFile).replaceAll("\\", "/"),
      seam: {
        start_luma: Number(seamStart.mean.toFixed(4)),
        start_luma_max: Number(seamStart.max.toFixed(2)),
        end_luma: Number(seamEnd.mean.toFixed(4)),
        end_luma_max: Number(seamEnd.max.toFixed(2)),
        loop_luma: loopSeam ? Number(loopSeam.mean.toFixed(4)) : null,
      },
      room: {
        mae_mean: Number(roomMean.toFixed(4)),
        mae_max: Number(roomMax.toFixed(4)),
        sampled_frames: roomValues.length,
        outside: "dog-box 30,660,450,1200 expanded 10 px",
      },
      jerk: {
        max: Number(jerks.max.toFixed(4)),
        at_frame: jerks.at,
        median: Number(jerks.median.toFixed(4)),
        frames: jerks.frames,
      },
      contact,
      zoom: {
        ecc_scale: Number(zoomScale.toFixed(6)),
        shift_x: Number(zoomFit.p[2].toFixed(3)),
        shift_y: Number(zoomFit.p[5].toFixed(3)),
        cc: Number(zoomFit.cc.toFixed(6)),
        pass: Math.abs(zoomScale - 1) <= 0.002,
      },
    };
    records.push(rec);
    console.log(`[${clip.id}] seam ${rec.seam.start_luma}/${rec.seam.end_luma} luma | room ${rec.room.mae_mean} (max ${rec.room.mae_max}) | jerk ${rec.jerk.max} @${rec.jerk.at_frame} | paws outside ${contact.pixels_outside_ellipse}px worst r ${contact.worst_r} | zoom ${rec.zoom.ecc_scale} (${rec.zoom.pass ? "ok" : "FAIL"})`);
  }
  await writeFile(METRICS, `${JSON.stringify({ generated_at: new Date().toISOString(), bed: BED, dog_box: DOG_BOX, records }, null, 2)}\n`, "utf8");
  const header = "id,type,start,end,seam_start_luma,seam_end_luma,seam_loop_luma,room_mae_mean,room_mae_max,jerk_max,jerk_at_frame,paws_outside_ellipse,worst_r,zoom_ecc_scale,zoom_pass\n";
  const rows = records.map((r) => [
    r.id, r.type, r.start, r.end, r.seam.start_luma, r.seam.end_luma, r.seam.loop_luma ?? "",
    r.room.mae_mean, r.room.mae_max, r.jerk.max, r.jerk.at_frame, r.contact.pixels_outside_ellipse,
    r.contact.worst_r ?? "", r.zoom.ecc_scale, r.zoom.pass,
  ].map(csvCell).join(","));
  await writeFile(CSV, `${header}${rows.join("\n")}\n`, "utf8");
  console.log(`wrote ${path.relative(ROOT, METRICS)} and ${path.relative(ROOT, CSV)}`);
}

await main();
