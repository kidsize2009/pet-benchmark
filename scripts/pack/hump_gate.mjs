#!/usr/bin/env node
/**
 * Background-luma hump gate for bookended / exported clips.
 *
 * The 4-frame canon ramp is a straight line from the clip body level to the
 * canon at the seam. For every clip this measures the mean background luma per
 * decoded frame on two fixed static-background samples and reports the signed
 * deviation from that line over the first and last 5 frames, plus the largest
 * frame-to-frame step inside the ramps.
 *
 * Regions:
 *   ours   - top 340 rows, every 7th pixel (the previous gate region).
 *   above  - 90x160 gray layout: top 60/160 rows (0..479) x cols 5..85
 *            (40..679), plus the left strip (x 0..24, y 380..1049). Sampled
 *            every 4 px. Dezoom fill is excluded for b4 clips.
 *
 * Usage:
 *   node scripts/pack/hump_gate.mjs <out.json> <clips-dir> [--verify <verify.json>]
 */
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { W, H, dilate, validMaskForAffine } from "../lib_ecc.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const require = createRequire(import.meta.url);
const ffmpeg = process.env.FFMPEG_BIN || "C:\\MyProjects\\petmotion\\tools\\pet-benchmark\\node_modules\\ffmpeg-static\\ffmpeg.exe";
const ffprobe = (() => {
  try { return require("ffprobe-static").path; } catch { return "ffprobe"; }
})();

const args = process.argv.slice(2);
if (args.length < 2) {
  console.error("usage: node scripts/pack/hump_gate.mjs <out.json> <clips-dir> [...]");
  process.exit(2);
}
const OUT = path.resolve(ROOT, args[0]);
const verifyArg = args.indexOf("--verify");
const VERIFY = verifyArg >= 0 ? path.resolve(ROOT, args[verifyArg + 1]) : null;
const DIRS = args.slice(1).filter((value, index) => {
  const absoluteIndex = index + 1;
  if (value.startsWith("--")) return false;
  if (verifyArg >= 0 && absoluteIndex === verifyArg + 1) return false;
  return true;
}).map((dir) => path.resolve(ROOT, dir));
const FRAME_BYTES = W * H * 3;
const GATE = 0.3;
const STEP_GATE = 0.5;

// ours: the old gate sample.
const ours = [];
for (let p = 0, y = 0; y < 340; y += 1) {
  for (let x = 0; x < W; x += 1, p += 1) if (p % 7 === 0) ours.push(p);
}
// above: top 60/160 rows x 5..85 cols + left strip, on the 90x160 grid.
const above = [];
for (let y = 0; y < 480; y += 4) for (let x = 40; x < 680; x += 4) above.push(y * W + x);
for (let y = 380; y < 1050; y += 4) for (let x = 0; x < 25; x += 4) above.push(y * W + x);
const SAMPLES = { ours, above };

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
      else reject(new Error(`${path.basename(bin)} exited ${code}: ${stderr.slice(-1000)}`));
    });
  });
}

async function probeFrames(file) {
  const { stdout } = await runProcess(ffprobe, [
    "-v", "error", "-select_streams", "v:0",
    "-show_entries", "stream=nb_frames,duration,r_frame_rate",
    "-of", "json", file,
  ]);
  const stream = JSON.parse(stdout).streams?.[0] ?? {};
  const [num, den] = String(stream.r_frame_rate || "0/1").split("/").map(Number);
  const fps = den ? num / den : num;
  return Number(stream.nb_frames) || Math.round(Number(stream.duration) * fps);
}

function frameMeans(file, samplesByRegion) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, [
      "-v", "error", "-i", file,
      "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], { windowsHide: true });
    let pending = Buffer.alloc(0);
    let stderr = "";
    const means = {};
    for (const key of Object.keys(samplesByRegion)) means[key] = [];
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.stdout.on("data", (chunk) => {
      pending = pending.length ? Buffer.concat([pending, chunk]) : chunk;
      while (pending.length >= FRAME_BYTES) {
        const frame = pending.subarray(0, FRAME_BYTES);
        for (const [key, sample] of Object.entries(samplesByRegion)) {
          let sum = 0;
          for (const p of sample) {
            const o = p * 3;
            sum += 0.2126 * frame[o] + 0.7152 * frame[o + 1] + 0.0722 * frame[o + 2];
          }
          means[key].push(sum / Math.max(1, sample.length));
        }
        pending = pending.subarray(FRAME_BYTES);
      }
    });
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) reject(new Error(`ffmpeg ${file}: ${stderr.slice(-1000)}`));
      else resolve(means);
    });
  });
}

function round(v, digits = 4) {
  return Number(v.toFixed(digits));
}

function measureRegion(means) {
  const n = means.length;
  if (n < 6) {
    return {
      frames: n, headDev: [], tailDev: [], headAbs: 0, tailAbs: 0, maxAbs: 0,
      minDev: 0, maxDev: 0, stepMax: 0, gate: false,
    };
  }
  // Straight line from the body frame (4 / n-5) to the canon (0 / n-1).
  const headDev = [0, 1, 2, 3, 4].map((i) => means[i] - (means[0] + (means[4] - means[0]) * i / 4));
  const tailDev = [0, 1, 2, 3, 4].map((k) => {
    const i = n - 5 + k;
    return means[i] - (means[n - 5] + (means[n - 1] - means[n - 5]) * k / 4);
  });
  const headAbs = Math.max(...headDev.map(Math.abs));
  const tailAbs = Math.max(...tailDev.map(Math.abs));
  const steps = [];
  for (let k = 0; k < 4; k += 1) steps.push(Math.abs(means[k + 1] - means[k]));
  for (let k = 0; k < 4; k += 1) steps.push(Math.abs(means[n - 5 + k + 1] - means[n - 5 + k]));
  const stepMax = Math.max(...steps);
  const devs = [...headDev, ...tailDev];
  return {
    frames: n,
    headDev: headDev.map((v) => round(v)),
    tailDev: tailDev.map((v) => round(v)),
    headAbs: round(headAbs),
    tailAbs: round(tailAbs),
    maxAbs: round(Math.max(headAbs, tailAbs)),
    minDev: round(Math.min(...devs)),
    maxDev: round(Math.max(...devs)),
    stepMax: round(stepMax),
    gate: Math.max(headAbs, tailAbs) <= GATE && stepMax <= STEP_GATE,
  };
}

async function main() {
  await mkdir(path.dirname(OUT), { recursive: true });
  const verify = VERIFY ? JSON.parse(await readFile(VERIFY, "utf8")) : null;
  const affineById = new Map((verify?.clips ?? []).map((clip) => [clip.id, clip.dezoom?.affine ?? null]));
  const records = [];
  for (const dir of DIRS) {
    const names = (await readdir(dir)).filter((name) => name.toLowerCase().endsWith(".mp4")).sort();
    for (const name of names) {
      const file = path.join(dir, name);
      const id = path.basename(name, ".mp4");
      const expectedFrames = await probeFrames(file);
      const samples = {};
      const affine = affineById.get(id);
      let exclude = null;
      if (affine) {
        const valid = validMaskForAffine(affine, W, H);
        const invalid = new Uint8Array(W * H);
        for (let p = 0; p < invalid.length; p += 1) invalid[p] = valid[p] ? 0 : 1;
        exclude = dilate(invalid, W, H, 2);
      }
      for (const [key, list] of Object.entries(SAMPLES)) {
        samples[key] = exclude ? list.filter((p) => !exclude[p]) : list;
      }
      const means = await frameMeans(file, samples);
      const regions = {};
      for (const key of Object.keys(samples)) regions[key] = measureRegion(means[key]);
      const gate = regions.ours.gate && regions.above.gate;
      const record = {
        id,
        file: path.relative(ROOT, file).replaceAll("\\", "/"),
        expectedFrames,
        gate,
        regions,
        means: Object.fromEntries(Object.entries(means).map(([key, values]) => [key, values.map((v) => round(v, 3))])),
      };
      records.push(record);
      console.log(`[${id}] ours ${regions.ours.maxAbs.toFixed(3)} step ${regions.ours.stepMax.toFixed(3)} | above ${regions.above.maxAbs.toFixed(3)} step ${regions.above.stepMax.toFixed(3)} ${gate ? "PASS" : "FAIL"}`);
    }
  }
  const summary = {};
  for (const key of Object.keys(SAMPLES)) {
    const rows = records.map((record) => record.regions[key]);
    const sorted = (values) => [...values].sort((a, b) => a - b);
    const median = (values) => {
      const s = sorted(values);
      const mid = s.length >> 1;
      return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
    };
    summary[key] = {
      over: rows.filter((row) => row.maxAbs > GATE).length,
      stepOver: rows.filter((row) => row.stepMax > STEP_GATE).length,
      medianMaxAbs: round(median(rows.map((row) => row.maxAbs))),
      medianMinDev: round(median(rows.map((row) => row.minDev))),
      medianMaxDev: round(median(rows.map((row) => row.maxDev))),
      worstMaxAbs: round(Math.max(...rows.map((row) => row.maxAbs))),
      mostNegative: round(Math.min(...rows.map((row) => row.minDev))),
      mostPositive: round(Math.max(...rows.map((row) => row.maxDev))),
      worstStep: round(Math.max(...rows.map((row) => row.stepMax))),
    };
  }
  await writeFile(OUT, `${JSON.stringify({
    generated_at: new Date().toISOString(),
    gate: GATE,
    stepGate: STEP_GATE,
    regions: {
      ours: "top 340 rows, every 7th pixel",
      above: "90x160 grid: top 60/160 rows x cols 5..85 + left strip, every 4 px; dezoom fill excluded",
    },
    summary,
    records,
  }, null, 2)}\n`, "utf8");
  const failing = records.filter((record) => !record.gate).length;
  console.log(`wrote ${path.relative(ROOT, OUT)}: ${records.length} clips, ${failing} fail`);
}

await main();
