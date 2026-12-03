#!/usr/bin/env node
/**
 * Export the Mikki room-v2 base pack for the app (on-phone test).
 *
 * - Copies accepted bookended day/night clips.
 * - Grades every day clip twice: morning = gradev2 v2a (sigma 25),
 *   evening = gradev3 (clip-keyed window).
 * - Encodes exactly like the bookend pipeline: libx264 slow CRF 18, 24 fps,
 *   yuv420p, BT.709, tv range, faststart, one keyframe.
 * - Replaces the decoded anchor frame (0 and last) of each graded copy with a
 *   per-phase/per-pose canonical grade so same-pose seams stay identical.
 * - Writes manifest.json for mode fullframe, packed false, anchor 219/1099.5.
 *
 * No paid calls, no network. Run from the pet-benchmark repository root:
 *   node scripts/pack/export_mikki_room_v2.mjs
 */
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { copyFileSync, existsSync, mkdirSync, statSync, writeFileSync } from "node:fs";
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import sharp from "sharp";
import {
  FPS, FRAME_BYTES, H, NPIX, W,
  blendRgb, buildRegistered, buildRoomV2Models, dogMaskFor,
  extendTargetGlass, fitClipTransformBuffers, gradeFrame, mae,
  windowAlphaFor,
} from "./room_v2_grade.mjs";

const require = createRequire(import.meta.url);
const ffmpeg = require("ffmpeg-static");

const ROOT = process.cwd();
const PACK = path.join(ROOT, "out/packs/mikki_room_v2");
const CLIPS_DIR = path.join(PACK, "clips");
const WORK = path.join(PACK, "work");
const PACKED = path.join(ROOT, "out/base-pack");

const DAY_CLIPS = [
  { id: "MK-S-01", src: `${PACKED}/b1/bookend/clips/MK-S-01.mp4`, start: "standing", end: "standing", kind: "idle", family: "idle_standing" },
  { id: "MK-S-03", src: `${PACKED}/b1/bookend/clips/MK-S-03.mp4`, start: "sitting", end: "sitting", kind: "idle", family: "idle_sitting" },
  { id: "MK-S-20", src: `${PACKED}/b1/bookend/clips/MK-S-20.mp4`, start: "lying", end: "lying", kind: "idle", family: "idle_lying" },
  { id: "MK-S-21", src: `${PACKED}/b1/bookend/clips/MK-S-21.mp4`, start: "sleeping", end: "sleeping", kind: "idle", family: "day_sleep" },
  { id: "MK-S-10", src: `${PACKED}/b1/bookend/clips/MK-S-10.mp4`, start: "standing", end: "sitting", kind: "transition", family: "sit_stand" },
  { id: "MK-S-11", src: `${PACKED}/b1/bookend/clips/MK-S-11.mp4`, start: "sitting", end: "standing", kind: "transition", family: "sit_stand" },
  { id: "MK-S-22", src: `${PACKED}/b1/bookend/clips/MK-S-22.mp4`, start: "standing", end: "lying", kind: "transition", family: "stand_lying" },
  { id: "MK-S-13", src: `${PACKED}/b1/bookend/clips/MK-S-13.mp4`, start: "lying", end: "standing", kind: "transition", family: "lying_stand" },
  { id: "MK-S-23", src: `${PACKED}/b1/bookend/clips/MK-S-23.mp4`, start: "lying", end: "sleeping", kind: "transition", family: "settle_sleep" },
  { id: "MK-S-24", src: `${PACKED}/b1/bookend/clips/MK-S-24.mp4`, start: "sleeping", end: "lying", kind: "transition", family: "wake_up" },
  { id: "MK-S-16", src: `${PACKED}/b2/bookend/clips/MK-S-16.mp4`, start: "standing", end: "empty", kind: "transition", family: "exit" },
  { id: "MK-S-17", src: `${PACKED}/b2/bookend/clips/MK-S-17.mp4`, start: "empty", end: "standing", kind: "transition", family: "enter" },
  { id: "MK-V-01", src: `${PACKED}/b2/bookend/clips/MK-V-01.mp4`, start: "sitting", end: "sitting", kind: "action", family: "wink" },
  { id: "MK-V-02", src: `${PACKED}/b2/bookend/clips/MK-V-02.mp4`, start: "standing", end: "standing", kind: "action", family: "wink" },
  { id: "MK-V-03", src: `${PACKED}/b2/bookend/clips/MK-V-03.mp4`, start: "sitting", end: "sitting", kind: "action", family: "window_to_viewer" },
  { id: "MK-V-04", src: `${PACKED}/b2/bookend/clips/MK-V-04.mp4`, start: "standing", end: "standing", kind: "action", family: "big_smile_wag" },
  { id: "MK-V-05", src: `${PACKED}/b2/bookend/clips/MK-V-05.mp4`, start: "sitting", end: "sitting", kind: "action", family: "puppy_eyes" },
  { id: "MK-V-06", src: `${PACKED}/b2/bookend/clips/MK-V-06.mp4`, start: "sitting", end: "sitting", kind: "action", family: "nose_lick" },
  { id: "MK-V-08", src: `${PACKED}/b2/bookend/clips/MK-V-08.mp4`, start: "lying", end: "lying", kind: "action", family: "sleepy_smile" },
  { id: "MK-G-01", src: `${PACKED}/b3/bookend/clips/MK-G-01.mp4`, start: "sitting", end: "sitting", kind: "episode", family: "yawn" },
  { id: "MK-G-02", src: `${PACKED}/b3/bookend/clips/MK-G-02.mp4`, start: "sitting", end: "sitting", kind: "episode", family: "ear_scratch" },
  { id: "MK-G-03", src: `${PACKED}/b3/bookend/clips/MK-G-03.mp4`, start: "standing", end: "standing", kind: "episode", family: "stretch" },
  { id: "MK-G-05", src: `${PACKED}/b3/bookend/clips/MK-G-05.mp4`, start: "sitting", end: "sitting", kind: "episode", family: "head_tilt_sound" },
  { id: "MK-G-06", src: `${PACKED}/b3/bookend/clips/MK-G-06.mp4`, start: "lying", end: "lying", kind: "episode", family: "sigh" },
  { id: "MK-G-07", src: `${PACKED}/b3/bookend/clips/MK-G-07.mp4`, start: "standing", end: "standing", kind: "episode", family: "look_window_sniff" },
  { id: "MK-G-08", src: `${PACKED}/b3/bookend/clips/MK-G-08.mp4`, start: "standing", end: "standing", kind: "episode", family: "circle_on_cushion" },
  { id: "MK-H-08", src: `${PACKED}/b3/bookend/clips/MK-H-08.mp4`, start: "lying", end: "lying", kind: "episode", family: "belly_up" },
  { id: "MK-H-09", src: `${PACKED}/b3-fix/bookend/clips/MK-H-09.mp4`, start: "sitting", end: "sitting", kind: "episode", family: "beg" },
  { id: "MK-H-09-2x-all", src: `${PACKED}/b3-fix/h09/MK-H-09-2x-all.mp4`, start: "sitting", end: "sitting", kind: "action", family: "beg" },
  { id: "MK-H-12", src: `${PACKED}/b3/bookend/clips/MK-H-12.mp4`, start: "standing", end: "standing", kind: "episode", family: "stomp" },
  { id: "MK-H-16", src: `${PACKED}/b3-fix/bookend/clips/MK-H-16.mp4`, start: "standing", end: "standing", kind: "episode", family: "wiggle" },
  { id: "MK-V-09", src: `${PACKED}/b3/bookend/clips/MK-V-09.mp4`, start: "standing", end: "standing", kind: "episode", family: "head_tilt_viewer" },
];

const ARMCHAIR_CLIPS = [
  { id: "MK-S-19", src: `${PACKED}/../armchair-sleep-test/bookend/MK-S-19.mp4`, raw: `${PACKED}/../armchair-sleep-test/raw/MK-S-19_pavel_v1.mp4`, start: "armchair", end: "armchair", kind: "idle", family: "idle_armchair", energy: "sleep", hiddenOnly: true },
];

const NIGHT_CLIPS = [
  { id: "MK-S-05", src: `${PACKED}/b1/bookend/clips/MK-S-05.mp4`, start: "standing", end: "standing", kind: "idle", family: "idle_standing" },
  { id: "MK-S-06", src: `${PACKED}/b1/bookend/clips/MK-S-06.mp4`, start: "lying", end: "lying", kind: "idle", family: "night_idle" },
  { id: "MK-S-08", src: `${PACKED}/b1/bookend/clips/MK-S-08.mp4`, start: "sleeping", end: "sleeping", kind: "idle", family: "night_sleep" },
  { id: "MK-S-09", src: `${PACKED}/b1/bookend/clips/MK-S-09.mp4`, start: "sleeping", end: "sleeping", kind: "idle", family: "night_sleep" },
  { id: "MK-S-12", src: `${PACKED}/b1/bookend/clips/MK-S-12.mp4`, start: "standing", end: "lying", kind: "transition", family: "stand_lying" },
  { id: "MK-S-14", src: `${PACKED}/b1/bookend/clips/MK-S-14.mp4`, start: "lying", end: "sleeping", kind: "transition", family: "settle_sleep" },
  { id: "MK-S-15", src: `${PACKED}/b1/bookend/clips/MK-S-15.mp4`, start: "sleeping", end: "lying", kind: "transition", family: "wake_up" },
  { id: "MK-V-07", src: `${PACKED}/b2/bookend/clips/MK-V-07.mp4`, start: "sleeping", end: "sleeping", kind: "action", family: "one_eye_open" },
];

const CANON = {
  standing: `${PACKED}/b1/bookend/canon/day_standing.png`,
  sitting: `${PACKED}/b1/bookend/canon/day_sitting.png`,
  lying: `${PACKED}/b1/bookend/canon/day_lying.png`,
  sleeping: `${PACKED}/b1/bookend/canon/day_sleeping.png`,
  empty: `${PACKED}/b2/bookend/canon/empty.png`,
  armchair: `${PACKED}/../armchair-sleep-test/bookend/canon/day_armchair_sleep.png`,
};

const EMPTY_PLATE = `${PACKED}/b2/bookend/canon/empty.png`;

const LOOK_AT_VIEWER_FAMILIES = new Set([
  "wink", "big_smile_wag", "puppy_eyes", "nose_lick", "sleepy_smile",
  "window_to_viewer", "head_tilt_viewer", "wiggle", "stomp", "beg", "one_eye_open",
]);

function energyFor(clip) {
  if (clip.energy) return clip.energy;
  const pose = clip.start;
  if (pose === "lying") return "rest";
  if (pose.includes("sleep")) return "sleep";
  return "active";
}

const DOG_BOX = { x0: 30, y0: 660, x1: 450, y1: 1200 };
const PHASE_ORDER = ["morning", "day", "evening", "winddown", "night", "bedtime"];
const KIND_ORDER = { idle: 0, transition: 1, episode: 2, action: 3 };

function safeName(value) {
  return String(value).replace(/[^A-Za-z0-9._-]+/g, "_");
}

function rawSourceFor(clip) {
  if (clip.raw) return path.resolve(ROOT, clip.raw);
  if (clip.src.includes("/bookend/clips/")) return path.resolve(ROOT, clip.src.replace("/bookend/clips/", "/bookend/raw/"));
  return path.resolve(ROOT, clip.src);
}

const GAIN_SCALE_ARG = process.argv.find((value) => value.startsWith("--gain-scale="));
const GAIN_SCALE = GAIN_SCALE_ARG ? Number(GAIN_SCALE_ARG.split("=")[1]) : 1;
const PHASE_CRF_ARG = process.argv.find((value) => value.startsWith("--phase-crf="));
const PHASE_CRF = PHASE_CRF_ARG ? Number(PHASE_CRF_ARG.split("=")[1]) : 18;
const DAY_CRF_ARG = process.argv.find((value) => value.startsWith("--day-crf="));
const DAY_CRF = DAY_CRF_ARG ? Number(DAY_CRF_ARG.split("=")[1]) : 18;
const GAIN_MIN = 0.8;
const GAIN_MAX = 1.25;
const BODY_SAMPLES = 13;

function dogMaskForClip(frame, ref) {
  const mask = dogMaskFor(frame, ref);
  for (let y = 0; y < 640; y++) for (let x = 0; x < W; x++) mask[y * W + x] = 0;
  return mask;
}

function applyChannelGain(frame, gain) {
  const out = Buffer.alloc(FRAME_BYTES);
  for (let o = 0; o < FRAME_BYTES; o += 3) {
    out[o] = Math.max(0, Math.min(255, Math.round(frame[o] * gain[0])));
    out[o + 1] = Math.max(0, Math.min(255, Math.round(frame[o + 1] * gain[1])));
    out[o + 2] = Math.max(0, Math.min(255, Math.round(frame[o + 2] * gain[2])));
  }
  return out;
}

function buildStaticBackgroundMask(regs) {
  const mask = new Uint8Array(NPIX);
  for (let y = 0; y < 340; y++) for (let x = 0; x < W; x++) mask[y * W + x] = 1;
  for (let y = 380; y < 1050; y++) for (let x = 0; x < 25; x++) mask[y * W + x] = 1;
  for (let p = 0; p < NPIX; p++) if (regs.regionReg[p]) mask[p] = 0;
  return mask;
}

function bodySampleIndices(frames) {
  const first = 4, last = frames - 5;
  if (last < first) return [];
  const count = Math.min(BODY_SAMPLES, last - first + 1);
  const out = [];
  for (let i = 0; i < count; i++) {
    out.push(first + Math.round((i * (last - first)) / Math.max(1, count - 1)));
  }
  return [...new Set(out)];
}

async function extractFramesAt(file, indices) {
  const expr = indices.map((index) => `eq(n\\,${index})`).join("+");
  const { code, stdout, stderr } = await new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, ["-v", "error", "-i", file, "-vf", `select=${expr}`, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { windowsHide: true });
    const chunks = [];
    let err = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", (code2) => resolve({ code: code2, stdout: Buffer.concat(chunks), stderr: err }));
  });
  if (code !== 0) throw new Error(`ffmpeg extract ${file}: ${stderr}`);
  const data = stdout;
  if (data.length < FRAME_BYTES * indices.length) throw new Error(`ffmpeg extract ${file}: only ${data.length} bytes`);
  return indices.map((_, i) => data.subarray(i * FRAME_BYTES, (i + 1) * FRAME_BYTES));
}

function medianOf(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

// One constant per-clip, per-channel gain: canon / median body frame over the
// static background (ceiling + left wall), with the window and dog excluded.
// Applied to the raw clip before the bookend ramp.
async function computeClipGain(rawFile, canonStart, canonEnd, staticMask) {
  const duration = await probeDuration(rawFile);
  const frames = Math.round(duration * FPS);
  const indices = bodySampleIndices(frames);
  if (!indices.length) return { gain: [1, 1, 1], frames, samples: 0, body: null };
  const bodyFrames = await extractFramesAt(rawFile, indices);
  const statPix = [];
  for (let p = 0; p < NPIX; p += 7) if (staticMask[p]) statPix.push(p);
  const canonSum = [0, 0, 0], bodySum = [0, 0, 0];
  const values = [new Array(bodyFrames.length), new Array(bodyFrames.length), new Array(bodyFrames.length)];
  for (const p of statPix) {
    const o = p * 3;
    for (let c = 0; c < 3; c++) {
      canonSum[c] += (canonStart[o + c] + canonEnd[o + c]) / 2;
      for (let k = 0; k < bodyFrames.length; k++) values[c][k] = bodyFrames[k][o + c];
      bodySum[c] += medianOf(values[c]);
    }
  }
  const gain = [0, 0, 0].map((_, c) => Math.max(GAIN_MIN, Math.min(GAIN_MAX, canonSum[c] / Math.max(1, bodySum[c]))) * GAIN_SCALE);
  return {
    gain: gain.map((v) => Number(v.toFixed(6))),
    frames,
    samples: bodyFrames.length,
    body: bodySum.map((sum) => sum / Math.max(1, statPix.length)),
    canon: canonSum.map((sum) => sum / Math.max(1, statPix.length)),
  };
}


function runProcess(bin, args) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, { windowsHide: true });
    let stdout = "", stderr = "";
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => resolve({ code, stdout, stderr }));
  });
}

async function probeDuration(file) {
  const { code, stdout, stderr } = await runProcess("ffprobe", ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", file]);
  if (code !== 0) throw new Error(`ffprobe ${file}: ${stderr}`);
  const value = Number(String(stdout).trim());
  if (!Number.isFinite(value) || value <= 0) throw new Error(`ffprobe ${file}: bad duration ${stdout}`);
  return value;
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
      pending++;
      child.stdout.pause();
      (async () => {
        acc = acc.length ? Buffer.concat([acc, chunk]) : chunk;
        while (acc.length >= FRAME_BYTES) {
          const frame = acc.subarray(0, FRAME_BYTES);
          acc = acc.subarray(FRAME_BYTES);
          await onFrame(frame, index);
          index++;
        }
      })().then(() => {
        pending--;
        child.stdout.resume();
        finish();
      }, (error) => {
        failed = true;
        child.kill();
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

function startEncoder(outFile, crf = 18) {
  const child = spawn(ffmpeg, [
    "-y", "-hide_banner", "-loglevel", "error",
    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", `${W}x${H}`, "-r", String(FPS), "-i", "-",
    "-vf", "format=yuv420p",
    "-c:v", "libx264", "-preset", "slow", "-crf", String(crf),
    "-g", "9999", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    "-color_range", "tv", "-movflags", "+faststart", "-an", outFile,
  ], { windowsHide: true });
  let stderr = "";
  child.stderr.on("data", (chunk) => (stderr += chunk));
  const done = new Promise((resolve, reject) => {
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve();
      else reject(new Error(`ffmpeg encode ${outFile}: ${stderr.slice(-3000)}`));
    });
  });
  return {
    write: (buf) => new Promise((resolve, reject) => {
      const ok = child.stdin.write(buf, (error) => { if (error) reject(error); });
      if (ok) resolve();
      else child.stdin.once("drain", resolve);
    }),
    end: () => {
      child.stdin.end();
      return done;
    },
  };
}

async function extractFirstLast(file, frames) {
  const last = Math.max(0, frames - 1);
  const { code, stdout, stderr } = await new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, [
      "-v", "error", "-i", file,
      "-vf", `select=eq(n\\,0)+eq(n\\,${last})`, "-vsync", "0",
      "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], { windowsHide: true });
    const chunks = [];
    let err = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", (code2) => resolve({ code: code2, stdout: Buffer.concat(chunks), stderr: err }));
  });
  if (code !== 0) throw new Error(`ffmpeg extract ${file}: ${stderr}`);
  if (stdout.length < FRAME_BYTES * 2) throw new Error(`ffmpeg extract ${file}: only ${stdout.length} bytes`);
  return [stdout.subarray(0, FRAME_BYTES), stdout.subarray(FRAME_BYTES, FRAME_BYTES * 2)];
}

function medianBuffers(buffers) {
  if (buffers.length === 1) return Buffer.from(buffers[0]);
  const out = Buffer.alloc(FRAME_BYTES);
  const values = new Uint8Array(buffers.length);
  for (let i = 0; i < FRAME_BYTES; i++) {
    for (let k = 0; k < buffers.length; k++) values[k] = buffers[k][i];
    for (let a = 1; a < values.length; a++) {
      const value = values[a];
      let b = a - 1;
      while (b >= 0 && values[b] > value) { values[b + 1] = values[b]; b--; }
      values[b + 1] = value;
    }
    out[i] = values.length % 2 ? values[(values.length - 1) >> 1] : Math.round((values[values.length / 2 - 1] + values[values.length / 2]) / 2);
  }
  return out;
}

async function buildDecodedCanons(dayClips, armchairClips) {
  const samples = new Map();
  const add = async (clip, which) => {
    const src = path.resolve(ROOT, clip.src);
    const duration = await probeDuration(src);
    const frames = Math.round(duration * FPS);
    const [first, last] = await extractFirstLast(src, frames);
    const pose = which === "first" ? clip.start : clip.end;
    if (!samples.has(pose)) samples.set(pose, []);
    samples.get(pose).push(Buffer.from(which === "first" ? first : last));
  };
  for (const clip of [...dayClips, ...armchairClips]) {
    await add(clip, "first");
    await add(clip, "last");
  }
  const canons = {};
  for (const [pose, buffers] of samples) canons[pose] = medianBuffers(buffers);
  return canons;
}

function weightCooldown(kind) {
  if (kind === "idle") return { weight: 1.0, cooldownMin: 0 };
  if (kind === "transition") return { weight: 0.8, cooldownMin: 0 };
  if (kind === "episode") return { weight: 1.0, cooldownMin: 1 };
  return { weight: 1.0, cooldownMin: 2 };
}

function entryFor({ id, file, phase, clip, durationSec, room }) {
  const { weight, cooldownMin } = weightCooldown(clip.kind);
  const entry = {
    id: `${id}__${phase}`,
    file,
    phase,
    kind: clip.kind,
    trigger: "none",
    poseStart: clip.start,
    poseEnd: clip.end,
    durationSec,
    weight,
    cooldownMin,
    family: clip.family,
    lookAtViewer: LOOK_AT_VIEWER_FAMILIES.has(clip.family),
  };
  if (clip.kind === "idle") entry.energy = energyFor(clip);
  if (clip.hiddenOnly) entry.hiddenOnly = true;
  return entry;
}

async function extractProbeFrames(file, frames) {
  const last = Math.max(0, frames - 1);
  const mid = Math.min(last, 30);
  const indices = [...new Set([0, mid, last])];
  const expr = indices.map((index) => `eq(n\\,${index})`).join("+");
  const { code, stdout, stderr } = await new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, [
      "-v", "error", "-i", file,
      "-vf", `select=${expr}`, "-vsync", "0",
      "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], { windowsHide: true });
    const chunks = [];
    let err = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", (code2) => resolve({ code: code2, stdout: Buffer.concat(chunks), stderr: err }));
  });
  if (code !== 0) throw new Error(`ffmpeg probe ${file}: ${stderr}`);
  const count = Math.floor(stdout.length / FRAME_BYTES);
  if (count < 1) throw new Error(`ffmpeg probe ${file}: no frames`);
  const framesOut = [];
  for (let i = 0; i < count; i++) framesOut.push(stdout.subarray(i * FRAME_BYTES, (i + 1) * FRAME_BYTES));
  return { frames: framesOut, duration: frames / FPS };
}

async function buildCanonGrades(models, regsMorning, regsEvening, decodedCanons, windows) {
  const canon = {};
  for (const pose of Object.keys(CANON)) {
    let src = decodedCanons[pose];
    if (!src) {
      src = await sharp(CANON[pose]).removeAlpha().raw().toBuffer();
      if (src.length !== FRAME_BYTES) throw new Error(`canon ${pose}: ${src.length} bytes`);
    }
    const morningAlpha = windows.morningPaste ? windowAlphaFor(src, regsMorning.regionReg, null, { gate: regsMorning.gateReg }) : null;
    const eveningAlpha = windowAlphaFor(src, regsEvening.regionReg, null, { gate: regsEvening.gateReg });
    canon[pose] = {
      source: src,
      day: src,
      morning: windows.morningPaste
        ? gradeFrame(src, models.models.morning.luts, models.models.morning.m, regsMorning.gainsReg.v2a, morningAlpha, null, windows.morningGlass)
        : gradeFrame(src, models.models.morning.luts, models.models.morning.m, regsMorning.gainsReg.v2a, null, null, null),
      evening: gradeFrame(src, models.models.evening.luts, models.models.evening.m, regsEvening.gainsReg.v3, eveningAlpha, null, windows.eveningGlass),
    };
  }
  return canon;
}

async function processDayClip(clip, models, canon, regsMorning, regsEvening, fitInfo, staticMask, windows) {
  const rawSrc = rawSourceFor(clip);
  if (!existsSync(rawSrc)) throw new Error(`missing raw source ${rawSrc}`);
  const duration = await probeDuration(rawSrc);
  const expectedFrames = Math.round(duration * FPS);
  const dayFile = path.join(CLIPS_DIR, `${safeName(clip.id)}.mp4`);
  const morningFile = path.join(CLIPS_DIR, `${safeName(clip.id)}__morning.mp4`);
  const eveningFile = path.join(CLIPS_DIR, `${safeName(clip.id)}__evening.mp4`);

  const gainInfo = await computeClipGain(rawSrc, canon[clip.start].source, canon[clip.end].source, staticMask);

  const dayEncoder = startEncoder(dayFile, DAY_CRF);
  const morningEncoder = startEncoder(morningFile, PHASE_CRF);
  const eveningEncoder = startEncoder(eveningFile, PHASE_CRF);
  let first = null, last = null;
  const frameCount = await streamFrames(rawSrc, async (frame, index) => {
    if (index === 0) first = Buffer.from(frame);
    last = Buffer.from(frame);
    const gained = applyChannelGain(frame, gainInfo.gain);
    // The dog mask is measured against the clip's own canon, so the window's
    // mullion/frame edges cannot be mistaken for the dog.
    const occl = dogMaskForClip(gained, canon[clip.start].source);
    const morningRaw = windows.morningPaste
      ? gradeFrame(gained, models.models.morning.luts, models.models.morning.m, regsMorning.gainsReg.v2a, windowAlphaFor(frame, regsMorning.regionReg, occl, { gate: regsMorning.gateReg }), occl, windows.morningGlass)
      : gradeFrame(gained, models.models.morning.luts, models.models.morning.m, regsMorning.gainsReg.v2a, null, null, null);
    const eveningRaw = gradeFrame(gained, models.models.evening.luts, models.models.evening.m, regsEvening.gainsReg.v3, windowAlphaFor(frame, regsEvening.regionReg, occl, { gate: regsEvening.gateReg }), occl, windows.eveningGlass);
    let dayBuf = gained, morningBuf = morningRaw, eveningBuf = eveningRaw;
    if (index === 0) {
      dayBuf = canon[clip.start].day;
      morningBuf = canon[clip.start].morning;
      eveningBuf = canon[clip.start].evening;
    } else if (index < 4) {
      const weight = (4 - index) / 4;
      dayBuf = blendRgb(gained, canon[clip.start].day, weight);
      morningBuf = blendRgb(morningRaw, canon[clip.start].morning, weight);
      eveningBuf = blendRgb(eveningRaw, canon[clip.start].evening, weight);
    } else if (index >= expectedFrames - 4) {
      const weight = (index - (expectedFrames - 4) + 1) / 4;
      dayBuf = blendRgb(gained, canon[clip.end].day, weight);
      morningBuf = blendRgb(morningRaw, canon[clip.end].morning, weight);
      eveningBuf = blendRgb(eveningRaw, canon[clip.end].evening, weight);
    }
    await Promise.all([dayEncoder.write(dayBuf), morningEncoder.write(morningBuf), eveningEncoder.write(eveningBuf)]);
  });
  await Promise.all([dayEncoder.end(), morningEncoder.end(), eveningEncoder.end()]);
  if (frameCount !== expectedFrames) throw new Error(`${clip.id}: decoded ${frameCount}, expected ${expectedFrames}`);
  if (!first || !last) throw new Error(`${clip.id}: no frames`);

  const firstVsCanon = mae(first, canon[clip.start].source, DOG_BOX.x0, DOG_BOX.y0, DOG_BOX.x1, DOG_BOX.y1);
  const lastVsCanon = mae(last, canon[clip.end].source, DOG_BOX.x0, DOG_BOX.y0, DOG_BOX.x1, DOG_BOX.y1);

  return {
    id: clip.id,
    src: clip.src,
    raw: path.relative(ROOT, rawSrc).replaceAll("\\", "/"),
    start: clip.start,
    end: clip.end,
    kind: clip.kind,
    family: clip.family,
    durationSec: Number(duration.toFixed(6)),
    frames: frameCount,
    files: {
      day: path.relative(PACK, dayFile).replaceAll("\\", "/"),
      morning: path.relative(PACK, morningFile).replaceAll("\\", "/"),
      evening: path.relative(PACK, eveningFile).replaceAll("\\", "/"),
    },
    gain: {
      rgb: gainInfo.gain,
      samples: gainInfo.samples,
      bodyMeanRgb: gainInfo.body,
      canonMeanRgb: gainInfo.canon,
    },
    identityCheck: {
      bestScale: fitInfo.best.s,
      bestTx: fitInfo.best.tx,
      bestTy: fitInfo.best.ty,
      bestScore: fitInfo.best.score,
      identityScore: fitInfo.identity,
      identityIsBest: fitInfo.best.s === 1 && fitInfo.best.tx === 0 && fitInfo.best.ty === 0,
    },
    firstVsCanonDogBox: firstVsCanon,
    lastVsCanonDogBox: lastVsCanon,
    usedIdentityForGrade: false,
    gradeTransform: { s: regsMorning.transform.s, tx: regsMorning.transform.tx, ty: regsMorning.transform.ty },
  };
}
async function processArmchairClip(clip, models, canon, regsEvening, staticMask, windows) {
  const rawSrc = rawSourceFor(clip);
  if (!existsSync(rawSrc)) throw new Error(`missing raw source ${rawSrc}`);
  const duration = await probeDuration(rawSrc);
  const expectedFrames = Math.round(duration * FPS);
  const dayFile = path.join(CLIPS_DIR, `${safeName(clip.id)}.mp4`);
  const eveningFile = path.join(CLIPS_DIR, `${safeName(clip.id)}__evening.mp4`);

  const gainInfo = await computeClipGain(rawSrc, canon[clip.start].source, canon[clip.end].source, staticMask);

  const dayEncoder = startEncoder(dayFile, DAY_CRF);
  const eveningEncoder = startEncoder(eveningFile, PHASE_CRF);
  let first = null, last = null;
  const frameCount = await streamFrames(rawSrc, async (frame, index) => {
    if (index === 0) first = Buffer.from(frame);
    last = Buffer.from(frame);
    const gained = applyChannelGain(frame, gainInfo.gain);
    const occl = dogMaskForClip(gained, canon[clip.start].source);
    const eveningRaw = gradeFrame(gained, models.models.evening.luts, models.models.evening.m, regsEvening.gainsReg.v3, windowAlphaFor(frame, regsEvening.regionReg, occl, { gate: regsEvening.gateReg }), occl, windows.eveningGlass);
    let dayBuf = gained, eveningBuf = eveningRaw;
    if (index === 0) {
      dayBuf = canon[clip.start].day;
      eveningBuf = canon[clip.start].evening;
    } else if (index < 4) {
      dayBuf = blendRgb(gained, canon[clip.start].day, (4 - index) / 4);
      eveningBuf = blendRgb(eveningRaw, canon[clip.start].evening, (4 - index) / 4);
    } else if (index >= expectedFrames - 4) {
      const weight = (index - (expectedFrames - 4) + 1) / 4;
      dayBuf = blendRgb(gained, canon[clip.end].day, weight);
      eveningBuf = blendRgb(eveningRaw, canon[clip.end].evening, weight);
    }
    await Promise.all([dayEncoder.write(dayBuf), eveningEncoder.write(eveningBuf)]);
  });
  await Promise.all([dayEncoder.end(), eveningEncoder.end()]);
  if (frameCount !== expectedFrames) throw new Error(`${clip.id}: decoded ${frameCount}, expected ${expectedFrames}`);
  if (!first || !last) throw new Error(`${clip.id}: no frames`);

  return {
    id: clip.id,
    src: clip.src,
    raw: path.relative(ROOT, rawSrc).replaceAll("\\", "/"),
    start: clip.start,
    end: clip.end,
    kind: clip.kind,
    family: clip.family,
    energy: clip.energy,
    hiddenOnly: clip.hiddenOnly,
    durationSec: Number(duration.toFixed(6)),
    frames: frameCount,
    files: {
      day: path.relative(PACK, dayFile).replaceAll("\\", "/"),
      evening: path.relative(PACK, eveningFile).replaceAll("\\", "/"),
    },
    gain: {
      rgb: gainInfo.gain,
      samples: gainInfo.samples,
      bodyMeanRgb: gainInfo.body,
      canonMeanRgb: gainInfo.canon,
    },
    firstVsCanonDogBox: mae(first, canon[clip.start].source, DOG_BOX.x0, DOG_BOX.y0, DOG_BOX.x1, DOG_BOX.y1),
    lastVsCanonDogBox: mae(last, canon[clip.end].source, DOG_BOX.x0, DOG_BOX.y0, DOG_BOX.x1, DOG_BOX.y1),
    usedIdentityForGrade: false,
    gradeTransform: { s: regsEvening.transform.s, tx: regsEvening.transform.tx, ty: regsEvening.transform.ty },
  };
}
async function processPhasesOnlyClip(clip, models, canon, regsMorning, regsEvening, windows, gain) {
  const rawSrc = rawSourceFor(clip);
  if (!existsSync(rawSrc)) throw new Error(`missing raw source ${rawSrc}`);
  const duration = await probeDuration(rawSrc);
  const expectedFrames = Math.round(duration * FPS);
  const morningFile = path.join(CLIPS_DIR, `${safeName(clip.id)}__morning.mp4`);
  const eveningFile = path.join(CLIPS_DIR, `${safeName(clip.id)}__evening.mp4`);
  const morningEncoder = startEncoder(morningFile, PHASE_CRF);
  const eveningEncoder = startEncoder(eveningFile, PHASE_CRF);
  const frameCount = await streamFrames(rawSrc, async (frame, index) => {
    const gained = applyChannelGain(frame, gain);
    const occl = dogMaskForClip(gained, canon[clip.start].source);
    const morningRaw = windows.morningPaste
      ? gradeFrame(gained, models.models.morning.luts, models.models.morning.m, regsMorning.gainsReg.v2a, windowAlphaFor(frame, regsMorning.regionReg, occl, { gate: regsMorning.gateReg }), occl, windows.morningGlass)
      : gradeFrame(gained, models.models.morning.luts, models.models.morning.m, regsMorning.gainsReg.v2a, null, null, null);
    const eveningRaw = gradeFrame(gained, models.models.evening.luts, models.models.evening.m, regsEvening.gainsReg.v3, windowAlphaFor(frame, regsEvening.regionReg, occl, { gate: regsEvening.gateReg }), occl, windows.eveningGlass);
    let morningBuf = morningRaw, eveningBuf = eveningRaw;
    if (index === 0) {
      morningBuf = canon[clip.start].morning;
      eveningBuf = canon[clip.start].evening;
    } else if (index < 4) {
      const weight = (4 - index) / 4;
      morningBuf = blendRgb(morningRaw, canon[clip.start].morning, weight);
      eveningBuf = blendRgb(eveningRaw, canon[clip.start].evening, weight);
    } else if (index >= expectedFrames - 4) {
      const weight = (index - (expectedFrames - 4) + 1) / 4;
      morningBuf = blendRgb(morningRaw, canon[clip.end].morning, weight);
      eveningBuf = blendRgb(eveningRaw, canon[clip.end].evening, weight);
    }
    await Promise.all([morningEncoder ? morningEncoder.write(morningBuf) : null, eveningEncoder ? eveningEncoder.write(eveningBuf) : null]);
  });
  await Promise.all([morningEncoder ? morningEncoder.end() : null, eveningEncoder ? eveningEncoder.end() : null]);
  if (frameCount !== expectedFrames) throw new Error(`${clip.id}: decoded ${frameCount}, expected ${expectedFrames}`);
}

async function processPhasesOnlyArmchair(clip, models, canon, regsEvening, windows, gain) {
  const rawSrc = rawSourceFor(clip);
  if (!existsSync(rawSrc)) throw new Error(`missing raw source ${rawSrc}`);
  const duration = await probeDuration(rawSrc);
  const expectedFrames = Math.round(duration * FPS);
  const eveningFile = path.join(CLIPS_DIR, `${safeName(clip.id)}__evening.mp4`);
  const eveningEncoder = startEncoder(eveningFile, PHASE_CRF);
  const frameCount = await streamFrames(rawSrc, async (frame, index) => {
    const gained = applyChannelGain(frame, gain);
    const occl = dogMaskForClip(gained, canon[clip.start].source);
    const eveningRaw = gradeFrame(gained, models.models.evening.luts, models.models.evening.m, regsEvening.gainsReg.v3, windowAlphaFor(frame, regsEvening.regionReg, occl, { gate: regsEvening.gateReg }), occl, windows.eveningGlass);
    let eveningBuf = eveningRaw;
    if (index === 0) eveningBuf = canon[clip.start].evening;
    else if (index < 4) eveningBuf = blendRgb(eveningRaw, canon[clip.start].evening, (4 - index) / 4);
    else if (index >= expectedFrames - 4) eveningBuf = blendRgb(eveningRaw, canon[clip.end].evening, (index - (expectedFrames - 4) + 1) / 4);
    await eveningEncoder.write(eveningBuf);
  });
  await eveningEncoder.end();
  if (frameCount !== expectedFrames) throw new Error(`${clip.id}: decoded ${frameCount}, expected ${expectedFrames}`);
}

async function buildBackgrounds(models, regsMorning, regsEvening, windows) {  const src = await sharp(EMPTY_PLATE).removeAlpha().raw().toBuffer();
  if (src.length !== FRAME_BYTES) throw new Error(`empty plate: ${src.length} bytes`);
  const morning = windows.morningPaste
    ? gradeFrame(src, models.models.morning.luts, models.models.morning.m, regsMorning.gainsReg.v2a, windowAlphaFor(src, regsMorning.regionReg, null, { gate: regsMorning.gateReg }), null, windows.morningGlass)
    : gradeFrame(src, models.models.morning.luts, models.models.morning.m, regsMorning.gainsReg.v2a, null, null, null);
  const evening = gradeFrame(src, models.models.evening.luts, models.models.evening.m, regsEvening.gainsReg.v3, windowAlphaFor(src, regsEvening.regionReg, null, { gate: regsEvening.gateReg }), null, windows.eveningGlass);
  const write = (buffer, name) => sharp(buffer, { raw: { width: W, height: H, channels: 3 } }).png({ compressionLevel: 6 }).toFile(path.join(PACK, name));
  await write(src, "bg_day.png");
  await write(morning, "bg_morning.png");
  await write(evening, "bg_evening.png");
  return { morning: "bg_morning.png", day: "bg_day.png", evening: "bg_evening.png" };
}

async function processNightClip(clip, nightCanon, staticMask) {
  const rawSrc = rawSourceFor(clip);
  if (!existsSync(rawSrc)) throw new Error(`missing raw source ${rawSrc}`);
  const duration = await probeDuration(rawSrc);
  const expectedFrames = Math.round(duration * FPS);
  const out = path.join(CLIPS_DIR, `${safeName(clip.id)}.mp4`);
  const gainInfo = await computeClipGain(rawSrc, nightCanon[clip.start], nightCanon[clip.end], staticMask);
  const encoder = startEncoder(out);
  let first = null, last = null;
  const frameCount = await streamFrames(rawSrc, async (frame, index) => {
    if (index === 0) first = Buffer.from(frame);
    last = Buffer.from(frame);
    let buf = applyChannelGain(frame, gainInfo.gain);
    if (index === 0) buf = nightCanon[clip.start];
    else if (index < 4) buf = blendRgb(buf, nightCanon[clip.start], (4 - index) / 4);
    else if (index >= expectedFrames - 4) buf = blendRgb(buf, nightCanon[clip.end], (index - (expectedFrames - 4) + 1) / 4);
    await encoder.write(buf);
  });
  await encoder.end();
  if (frameCount !== expectedFrames) throw new Error(`${clip.id}: decoded ${frameCount}, expected ${expectedFrames}`);
  if (!first || !last) throw new Error(`${clip.id}: no frames`);
  return {
    id: clip.id,
    src: clip.src,
    raw: path.relative(ROOT, rawSrc).replaceAll("\\", "/"),
    start: clip.start,
    end: clip.end,
    kind: clip.kind,
    family: clip.family,
    durationSec: Number(duration.toFixed(6)),
    frames: frameCount,
    files: { night: path.relative(PACK, out).replaceAll("\\", "/") },
    gain: {
      rgb: gainInfo.gain,
      samples: gainInfo.samples,
      bodyMeanRgb: gainInfo.body,
      canonMeanRgb: gainInfo.canon,
    },
    firstVsCanonDogBox: mae(first, nightCanon[clip.start], DOG_BOX.x0, DOG_BOX.y0, DOG_BOX.x1, DOG_BOX.y1),
    lastVsCanonDogBox: mae(last, nightCanon[clip.end], DOG_BOX.x0, DOG_BOX.y0, DOG_BOX.x1, DOG_BOX.y1),
  };
}


function buildManifest(dayResults, nightResults, armchairResult, backgrounds) {
  const clips = [];
  for (const result of dayResults) {
    const clip = { ...result, room: "day" };
    clips.push(entryFor({ id: result.id, file: result.files.morning, phase: "morning", clip, durationSec: result.durationSec, room: "day" }));
    clips.push(entryFor({ id: result.id, file: result.files.day, phase: "day", clip, durationSec: result.durationSec, room: "day" }));
    clips.push(entryFor({ id: result.id, file: result.files.evening, phase: "evening", clip, durationSec: result.durationSec, room: "day" }));
    clips.push(entryFor({ id: result.id, file: result.files.evening, phase: "bedtime", clip, durationSec: result.durationSec, room: "day" }));
  }
  if (armchairResult) {
    const clip = { ...armchairResult, room: "day" };
    clips.push(entryFor({ id: armchairResult.id, file: armchairResult.files.day, phase: "day", clip, durationSec: armchairResult.durationSec, room: "day" }));
    clips.push(entryFor({ id: armchairResult.id, file: armchairResult.files.evening, phase: "evening", clip, durationSec: armchairResult.durationSec, room: "day" }));
  }
  for (const result of nightResults) {
    const clip = { ...result, room: "night" };
    clips.push(entryFor({ id: result.id, file: result.files.night, phase: "night", clip, durationSec: result.durationSec, room: "night" }));
  }
  clips.sort((a, b) => {
    const phase = PHASE_ORDER.indexOf(a.phase) - PHASE_ORDER.indexOf(b.phase);
    if (phase) return phase;
    const kind = KIND_ORDER[a.kind] - KIND_ORDER[b.kind];
    if (kind) return kind;
    return a.id.localeCompare(b.id);
  });
  return {
    id: "mikki_room_v2",
    name: "Mikki room v2 base pack (on-phone test)",
    mode: "fullframe",
    packed: false,
    description: "Accepted Mikki room-v2 bookended base pack. Day clips are copied as-is; morning copies use the v2a sigma-25 grade, evening copies use the v3 clip-keyed window grade. Night room clips are ungraded. Winddown/bedtime reuse the evening/night files. Coarse phase backgrounds come from the batch-2 empty canon, graded per phase.",
    backgrounds: backgrounds ?? {},
    anchor: { x: 219, y: 1099.5 },
    clips,
  };
}

async function measureSeams(manifest, resultsById) {
  const framesByFile = new Map();
  for (const entry of manifest.clips) {
    if (framesByFile.has(entry.file)) continue;
    const info = resultsById.get(entry.id.replace(/__(morning|day|evening|winddown|night|bedtime)$/, ""));
    const frames = info?.frames ?? Math.round((await probeDuration(path.join(PACK, entry.file))) * FPS);
    const [first, last] = await extractFirstLast(path.join(PACK, entry.file), frames);
    framesByFile.set(entry.file, { first, last, frames });
  }
  const phases = new Map();
  for (const entry of manifest.clips) {
    if (!phases.has(entry.phase)) phases.set(entry.phase, []);
    phases.get(entry.phase).push(entry);
  }
  const report = {};
  for (const [phase, entries] of phases) {
    const poses = new Map();
    for (const entry of entries) {
      if (!poses.has(entry.poseEnd)) poses.set(entry.poseEnd, []);
      poses.get(entry.poseEnd).push({ entry, role: "end" });
    }
    const rows = [];
    for (const [pose, ending] of poses) {
      const starting = entries.filter((entry) => entry.poseStart === pose).map((entry) => ({ entry, role: "start" }));
      if (!starting.length) continue;
      let maxDog = 0, maxFull = 0, count = 0, crossRoom = 0, maxCross = 0;
      for (const a of ending) {
        const aFrames = framesByFile.get(a.entry.file);
        for (const b of starting) {
          const bFrames = framesByFile.get(b.entry.file);
          const dog = mae(aFrames.last, bFrames.first, DOG_BOX.x0, DOG_BOX.y0, DOG_BOX.x1, DOG_BOX.y1);
          const full = mae(aFrames.last, bFrames.first);
          maxDog = Math.max(maxDog, dog);
          maxFull = Math.max(maxFull, full);
          if ((a.entry.phase === "night" ? "night" : "day") !== (b.entry.phase === "night" ? "night" : "day")) { crossRoom++; maxCross = Math.max(maxCross, dog); }
          count++;
        }
      }
      rows.push({ pose, pairs: count, maxDog, maxFull, crossRoomPairs: crossRoom, maxCrossRoomDog: maxCross });
    }
    report[phase] = { rows };
  }
  return report;
}

async function processDayOnlyClip(clip, canon, gain, crf) {
  const rawSrc = rawSourceFor(clip);
  if (!existsSync(rawSrc)) throw new Error(`missing raw source ${rawSrc}`);
  const duration = await probeDuration(rawSrc);
  const expectedFrames = Math.round(duration * FPS);
  const dayFile = path.join(CLIPS_DIR, `${safeName(clip.id)}.mp4`);
  const encoder = startEncoder(dayFile, crf);
  const frameCount = await streamFrames(rawSrc, async (frame, index) => {
    let buf = applyChannelGain(frame, gain);
    if (index === 0) buf = canon[clip.start].day;
    else if (index < 4) buf = blendRgb(buf, canon[clip.start].day, (4 - index) / 4);
    else if (index >= expectedFrames - 4) buf = blendRgb(buf, canon[clip.end].day, (index - (expectedFrames - 4) + 1) / 4);
    await encoder.write(buf);
  });
  await encoder.end();
  if (frameCount !== expectedFrames) throw new Error(`${clip.id}: decoded ${frameCount}, expected ${expectedFrames}`);
}

async function processFromDayClip(clip, models, regsMorning, regsEvening, windows, { morning = true, evening = true } = {}) {
  const dayFile = path.join(CLIPS_DIR, `${safeName(clip.id)}.mp4`);
  if (!existsSync(dayFile)) throw new Error(`missing day file ${dayFile}`);
  const duration = await probeDuration(dayFile);
  const expectedFrames = Math.round(duration * FPS);
  const morningFile = path.join(CLIPS_DIR, `${safeName(clip.id)}__morning.mp4`);
  const eveningFile = path.join(CLIPS_DIR, `${safeName(clip.id)}__evening.mp4`);
  const morningEncoder = morning ? startEncoder(morningFile, PHASE_CRF) : null;
  const eveningEncoder = evening ? startEncoder(eveningFile, PHASE_CRF) : null;
  const day0 = (await extractFramesAt(dayFile, [0]))[0];
  const frameCount = await streamFrames(dayFile, async (frame, index) => {
    const occl = dogMaskFor(frame, day0);
    for (let y = 0; y < 640; y++) for (let x = 0; x < W; x++) occl[y * W + x] = 0;
    const morningBuf = gradeFrame(frame, models.models.morning.luts, models.models.morning.m, regsMorning.gainsReg.v2a, windowAlphaFor(frame, regsMorning.regionReg, occl, { gate: regsMorning.gateReg }), occl, windows.morningGlass);
    const eveningBuf = gradeFrame(frame, models.models.evening.luts, models.models.evening.m, regsEvening.gainsReg.v3, windowAlphaFor(frame, regsEvening.regionReg, occl, { gate: regsEvening.gateReg }), occl, windows.eveningGlass);
    await Promise.all([morningEncoder ? morningEncoder.write(morningBuf) : null, eveningEncoder ? eveningEncoder.write(eveningBuf) : null]);
  });
  await Promise.all([morningEncoder ? morningEncoder.end() : null, eveningEncoder ? eveningEncoder.end() : null]);
  if (frameCount !== expectedFrames) throw new Error(`${clip.id}: decoded ${frameCount}, expected ${expectedFrames}`);
}

const PHASE_ALIAS_NOTE = "The engine maps winddown and bedtime to BEDTIME. The pack uses the canonical `bedtime` phase string with the evening-graded (winddown) files, so BEDTIME stays in one room; NIGHT keeps the night-room clips. Mixing evening and night in BEDTIME produced 56-59 MAE cross-room seams, so it is deliberately not done.";

async function main() {
  const manifestOnly = process.argv.includes("--manifest-only");
  if (manifestOnly) {
    const previous = JSON.parse(await readFile(path.join(PACK, "export-report.json"), "utf8"));
    const manifest = buildManifest(previous.clips, previous.nightClips, previous.armchairClips?.[0] ?? null, previous.backgrounds ?? {});
    await writeFile(path.join(PACK, "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
    previous.seams.bedtime = previous.seams.evening;
    delete previous.seams.winddown;
    previous.phaseAliasing = PHASE_ALIAS_NOTE;
    await writeFile(path.join(PACK, "export-report.json"), `${JSON.stringify(previous, null, 2)}\n`, "utf8");
    console.log(JSON.stringify({ manifestClips: manifest.clips.length, uniqueFiles: new Set(manifest.clips.map((clip) => clip.file)).size }, null, 2));
    return;
  }
  if (process.argv.includes("--day-only")) {
    const onlyArg = process.argv.find((value) => value.startsWith("--only="));
    const only = onlyArg ? new Set(onlyArg.slice("--only=".length).split(",").map((value) => value.trim()).filter(Boolean)) : null;
    const dayList = only ? DAY_CLIPS.filter((clip) => only.has(clip.id)) : DAY_CLIPS;
    const armList = only ? ARMCHAIR_CLIPS.filter((clip) => only.has(clip.id)) : ARMCHAIR_CLIPS;
    const previous = JSON.parse(await readFile(path.join(PACK, "export-report.json"), "utf8"));
    const gainById = new Map(previous.clips.map((clip) => [clip.id, clip.gain?.rgb ?? [1, 1, 1]]));
    const decoded = await buildDecodedCanons(DAY_CLIPS, ARMCHAIR_CLIPS);
    const canon = {};
    for (const [pose, buffer] of Object.entries(decoded)) canon[pose] = { day: buffer, source: buffer };
    for (const clip of dayList) {
      console.log(`  day-only ${clip.id} (crf ${DAY_CRF})`);
      await processDayOnlyClip(clip, canon, gainById.get(clip.id) ?? [1, 1, 1], DAY_CRF);
    }
    for (const clip of armList) {
      console.log(`  day-only ${clip.id} (crf ${DAY_CRF})`);
      const armGain = previous.armchairClips?.[0]?.gain?.rgb ?? [1, 1, 1];
      await processDayOnlyClip(clip, canon, armGain, DAY_CRF);
    }
    console.log("day-only done");
    return;
  }
  await mkdir(CLIPS_DIR, { recursive: true });
  await mkdir(WORK, { recursive: true });
  const onlyArg = process.argv.find((value) => value.startsWith("--only="));
  const only = onlyArg ? new Set(onlyArg.slice("--only=".length).split(",").map((value) => value.trim()).filter(Boolean)) : null;
  const dayClips = only ? DAY_CLIPS.filter((clip) => only.has(clip.id)) : DAY_CLIPS;
  const nightClips = only ? NIGHT_CLIPS.filter((clip) => only.has(clip.id)) : NIGHT_CLIPS;
  const armchairClips = only ? ARMCHAIR_CLIPS.filter((clip) => only.has(clip.id)) : ARMCHAIR_CLIPS;

  console.log("Building room-v2 grade models (exactly gradev2 v2a + gradev3)");
  const models = await buildRoomV2Models({
    dayPath: path.join(ROOT, "out/room-v2/room_v2_final.png"),
    morningPath: path.join(ROOT, "out/room-v2/room_v2_morning.png"),
    eveningPath: path.join(ROOT, "out/room-v2/room_v2_evening.png"),
  });
  console.log(`  glass mask ${models.win.stats.area} px`);

  console.log("Checking per-clip similarity to the room plate");
  const fits = new Map();
  for (const clip of dayClips) {
    const duration = await probeDuration(path.resolve(ROOT, clip.src));
    const frames = Math.round(duration * FPS);
    const probes = await extractProbeFrames(path.resolve(ROOT, clip.src), frames);
    const fit = await fitClipTransformBuffers(probes.frames, models.day);
    fits.set(clip.id, fit);
    console.log(`  ${clip.id}: best ${fit.best.s},${fit.best.tx},${fit.best.ty} (${fit.best.score.toFixed(3)}) vs identity ${fit.identity.toFixed(3)}`);
  }
  const fitValues = [...fits.values()];
  const counts = new Map();
  for (const fit of fitValues) {
    const key = `${fit.best.s},${fit.best.tx},${fit.best.ty}`;
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  const chosenKey = counts.size ? [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0] : "0.9775,0,0";
  const [chosenS, chosenTx, chosenTy] = chosenKey.split(",").map(Number);
  const chosen = { s: chosenS, tx: chosenTx, ty: chosenTy };
  const identityCount = fitValues.filter((fit) => fit.best.s === 1 && fit.best.tx === 0 && fit.best.ty === 0).length;
  console.log(`  pack transform ${chosen.s},${chosen.tx},${chosen.ty} (${counts.get(chosenKey)}/${fitValues.length} clips; identity best for ${identityCount})`);

  const regsMorning = buildRegistered({
    day: models.day, target: models.targets.morning, gains: { v2a: models.models.morning.gain25 },
    win: models.win, ...chosen,
  });
  const regsEvening = buildRegistered({
    day: models.day, target: models.targets.evening, gains: { v3: models.models.evening.gainV3 },
    win: models.win, ...chosen,
  });
  const windows = {
    morningPaste: true,
    morningGlass: extendTargetGlass(regsMorning.targetReg, regsMorning.sourceReg, regsMorning.fillReg),
    eveningGlass: extendTargetGlass(regsEvening.targetReg, regsEvening.sourceReg, regsEvening.fillReg),
  };
  const staticMask = buildStaticBackgroundMask(regsMorning);

  if (process.argv.includes("--from-day")) {
    const onlyArg = process.argv.find((value) => value.startsWith("--only="));
    const only = onlyArg ? new Set(onlyArg.slice("--only=".length).split(",").map((value) => value.trim()).filter(Boolean)) : null;
    const dayList = only ? DAY_CLIPS.filter((clip) => only.has(clip.id)) : DAY_CLIPS;
    const armList = only ? ARMCHAIR_CLIPS.filter((clip) => only.has(clip.id)) : ARMCHAIR_CLIPS;
    for (const clip of dayList) {
      console.log(`  from-day ${clip.id}`);
      await processFromDayClip(clip, models, regsMorning, regsEvening, windows);
    }
    for (const clip of armList) {
      console.log(`  from-day ${clip.id} (evening)`);
      await processFromDayClip(clip, models, regsMorning, regsEvening, windows);
    }
    console.log("from-day done");
    return;
  }

  console.log("Decoding shared pose canons from the bookended source frames");
  const decodedCanons = await buildDecodedCanons(DAY_CLIPS, ARMCHAIR_CLIPS);
  const nightCanons = await buildDecodedCanons(NIGHT_CLIPS, []);
  console.log("Grading canonical anchors per pose with the checked similarity");
  const canon = await buildCanonGrades(models, regsMorning, regsEvening, decodedCanons, windows);
  console.log("Building per-phase empty-room backgrounds");
  const backgrounds = await buildBackgrounds(models, regsMorning, regsEvening, windows);

  const noDay = process.argv.includes("--no-day");
  if (noDay) {
    const previous = JSON.parse(await readFile(path.join(PACK, "export-report.json"), "utf8"));
    const gainById = new Map(previous.clips.map((clip) => [clip.id, clip.gain?.rgb ?? [1, 1, 1]]));
    for (const clip of dayClips) {
      console.log(`  phases ${clip.id}`);
      await processPhasesOnlyClip(clip, models, canon, regsMorning, regsEvening, windows, (gainById.get(clip.id) ?? [1, 1, 1]).map((v) => v * GAIN_SCALE));
    }
    for (const clip of armchairClips) {
      console.log(`  phases ${clip.id} (evening)`);
      await processPhasesOnlyArmchair(clip, models, canon, regsEvening, windows, previous.armchairClips?.[0]?.gain?.rgb ?? [1, 1, 1]);
    }
    console.log("phases-only done");
    return;
  }

  const dayResults = [];
  for (const clip of dayClips) {
    console.log(`  day ${clip.id} (${clip.kind})`);
    dayResults.push(await processDayClip(clip, models, canon, regsMorning, regsEvening, fits.get(clip.id), staticMask, windows));
  }
  const armchairResults = [];
  for (const clip of armchairClips) {
    console.log(`  armchair ${clip.id} (day + evening)`);
    armchairResults.push(await processArmchairClip(clip, models, canon, regsEvening, staticMask, windows));
  }
  const nightResults = [];
  console.log(`  night canon poses: ${Object.keys(nightCanons).join(", ")}`);
  for (const clip of nightClips) {
    console.log(`  night ${clip.id} (${clip.kind}) ${clip.start}->${clip.end}`);
    nightResults.push(await processNightClip(clip, nightCanons, staticMask));
  }

  const manifest = buildManifest(dayResults, nightResults, armchairResults[0] ?? null, backgrounds);
  await writeFile(path.join(PACK, "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`, "utf8");

  const resultsById = new Map([...dayResults, ...armchairResults, ...nightResults].map((r) => [r.id, r]));
  console.log("Measuring decoded same-pose seams per phase");
  const seams = await measureSeams(manifest, resultsById);

  const report = {
    generatedAt: new Date().toISOString(),
    pack: "mikki_room_v2",
    encode: {
      libx264: "slow", crf: 18, fps: FPS, pixelFormat: "yuv420p",
      color: "bt709 / tv", faststart: true, keyframes: "single at frame 0",
    },
    grade: {
      morning: "global curves + 3x3 matrix + sigma-25 per-channel light map (window glass + 12 px excluded) + per-frame day-glass key inside the registered precise plate glass mask, target morning glass extended under the mullions, luminance-aware composite (target luma weight 0.5); dog mask excludes the paste",
      evening: "same fixed grade with the evening target glass; no fixed rectangular or eroded window mask",
      transform: `checked pack-wide similarity ${chosen.s},${chosen.tx},${chosen.ty} (identity was best for ${identityCount}/${fitValues.length} clips); per-clip fit results are in clips[].identityCheck`,
      anchorFrames: "one graded canon per phase+pose built from the median decoded endpoint frames of that pose; every clip re-runs the 4-frame bookend ramps on the graded frames so frame 0 and the last frame equal that shared canon",
      window: "precise plate glass mask = enclosed non-frame region after flood-filling the brown frame outline from the image border; the per-frame key may reach 6 px outside it, but the soft plate gate stops the bright wall outside the arch. Target glass is sampled from a 4 px-eroded core and extended 24 px under the mullions/frame before a 2 px smooth.",
      dogOcclusion: "dog mask = max-channel difference from the clip's own start canon (day frame 0) > 25, dilated 3 px; plates are never pasted on masked pixels",
      lightMap: "sigma-25 per-channel gain fitted on the plate with the precise window glass + 12 px margin excluded, so the wall next to the window is not tinted",
      canonGain: "one constant per-clip, per-channel gain = canon / median body frame over the static ceiling+left-wall background (window and dog excluded), applied to the raw clip before the 4-frame bookend ramp; MK-V-09 retuned x0.999",
      backgrounds: "bg_morning/bg_day/bg_evening from out/base-pack/b2/bookend/canon/empty.png, graded with the same per-phase models and registration as the clips",
    },
    backgrounds,
    clips: dayResults,
    armchairClips: armchairResults,
    nightClips: nightResults,
    seams,
    skipped: [
      "MK-H-09 original (b3) - superseded by b3-fix retake v2 and 2x-all",
      "MK-H-09 2x-hold (b3-fix) - Pavel Р±СЂР°Рє",
      "MK-H-16 original (b3) - superseded by b3-fix retake v2",
    ],
    phaseAliasing: PHASE_ALIAS_NOTE,
  };
  await writeFile(path.join(PACK, "export-report.json"), `${JSON.stringify(report, null, 2)}\n`, "utf8");

  console.log("Done");
  console.log(JSON.stringify({ manifestClips: manifest.clips.length, daySources: dayResults.length, nightSources: nightResults.length }, null, 2));
}

main().catch((error) => {
  console.error(error?.stack || String(error));
  process.exit(1);
});
