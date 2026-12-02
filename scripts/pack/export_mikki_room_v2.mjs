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
  alphaFromFrame, blendRgb, buildRegistered, buildRoomV2Models, dogMaskFor,
  fitClipTransformBuffers, gradeFrame, keyRegionFrom, mae,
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
  { id: "MK-S-19", src: `${PACKED}/../armchair-sleep-test/bookend/MK-S-19.mp4`, start: "armchair", end: "armchair", kind: "idle", family: "idle_armchair", energy: "sleep", hiddenOnly: true },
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

function startEncoder(outFile) {
  const child = spawn(ffmpeg, [
    "-y", "-hide_banner", "-loglevel", "error",
    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", `${W}x${H}`, "-r", String(FPS), "-i", "-",
    "-vf", "format=yuv420p",
    "-c:v", "libx264", "-preset", "slow", "-crf", "18",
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

async function buildCanonGrades(models, regsMorning, regsEvening, dayReg, decodedCanons, alphaEvening) {
  const canon = {};
  for (const pose of Object.keys(CANON)) {
    let src = decodedCanons[pose];
    if (!src) {
      src = await sharp(CANON[pose]).removeAlpha().raw().toBuffer();
      if (src.length !== FRAME_BYTES) throw new Error(`canon ${pose}: ${src.length} bytes`);
    }
    const occl = dogMaskFor(src, dayReg);
    canon[pose] = {
      source: src,
      morning: gradeFrame(src, models.models.morning.luts, models.models.morning.m, regsMorning.gainsReg.v2a, regsMorning.alphaReg, occl, regsMorning.targetReg),
      evening: gradeFrame(src, models.models.evening.luts, models.models.evening.m, regsEvening.gainsReg.v3, alphaEvening, occl, regsEvening.targetReg, true),
    };
  }
  return canon;
}

async function processDayClip(clip, models, canon, regsMorning, regsEvening, fitInfo, dayReg, alphaEvening) {
  const src = path.resolve(ROOT, clip.src);
  if (!existsSync(src)) throw new Error(`missing source ${src}`);
  const duration = await probeDuration(src);
  const expectedFrames = Math.round(duration * FPS);
  const dayFile = path.join(CLIPS_DIR, `${safeName(clip.id)}.mp4`);
  const morningFile = path.join(CLIPS_DIR, `${safeName(clip.id)}__morning.mp4`);
  const eveningFile = path.join(CLIPS_DIR, `${safeName(clip.id)}__evening.mp4`);
  copyFileSync(src, dayFile);

  const morningEncoder = startEncoder(morningFile);
  const eveningEncoder = startEncoder(eveningFile);
  let first = null, last = null;
  const frameCount = await streamFrames(src, async (frame, index) => {
    if (index === 0) first = Buffer.from(frame);
    last = Buffer.from(frame);
    const occl = dogMaskFor(frame, dayReg);
    const morningRaw = gradeFrame(frame, models.models.morning.luts, models.models.morning.m, regsMorning.gainsReg.v2a, regsMorning.alphaReg, occl, regsMorning.targetReg);
    const eveningRaw = gradeFrame(frame, models.models.evening.luts, models.models.evening.m, regsEvening.gainsReg.v3, alphaEvening, occl, regsEvening.targetReg, true);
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
    await morningEncoder.write(morningBuf);
    await eveningEncoder.write(eveningBuf);
  });
  await Promise.all([morningEncoder.end(), eveningEncoder.end()]);
  if (frameCount !== expectedFrames) throw new Error(`${clip.id}: decoded ${frameCount}, expected ${expectedFrames}`);
  if (!first || !last) throw new Error(`${clip.id}: no frames`);

  const firstVsCanon = mae(first, canon[clip.start].source, DOG_BOX.x0, DOG_BOX.y0, DOG_BOX.x1, DOG_BOX.y1);
  const lastVsCanon = mae(last, canon[clip.end].source, DOG_BOX.x0, DOG_BOX.y0, DOG_BOX.x1, DOG_BOX.y1);

  return {
    id: clip.id,
    src: clip.src,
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
async function processArmchairClip(clip, models, canon, regsEvening, dayReg, alphaEvening) {
  const src = path.resolve(ROOT, clip.src);
  if (!existsSync(src)) throw new Error(`missing source ${src}`);
  const duration = await probeDuration(src);
  const expectedFrames = Math.round(duration * FPS);
  const dayFile = path.join(CLIPS_DIR, `${safeName(clip.id)}.mp4`);
  const eveningFile = path.join(CLIPS_DIR, `${safeName(clip.id)}__evening.mp4`);
  copyFileSync(src, dayFile);

  const eveningEncoder = startEncoder(eveningFile);
  let first = null, last = null;
  const frameCount = await streamFrames(src, async (frame, index) => {
    if (index === 0) first = Buffer.from(frame);
    last = Buffer.from(frame);
    const occl = dogMaskFor(frame, dayReg);
    const eveningRaw = gradeFrame(frame, models.models.evening.luts, models.models.evening.m, regsEvening.gainsReg.v3, alphaEvening, occl, regsEvening.targetReg, true);
    let eveningBuf = eveningRaw;
    if (index === 0) eveningBuf = canon[clip.start].evening;
    else if (index < 4) eveningBuf = blendRgb(eveningRaw, canon[clip.start].evening, (4 - index) / 4);
    else if (index >= expectedFrames - 4) eveningBuf = blendRgb(eveningRaw, canon[clip.end].evening, (index - (expectedFrames - 4) + 1) / 4);
    await eveningEncoder.write(eveningBuf);
  });
  await eveningEncoder.end();
  if (frameCount !== expectedFrames) throw new Error(`${clip.id}: decoded ${frameCount}, expected ${expectedFrames}`);
  if (!first || !last) throw new Error(`${clip.id}: no frames`);

  return {
    id: clip.id,
    src: clip.src,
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
    firstVsCanonDogBox: mae(first, canon[clip.start].source, DOG_BOX.x0, DOG_BOX.y0, DOG_BOX.x1, DOG_BOX.y1),
    lastVsCanonDogBox: mae(last, canon[clip.end].source, DOG_BOX.x0, DOG_BOX.y0, DOG_BOX.x1, DOG_BOX.y1),
    usedIdentityForGrade: false,
    gradeTransform: { s: regsEvening.transform.s, tx: regsEvening.transform.tx, ty: regsEvening.transform.ty },
  };
}
async function buildBackgrounds(models, regsMorning, regsEvening, dayReg, alphaEvening) {
  const src = await sharp(EMPTY_PLATE).removeAlpha().raw().toBuffer();
  if (src.length !== FRAME_BYTES) throw new Error(`empty plate: ${src.length} bytes`);
  const occl = dogMaskFor(src, dayReg);
  const morning = gradeFrame(src, models.models.morning.luts, models.models.morning.m, regsMorning.gainsReg.v2a, regsMorning.alphaReg, occl, regsMorning.targetReg);
  const evening = gradeFrame(src, models.models.evening.luts, models.models.evening.m, regsEvening.gainsReg.v3, alphaEvening, occl, regsEvening.targetReg, true);
  const write = (buffer, name) => sharp(buffer, { raw: { width: W, height: H, channels: 3 } }).png({ compressionLevel: 6 }).toFile(path.join(PACK, name));
  await write(src, "bg_day.png");
  await write(morning, "bg_morning.png");
  await write(evening, "bg_evening.png");
  return { morning: "bg_morning.png", day: "bg_day.png", evening: "bg_evening.png" };
}

async function copyNightClip(clip) {
  const src = path.resolve(ROOT, clip.src);
  if (!existsSync(src)) throw new Error(`missing source ${src}`);
  const duration = await probeDuration(src);
  const out = path.join(CLIPS_DIR, `${safeName(clip.id)}.mp4`);
  copyFileSync(src, out);
  return {
    id: clip.id,
    src: clip.src,
    start: clip.start,
    end: clip.end,
    kind: clip.kind,
    family: clip.family,
    durationSec: Number(duration.toFixed(6)),
    frames: Math.round(duration * FPS),
    files: { night: path.relative(PACK, out).replaceAll("\\", "/") },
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
  if (process.argv.includes("--finish")) {
    const backgrounds = { morning: "bg_morning.png", day: "bg_day.png", evening: "bg_evening.png" };
    for (const file of Object.values(backgrounds)) {
      if (!existsSync(path.join(PACK, file))) throw new Error(`missing background ${file}`);
    }
    const dayResults = [];
    for (const clip of DAY_CLIPS) {
      const src = path.resolve(ROOT, clip.src);
      const duration = await probeDuration(src);
      const frames = Math.round(duration * FPS);
      const files = {
        day: `clips/${safeName(clip.id)}.mp4`,
        morning: `clips/${safeName(clip.id)}__morning.mp4`,
        evening: `clips/${safeName(clip.id)}__evening.mp4`,
      };
      for (const file of Object.values(files)) {
        if (!existsSync(path.join(PACK, file))) throw new Error(`missing output ${file}`);
      }
      dayResults.push({
        id: clip.id, src: clip.src, start: clip.start, end: clip.end, kind: clip.kind, family: clip.family,
        durationSec: Number(duration.toFixed(6)), frames, files,
      });
    }
    const armchair = ARMCHAIR_CLIPS[0];
    const armchairSrc = path.resolve(ROOT, armchair.src);
    const armchairDuration = await probeDuration(armchairSrc);
    for (const file of [`clips/${safeName(armchair.id)}.mp4`, `clips/${safeName(armchair.id)}__evening.mp4`]) {
      if (!existsSync(path.join(PACK, file))) throw new Error(`missing output ${file}`);
    }
    const armchairResults = [{
      id: armchair.id, src: armchair.src, start: armchair.start, end: armchair.end, kind: armchair.kind,
      family: armchair.family, energy: armchair.energy, hiddenOnly: armchair.hiddenOnly,
      durationSec: Number(armchairDuration.toFixed(6)), frames: Math.round(armchairDuration * FPS),
      files: { day: `clips/${safeName(armchair.id)}.mp4`, evening: `clips/${safeName(armchair.id)}__evening.mp4` },
    }];
    const nightResults = [];
    for (const clip of NIGHT_CLIPS) nightResults.push(await copyNightClip(clip));
    const manifest = buildManifest(dayResults, nightResults, armchairResults[0], backgrounds);
    await writeFile(path.join(PACK, "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
    const resultsById = new Map([...dayResults, ...armchairResults, ...nightResults].map((result) => [result.id, result]));
    const seams = await measureSeams(manifest, resultsById);
    const report = {
      generatedAt: new Date().toISOString(),
      pack: "mikki_room_v2",
      encode: {
        libx264: "slow", crf: 18, fps: FPS, pixelFormat: "yuv420p",
        color: "bt709 / tv", faststart: true, keyframes: "single at frame 0",
      },
      grade: {
        morning: "gradev2 v2a: global curves + 3x3 matrix + sigma-25 per-channel light map + fixed plate window alpha; per-frame dog mask excludes the paste",
        evening: "gradev3: v2a outside the window, fixed per-phase window alpha from the empty plate, evening target glass; per-frame dog mask excludes the paste",
        transform: "checked pack-wide similarity 0.9775,0,0; per-clip fits were measured during the full export (31/32 clips preferred 0.9775, MK-V-04 preferred 0.98)",
        anchorFrames: "one graded canon per phase+pose built from the median decoded endpoint frames of that pose; every clip re-runs the 4-frame bookend ramps on the graded frames so frame 0 and the last frame equal that shared canon",
        dogOcclusion: "dog mask = max-channel difference from the clean plate at 0.9775 registration > 25, dilated 3 px; plates are never pasted on masked pixels",
        backgrounds: "bg_morning/bg_day/bg_evening from out/base-pack/b2/bookend/canon/empty.png, graded with the same per-phase models and registration as the clips",
      },
      backgrounds,
      clips: dayResults,
      armchairClips: armchairResults,
      nightClips: nightResults,
      seams,
      skipped: [
        "MK-H-09 original (b3) - superseded by b3-fix retake v2 and 2x-all",
        "MK-H-09 2x-hold (b3-fix) - Pavel брак",
        "MK-H-16 original (b3) - superseded by b3-fix retake v2",
      ],
      phaseAliasing: PHASE_ALIAS_NOTE,
    };
    await writeFile(path.join(PACK, "export-report.json"), `${JSON.stringify(report, null, 2)}\n`, "utf8");
    console.log(JSON.stringify({ manifestClips: manifest.clips.length, uniqueFiles: new Set(manifest.clips.map((clip) => clip.file)).size }, null, 2));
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
  const keyIdx = keyRegionFrom(regsMorning.binaryReg);
  console.log(`  key region ${keyIdx.length} px in clip coordinates`);

  const dayReg = regsMorning.dayReg;
  const emptySrc = await sharp(EMPTY_PLATE).removeAlpha().raw().toBuffer();
  if (emptySrc.length !== FRAME_BYTES) throw new Error(`empty plate: ${emptySrc.length} bytes`);
  const alphaEvening = alphaFromFrame(emptySrc, keyIdx);

  console.log("Decoding shared pose canons from the bookended source frames");
  const decodedCanons = await buildDecodedCanons(DAY_CLIPS, ARMCHAIR_CLIPS);
  console.log("Grading canonical anchors per pose with the checked similarity");
  const canon = await buildCanonGrades(models, regsMorning, regsEvening, dayReg, decodedCanons, alphaEvening);
  console.log("Building per-phase empty-room backgrounds");
  const backgrounds = await buildBackgrounds(models, regsMorning, regsEvening, dayReg, alphaEvening);

  const dayResults = [];
  for (const clip of dayClips) {
    console.log(`  day ${clip.id} (${clip.kind})`);
    dayResults.push(await processDayClip(clip, models, canon, regsMorning, regsEvening, fits.get(clip.id), dayReg, alphaEvening));
  }
  const armchairResults = [];
  for (const clip of armchairClips) {
    console.log(`  armchair ${clip.id} (day + evening)`);
    armchairResults.push(await processArmchairClip(clip, models, canon, regsEvening, dayReg, alphaEvening));
  }
  const nightResults = [];
  for (const clip of nightClips) {
    console.log(`  night ${clip.id} (${clip.kind})`);
    nightResults.push(await copyNightClip(clip));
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
      morning: "gradev2 v2a: global curves + 3x3 matrix + sigma-25 per-channel light map + fixed plate window alpha; per-frame dog mask excludes the paste",
      evening: "gradev3: v2a outside the window, fixed per-phase window alpha from the empty plate, evening target glass; per-frame dog mask excludes the paste",
      transform: `checked pack-wide similarity ${chosen.s},${chosen.tx},${chosen.ty} (identity was best for ${identityCount}/${fitValues.length} clips); per-clip fit results are in clips[].identityCheck`,
      anchorFrames: "one graded canon per phase+pose built from the median decoded endpoint frames of that pose; every clip re-runs the 4-frame bookend ramps on the graded frames so frame 0 and the last frame equal that shared canon",
      dogOcclusion: "dog mask = max-channel difference from the clean plate at 0.9775 registration > 25, dilated 3 px; plates are never pasted on masked pixels",
      backgrounds: "bg_morning/bg_day/bg_evening from out/base-pack/b2/bookend/canon/empty.png, graded with the same per-phase models and registration as the clips",
    },
    backgrounds,
    clips: dayResults,
    armchairClips: armchairResults,
    nightClips: nightResults,
    seams,
    skipped: [
      "MK-H-09 original (b3) - superseded by b3-fix retake v2 and 2x-all",
      "MK-H-09 2x-hold (b3-fix) - Pavel брак",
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
