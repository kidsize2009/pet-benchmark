#!/usr/bin/env node
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import {
  W,
  H,
  affineScale,
  dilate,
  distanceToSeed,
  ellipseMask,
  fitAffineEcc,
  gray,
  highPassRatio,
  maeOutside,
  readRgb,
  smoothstep,
  warpMask,
  warpRgb,
  writeMask,
  writeRgb,
} from "./lib_ecc.mjs";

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
const CANON = path.join(OUT, "canon");
const WORK = path.join(OUT, "work", "canon-sheet");
const SIDE = path.join(OUT, "seedance", "side-sleep-seedance");
const RAW = path.join(SIDE, "raw");
const MASKS = path.join(SIDE, "masks");
const POSES = path.join(OUT, "poses");
const CROPS = path.join(OUT, "review", "crops");
const METRICS = path.join(OUT, "canon_metrics.json");

const B1 = path.join(ROOT, "out", "base-pack", "b1", "bookend", "canon");
const CUSHION = { cx: 219, cy: 1107.5, rx: 200, ry: 95 };
const DILATE = 30;
const FEATHER = 30;

const PICKS = [
  { phase: "day", take: "day_s2", canon: path.join(B1, "day_sleeping.png"), mask: path.join(MASKS, "day_s2.png") },
  { phase: "night", take: "night_s1", canon: path.join(B1, "night_sleeping.png"), mask: path.join(MASKS, "night_s1.png") },
];

const COPIES = [
  { src: path.join(POSES, "day_rest_v3.png"), dst: path.join(CANON, "day_rest.png") },
  { src: path.join(POSES, "day_window_v2.png"), dst: path.join(CANON, "day_window.png") },
  { src: path.join(POSES, "night_rest_v3.png"), dst: path.join(CANON, "night_rest.png") },
];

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

async function exists(file) {
  try {
    await readFile(file);
    return true;
  } catch {
    return false;
  }
}

async function extractLast(file, outFile) {
  await mkdir(path.dirname(outFile), { recursive: true });
  const { stdout } = await runProcess(ffprobe, [
    "-v", "error", "-select_streams", "v:0",
    "-show_entries", "stream=nb_frames,duration,r_frame_rate",
    "-of", "json", file,
  ]);
  const stream = JSON.parse(stdout).streams?.[0];
  if (!stream) throw new Error(`no video stream: ${file}`);
  const [num, den] = String(stream.r_frame_rate || "0/1").split("/").map(Number);
  const fps = den ? num / den : num;
  const frames = Number(stream.nb_frames) || Math.round(Number(stream.duration) * fps);
  await runProcess(ffmpeg, [
    "-y", "-v", "error", "-i", file,
    "-vf", `select=eq(n\\,${Math.max(0, frames - 1)})`,
    "-vframes", "1", outFile,
  ]);
  return frames;
}

function loadMaskFile(rgb) {
  const mask = new Uint8Array(W * H);
  for (let p = 0; p < mask.length; p += 1) {
    const o = p * rgb.channels;
    mask[p] = rgb.data[o] > 128 ? 1 : 0;
  }
  return mask;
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

async function crop3x(srcFile, outFile, box) {
  const meta = await sharp(srcFile).metadata();
  const left = Math.max(0, Math.floor(box.left));
  const top = Math.max(0, Math.floor(box.top));
  const width = Math.min(meta.width - left, Math.ceil(box.width));
  const height = Math.min(meta.height - top, Math.ceil(box.height));
  await sharp(srcFile)
    .extract({ left, top, width, height })
    .resize(width * 3, height * 3, { kernel: "lanczos3" })
    .jpeg({ quality: 92 })
    .toFile(outFile);
}

function bboxOf(mask) {
  let minx = W;
  let miny = H;
  let maxx = -1;
  let maxy = -1;
  let n = 0;
  for (let y = 0; y < H; y += 1) {
    for (let x = 0; x < W; x += 1) {
      if (!mask[y * W + x]) continue;
      n += 1;
      if (x < minx) minx = x;
      if (x > maxx) maxx = x;
      if (y < miny) miny = y;
      if (y > maxy) maxy = y;
    }
  }
  if (!n) return null;
  return { minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1, area: n };
}

function buildStaticMask(canonDog) {
  const mask = new Uint8Array(W * H);
  const excl = dilate(canonDog, W, H, 60);
  const bed = ellipseMask(CUSHION.cx, CUSHION.cy, CUSHION.rx + 40, CUSHION.ry + 40);
  for (let y = 160; y < H - 80; y += 1) {
    for (let x = 20; x < W - 20; x += 1) {
      const p = y * W + x;
      if (excl[p] || bed[p]) continue;
      mask[p] = 1;
    }
  }
  return mask;
}

function compose(canon, rawWarp, dogMaskWarp) {
  const cushion = ellipseMask(CUSHION.cx, CUSHION.cy, CUSHION.rx, CUSHION.ry);
  const core = new Uint8Array(W * H);
  for (let p = 0; p < core.length; p += 1) core[p] = dogMaskWarp[p] || cushion[p] ? 1 : 0;
  const zone = dilate(core, W, H, DILATE);
  const distToCore = distanceToSeed(core, W, H);
  const out = Buffer.from(canon.data);
  const alpha = new Float32Array(W * H);
  for (let p = 0; p < core.length; p += 1) {
    if (!zone[p]) continue;
    const a = core[p] ? 1 : 1 - smoothstep(distToCore[p] / FEATHER);
    alpha[p] = a;
    if (a <= 0) continue;
    const o = p * 3;
    for (let c = 0; c < 3; c += 1) {
      out[o + c] = Math.round(canon.data[o + c] * (1 - a) + rawWarp[o + c] * a);
    }
  }
  for (let p = 0; p < dogMaskWarp.length; p += 1) {
    if (!dogMaskWarp[p]) continue;
    const o = p * 3;
    out[o] = rawWarp[o];
    out[o + 1] = rawWarp[o + 1];
    out[o + 2] = rawWarp[o + 2];
    alpha[p] = 1;
  }
  const ring = new Uint8Array(W * H);
  for (let p = 0; p < zone.length; p += 1) ring[p] = zone[p] && !core[p] ? 1 : 0;
  const surround = new Uint8Array(W * H);
  const zone30 = dilate(zone, W, H, 30);
  for (let p = 0; p < zone30.length; p += 1) surround[p] = zone30[p] && !zone[p] ? 1 : 0;
  return { out, core, zone, ring, surround, distToCore };
}

async function main() {
  await mkdir(CANON, { recursive: true });
  await mkdir(WORK, { recursive: true });
  await mkdir(CROPS, { recursive: true });

  const records = [];
  for (const pick of PICKS) {
    const lastRaw = path.join(WORK, `${pick.take}_last_raw.png`);
    const frames = await extractLast(path.join(RAW, `${pick.take}.mp4`), lastRaw);
    const canonRgb = await readRgb(pick.canon);
    const rawRgb = await readRgb(lastRaw);
    const canonGray = gray(canonRgb.data, W, H);
    const rawGray = gray(rawRgb.data, W, H);
    const canonDog = await loadMask(path.join(MASKS, pick.phase === "day" ? "day_canon.png" : "night_canon.png"));
    const rawDog = await loadMask(pick.mask);
    const fit = fitAffineEcc(canonGray, rawGray, buildStaticMask(canonDog), { levels: 4, maxIter: 100 });
    const scale = affineScale(fit.p);
    const rawWarp = warpRgb(rawRgb.data, W, H, fit.p);
    const dogWarp = warpMask(rawDog, W, H, fit.p);
    const { out, core, zone, ring, surround } = compose(canonRgb, rawWarp, dogWarp);
    const outside = new Uint8Array(W * H);
    for (let p = 0; p < outside.length; p += 1) outside[p] = zone[p] ? 1 : 0;
    const room = maeOutside(out, canonRgb.data, W, H, outside);
    let dogMax = 0;
    let dogN = 0;
    for (let p = 0; p < dogWarp.length; p += 1) {
      if (!dogWarp[p]) continue;
      const o = p * 3;
      dogMax = Math.max(dogMax, Math.abs(out[o] - rawWarp[o]), Math.abs(out[o + 1] - rawWarp[o + 1]), Math.abs(out[o + 2] - rawWarp[o + 2]));
      dogN += 1;
    }
    const hp = highPassRatio(out, W, H, ring, surround, 12);
    const hp4 = highPassRatio(out, W, H, ring, surround, 4);
    const box = bboxOf(core);
    const pad = 16;
    const cropBox = {
      left: Math.max(0, box.minx - pad),
      top: Math.max(0, box.miny - pad),
      width: box.width + pad * 2,
      height: box.height + pad * 2,
    };
    const canonFile = path.join(CANON, `${pick.phase}_sleep_side.png`);
    await writeRgb(out, W, H, canonFile);
    const cropFile = path.join(CROPS, `${pick.phase}_sleep_side_canon_3x.jpg`);
    await crop3x(canonFile, cropFile, cropBox);
    const zoneMaskFile = path.join(WORK, `${pick.phase}_zone.png`);
    await writeMask(zone, W, H, zoneMaskFile);
    const rec = {
      phase: pick.phase,
      take: pick.take,
      raw: path.relative(ROOT, path.join(RAW, `${pick.take}.mp4`)).replaceAll("\\", "/"),
      last_raw: path.relative(ROOT, lastRaw).replaceAll("\\", "/"),
      canon: path.relative(ROOT, canonFile).replaceAll("\\", "/"),
      crop3x: path.relative(ROOT, cropFile).replaceAll("\\", "/"),
      frames,
      ecc: {
        affine: fit.p,
        scale: Number(scale.toFixed(6)),
        shift_x: Number(fit.p[2].toFixed(3)),
        shift_y: Number(fit.p[5].toFixed(3)),
        cc: Number(fit.cc.toFixed(6)),
        iterations: fit.iterations,
      },
      room_outside_zone: { mae: Number(room.mae.toFixed(6)), max: Number(room.max.toFixed(6)), pixels: room.pixels },
      dog_untouched: { max: dogMax, pixels: dogN },
      high_pass: {
        feather_ring: hp,
        feather_ring_r4: hp4,
        gate: Number((hp.ratio).toFixed(4)),
        pass: hp.ratio <= 1.1,
      },
      zone_pixels: zone.reduce((s, v) => s + v, 0),
      core_bbox: box,
      gates: {
        room_exact: room.max === 0,
        highpass_ok: hp.ratio <= 1.1,
        dog_exact: dogMax === 0,
      },
    };
    records.push(rec);
    console.log(`[${pick.phase}] ${pick.take} frames=${frames} scale=${scale.toFixed(6)} shift=(${fit.p[2].toFixed(2)}, ${fit.p[5].toFixed(2)}) cc=${fit.cc.toFixed(6)} it=${fit.iterations}`);
    console.log(`  room max ${room.max} (${room.pixels}px) | dog max ${dogMax} (${dogN}px) | hp ring ${hp.ratio.toFixed(4)} | gates ${JSON.stringify(rec.gates)}`);
  }

  for (const copy of COPIES) {
    await copyFile(copy.src, copy.dst);
    const name = path.basename(copy.dst, ".png");
    const box = name === "day_window" ? { left: 0, top: 860, width: 360, height: 360 } : { left: 10, top: 980, width: 360, height: 240 };
    await crop3x(copy.dst, path.join(CROPS, `${name}_canon_3x.jpg`), box);
    records.push({
      phase: name,
      copied_from: path.relative(ROOT, copy.src).replaceAll("\\", "/"),
      canon: path.relative(ROOT, copy.dst).replaceAll("\\", "/"),
      crop3x: path.relative(ROOT, path.join(CROPS, `${name}_canon_3x.jpg`)).replaceAll("\\", "/"),
      gates: { copied: true },
    });
  }

  await writeFile(METRICS, `${JSON.stringify({ generated_at: new Date().toISOString(), picks: PICKS.map((p) => p.take), cushion: CUSHION, dilate_px: DILATE, feather_px: FEATHER, records }, null, 2)}\n`, "utf8");
  console.log(`wrote ${path.relative(ROOT, METRICS)}`);
}

await main();
