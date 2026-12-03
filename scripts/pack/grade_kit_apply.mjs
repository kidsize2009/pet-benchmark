#!/usr/bin/env node
// Reference implementation of the on-device morning/evening grade.
// Uses only grade.json + the textures in grade/, plus the day clip frame and its
// frame 0 as the dog reference. Single frame, no temporal median.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { readFile, writeFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";
import path from "node:path";
import sharp from "sharp";
import { FPS, FRAME_BYTES, H, NPIX, W } from "./room_v2_grade.mjs";
import { readPng16 } from "./png16.mjs";

const req = createRequire(import.meta.url);
const ffmpeg = req("ffmpeg-static");
const ROOT = process.cwd();
const DEFAULT_GRADE = path.join(ROOT, "out/packs/mikki_room_v2/grade");

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const clamp255 = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);
const luma = (r, g, b) => 0.299 * r + 0.587 * g + 0.114 * b;

function probeDuration(file) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, ["-hide_banner", "-i", file], { windowsHide: true });
    let err = "";
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", () => {
      const match = err.match(/Duration: (\d+):(\d+):(\d+(?:\.\d+)?)/);
      if (!match) reject(new Error(`ffmpeg duration ${file}`));
      else resolve(Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3]));
    });
  });
}

function extractFrame(file, index) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, ["-v", "error", "-i", file, "-vf", `select=eq(n\\,${index})`, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { windowsHide: true });
    const chunks = [];
    let err = "";
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", (code) => (code ? reject(new Error(err)) : resolve(Buffer.concat(chunks).subarray(0, FRAME_BYTES))));
  });
}

function bilinear8(data, x, y) {
  const x0 = Math.max(0, Math.min(W - 1, Math.floor(x))), y0 = Math.max(0, Math.min(H - 1, Math.floor(y)));
  const x1 = Math.min(W - 1, x0 + 1), y1 = Math.min(H - 1, y0 + 1);
  const fx = x - x0, fy = y - y0;
  const p = (xx, yy) => yy * W + xx;
  const a = data[p(x0, y0)] * (1 - fx) * (1 - fy) + data[p(x1, y0)] * fx * (1 - fy) + data[p(x0, y1)] * (1 - fx) * fy + data[p(x1, y1)] * fx * fy;
  return a;
}

function bilinear8Rgb(data, x, y, c) {
  const x0 = Math.max(0, Math.min(W - 1, Math.floor(x))), y0 = Math.max(0, Math.min(H - 1, Math.floor(y)));
  const x1 = Math.min(W - 1, x0 + 1), y1 = Math.min(H - 1, y0 + 1);
  const fx = x - x0, fy = y - y0;
  const p = (xx, yy) => (yy * W + xx) * 3 + c;
  return data[p(x0, y0)] * (1 - fx) * (1 - fy) + data[p(x1, y0)] * fx * (1 - fy) + data[p(x0, y1)] * (1 - fx) * fy + data[p(x1, y1)] * fx * fy;
}

function bilinear16(data, x, y, c) {
  const x0 = Math.max(0, Math.min(W - 1, Math.floor(x))), y0 = Math.max(0, Math.min(H - 1, Math.floor(y)));
  const x1 = Math.min(W - 1, x0 + 1), y1 = Math.min(H - 1, y0 + 1);
  const fx = x - x0, fy = y - y0;
  const p = (xx, yy) => (yy * W + xx) * 3 + c;
  return data[p(x0, y0)] * (1 - fx) * (1 - fy) + data[p(x1, y0)] * fx * (1 - fy) + data[p(x0, y1)] * (1 - fx) * fy + data[p(x1, y1)] * fx * fy;
}

function keyValue(r, g, b, k) {
  const l = (r + g + b) / 3;
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), sat = mx - mn;
  const s = clamp01;
  const blue = s((b - r + k.blue.bMinusR) / k.blue.bMinusRRange) * s((l + k.blue.lOffset) / k.blue.lRange) * s((b - g + k.blue.bMinusG) / k.blue.bMinusGRange);
  const green = s((g - b + k.green.gMinusB) / k.green.gMinusBRange) * s((g - r + k.green.gMinusR) / k.green.gMinusRRange) * s((l + k.green.lOffset) / k.green.lRange);
  const cloud = s((l + k.cloud.lOffset) / k.cloud.lRange) * s((k.cloud.satMax - sat) / k.cloud.satRange) * s((b - r + k.cloud.bMinusR) / k.cloud.bMinusRRange);
  return Math.max(blue, green, cloud);
}

function smoothstep(lo, hi, v) {
  const t = clamp01((v - lo) / Math.max(1e-6, hi - lo));
  return t * t * (3 - 2 * t);
}

function dilate(mask, radius) {
  const out = new Uint8Array(NPIX);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let hit = 0;
    for (let dy = -radius; dy <= radius && !hit; dy++) for (let dx = -radius; dx <= radius && !hit; dx++) {
      const nx = x + dx, ny = y + dy;
      if (nx >= 0 && nx < W && ny >= 0 && ny < H && mask[ny * W + nx]) hit = 1;
    }
    out[y * W + x] = hit;
  }
  return out;
}

export async function loadGradeKit(gradeDir = DEFAULT_GRADE) {
  const json = JSON.parse(await readFile(path.join(gradeDir, "grade.json"), "utf8"));
  const load8 = async (name) => {
    const { data } = await sharp(path.join(gradeDir, name)).removeAlpha().raw().toBuffer({ resolveWithObject: true });
    return data;
  };
  const load1 = async (name) => {
    const { data } = await sharp(path.join(gradeDir, name)).removeAlpha().extractChannel(0).raw().toBuffer({ resolveWithObject: true });
    return data;
  };
  const load16 = async (name) => {
    return readPng16(path.join(gradeDir, name)).data;
  };
  const textures = {
    mask: await load1(json.window.mask.file),
    target: {
      morning: await load8(json.window.target_glass.morning.file),
      evening: await load8(json.window.target_glass.evening.file),
    },
    light: {
      morning: await load16(json.light_map.morning.file),
      evening: await load16(json.light_map.evening.file),
    },
  };
  return { json, textures };
}

export function applyGradeKit(dayFrame, refFrame, clipId, phase, kit) {
  const { json, textures } = kit;
  const reg = json.registration[clipId] ?? json.registration.default ?? { s: 0.9775, tx: 0, ty: 0 };
  const luts = json.tone_curves[phase];
  const m = json.matrix[phase];
  const offset = json.offset?.[phase] ?? [0, 0, 0];
  const light = textures.light[phase];
  const target = textures.target[phase];
  const mask = textures.mask;
  const lumaWeight = json.window.luma_weight ?? 0.5;
  const lo = json.window.key.thresholds.lo, hi = json.window.key.thresholds.hi;
  const dog = json.window.dog_rejection;
  const dogMask = new Uint8Array(NPIX);
  if (dog && refFrame) {
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = y * W + x, o = p * 3;
      const d = Math.max(Math.abs(dayFrame[o] - refFrame[o]), Math.abs(dayFrame[o + 1] - refFrame[o + 1]), Math.abs(dayFrame[o + 2] - refFrame[o + 2]));
      if (d > dog.threshold) dogMask[p] = 1;
    }
  }
  const dogD = dog ? dilate(dogMask, dog.dilate) : null;
  if (dogD) for (let y = 0; y < 640; y++) for (let x = 0; x < W; x++) dogD[y * W + x] = 0;

  const out = Buffer.alloc(FRAME_BYTES);
  const gainEnc = json.light_map[phase].encoding;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x, o = p * 3;
    const X = Math.max(0, Math.min(W - 1, 360 + (x - 360) * reg.s + reg.tx));
    const Y = Math.max(0, Math.min(H - 1, 640 + (y - 640) * reg.s + reg.ty));
    let R = luts[0][dayFrame[o]];
    let G = luts[1][dayFrame[o + 1]];
    let B = luts[2][dayFrame[o + 2]];
    const r2 = m[0][0] * R + m[0][1] * G + m[0][2] * B + offset[0];
    const g2 = m[1][0] * R + m[1][1] * G + m[1][2] * B + offset[1];
    const b2 = m[2][0] * R + m[2][1] * G + m[2][2] * B + offset[2];
    const lr = gainEnc.offset + (bilinear16(light, X, Y, 0) / 65535) * gainEnc.scale;
    const lg = gainEnc.offset + (bilinear16(light, X, Y, 1) / 65535) * gainEnc.scale;
    const lb = gainEnc.offset + (bilinear16(light, X, Y, 2) / 65535) * gainEnc.scale;
    R = clamp255(r2 * lr); G = clamp255(g2 * lg); B = clamp255(b2 * lb);

    if (!dogD || !dogD[p]) {
      const key = keyValue(dayFrame[o], dayFrame[o + 1], dayFrame[o + 2], json.window.key);
      const gate = bilinear8(mask, X, Y) / 255;
      const a = smoothstep(lo, hi, key) * gate;
      if (a > 0.001) {
        const targetIdentity = (json.window.target_glass[phase].sampling ?? "").startsWith("identity");
        const tX = targetIdentity ? x : X;
        const tY = targetIdentity ? y : Y;
        const tr = bilinear8Rgb(target, tX, tY, 0);
        const tg = bilinear8Rgb(target, tX, tY, 1);
        const tb = bilinear8Rgb(target, tX, tY, 2);
        const drop = (1 - lumaWeight) * (luma(tr, tg, tb) - luma(R, G, B));
        R += a * ((tr - R) - drop);
        G += a * ((tg - G) - drop);
        B += a * ((tb - B) - drop);
      }
    }
    out[o] = Math.round(clamp255(R)); out[o + 1] = Math.round(clamp255(G)); out[o + 2] = Math.round(clamp255(B));
  }
  return out;
}

async function main() {
  const args = process.argv.slice(2);
  const get = (name) => {
    const index = args.indexOf(name);
    return index >= 0 ? args[index + 1] : null;
  };
  const day = get("--day");
  const clipId = get("--clip");
  const phase = get("--phase");
  const outFile = get("--out");
  const frameIndex = Number(get("--frame") ?? "0");
  const gradeDir = get("--grade") ?? DEFAULT_GRADE;
  if (!day || !clipId || !phase || !outFile) throw new Error("usage: --day <mp4> --clip <id> --phase morning|evening --frame N --out <png>");
  const kit = await loadGradeKit(gradeDir);
  const duration = await probeDuration(day);
  const last = Math.max(0, Math.round(duration * FPS) - 1);
  const index = Math.max(0, Math.min(last, frameIndex));
  const [frame, ref] = await Promise.all([extractFrame(day, index), extractFrame(day, 0)]);
  const result = applyGradeKit(frame, ref, clipId, phase, kit);
  await sharp(result, { raw: { width: W, height: H, channels: 3 } }).png({ compressionLevel: 9 }).toFile(outFile);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((error) => { console.error(error); process.exit(1); });
}
