#!/usr/bin/env node
// Builds out/packs/mikki_room_v2/review_fix.jpg:
//   3x window crops old | new | new high-pass for bg_morning, bg_evening,
//   one morning clip and one evening clip, plus luma-over-time plots for 3 clips.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { readFile } from "node:fs/promises";
import path from "node:path";
import sharp from "sharp";
import { FPS, FRAME_BYTES, H, NPIX, W } from "./room_v2_grade.mjs";

const req = createRequire(import.meta.url);
const ffmpeg = req("ffmpeg-static");
const ROOT = process.cwd();
const NEW = path.join(ROOT, "out/packs/mikki_room_v2");
const OLD = path.join(ROOT, "out/packs/mikki_room_v2_prev2");
const CROP = { left: 16, top: 376, width: 192, height: 544 };
const SCALE = 3;
const CELL_W = CROP.width * SCALE;
const CELL_H = CROP.height * SCALE;

const luma = (buf, o) => 0.299 * buf[o] + 0.587 * buf[o + 1] + 0.114 * buf[o + 2];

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

function streamMeans(file, mask) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, ["-v", "error", "-i", file, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { windowsHide: true });
    let pending = Buffer.alloc(0);
    const means = [];
    let err = "";
    child.stdout.on("data", (chunk) => {
      pending = Buffer.concat([pending, chunk]);
      while (pending.length >= FRAME_BYTES) {
        const frame = pending.subarray(0, FRAME_BYTES);
        let sum = 0, count = 0;
        for (let p = 0; p < NPIX; p++) if (mask[p]) { sum += luma(frame, p * 3); count++; }
        means.push(sum / Math.max(1, count));
        pending = pending.subarray(FRAME_BYTES);
      }
    });
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", (code) => (code ? reject(new Error(err)) : resolve(means)));
  });
}

function gaussKernel(sigma) {
  const radius = Math.ceil(sigma * 3);
  const k = new Float32Array(radius * 2 + 1);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k[i + radius] = v; sum += v; }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  return { k, radius };
}

function highPassCrop(rgb, width, height, sigma = 6) {
  const { k, radius } = gaussKernel(sigma);
  const l = new Float32Array(width * height);
  for (let p = 0; p < width * height; p++) l[p] = luma(rgb, p * 3);
  const tmp = new Float32Array(width * height), blur = new Float32Array(width * height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    let sum = 0;
    for (let i = -radius; i <= radius; i++) sum += l[y * width + Math.min(width - 1, Math.max(0, x + i))] * k[i + radius];
    tmp[y * width + x] = sum;
  }
  for (let x = 0; x < width; x++) for (let y = 0; y < height; y++) {
    let sum = 0;
    for (let i = -radius; i <= radius; i++) sum += tmp[Math.min(height - 1, Math.max(0, y + i)) * width + x] * k[i + radius];
    blur[y * width + x] = sum;
  }
  const out = Buffer.alloc(width * height * 3);
  for (let p = 0; p < width * height; p++) {
    const v = Math.max(0, Math.min(255, Math.round(128 + (l[p] - blur[p]) * 6)));
    out[p * 3] = v; out[p * 3 + 1] = v; out[p * 3 + 2] = v;
  }
  return out;
}

async function cropRgb(rgb) {
  return sharp(rgb, { raw: { width: W, height: H, channels: 3 } })
    .extract(CROP)
    .resize(CELL_W, CELL_H, { kernel: "nearest" })
    .png()
    .toBuffer();
}

async function cropPng(file) {
  return sharp(file)
    .removeAlpha()
    .extract(CROP)
    .resize(CELL_W, CELL_H, { kernel: "nearest" })
    .png()
    .toBuffer();
}

function labelSvg(text, width, height, size = 34) {
  return Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">
    <rect width="100%" height="100%" fill="#1b1b1b"/>
    <text x="12" y="${Math.round(height * 0.68)}" font-family="Segoe UI, Arial" font-size="${size}" fill="#f2f2f2">${text}</text>
  </svg>`);
}

async function clipCropCell(rel, index, highPass = false) {
  const frame = await extractFrame(path.join(NEW, rel), index);
  if (!highPass) return cropRgb(frame);
  const raw = sharp(frame, { raw: { width: W, height: H, channels: 3 } }).extract(CROP).raw().toBuffer({ resolveWithObject: true });
  const { data, info } = await raw;
  const hp = highPassCrop(data, info.width, info.height);
  return sharp(hp, { raw: { width: info.width, height: info.height, channels: 3 } }).resize(CELL_W, CELL_H, { kernel: "nearest" }).png().toBuffer();
}

function linePlotSvg(series, width, height) {
  const padL = 70, padR = 20, padT = 34, padB = 34;
  const plotW = width - padL - padR, plotH = height - padT - padB;
  const all = series.flatMap((s) => s.old.concat(s.new));
  const min = Math.min(...all), max = Math.max(...all);
  const span = Math.max(1, max - min);
  const n = Math.max(...series.map((s) => Math.max(s.old.length, s.new.length)));
  const x = (i) => padL + (i / Math.max(1, n - 1)) * plotW;
  const y = (v) => padT + (1 - (v - min) / span) * plotH;
  const poly = (values, color, dash) => {
    const pts = values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    return `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2.2" ${dash ? 'stroke-dasharray="7 5"' : ""}/>`;
  };
  let body = "";
  for (let g = 0; g <= 4; g++) {
    const v = min + (span * g) / 4;
    body += `<line x1="${padL}" y1="${y(v)}" x2="${width - padR}" y2="${y(v)}" stroke="#333" stroke-width="1"/>`;
    body += `<text x="${padL - 8}" y="${y(v) + 5}" text-anchor="end" font-size="16" fill="#aaa">${v.toFixed(1)}</text>`;
  }
  for (const s of series) {
    body += poly(s.old, "#ff8a65", true);
    body += poly(s.new, "#4fc3f7", false);
  }
  body += `<text x="${padL}" y="22" font-size="18" fill="#eee">${series.map((s) => s.name).join(" | ")}</text>`;
  body += `<text x="${width - padR - 160}" y="22" font-size="15" fill="#ff8a65">old (dashed)</text>`;
  body += `<text x="${width - padR - 60}" y="22" font-size="15" fill="#4fc3f7">new</text>`;
  return Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">${body}</svg>`);
}

async function main() {
  const items = [];
  items.push({ name: "bg_morning", old: await cropPng(path.join(OLD, "bg_morning.png")), new: await cropPng(path.join(NEW, "bg_morning.png")), hp: await (async () => {
    const { data, info } = await sharp(path.join(NEW, "bg_morning.png")).removeAlpha().extract(CROP).raw().toBuffer({ resolveWithObject: true });
    const hp = highPassCrop(data, info.width, info.height);
    return sharp(hp, { raw: { width: info.width, height: info.height, channels: 3 } }).resize(CELL_W, CELL_H, { kernel: "nearest" }).png().toBuffer();
  })() });
  items.push({ name: "bg_evening", old: await cropPng(path.join(OLD, "bg_evening.png")), new: await cropPng(path.join(NEW, "bg_evening.png")), hp: await (async () => {
    const { data, info } = await sharp(path.join(NEW, "bg_evening.png")).removeAlpha().extract(CROP).raw().toBuffer({ resolveWithObject: true });
    const hp = highPassCrop(data, info.data ? info.width : info.width, info.height);
    return sharp(hp, { raw: { width: info.width, height: info.height, channels: 3 } }).resize(CELL_W, CELL_H, { kernel: "nearest" }).png().toBuffer();
  })() });
  for (const [name, rel] of [["MK-S-01__morning", "clips/MK-S-01__morning.mp4"], ["MK-S-01__evening", "clips/MK-S-01__evening.mp4"]]) {
    items.push({ name, old: await cropRgb(await extractFrame(path.join(OLD, rel), 30)), new: await clipCropCell(rel, 30), hp: await clipCropCell(rel, 30, true) });
  }

  const headerH = 70;
  const rowLabelW = 290;
  const rowH = CELL_H + 54;
  const sheetW = rowLabelW + CELL_W * 3 + 20;
  const sheetH = headerH + rowH * items.length + 3 * 360 + 40;

  const composites = [];
  composites.push({ input: labelSvg("mikki_room_v2 window fix - 3x crops  |  old (prev2)  |  new  |  new high-pass", sheetW, headerH, 32), left: 0, top: 0 });
  let top = headerH;
  for (const item of items) {
    composites.push({ input: labelSvg(item.name, rowLabelW, CELL_H), left: 0, top });
    composites.push({ input: item.old, left: rowLabelW, top });
    composites.push({ input: item.new, left: rowLabelW + CELL_W, top });
    composites.push({ input: item.hp, left: rowLabelW + CELL_W * 2, top });
    top += rowH;
  }
  top += 10;
  const plotMask = new Uint8Array(NPIX);
  for (let y = 0; y < 340; y++) for (let x = 0; x < W; x++) plotMask[y * W + x] = 1;
  for (let y = 380; y < 1050; y++) for (let x = 0; x < 25; x++) plotMask[y * W + x] = 1;
  const plots = [
    { name: "MK-S-01 (day)", rel: "clips/MK-S-01.mp4" },
    { name: "MK-S-13__evening", rel: "clips/MK-S-13__evening.mp4" },
    { name: "MK-S-05 (night)", rel: "clips/MK-S-05.mp4" },
  ];
  for (const plot of plots) {
    const [oldMeans, newMeans] = await Promise.all([
      streamMeans(path.join(OLD, plot.rel), plotMask),
      streamMeans(path.join(NEW, plot.rel), plotMask),
    ]);
    const svg = linePlotSvg([{ ...plot, old: oldMeans, new: newMeans }], sheetW - 40, 330);
    composites.push({ input: svg, left: 20, top });
    top += 350;
  }

  await sharp({ create: { width: sheetW, height: sheetH, channels: 3, background: { r: 24, g: 24, b: 24 } } })
    .composite(composites)
    .jpeg({ quality: 90, mozjpeg: true })
    .toFile(path.join(NEW, "review_fix.jpg"));
  console.log(`review_fix.jpg ${sheetW}x${sheetH}`);
}

main().catch((error) => { console.error(error); process.exit(1); });
