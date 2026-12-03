#!/usr/bin/env node
// Verifies the Dec-2 window and loop-seam fixes against out/packs/mikki_room_v2_prev2.
// Writes out/packs/mikki_room_v2/fix-gates.json and fix-gates.md.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import sharp from "sharp";
import { FPS, FRAME_BYTES, H, NPIX, W, buildRegistered, buildRoomV2Models, keyPx } from "./room_v2_grade.mjs";

const req = createRequire(import.meta.url);
const ffmpeg = req("ffmpeg-static");
const ROOT = process.cwd();
const NEW = path.join(ROOT, "out/packs/mikki_room_v2");
const OLD = path.join(ROOT, "out/packs/mikki_room_v2_prev2");
const WINDOW = { x0: 20, x1: 200, y0: 380, y1: 1050 };
const WALL = { x0: 200, x1: 260, y0: 600, y1: 900 };

const luma = (buf, p) => {
  const o = p * 3;
  return 0.299 * buf[o] + 0.587 * buf[o + 1] + 0.114 * buf[o + 2];
};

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

async function extractFrames(file, indices) {
  const expr = indices.map((index) => `eq(n\\,${index})`).join("+");
  const { code, stdout, stderr } = await new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, [
      "-v", "error", "-i", file, "-vf", `select=${expr}`, "-vsync", "0",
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
  const data = stdout;
  return indices.map((index, i) => {
    const frame = data.subarray(i * FRAME_BYTES, (i + 1) * FRAME_BYTES);
    if (frame.length !== FRAME_BYTES) throw new Error(`ffmpeg extract ${file}: short frame ${index}`);
    return frame;
  });
}

async function streamFrameMeans(file, mask) {
  return new Promise((resolve, reject) => {
    const child = spawn(ffmpeg, [
      "-v", "error", "-i", file, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], { windowsHide: true });
    let pending = Buffer.alloc(0);
    const means = [];
    let err = "";
    child.stdout.on("data", (chunk) => {
      pending = Buffer.concat([pending, chunk]);
      while (pending.length >= FRAME_BYTES) {
        const frame = pending.subarray(0, FRAME_BYTES);
        let sum = 0, count = 0;
        for (let p = 0; p < NPIX; p++) if (mask[p]) { sum += luma(frame, p); count++; }
        means.push(sum / Math.max(1, count));
        pending = pending.subarray(FRAME_BYTES);
      }
    });
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) reject(new Error(`ffmpeg stream ${file}: ${err}`));
      else resolve(means);
    });
  });
}

function percentile(values, q) {
  const sorted = [...values].sort((a, b) => a - b);
  if (!sorted.length) return 0;
  const index = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * q)));
  return sorted[index];
}

function dilateRect(mask, radius, rect) {
  const out = new Uint8Array(NPIX);
  for (let y = rect.y0; y < rect.y1; y++) for (let x = rect.x0; x < rect.x1; x++) {
    let hit = 0;
    for (let dy = -radius; dy <= radius && !hit; dy++) for (let dx = -radius; dx <= radius && !hit; dx++) {
      const nx = x + dx, ny = y + dy;
      if (nx >= 0 && nx < W && ny >= 0 && ny < H && mask[ny * W + nx]) hit = 1;
    }
    out[y * W + x] = hit;
  }
  return out;
}

function erodeRect(mask, radius, rect) {
  const out = new Uint8Array(NPIX);
  for (let y = rect.y0; y < rect.y1; y++) for (let x = rect.x0; x < rect.x1; x++) {
    const p = y * W + x;
    if (!mask[p]) continue;
    let all = 1;
    for (let dy = -radius; dy <= radius && all; dy++) for (let dx = -radius; dx <= radius && all; dx++) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || nx >= W || ny < 0 || ny >= H || !mask[ny * W + nx]) all = 0;
    }
    out[p] = all;
  }
  return out;
}

function boxBlur1D(src, radius, horizontal) {
  const out = new Float32Array(src.length);
  const win = radius * 2 + 1;
  if (horizontal) {
    for (let y = 0; y < H; y++) {
      let sum = 0;
      for (let x = -radius; x <= radius; x++) sum += src[y * W + Math.min(W - 1, Math.max(0, x))];
      for (let x = 0; x < W; x++) {
        out[y * W + x] = sum / win;
        sum += src[y * W + Math.min(W - 1, x + radius + 1)] - src[y * W + Math.max(0, x - radius)];
      }
    }
  } else {
    for (let x = 0; x < W; x++) {
      let sum = 0;
      for (let y = -radius; y <= radius; y++) sum += src[Math.min(H - 1, Math.max(0, y)) * W + x];
      for (let y = 0; y < H; y++) {
        out[y * W + x] = sum / win;
        sum += src[Math.min(H - 1, y + radius + 1) * W + x] - src[Math.max(0, y - radius) * W + x];
      }
    }
  }
  return out;
}

function gaussBlur(src, sigma) {
  const radius = Math.ceil(sigma * 3);
  const k = new Float32Array(radius * 2 + 1);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k[i + radius] = v; sum += v; }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  const tmp = new Float32Array(NPIX), out = new Float32Array(NPIX);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let a = 0;
    for (let i = -radius; i <= radius; i++) a += src[y * W + Math.min(W - 1, Math.max(0, x + i))] * k[i + radius];
    tmp[y * W + x] = a;
  }
  for (let x = 0; x < W; x++) for (let y = 0; y < H; y++) {
    let a = 0;
    for (let i = -radius; i <= radius; i++) a += tmp[Math.min(H - 1, Math.max(0, y + i)) * W + x] * k[i + radius];
    out[y * W + x] = a;
  }
  return out;
}

function highPass(frame) {
  const l = new Float32Array(NPIX);
  for (let p = 0; p < NPIX; p++) l[p] = luma(frame, p);
  const b = gaussBlur(l, 6);
  const hp = new Float32Array(NPIX);
  for (let p = 0; p < NPIX; p++) hp[p] = l[p] - b[p];
  return hp;
}

function rms(hp, mask, skip) {
  let sum = 0, count = 0;
  for (let p = 0; p < NPIX; p++) if (mask[p] && !(skip && skip[p])) { sum += hp[p] * hp[p]; count++; }
  return Math.sqrt(sum / Math.max(1, count));
}

function maeRgb(a, b, mask, skip) {
  let sum = 0, count = 0;
  for (let p = 0; p < NPIX; p++) {
    if (!mask[p] || (skip && skip[p])) continue;
    const o = p * 3;
    sum += Math.abs(a[o] - b[o]) + Math.abs(a[o + 1] - b[o + 1]) + Math.abs(a[o + 2] - b[o + 2]);
    count += 3;
  }
  return sum / Math.max(1, count);
}

function diffDogMask(frame, dayReg) {
  const mask = new Uint8Array(NPIX);
  for (let y = 640; y < 1240; y++) for (let x = 20; x < 480; x++) {
    const p = y * W + x, o = p * 3;
    const d = Math.max(Math.abs(frame[o] - dayReg[o]), Math.abs(frame[o + 1] - dayReg[o + 1]), Math.abs(frame[o + 2] - dayReg[o + 2]));
    if (d > 25) mask[p] = 1;
  }
  return mask;
}

function countGlassColours(frame, mask, skip) {
  let green = 0, blue = 0;
  for (let y = WINDOW.y0; y < WINDOW.y1; y++) for (let x = WINDOW.x0; x < WINDOW.x1; x++) {
    const p = y * W + x;
    if (!mask[p] || (skip && skip[p])) continue;
    const o = p * 3, r = frame[o], g = frame[o + 1], b = frame[o + 2];
    if (g > r + 5 && g > b + 5) green++;
    if (b > r + 10 && b > g) blue++;
  }
  return { green, blue };
}

async function loadPng(file) {
  const { data } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  return data;
}

async function main() {
  const report = JSON.parse(await readFile(path.join(NEW, "export-report.json"), "utf8"));
  const transform = report.clips[0]?.gradeTransform ?? { s: 0.9775, tx: 0, ty: 0 };
  const models = await buildRoomV2Models({
    dayPath: path.join(ROOT, "out/room-v2/room_v2_final.png"),
    morningPath: path.join(ROOT, "out/room-v2/room_v2_morning.png"),
    eveningPath: path.join(ROOT, "out/room-v2/room_v2_evening.png"),
  });
  const regs = buildRegistered({
    day: models.day, target: models.targets.morning, gains: { v2a: models.models.morning.gain25 },
    win: models.win, ...transform,
  });
  const dayReg = regs.dayReg;
  const glass = regs.binaryReg;
  const near = dilateRect(glass, 4, WINDOW);
  const frameMask = new Uint8Array(NPIX);
  for (let y = WINDOW.y0; y < WINDOW.y1; y++) for (let x = WINDOW.x0; x < WINDOW.x1; x++) {
    const p = y * W + x;
    if (!glass[p] && near[p]) frameMask[p] = 1;
  }
  const bandFrame = new Uint8Array(NPIX);
  for (let y = WINDOW.y0; y < WINDOW.y1; y++) for (let x = WINDOW.x0; x < WINDOW.x1; x++) {
    const o = (y * W + x) * 3, r = dayReg[o], g = dayReg[o + 1], b = dayReg[o + 2], l = (r + g + b) / 3;
    if ((r > g + 8 && r > b + 24 && l < 215) || l < 95) bandFrame[y * W + x] = 1;
  }
  const band = dilateRect(bandFrame, 6, WINDOW);
  const countMask = Uint8Array.from(glass);

  const armchair = new Uint8Array(NPIX);
  for (let y = 800; y < 1060; y++) for (let x = 110; x < 230; x++) {
    const o = (y * W + x) * 3;
    if (dayReg[o] > dayReg[o + 1] + 35 || dayReg[o] < 120) armchair[y * W + x] = 1;
  }
  const armchairD = dilateRect(armchair, 4, { x0: 100, y0: 780, x1: 240, y1: 1070 });
  const frameWood = new Uint8Array(NPIX);
  for (let y = WINDOW.y0; y < WINDOW.y1; y++) for (let x = WINDOW.x0; x < WINDOW.x1; x++) {
    const o = (y * W + x) * 3, r = dayReg[o], g = dayReg[o + 1], b = dayReg[o + 2], l = (r + g + b) / 3;
    if ((r > g + 8 && r > b + 24 && l < 215) || l < 95) frameWood[y * W + x] = 1;
  }
  const structureCore = new Uint8Array(NPIX);
  const frameCore = erodeRect(frameWood, 2, WINDOW);
  const armCore = erodeRect(armchairD, 2, { x0: 100, y0: 780, x1: 240, y1: 1070 });
  for (let p = 0; p < NPIX; p++) if (frameCore[p] || armCore[p]) structureCore[p] = 1;

  const wallMask = new Uint8Array(NPIX);
  for (let y = WALL.y0; y < WALL.y1; y++) for (let x = WALL.x0; x < WALL.x1; x++) wallMask[y * W + x] = 1;

  const staticMask = new Uint8Array(NPIX);
  for (let y = 0; y < 340; y++) for (let x = 0; x < W; x++) staticMask[y * W + x] = 1;
  for (let y = 380; y < 1050; y++) for (let x = 0; x < 25; x++) staticMask[y * W + x] = 1;

  const files = new Map();
  const addClip = (clip) => {
    for (const [phase, rel] of Object.entries(clip.files ?? {})) {
      if (phase === "day") continue;
      files.set(rel, { rel, phase, clip });
    }
  };
  for (const clip of report.clips) addClip(clip);
  for (const clip of report.armchairClips ?? []) addClip(clip);
  for (const clip of report.nightClips ?? []) addClip(clip);

  const sampled = [];
  const windowRows = [];
  for (const { rel, phase, clip } of files.values()) {
    if (phase !== "morning" && phase !== "evening") continue;
    const dayRel = clip.files.day;
    const newDay = path.join(NEW, dayRel);
    const newPhase = path.join(NEW, rel);
    const oldPhase = path.join(OLD, rel);
    const duration = await probeDuration(newDay);
    const frames = Math.round(duration * FPS);
    const indices = [];
    for (let i = 0; i < frames; i += 10) indices.push(i);
    if (!indices.includes(30)) indices.push(30);
    const [dayFrames, newFrames, oldFrames] = await Promise.all([
      extractFrames(newDay, indices), extractFrames(newPhase, indices), extractFrames(oldPhase, indices),
    ]);
    const row = {
      file: rel, phase, frames: indices.length,
      greenOld: 0, greenNew: 0, blueOld: 0, blueNew: 0,
      bandOld: 0, bandNew: 0, wallOld: 0, wallNew: 0, structMae: 0,
    };
    for (let i = 0; i < indices.length; i++) {
      const day = dayFrames[i], nf = newFrames[i], of = oldFrames[i];
      const dog = diffDogMask(day, dayFrames[0]);
      const skip = new Uint8Array(NPIX);
      for (let p = 0; p < NPIX; p++) if ((dog && dog[p]) || armchairD[p]) skip[p] = 1;
      const dayHp = highPass(day), newHp = highPass(nf), oldHp = highPass(of);
      const bd = rms(dayHp, band, skip);
      const bn = rms(newHp, band, skip);
      const bo = rms(oldHp, band, skip);
      const wd = rms(dayHp, wallMask, skip);
      const wn = rms(newHp, wallMask, skip);
      const wo = rms(oldHp, wallMask, skip);
      if (phase === "evening") {
        const cn = countGlassColours(nf, countMask, skip);
        const co = countGlassColours(of, countMask, skip);
        row.greenNew = Math.max(row.greenNew, cn.green); row.blueNew = Math.max(row.blueNew, cn.blue);
        row.greenOld = Math.max(row.greenOld, co.green); row.blueOld = Math.max(row.blueOld, co.blue);
      }
      row.bandNew = Math.max(row.bandNew, bn / Math.max(1e-6, bd));
      row.bandOld = Math.max(row.bandOld, bo / Math.max(1e-6, bd));
      row.wallNew = Math.max(row.wallNew, wn / Math.max(1e-6, wd));
      row.wallOld = Math.max(row.wallOld, wo / Math.max(1e-6, wd));
      row.structMae = Math.max(row.structMae, maeRgb(nf, of, structureCore, dog));
    }
    windowRows.push(row);
  }

  // Background rows.
  for (const phase of ["morning", "evening"]) {
    const day = await loadPng(path.join(NEW, "bg_day.png"));
    const nf = await loadPng(path.join(NEW, `bg_${phase}.png`));
    const of = await loadPng(path.join(OLD, `bg_${phase}.png`));
    const skip = armchairD;
    const dayHp = highPass(day), newHp = highPass(nf), oldHp = highPass(of);
    const row = {
      file: `bg_${phase}.png`, phase, frames: 1,
      greenOld: 0, greenNew: 0, blueOld: 0, blueNew: 0,
      bandOld: rms(oldHp, band, skip) / Math.max(1e-6, rms(dayHp, band, skip)),
      bandNew: rms(newHp, band, skip) / Math.max(1e-6, rms(dayHp, band, skip)),
      wallOld: rms(oldHp, wallMask, skip) / Math.max(1e-6, rms(dayHp, wallMask, skip)),
      wallNew: rms(newHp, wallMask, skip) / Math.max(1e-6, rms(dayHp, wallMask, skip)),
      structMae: maeRgb(nf, of, structureCore, null),
    };
    if (phase === "evening") {
      const cn = countGlassColours(nf, countMask, skip);
      const co = countGlassColours(of, countMask, skip);
      row.greenNew = cn.green; row.blueNew = cn.blue; row.greenOld = co.green; row.blueOld = co.blue;
    }
    windowRows.push(row);
  }

  // Loop-seam pulse for every unique file in the manifest.
  const windowOnly = process.argv.includes("--window-only");
  let pulseRows = [];
  if (windowOnly) {
    try { pulseRows = JSON.parse(await readFile(path.join(NEW, "fix-gates.json"), "utf8")).pulseRows ?? []; } catch { pulseRows = []; }
  }
  const pulseFiles = new Map();
  for (const clip of [...report.clips, ...(report.armchairClips ?? []), ...(report.nightClips ?? [])]) {
    for (const rel of Object.values(clip.files ?? {})) pulseFiles.set(rel, clip);
  }
  if (!windowOnly) for (const rel of pulseFiles.keys()) {
    const newFile = path.join(NEW, rel);
    const oldFile = path.join(OLD, rel);
    const nMeans = await streamFrameMeans(newFile, staticMask);
    const oMeans = await streamFrameMeans(oldFile, staticMask);
    const measure = (means) => {
      const n = means.length;
      const seam = (means[0] + means[n - 1]) / 2;
      const body = means.slice(4, Math.max(5, n - 4));
      const med = percentile(body, 0.5);
      const drift = Math.max(...body.map((v) => Math.abs(v - med)));
      return { seam, body: med, delta: seam - med, drift };
    };
    const before = measure(oMeans);
    const after = measure(nMeans);
    pulseRows.push({ file: rel, before, after });
  }

  const summary = {
    window: {
      eveningGreenBefore: Math.max(...windowRows.filter((r) => r.phase === "evening").map((r) => r.greenOld)),
      eveningGreenAfter: Math.max(...windowRows.filter((r) => r.phase === "evening").map((r) => r.greenNew)),
      eveningBlueBefore: Math.max(...windowRows.filter((r) => r.phase === "evening").map((r) => r.blueOld)),
      eveningBlueAfter: Math.max(...windowRows.filter((r) => r.phase === "evening").map((r) => r.blueNew)),
      bandBefore: Math.max(...windowRows.map((r) => r.bandOld)),
      bandAfter: Math.max(...windowRows.map((r) => r.bandNew)),
      wallBefore: Math.max(...windowRows.map((r) => r.wallOld)),
      wallAfter: Math.max(...windowRows.map((r) => r.wallNew)),
      structMae: Math.max(...windowRows.map((r) => r.structMae)),
    },
    pulse: {
      deltaBefore: Math.max(...pulseRows.map((r) => Math.abs(r.before.delta))),
      deltaAfter: Math.max(...pulseRows.map((r) => Math.abs(r.after.delta))),
      driftBefore: Math.max(...pulseRows.map((r) => r.before.drift)),
      driftAfter: Math.max(...pulseRows.map((r) => r.after.drift)),
      aboveOneBefore: pulseRows.filter((r) => Math.abs(r.before.delta) > 1).length,
      aboveOneAfter: pulseRows.filter((r) => Math.abs(r.after.delta) > 1).length,
    },
  };

  const result = { generatedAt: new Date().toISOString(), transform, summary, windowRows, pulseRows };
  await writeFile(path.join(NEW, "fix-gates.json"), `${JSON.stringify(result, null, 2)}\n`, "utf8");

  const f1 = (v) => Number(v).toFixed(2);
  const lines = [
    "# Fix verification",
    "",
    "| item | before | after | gate |",
    "|---|---:|---:|---|",
    `| evening green max | ${summary.window.eveningGreenBefore} | ${summary.window.eveningGreenAfter} | <= 20 |`,
    `| evening sky-blue max | ${summary.window.eveningBlueBefore} | ${summary.window.eveningBlueAfter} | <= 20 |`,
    `| window-band high-pass max ratio | ${f1(summary.window.bandBefore)} | ${f1(summary.window.bandAfter)} | <= 1.10 |`,
    `| wall high-pass max ratio | ${f1(summary.window.wallBefore)} | ${f1(summary.window.wallAfter)} | <= 1.10 |`,
    `| structure MAE vs previous grade | - | ${f1(summary.window.structMae)} | < 2 |`,
    `| loop seam max abs delta (levels) | ${f1(summary.pulse.deltaBefore)} | ${f1(summary.pulse.deltaAfter)} | <= 0.4 |`,
    `| body drift max (levels) | ${f1(summary.pulse.driftBefore)} | ${f1(summary.pulse.driftAfter)} | <= 1.0 |`,
    `| files with seam delta > 1 | ${summary.pulse.aboveOneBefore} | ${summary.pulse.aboveOneAfter} | 0 |`,
    "",
    "## Window rows",
    "",
    "| file | green old | green new | blue old | blue new | band old | band new | wall old | wall new | struct MAE |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ...windowRows.map((r) => `| ${r.file} | ${r.greenOld} | ${r.greenNew} | ${r.blueOld} | ${r.blueNew} | ${f1(r.bandOld)} | ${f1(r.bandNew)} | ${f1(r.wallOld)} | ${f1(r.wallNew)} | ${f1(r.structMae)} |`),
    "",
    "## Loop-seam pulse",
    "",
    "| file | delta before | delta after | drift before | drift after |",
    "|---|---:|---:|---:|---:|",
    ...pulseRows.map((r) => `| ${r.file} | ${f1(r.before.delta)} | ${f1(r.after.delta)} | ${f1(r.before.drift)} | ${f1(r.after.drift)} |`),
    "",
  ];
  await writeFile(path.join(NEW, "fix-gates.md"), `${lines.join("\n")}\n`, "utf8");

  console.log(JSON.stringify(summary, null, 2));
}

main().catch((error) => { console.error(error); process.exit(1); });
