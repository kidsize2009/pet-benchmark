// Stage 2: clean cutouts (remove shadow remnants / white fringe) and place each
// character on a flat chroma canvas (720x1280) with >=20% margin on every side.
// fish, axolotl -> #00B140 (green); turtle -> #0047FF (blue).
import path from "node:path";
import sharp from "sharp";
import {
  OUT, exists, ensureDir, log, readJson, writeJson, toRepoPath,
} from "./common.mjs";

const SEG_DIR = path.join(OUT, "seg");
const BASE_DIR = path.join(OUT, "base");
await ensureDir(BASE_DIR);

const FRAME_W = 720;
const FRAME_H = 1280;
const MIN_MARGIN = 0.20; // every side >= 20%
const CHARS = [
  { key: "fish", bg: { r: 0, g: 177, b: 64 }, hex: "00B140" },
  { key: "turtle", bg: { r: 0, g: 71, b: 255 }, hex: "0047FF" },
  { key: "axolotl", bg: { r: 0, g: 177, b: 64 }, hex: "00B140" },
];
const SOURCE = { fish: "fish.jpeg", turtle: "turtle.png", axolotl: "axolotl.jpeg" };

async function loadRaw(file) {
  const { data, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  return { data, w: info.width, h: info.height };
}

// Source backgrounds are near-white (#FEFEFE). BiRefNet returns the source RGB
// unchanged, so soft-alpha pixels carry white; unpremultiply them against white.
function unpremultiplyAgainstWhite(data, w, h, bgVal = 254) {
  let changed = 0;
  for (let p = 0; p < w * h; p++) {
    const o = p * 4;
    const a = data[o + 3];
    if (a === 0 || a === 255) continue;
    const af = a / 255;
    for (let c = 0; c < 3; c++) {
      const v = (data[o + c] - (1 - af) * bgVal) / af;
      data[o + c] = Math.max(0, Math.min(255, Math.round(v)));
    }
    changed++;
  }
  return changed;
}

// Drop tiny alpha speckles (cast-shadow residue / JPEG flecks): alpha<8 -> 0,
// and remove connected components smaller than minPx with significant alpha.
function cleanAlpha(data, w, h, minPx = 24) {
  for (let p = 0; p < w * h; p++) {
    if (data[p * 4 + 3] < 8) data[p * 4 + 3] = 0;
  }
  const seen = new Uint8Array(w * h);
  const stack = [];
  for (let start = 0; start < w * h; start++) {
    if (seen[start] || data[start * 4 + 3] < 8) continue;
    const comp = [];
    let peak = 0;
    stack.push(start);
    seen[start] = 1;
    while (stack.length) {
      const p = stack.pop();
      comp.push(p);
      const a = data[p * 4 + 3];
      if (a > peak) peak = a;
      const x = p % w, y = (p - x) / w;
      if (x > 0 && !seen[p - 1] && data[(p - 1) * 4 + 3] >= 8) { seen[p - 1] = 1; stack.push(p - 1); }
      if (x < w - 1 && !seen[p + 1] && data[(p + 1) * 4 + 3] >= 8) { seen[p + 1] = 1; stack.push(p + 1); }
      if (y > 0 && !seen[p - w] && data[(p - w) * 4 + 3] >= 8) { seen[p - w] = 1; stack.push(p - w); }
      if (y < h - 1 && !seen[p + w] && data[(p + w) * 4 + 3] >= 8) { seen[p + w] = 1; stack.push(p + w); }
    }
    if (comp.length < minPx || peak < 32) {
      for (const p of comp) data[p * 4 + 3] = 0;
    }
  }
}

function bboxAlpha(data, w, h, threshold = 16) {
  let minx = w, miny = h, maxx = -1, maxy = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (data[(y * w + x) * 4 + 3] > threshold) {
        if (x < minx) minx = x;
        if (x > maxx) maxx = x;
        if (y < miny) miny = y;
        if (y > maxy) maxy = y;
      }
    }
  }
  if (maxx < minx) return null;
  return { minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1 };
}

// Count non-white pixels of the source that the matte dropped and that sit in
// the lower part of the image (cast shadow on the white studio floor).
async function shadowResidueCheck(srcFile, cutFile, bbox) {
  const src = await sharp(srcFile).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const cut = await sharp(cutFile).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const w = src.info.width, h = src.info.height;
  let droppedShadowPx = 0, keptShadowPx = 0;
  const yFloor = Math.round(h * 0.62);
  for (let y = yFloor; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const so = (y * w + x) * 3;
      const r = src.data[so], g = src.data[so + 1], b = src.data[so + 2];
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      const neutralShadow = mn < 244 && (mx - mn) <= 22 && mx >= 190;
      if (!neutralShadow) continue;
      const a = cut.data[(y * w + x) * 4 + 3];
      if (a < 124) droppedShadowPx++;
      else keptShadowPx++;
    }
  }
  return { droppedShadowPx, keptShadowPx, belowY: yFloor, bbox };
}

const meta = { frame: { width: FRAME_W, height: FRAME_H }, minMarginPct: MIN_MARGIN * 100, chars: {} };

for (const ch of CHARS) {
  const segFile = path.join(SEG_DIR, `${ch.key}_birefnet.png`);
  if (!(await exists(segFile))) throw new Error(`missing segmentation ${segFile}`);
  const raw = await loadRaw(segFile);
  unpremultiplyAgainstWhite(raw.data, raw.w, raw.h, 254);
  cleanAlpha(raw.data, raw.w, raw.h, 24);

  const cutFile = path.join(SEG_DIR, `${ch.key}_cutout.png`);
  await sharp(raw.data, { raw: { width: raw.w, height: raw.h, channels: 4 } }).png().toFile(cutFile);

  const bbox = bboxAlpha(raw.data, raw.w, raw.h, 16);
  if (!bbox) throw new Error(`empty matte ${ch.key}`);

  const srcFile = path.join(OUT, "..", "..", "inputs", "aquarium", SOURCE[ch.key]);
  const shadow = await shadowResidueCheck(srcFile, cutFile, bbox);

  const maxW = Math.floor(FRAME_W * (1 - 2 * MIN_MARGIN)); // 432
  const maxH = Math.floor(FRAME_H * (1 - 2 * MIN_MARGIN)); // 768
  const scale = Math.min(maxW / bbox.width, maxH / bbox.height);
  const sw = Math.max(1, Math.round(bbox.width * scale));
  const sh = Math.max(1, Math.round(bbox.height * scale));

  const cropped = await sharp(cutFile)
    .extract({ left: bbox.minx, top: bbox.miny, width: bbox.width, height: bbox.height })
    .resize(sw, sh, { fit: "fill", kernel: "lanczos3" })
    .raw()
    .toBuffer();

  const x = Math.round((FRAME_W - sw) / 2);
  const y = Math.round((FRAME_H - sh) / 2);
  const outFile = path.join(BASE_DIR, `${ch.key}_${ch.hex}.png`);

  await sharp({ create: { width: FRAME_W, height: FRAME_H, channels: 3, background: ch.bg } })
    .composite([{ input: cropped, raw: { width: sw, height: sh, channels: 4 }, left: x, top: y }])
    .png()
    .toFile(outFile);

  // verify flat border + margins
  const outRaw = await sharp(outFile).raw().toBuffer({ resolveWithObject: true });
  const ow = outRaw.info.width, oh = outRaw.info.height, oc = outRaw.info.channels;
  let borderOk = true;
  for (let yy = 0; yy < 20; yy++) {
    for (let xx = 0; xx < ow; xx++) {
      const o = (yy * ow + xx) * oc;
      if (outRaw.data[o] !== ch.bg.r || outRaw.data[o + 1] !== ch.bg.g || outRaw.data[o + 2] !== ch.bg.b) { borderOk = false; break; }
    }
  }
  const margins = {
    leftPx: x, rightPx: FRAME_W - x - sw, topPx: y, bottomPx: FRAME_H - y - sh,
    leftPct: +((100 * x) / FRAME_W).toFixed(1),
    rightPct: +((100 * (FRAME_W - x - sw)) / FRAME_W).toFixed(1),
    topPct: +((100 * y) / FRAME_H).toFixed(1),
    bottomPct: +((100 * (FRAME_H - y - sh)) / FRAME_H).toFixed(1),
  };
  const okMargins = Object.entries(margins).filter(([k]) => k.endsWith("Pct")).every(([, v]) => v >= 20);
  if (!borderOk || !okMargins) throw new Error(`${ch.key}: borderOk=${borderOk} okMargins=${okMargins}`);

  meta.chars[ch.key] = {
    source: `inputs/aquarium/${SOURCE[ch.key]}`,
    segFile: toRepoPath(segFile),
    cutoutFile: toRepoPath(cutFile),
    baseFile: toRepoPath(outFile),
    background: { hex: ch.hex, rgb: ch.bg },
    bbox,
    scale: +scale.toFixed(5),
    placed: { x, y, w: sw, h: sh },
    margins,
    borderExact: borderOk,
    shadowCheck: shadow,
  };
  log(`BASE ${ch.key}: ${toRepoPath(outFile)} cutout bbox ${bbox.width}x${bbox.height} -> ${sw}x${sh} at (${x},${y}); bbox after = (${x},${y})-(${x + sw - 1},${y + sh - 1}); margins L/R/T/B = ${margins.leftPct}%/${margins.rightPct}%/${margins.topPct}%/${margins.bottomPct}%; borderExact=${borderOk}; shadow dropped=${shadow.droppedShadowPx}px kept=${shadow.keptShadowPx}px`);
}

await writeJson(path.join(OUT, "meta", "base.json"), meta);
log("BASE META -> out/aquarium-proto/meta/base.json");
