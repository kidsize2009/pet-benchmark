#!/usr/bin/env node
/**
 * scale_anchor.mjs - rescale a Mikki anchor's dog layer (dog + contact shadow +
 * prop) around its floor/cushion contact point, then recomposite on the exact
 * plate. Outside the scaled mask the output is exact plate pixels.
 *
 * The scale factor comes from the body-length row in out/loops-20/size_gate.json:
 * factor = reference body length / measured body length.
 *
 * Usage:
 *   node scripts/qa/scale_anchor.mjs --id "MK-S-50 a" --out out/loops-20/anchors3/MK-S-50a.png
 */
import path from "node:path";
import { fileURLToPath } from "node:url";
import { mkdir, readFile, writeFile, access } from "node:fs/promises";
import sharp from "sharp";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const W = 720;
const H = 1280;
const RUN = path.join(ROOT, "out", "loops-20");
const GATE = path.join(RUN, "size_gate.json");
const OUT = path.join(RUN, "anchors3");
const OUT_3B = path.join(RUN, "anchors3b");
const args = process.argv.slice(2);
const arg = (name) => {
  const hit = args.find((item) => item.startsWith(`--${name}=`));
  return hit ? hit.slice(name.length + 3) : null;
};
const argValue = (name) => {
  const eq = args.find((item) => item.startsWith(`--${name}=`));
  if (eq) return eq.slice(name.length + 3);
  const idx = args.indexOf(`--${name}`);
  return idx >= 0 && args[idx + 1] && !args[idx + 1].startsWith("--") ? args[idx + 1] : null;
};
const ANIMAL = argValue("animal") || process.env.PAWSCREEN_ANIMAL || "mikki";
const passport = JSON.parse(await readFile(path.join(ROOT, "animals", ANIMAL, "animal.json"), "utf8"));
// Plates and frame come from the animal passport (no hard-coded Mikki plate).
const FRAME = passport.frame || { width: 720, height: 1280 };
const PLATE = {};
for (const phase of ["day", "night", "morning", "evening"]) {
  if (passport.plates?.[phase]) PLATE[phase] = passport.plates[phase];
}

const JOBS = [
  {
    id: "MK-S-50 a", key: "day_chin_on_paws", phase: "day",
    image: "out/loops-20/anchors2_work/day_chin_on_paws_v1_anchor.png",
    mask: "out/loops-20/anchors2_work/masks/day_chin_on_paws_v1_soft_mask.png",
    json: "out/loops-20/anchors2_work/day_chin_on_paws.json", cand: 1,
    out: "MK-S-50a_anchor.png",
  },
  {
    id: "MK-S-50 b", key: "day_chin_on_paws", phase: "day",
    image: "out/loops-20/anchors2_work/day_chin_on_paws_v2_anchor.png",
    mask: "out/loops-20/anchors2_work/masks/day_chin_on_paws_v2_soft_mask.png",
    json: "out/loops-20/anchors2_work/day_chin_on_paws.json", cand: 2,
    out: "MK-S-50b_anchor.png",
  },
  {
    id: "MK-S-59 b", key: "night_donut", phase: "night",
    image: "out/loops-20/anchors2_work/night_donut_v15_anchor.png",
    mask: "out/loops-20/anchors2_work/masks/night_donut_v15_soft_mask.png",
    json: "out/loops-20/anchors2_work/night_donut.json", cand: 15,
    out: "MK-S-59b_anchor.png",
  },
  {
    id: "MK-S-63 b", key: "day_chew_toy", phase: "day",
    image: "out/loops-20/anchors2_work/day_chew_toy_v2_anchor.png",
    mask: "out/loops-20/anchors2_work/masks/day_chew_toy_v2_soft_mask.png",
    json: "out/loops-20/anchors2_work/day_chew_toy.json", cand: 2,
    out: "MK-S-63b_anchor.png",
  },
  {
    id: "MK-S-64 a", key: "day_door_lying", phase: "day",
    image: "out/loops-20/anchors2_work/day_door_lying_v2_anchor.png",
    mask: "out/loops-20/anchors2_work/masks/day_door_lying_v2_soft_mask.png",
    softOnly: true,
    out: "MK-S-64a_anchor.png",
  },
  {
    id: "MK-S-60", key: "day_frog_sploot", phase: "day",
    image: "out/loops-20/anchors/day_frog_sploot.png",
    mask: "out/loops-20/anchors_work/masks/day_frog_sploot_v2_soft_mask.png",
    json: "out/loops-20/anchors/day_frog_sploot.json", cand: 2,
    out: "MK-S-60_anchor.png",
  },
  {
    id: "MK-S-61", key: "day_sun_spot", phase: "day",
    image: "out/loops-20/anchors/day_sun_spot.png",
    mask: "out/loops-20/anchors_work/masks/day_sun_spot_v1_soft_mask.png",
    json: "out/loops-20/anchors/day_sun_spot.json", cand: 1,
    out: "MK-S-61_anchor.png",
  },
];

// Plates come from the animal passport (PLATE above).

// Stage 3b: Pavel's verdicts on the same-scale sheet. Explicit factors replace
// the automatic cross-pose body/head estimate (which is only a hint).
const JOBS_3B = [
  {
    id: "MK-S-57", key: "day_belly_up", phase: "day",
    image: "out/loops-20/anchors/day_belly_up.png",
    mask: "out/loops-20/anchors_work/masks/day_belly_up_v1_soft_mask.png",
    json: "out/loops-20/anchors/day_belly_up.json", cand: 1,
    factor: 1.06, reason: "Pavel: slightly larger",
    out: "MK-S-57_anchor.png",
  },
  {
    id: "MK-S-58", key: "night_belly_up", phase: "night",
    image: "out/loops-20/anchors/night_belly_up.png",
    mask: "out/loops-20/anchors_work/masks/night_belly_up_v2_soft_mask.png",
    json: "out/loops-20/anchors/night_belly_up.json", cand: 2,
    factor: 0.84, reason: "Pavel: smaller",
    out: "MK-S-58_anchor.png",
  },
  {
    id: "MK-S-61", key: "day_sun_spot", phase: "day",
    image: "out/loops-20/anchors/day_sun_spot.png",
    mask: "out/loops-20/anchors_work/masks/day_sun_spot_v1_soft_mask.png",
    json: "out/loops-20/anchors/day_sun_spot.json", cand: 1,
    factor: 0.95, reason: "Pavel: slightly smaller",
    out: "MK-S-61_anchor.png",
  },
  {
    id: "MK-S-62", key: "day_guard_toy", phase: "day",
    image: "out/loops-20/anchors/day_guard_toy.png",
    mask: "out/loops-20/anchors_work/masks/day_guard_toy_v2_soft_mask.png",
    json: "out/loops-20/anchors/day_guard_toy.json", cand: 2,
    factor: 0.78, reason: "Pavel: smaller; head much larger than preset, dog wider than the cushion",
    out: "MK-S-62_anchor.png",
  },
  {
    id: "MK-S-63b", key: "day_chew_toy", phase: "day",
    image: "out/loops-20/anchors2_work/day_chew_toy_v2_anchor.png",
    mask: "out/loops-20/anchors2_work/masks/day_chew_toy_v2_soft_mask.png",
    json: "out/loops-20/anchors2_work/day_chew_toy.json", cand: 2,
    factor: 0.80, reason: "Pavel: smaller; body longer than the cushion",
    out: "MK-S-63b_anchor.png",
  },
  {
    id: "MK-S-64a", key: "day_door_lying", phase: "day",
    image: "out/loops-20/anchors2_work/day_door_lying_v2_anchor.png",
    mask: "out/loops-20/anchors2_work/masks/day_door_lying_v2_soft_mask.png",
    softOnly: true,
    factor: 0.68, reason: "Pavel: clearly smaller; match the day_door canon at the door depth",
    out: "MK-S-64a_anchor.png",
  },
];

async function exists(file) { try { await access(file); return true; } catch { return false; } }

function bboxOfMask(mask) {
  let minx = W, miny = H, maxx = -1, maxy = -1;
  for (let i = 0; i < mask.length; i += 1) {
    if (!mask[i]) continue;
    const x = i % W, y = (i / W) | 0;
    if (x < minx) minx = x; if (x > maxx) maxx = x;
    if (y < miny) miny = y; if (y > maxy) maxy = y;
  }
  return maxx < 0 ? null : { minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1 };
}

async function loadBinary(file) {
  const { data, info } = await sharp(file).toColourspace("b-w").raw().toBuffer({ resolveWithObject: true });
  const mask = new Uint8Array(W * H);
  for (let i = 0; i < mask.length; i += 1) mask[i] = data[i] > 0 ? 1 : 0;
  return mask;
}
function blueLike(r, g, b) { return b > r + 18 && b > g + 8; }
function tanLike(r, g, b) {
  const lum = 0.299 * r + 0.587 * g + 0.114 * b;
  return r > g + 14 && g >= b - 3 && r - b > 34 && lum < 212;
}
function label(mask) {
  const seen = new Uint8Array(W * H);
  const comps = [];
  const stack = new Int32Array(W * H);
  for (let start = 0; start < mask.length; start += 1) {
    if (!mask[start] || seen[start]) continue;
    let top = 0;
    stack[top++] = start;
    seen[start] = 1;
    const pixels = [];
    let minx = W, miny = H, maxx = -1, maxy = -1;
    while (top > 0) {
      const p = stack[--top];
      pixels.push(p);
      const x = p % W, y = (p / W) | 0;
      if (x < minx) minx = x; if (x > maxx) maxx = x;
      if (y < miny) miny = y; if (y > maxy) maxy = y;
      for (let dy = -1; dy <= 1; dy += 1) for (let dx = -1; dx <= 1; dx += 1) {
        if (!dx && !dy) continue;
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
        const q = ny * W + nx;
        if (mask[q] && !seen[q]) { seen[q] = 1; stack[top++] = q; }
      }
    }
    comps.push({ pixels, area: pixels.length, minx, miny, maxx, maxy });
  }
  return comps;
}
async function dogMaskFromCandidate(entry) {
  const seg = await sharp(path.join(ROOT, entry.segFile)).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const raw = new Uint8Array(W * H);
  for (let i = 0; i < raw.length; i += 1) raw[i] = seg.data[i * seg.info.channels + 3] > 16 ? 1 : 0;
  const gen = await sharp(path.join(ROOT, entry.genFile)).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  let comps = label(raw).filter((c) => c.area >= 250);
  const kept = new Uint8Array(W * H);
  for (const c of comps) for (const p of c.pixels) {
    const o = p * 3;
    if (blueLike(gen.data[o], gen.data[o + 1], gen.data[o + 2]) && !tanLike(gen.data[o], gen.data[o + 1], gen.data[o + 2])) continue;
    kept[p] = 1;
  }
  comps = label(kept).filter((c) => c.area >= 200).sort((a, b) => b.area - a.area);
  const mask = new Uint8Array(W * H);
  if (comps.length) {
    const main = comps[0];
    const near = (a, b) => a.minx <= b.maxx + 44 && a.maxx >= b.minx - 44 && a.miny <= b.maxy + 34 && a.maxy >= b.miny - 34;
    for (const c of comps) if (c === main || near(c, main)) for (const p of c.pixels) mask[p] = 1;
  }
  const rb = bboxOfMask(mask);
  const p = entry.placed;
  const out = new Uint8Array(W * H);
  for (let y = 0; y < p.nh; y += 1) for (let x = 0; x < p.nw; x += 1) {
    const sx = rb.minx + Math.min(rb.width - 1, Math.floor(((x + 0.5) * rb.width) / p.nw));
    const sy = rb.miny + Math.min(rb.height - 1, Math.floor(((y + 0.5) * rb.height) / p.nh));
    if (mask[sy * W + sx]) out[(p.py + y) * W + p.px + x] = 1;
  }
  return { mask: out, box: bboxOfMask(out) };
}
async function candidateEntry(jsonFile, cand) {
  const data = JSON.parse(await readFile(path.join(ROOT, jsonFile), "utf8"));
  const entry = (data.candidates ?? []).find((item) => item.cand === cand);
  if (!entry) throw new Error(`candidate ${cand} not found in ${jsonFile}`);
  return entry;
}

async function main() {
  const set3b = arg("set") === "3b";
  const outDir = set3b ? OUT_3B : OUT;
  await mkdir(outDir, { recursive: true });
  if (!(await exists(GATE))) throw new Error("run dog_size.mjs --anchors first");
  const gate = JSON.parse(await readFile(GATE, "utf8"));
  const list = set3b ? JOBS_3B : JOBS;
  const todo = arg("id") ? list.filter((job) => job.id === arg("id")) : list;
  const results = [];
  for (const job of todo) {
    const row = gate.anchors.find((anchor) => anchor.id === job.id) ?? null;
    let clamped;
    if (job.factor) {
      clamped = Math.max(0.35, Math.min(2.2, job.factor));
    } else {
      if (!row) throw new Error(`no gate row for ${job.id}`);
      const areaFactor = Math.sqrt(row.bodyAreaRef / row.bodyArea);
      let factor = areaFactor;
      if (row.headReliable && row.headWidth) {
        const headFactor = row.headRef / row.headWidth;
        factor = headFactor > factor
          ? Math.min(headFactor, areaFactor * 1.045)
          : Math.max(headFactor, areaFactor * 0.955);
      }
      clamped = Math.max(0.35, Math.min(2.2, factor));
    }
    const image = await sharp(path.join(ROOT, job.image)).removeAlpha().raw().toBuffer({ resolveWithObject: true });
    const mask = await loadBinary(path.join(ROOT, job.mask));
    const box = bboxOfMask(mask);
    if (!box) throw new Error(`no mask ${job.mask}`);
    const pad = 6;
    const left = Math.max(0, box.minx - pad), top = Math.max(0, box.miny - pad);
    const right = Math.min(W, box.maxx + pad + 1), bottom = Math.min(H, box.maxy + pad + 1);
    const cw = right - left, chh = bottom - top;
    const sprite = Buffer.alloc(cw * chh * 4);
    for (let y = 0; y < chh; y += 1) for (let x = 0; x < cw; x += 1) {
      const sp = (top + y) * W + (left + x);
      const dp = (y * cw + x) * 4;
      const o = sp * 3;
      sprite[dp] = image.data[o];
      sprite[dp + 1] = image.data[o + 1];
      sprite[dp + 2] = image.data[o + 2];
      sprite[dp + 3] = mask[sp] ? 255 : 0;
    }
    const nw = Math.max(1, Math.round(cw * clamped));
    const nh = Math.max(1, Math.round(chh * clamped));
    const scaled = await sharp(sprite, { raw: { width: cw, height: chh, channels: 4 } })
      .resize(nw, nh, { fit: "fill", kernel: "lanczos3" })
      .ensureAlpha().raw().toBuffer({ resolveWithObject: true });

    // Contact point = bottom centre of the dog mask; it stays fixed.
    const contactX = Math.round((box.minx + box.maxx) / 2);
    const contactY = box.maxy;
    const px = Math.round(contactX - (contactX - left) * clamped);
    const py = Math.round(contactY - (contactY - top) * clamped);

    const plate = await sharp(path.join(ROOT, PLATE[job.phase])).removeAlpha().raw().toBuffer({ resolveWithObject: true });
    const out = Buffer.from(plate.data);
    const outMask = new Uint8Array(W * H);
    const areaMask = new Uint8Array(W * H);
    for (let y = 0; y < nh; y += 1) for (let x = 0; x < nw; x += 1) {
      const gx = px + x, gy = py + y;
      if (gx < 0 || gy < 0 || gx >= W || gy >= H) continue;
      const sp = (y * nw + x) * 4;
      const a = scaled.data[sp + 3] / 255;
      if (a <= 0) continue;
      const p = gy * W + gx;
      for (let c = 0; c < 3; c += 1) out[p * 3 + c] = Math.max(0, Math.min(255, Math.round(out[p * 3 + c] * (1 - a) + scaled.data[sp + c] * a)));
      if (a > 0) outMask[p] = 1;
      if (a > 0.5) areaMask[p] = 1;
    }
    let outsideMax = 0;
    for (let p = 0; p < W * H; p += 1) {
      if (outMask[p]) continue;
      for (let c = 0; c < 3; c += 1) {
        const d = Math.abs(out[p * 3 + c] - plate.data[p * 3 + c]);
        if (d > outsideMax) outsideMax = d;
      }
    }
    const outFile = path.join(outDir, job.out);
    await sharp(out, { raw: { width: W, height: H, channels: 3 } }).png().toFile(outFile);
    const maskFile = path.join(outDir, job.out.replace(/\.png$/, "_soft_mask.png"));
    await sharp(outMask, { raw: { width: W, height: H, channels: 1 } }).png().toFile(maskFile);
    const areaMaskFile = path.join(outDir, job.out.replace(/\.png$/, "_area_mask.png"));
    await sharp(areaMask, { raw: { width: W, height: H, channels: 1 } }).png().toFile(areaMaskFile);

    let dogMaskFile = null;
    let dogMaskArea = null;
    if (job.json) {
      const entry = await candidateEntry(job.json, job.cand);
      const dog = await dogMaskFromCandidate(entry);
      const db = bboxOfMask(dog.mask);
      const dleft = db.minx, dtop = db.miny, dcw = db.width, dch = db.height;
      const dsprite = Buffer.alloc(dcw * dch);
      for (let y = 0; y < dch; y += 1) for (let x = 0; x < dcw; x += 1) dsprite[y * dcw + x] = dog.mask[(dtop + y) * W + dleft + x] ? 255 : 0;
      const dnw = Math.max(1, Math.round(dcw * clamped));
      const dnh = Math.max(1, Math.round(dch * clamped));
      const dscaled = await sharp(dsprite, { raw: { width: dcw, height: dch, channels: 1 } })
        .resize(dnw, dnh, { fit: "fill", kernel: "nearest" }).raw().toBuffer({ resolveWithObject: true });
      const dcx = (db.minx + db.maxx) / 2;
      const dpx = Math.round(contactX - (contactX - dleft) * clamped);
      const dpy = Math.round(contactY - (contactY - dtop) * clamped);
      const dmask = new Uint8Array(W * H);
      for (let y = 0; y < dnh; y += 1) for (let x = 0; x < dnw; x += 1) {
        if (dscaled.data[y * dnw + x] <= 64) continue;
        const gx = dpx + x, gy = dpy + y;
        if (gx < 0 || gy < 0 || gx >= W || gy >= H) continue;
        dmask[gy * W + gx] = 1;
      }
      dogMaskArea = dmask.reduce((a, v) => a + v, 0);
      dogMaskFile = path.join(outDir, job.out.replace(/\.png$/, "_dog_mask.png"));
      await sharp(dmask, { raw: { width: W, height: H, channels: 1 } }).png().toFile(dogMaskFile);
    }

    const meta = {
      id: job.id, key: job.key, phase: job.phase, based_on: job.image, mask_in: job.mask,
      out: path.relative(ROOT, outFile).replaceAll("\\", "/"), mask_out: path.relative(ROOT, maskFile).replaceAll("\\", "/"),
      area_mask_out: path.relative(ROOT, areaMaskFile).replaceAll("\\", "/"),
      dog_mask_out: dogMaskFile ? path.relative(ROOT, dogMaskFile).replaceAll("\\", "/") : null,
      factor: Number(clamped.toFixed(4)), factor_raw: Number((job.factor ?? clamped).toFixed(4)),
      body_before: row?.bodyLength ?? null, body_ref: row?.bodyRef ?? null, area_before: row?.bodyArea ?? null, area_ref: row?.bodyAreaRef ?? null,
      head_before: row?.headWidth ?? null, head_ref: row?.headRef ?? null,
      contact: { x: contactX, y: contactY }, placed: { px, py, nw, nh },
      outside_max: outsideMax, mask_area: areaMask.reduce((a, v) => a + v, 0), dog_mask_area: dogMaskArea,
      generated_at: new Date().toISOString(),
      note: "dog + contact shadow + prop rescaled around the contact point; outside mask = exact plate",
      reason: job.reason ?? null,
    };
    await writeFile(path.join(outDir, `${job.id.replace(/\s+/g, "_")}.json`), `${JSON.stringify(meta, null, 2)}\n`, "utf8");
    results.push(meta);
    console.log(`${job.id}: factor ${clamped.toFixed(3)} -> ${path.relative(ROOT, outFile)} (outsideMax ${outsideMax})`);
  }
  console.log(JSON.stringify(results, null, 2));
}

await main();
