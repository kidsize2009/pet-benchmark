import { createRequire } from "node:module";
import path from "node:path";
import sharp from "sharp";

const require = createRequire(import.meta.url);

export const W = 720;
export const H = 1280;
export const NPIX = W * H;
export const FPS = 24;
export const CRF = 18;
export const PRESET = "slow";
export const FRAME_BYTES = NPIX * 3;

const CUSHION = { cx: 218.0, cy: 1103.5, rx: 147.0, ry: 62.5 };

const lum = (r, g, b) => 0.299 * r + 0.587 * g + 0.114 * b;
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const clamp255 = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);

export async function readRgb(file) {
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  if (info.width !== W || info.height !== H || info.channels !== 3) {
    throw new Error(`${file}: expected ${W}x${H}x3, got ${info.width}x${info.height}x${info.channels}`);
  }
  return Buffer.from(data);
}

function boxBlurF(src, radius) {
  const tmp = new Float32Array(src.length), out = new Float32Array(src.length);
  const win = radius * 2 + 1;
  for (let y = 0; y < H; y++) {
    let sum = 0;
    for (let x = -radius; x <= radius; x++) sum += src[y * W + Math.min(W - 1, Math.max(0, x))];
    for (let x = 0; x < W; x++) {
      tmp[y * W + x] = sum / win;
      sum += src[y * W + Math.min(W - 1, x + radius + 1)] - src[y * W + Math.max(0, x - radius)];
    }
  }
  for (let x = 0; x < W; x++) {
    let sum = 0;
    for (let y = -radius; y <= radius; y++) sum += tmp[Math.min(H - 1, Math.max(0, y)) * W + x];
    for (let y = 0; y < H; y++) {
      out[y * W + x] = sum / win;
      sum += tmp[Math.min(H - 1, y + radius + 1) * W + x] - tmp[Math.max(0, y - radius) * W + x];
    }
  }
  return out;
}

function morph(mask, radius, dilate) {
  const tmp = new Uint8Array(mask.length), out = new Uint8Array(mask.length);
  const init = dilate ? 0 : 1, hit = dilate ? 1 : 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let v = init;
    for (let dx = -radius; dx <= radius && v !== hit; dx++) v = mask[y * W + Math.min(W - 1, Math.max(0, x + dx))];
    tmp[y * W + x] = v;
  }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let v = init;
    for (let dy = -radius; dy <= radius && v !== hit; dy++) v = tmp[Math.min(H - 1, Math.max(0, y + dy)) * W + x];
    out[y * W + x] = v;
  }
  return out;
}

// Precise window glass geometry: the brown frame/mullions/transoms form a
// closed outline. Flood the non-frame from the image border; the enclosed
// non-frame region is the glass. This excludes the bright wall just outside the
// arch, which a pure colour key cannot separate from cloud.
function buildPreciseGlassMask(day) {
  const frame = new Uint8Array(NPIX);
  for (let p = 0; p < NPIX; p++) {
    const o = p * 3, r = day[o], g = day[o + 1], b = day[o + 2], l = (r + g + b) / 3;
    if ((r > g + 8 && r > b + 24 && l < 215) || l < 95) frame[p] = 1;
  }
  const frameD = morph(frame, 1, true);
  const outside = new Uint8Array(NPIX);
  const queue = new Int32Array(NPIX);
  let head = 0, tail = 0;
  const push = (p) => { if (!outside[p] && !frameD[p]) { outside[p] = 1; queue[tail++] = p; } };
  for (let x = 0; x < W; x++) { push(x); push((H - 1) * W + x); }
  for (let y = 0; y < H; y++) { push(y * W); push(y * W + W - 1); }
  while (head < tail) {
    const p = queue[head++], x = p % W, y = (p - x) / W;
    if (x > 0) push(p - 1);
    if (x < W - 1) push(p + 1);
    if (y > 0) push(p - W);
    if (y < H - 1) push(p + W);
  }
  const mask = new Uint8Array(NPIX);
  for (let y = 370; y < 895; y++) for (let x = 16; x < 196; x++) {
    const p = y * W + x;
    if (!frameD[p] && !outside[p]) mask[p] = 1;
  }
  return mask;
}

function buildGlassMask(day) {  const X0 = 30, X1 = 188, Y0 = 392, Y1 = 1038;
  const raw = new Uint8Array(NPIX);
  for (let y = Y0; y < Y1; y++) for (let x = X0; x < X1; x++) {
    const p = y * W + x, o = p * 3;
    const r = day[o], g = day[o + 1], b = day[o + 2], l = lum(r, g, b);
    let ok = false;
    if (b > r + 5) ok = true;
    else if (l > 190 && r - b < 50) ok = true;
    else if (g >= r - 4 && g > b + 20 && l > 90) ok = true;
    else if (x < 150 && r - b > 85 && r - g > 25 && l > 110) ok = true;
    if (ok) raw[p] = 1;
  }
  const seen = new Uint8Array(NPIX);
  const stack = new Int32Array(NPIX);
  const mask = new Uint8Array(NPIX);
  for (let p0 = 0; p0 < NPIX; p0++) {
    if (!raw[p0] || seen[p0]) continue;
    let sp = 0; stack[sp++] = p0; seen[p0] = 1;
    const pix = [];
    while (sp) {
      const q = stack[--sp]; pix.push(q);
      const qx = q % W, qy = (q - qx) / W;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        const nx = qx + dx, ny = qy + dy;
        if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
        const n = ny * W + nx;
        if (raw[n] && !seen[n]) { seen[n] = 1; stack[sp++] = n; }
      }
    }
    if (pix.length >= 700) for (const q of pix) mask[q] = 1;
  }
  const core = morph(mask, 2, false);
  const alpha = boxBlurF(Float32Array.from(core), 3);
  let area = 0, minx = W, miny = H, maxx = -1, maxy = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (mask[y * W + x]) {
    area++;
    if (x < minx) minx = x; if (x > maxx) maxx = x;
    if (y < miny) miny = y; if (y > maxy) maxy = y;
  }
  return { binary: mask, core, alpha, stats: { area, fraction: area / NPIX, x0: minx, y0: miny, x1: maxx + 1, y1: maxy + 1 } };
}

export function keyPx(r, g, b) {
  const l = (r + g + b) / 3, mx = Math.max(r, g, b), mn = Math.min(r, g, b), sat = mx - mn;
  const s = clamp01;
  const blue = s((b - r - 3) / 14) * s((l - 60) / 50) * s((b - g + 12) / 16);
  const green = s((g - b - 15) / 25) * s((g - r + 14) / 18) * s((l - 80) / 50);
  const cloud = s((l - 160) / 45) * s((60 - sat) / 24) * s((b - r + 45) / 22);
  return Math.max(blue, green, cloud);
}

const smoothstep01 = (lo, hi, v) => {
  const t = clamp01((v - lo) / Math.max(1e-6, hi - lo));
  return t * t * (3 - 2 * t);
};

// Soft per-frame window alpha: the frame itself supplies the glass key, but it
// is only allowed inside the registered plate glass mask dilated by `dilate`.
export function windowAlphaFor(frame, regionReg, occl = null, { lo = 0.08, hi = 0.32, gate = null } = {}) {
  const alpha = new Float32Array(NPIX);
  for (let p = 0; p < NPIX; p++) {
    if (!regionReg[p]) continue;
    if (occl && occl[p]) continue;
    const o = p * 3;
    let a = smoothstep01(lo, hi, keyPx(frame[o], frame[o + 1], frame[o + 2]));
    if (gate) a *= gate[p];
    alpha[p] = a;
  }
  return alpha;
}

// Extend the target glass under the registered mullions/frame so an antialiased
// glass key never blends in the target's structure colour. The plate glass mask
// (not an eroded or rectangular mask) is the source, and the fill is limited to
// the region that the per-frame key can reach.
export function extendTargetGlass(targetReg, sourceReg, regionReg) {  const out = Buffer.from(targetReg);
  const known = Uint8Array.from(sourceReg);
  const queue = new Int32Array(regionReg.length);
  let head = 0, tail = 0;
  for (let p = 0; p < NPIX; p++) if (known[p] && regionReg[p]) queue[tail++] = p;
  while (head < tail) {
    const p = queue[head++];
    const x = p % W, y = (p - x) / W;
    for (let d = 0; d < 4; d++) {
      const nx = x + (d === 0 ? -1 : d === 1 ? 1 : 0);
      const ny = y + (d === 2 ? -1 : d === 3 ? 1 : 0);
      if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
      const q = ny * W + nx;
      if (!regionReg[q] || known[q]) continue;
      let r = 0, g = 0, b = 0, n = 0;
      for (let e = 0; e < 4; e++) {
        const ax = nx + (e === 0 ? -1 : e === 1 ? 1 : 0);
        const ay = ny + (e === 2 ? -1 : e === 3 ? 1 : 0);
        if (ax < 0 || ax >= W || ay < 0 || ay >= H) continue;
        const aq = ay * W + ax;
        if (!known[aq]) continue;
        const ao = aq * 3;
        r += out[ao]; g += out[ao + 1]; b += out[ao + 2]; n++;
      }
      if (!n) continue;
      const o = q * 3;
      out[o] = Math.round(r / n);
      out[o + 1] = Math.round(g / n);
      out[o + 2] = Math.round(b / n);
      known[q] = 1;
      queue[tail++] = q;
    }
  }
  return smoothRegionRgb(out, regionReg, 2);
}

// Box-smooth the inpainted target glass only inside the reachable region, so
// the BFS extension cannot leave blocky steps along the arch or right frame.
function smoothRegionRgb(buffer, region, radius) {
  const out = Buffer.from(buffer);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x;
    if (!region[p]) continue;
    let r = 0, g = 0, b = 0, n = 0;
    for (let dy = -radius; dy <= radius; dy++) for (let dx = -radius; dx <= radius; dx++) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
      const q = ny * W + nx;
      if (!region[q]) continue;
      const o = q * 3;
      r += buffer[o]; g += buffer[o + 1]; b += buffer[o + 2]; n++;
    }
    if (!n) continue;
    const o = p * 3;
    out[o] = Math.round(r / n); out[o + 1] = Math.round(g / n); out[o + 2] = Math.round(b / n);
  }
  return out;
}

// Plate-space helpers for the on-device grade kit.
export function buildPlateGateMask(binary, dilateRadius = 1, blurRadius = 1) {
  return boxBlurF(Float32Array.from(morph(binary, dilateRadius, true)), blurRadius);
}

export function buildPlateTargetGlass(target, binary) {
  const source = morph(binary, 4, false);
  const fill = morph(binary, 24, true);
  return extendTargetGlass(target, source, fill);
}

export function buildPlateGlassCore(binary, radius = 3) {
  return morph(binary, radius, false);
}

const KEYWIN = { x0: 16, x1: 200, y0: 376, y1: 1056 };

function buildPlateKey(day) {
  const k = new Uint8Array(NPIX);
  for (let y = KEYWIN.y0; y < KEYWIN.y1; y++) for (let x = KEYWIN.x0; x < KEYWIN.x1; x++) {
    const p = y * W + x, o = p * 3;
    k[p] = Math.round(255 * keyPx(day[o], day[o + 1], day[o + 2]));
  }
  return k;
}

function buildGainGlassMask(plateKey, plateBin) {
  const m = new Uint8Array(NPIX);
  for (let y = 376; y < 1056; y++) for (let x = 16; x < 200; x++) {
    const p = y * W + x;
    if (y < 760) {
      if (plateBin[p] || plateKey[p] > 64) m[p] = 1;
    } else if (plateKey[p] > 64) {
      m[p] = 1;
    }
  }
  return m;
}

function gaussKernel(sigma, radius) {
  const k = new Float32Array(radius * 2 + 1);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k[i + radius] = v; sum += v; }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  return k;
}

function smoothLut(lut, sigma = 1.5, radius = 4) {
  const k = gaussKernel(sigma, radius);
  const out = new Float32Array(256);
  for (let v = 0; v < 256; v++) {
    let acc = 0;
    for (let i = -radius; i <= radius; i++) acc += lut[Math.min(255, Math.max(0, v + i))] * k[i + radius];
    out[v] = acc;
  }
  for (let v = 1; v < 256; v++) if (out[v] < out[v - 1]) out[v] = out[v - 1];
  return out;
}

function buildChannelLut(day, target, keepMask) {
  const hd = new Float64Array(256), ht = new Float64Array(256);
  let nd = 0, nt = 0;
  for (let p = 0; p < NPIX; p++) {
    if (!keepMask[p]) continue;
    hd[day[p]]++; nd++;
    ht[target[p]]++; nt++;
  }
  const cd = new Float64Array(256), ct = new Float64Array(256);
  let a = 0, b = 0;
  for (let v = 0; v < 256; v++) { a += hd[v]; b += ht[v]; cd[v] = a / nd; ct[v] = b / nt; }
  const lut = new Float32Array(256);
  for (let v = 0; v < 256; v++) {
    const q = (cd[v] + (v ? cd[v - 1] : 0)) / 2;
    let lo = 0, hi = 255;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (ct[mid] < q) lo = mid + 1; else hi = mid; }
    const prev = lo ? ct[lo - 1] : 0;
    const span = ct[lo] - prev;
    const t = lo - 0.5 + (span > 0 ? (q - prev) / span : 0.5);
    lut[v] = Math.max(0, Math.min(255, t));
  }
  return smoothLut(lut);
}

function solve3(A, b) {
  const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const D = det(A);
  if (Math.abs(D) < 1e-12) throw new Error("singular normal equations");
  const out = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const M = A.map((row) => row.slice());
    for (let i = 0; i < 3; i++) M[i][c] = b[i];
    out[c] = det(M) / D;
  }
  return out;
}

function fitMatrix(graded, target, keepMask) {
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const B = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let n = 0;
  for (let p = 0; p < NPIX; p += 2) {
    if (!keepMask[p]) continue;
    const o = p * 3;
    const x = [graded[o], graded[o + 1], graded[o + 2]];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) A[i][j] += x[i] * x[j];
    for (let c = 0; c < 3; c++) B[c][0] += x[0] * target[o + c], B[c][1] += x[1] * target[o + c], B[c][2] += x[2] * target[o + c];
    n++;
  }
  const ridge = 1e-7 * n;
  for (let i = 0; i < 3; i++) A[i][i] += ridge;
  const m = [];
  for (let c = 0; c < 3; c++) m.push(solve3(A, B[c]));
  return { m, n };
}

function applyCurves(day, luts) {
  const out = new Float32Array(NPIX * 3);
  for (let p = 0; p < NPIX; p++) {
    const o = p * 3;
    out[o] = luts[0][day[o]];
    out[o + 1] = luts[1][day[o + 1]];
    out[o + 2] = luts[2][day[o + 2]];
  }
  return out;
}

function applyMatrix(buf, m) {
  const out = Buffer.alloc(NPIX * 3);
  for (let p = 0; p < NPIX; p++) {
    const o = p * 3;
    const r = buf[o], g = buf[o + 1], b = buf[o + 2];
    out[o] = Math.round(clamp255(m[0][0] * r + m[0][1] * g + m[0][2] * b));
    out[o + 1] = Math.round(clamp255(m[1][0] * r + m[1][1] * g + m[1][2] * b));
    out[o + 2] = Math.round(clamp255(m[2][0] * r + m[2][1] * g + m[2][2] * b));
  }
  return out;
}

function gradeGlobal(day, luts, m) {
  return applyMatrix(applyCurves(day, luts), m);
}

function gradePlateFloat(day, luts, m) {
  const curved = applyCurves(day, luts);
  const out = new Float32Array(NPIX * 3);
  for (let p = 0; p < NPIX; p++) {
    const o = p * 3, r = curved[o], g = curved[o + 1], b = curved[o + 2];
    out[o] = clamp255(m[0][0] * r + m[0][1] * g + m[0][2] * b);
    out[o + 1] = clamp255(m[1][0] * r + m[1][1] * g + m[1][2] * b);
    out[o + 2] = clamp255(m[2][0] * r + m[2][1] * g + m[2][2] * b);
  }
  return out;
}

function gaussianBlurF(src, w, h, sigma) {
  const radius = Math.ceil(sigma * 3);
  const k = gaussKernel(sigma, radius);
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -radius; i <= radius; i++) acc += src[row + Math.min(w - 1, Math.max(0, x + i))] * k[i + radius];
      tmp[row + x] = acc;
    }
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      let acc = 0;
      for (let i = -radius; i <= radius; i++) acc += tmp[Math.min(h - 1, Math.max(0, y + i)) * w + x] * k[i + radius];
      out[y * w + x] = acc;
    }
  }
  return out;
}

function upsampleGain(blurred, w2, h2) {
  const full = [new Float32Array(NPIX), new Float32Array(NPIX), new Float32Array(NPIX)];
  for (let c = 0; c < 3; c++) {
    const src = blurred[c];
    for (let y = 0; y < H; y++) {
      const fy = (y + 0.5) / 2 - 0.5;
      const y0 = Math.floor(fy), ty = fy - y0;
      const ya = Math.min(h2 - 1, Math.max(0, y0)), yb = Math.min(h2 - 1, Math.max(0, y0 + 1));
      for (let x = 0; x < W; x++) {
        const fx = (x + 0.5) / 2 - 0.5;
        const x0 = Math.floor(fx), tx = fx - x0;
        const xa = Math.min(w2 - 1, Math.max(0, x0)), xb = Math.min(w2 - 1, Math.max(0, x0 + 1));
        const v = src[ya * w2 + xa] * (1 - tx) * (1 - ty) + src[ya * w2 + xb] * tx * (1 - ty)
          + src[yb * w2 + xa] * (1 - tx) * ty + src[yb * w2 + xb] * tx * ty;
        full[c][y * W + x] = v;
      }
    }
  }
  return full;
}

function buildGain(target, gradedDay, sigma, glassMask) {
  const w2 = W >> 1, h2 = H >> 1;
  const gFull = [new Float32Array(NPIX), new Float32Array(NPIX), new Float32Array(NPIX)];
  for (let p = 0; p < NPIX; p++) {
    if (glassMask && glassMask[p]) continue;
    const o = p * 3;
    gFull[0][p] = Math.max(0.6, Math.min(1.6, target[o] / Math.max(1, gradedDay[o])));
    gFull[1][p] = Math.max(0.6, Math.min(1.6, target[o + 1] / Math.max(1, gradedDay[o + 1])));
    gFull[2][p] = Math.max(0.6, Math.min(1.6, target[o + 2] / Math.max(1, gradedDay[o + 2])));
  }
  const gains2 = [new Float32Array(w2 * h2), new Float32Array(w2 * h2), new Float32Array(w2 * h2)];
  const valid2 = new Uint8Array(w2 * h2);
  for (let y = 0; y < h2; y++) for (let x = 0; x < w2; x++) {
    let w = 0, g0 = 0, g1 = 0, g2 = 0;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
      const p = ((y * 2 + dy) * W + (x * 2 + dx));
      if (glassMask && glassMask[p]) continue;
      w++; g0 += gFull[0][p]; g1 += gFull[1][p]; g2 += gFull[2][p];
    }
    const q = y * w2 + x;
    if (w) {
      gains2[0][q] = g0 / w; gains2[1][q] = g1 / w; gains2[2][q] = g2 / w;
      valid2[q] = 1;
    }
  }
  if (glassMask) {
    for (let c = 0; c < 3; c++) {
      const v = gains2[c];
      const filled = Uint8Array.from(valid2);
      const next = new Uint8Array(filled.length);
      let total = 0, cnt = 0;
      for (let q = 0; q < v.length; q++) if (filled[q]) { total += v[q]; cnt++; }
      const fallback = cnt ? total / cnt : 1;
      for (let it = 0; it < 400; it++) {
        let any = false;
        for (let q = 0; q < v.length; q++) if (!filled[q]) {
          const x = q % w2, y = (q - x) / w2;
          let s = 0, n = 0;
          if (x > 0 && filled[q - 1]) { s += v[q - 1]; n++; }
          if (x < w2 - 1 && filled[q + 1]) { s += v[q + 1]; n++; }
          if (y > 0 && filled[q - w2]) { s += v[q - w2]; n++; }
          if (y < h2 - 1 && filled[q + w2]) { s += v[q + w2]; n++; }
          if (n) { next[q] = Math.max(0.6, Math.min(1.6, s / n)); any = true; }
        }
        if (!any) break;
        for (let q = 0; q < v.length; q++) if (!filled[q] && next[q] > 0) { v[q] = next[q]; filled[q] = 1; next[q] = 0; }
      }
      for (let q = 0; q < v.length; q++) if (!filled[q]) v[q] = fallback;
    }
  }
  const blurred = gains2.map((g) => {
    const b = gaussianBlurF(g, w2, h2, sigma / 2);
    for (let i = 0; i < b.length; i++) b[i] = Math.max(0.6, Math.min(1.6, b[i]));
    return b;
  });
  return upsampleGain(blurred, w2, h2);
}

export function gradeFrame(src, luts, m, gain, alpha, occl, plate, alphaBytes = false, windowLumaWeight = 0.5) {
  const out = Buffer.alloc(NPIX * 3);
  const L0 = luts[0], L1 = luts[1], L2 = luts[2];
  const m00 = m[0][0], m01 = m[0][1], m02 = m[0][2];
  const m10 = m[1][0], m11 = m[1][1], m12 = m[1][2];
  const m20 = m[2][0], m21 = m[2][1], m22 = m[2][2];
  const g0 = gain[0], g1 = gain[1], g2 = gain[2];
  const aScale = alphaBytes ? 1 / 255 : 1;
  for (let p = 0; p < NPIX; p++) {
    const o = p * 3;
    const r = L0[src[o]], g = L1[src[o + 1]], b = L2[src[o + 2]];
    let R = m00 * r + m01 * g + m02 * b;
    let G = m10 * r + m11 * g + m12 * b;
    let B = m20 * r + m21 * g + m22 * b;
    R = clamp255(R * g0[p]); G = clamp255(G * g1[p]); B = clamp255(B * g2[p]);
    if (plate) {
      let a = alpha[p] * aScale;
      if (occl && occl[p]) a = 0;
      if (a > 0.001) {
        // Luminance-aware target-glass composite. The target supplies the
        // chroma; a configurable fraction of its luminance difference is kept.
        // At 0.5 the glass edge keeps about half of the day/grade luminance
        // slope, which avoids a bright target-glass step against the mullions.
        const Lg = 0.299 * R + 0.587 * G + 0.114 * B;
        const Lt = 0.299 * plate[o] + 0.587 * plate[o + 1] + 0.114 * plate[o + 2];
        const drop = (1 - windowLumaWeight) * (Lt - Lg);
        R += a * ((plate[o] - R) - drop);
        G += a * ((plate[o + 1] - G) - drop);
        B += a * ((plate[o + 2] - B) - drop);
      }
    }
    out[o] = Math.round(R); out[o + 1] = Math.round(G); out[o + 2] = Math.round(B);
  }
  return out;
}

function diffMask(frame, empty) {
  const mask = new Uint8Array(NPIX);
  for (let p = 0; p < NPIX; p++) {
    const o = p * 3;
    const d = Math.max(Math.abs(frame[o] - empty[o]), Math.abs(frame[o + 1] - empty[o + 1]), Math.abs(frame[o + 2] - empty[o + 2]));
    if (d > 25) mask[p] = 1;
  }
  return mask;
}

export async function buildRoomV2Models({ dayPath, morningPath, eveningPath }) {
  const day = await readRgb(dayPath);
  const targets = { morning: await readRgb(morningPath), evening: await readRgb(eveningPath) };
  const win = buildGlassMask(day);
  win.windowMask = buildPreciseGlassMask(day);
  const plateKey = buildPlateKey(day);
  const gainGlass = buildGainGlassMask(plateKey, win.binary);
  const lightExclusion = morph(win.binary, 12, true);
  const keep = new Uint8Array(NPIX);
  for (let p = 0; p < NPIX; p++) keep[p] = win.binary[p] ? 0 : 1;

  const models = {};
  for (const name of ["morning", "evening"]) {
    const target = targets[name];
    const luts = [0, 1, 2].map((c) => {
      const dc = new Uint8Array(NPIX), tc = new Uint8Array(NPIX);
      for (let p = 0; p < NPIX; p++) { dc[p] = day[p * 3 + c]; tc[p] = target[p * 3 + c]; }
      return buildChannelLut(dc, tc, keep);
    });
    const curved = applyCurves(day, luts);
    const curvedBuf = Buffer.alloc(NPIX * 3);
    for (let i = 0; i < curved.length; i++) curvedBuf[i] = Math.round(clamp255(curved[i]));
    const { m } = fitMatrix(curvedBuf, target, keep);
    const global = gradeGlobal(day, luts, m);
    const gradedF = gradePlateFloat(day, luts, m);
    // The light map must not sample the bright window glass: otherwise the
    // sigma-25 blur tints the wall next to the window.
    const gain25 = buildGain(target, gradedF, 25, lightExclusion);
    const gainV3 = buildGain(target, gradedF, 25, lightExclusion);
    models[name] = { luts, m, global, gain25, gainV3 };
  }

  const keyRegion = morph(win.binary, 12, true);
  const keyIdx = [];
  for (let p = 0; p < NPIX; p++) if (keyRegion[p]) keyIdx.push(p);

  return {
    day, targets, win, plateKey, gainGlass, keyRegion, keyIdx: Int32Array.from(keyIdx), models,
    gradeMorning: (frame) => gradeFrame(frame, models.morning.luts, models.morning.m, models.morning.gain25, win.alpha, null, targets.morning),
    gradeEvening: (frame, alpha) => gradeFrame(frame, models.evening.luts, models.evening.m, models.evening.gainV3, alpha, null, targets.evening, true),
    keyFrame: (frame) => {
      const out = new Uint8Array(NPIX);
      for (let j = 0; j < keyIdx.length; j++) {
        const p = keyIdx[j], o = p * 3;
        out[p] = Math.round(255 * keyPx(frame[o], frame[o + 1], frame[o + 2]));
      }
      return out;
    },
    compactKey: (frame) => {
      const out = new Uint8Array(keyIdx.length);
      for (let j = 0; j < keyIdx.length; j++) {
        const o = keyIdx[j] * 3;
        out[j] = Math.round(255 * keyPx(frame[o], frame[o + 1], frame[o + 2]));
      }
      return out;
    },
    keyIdxLength: keyIdx.length,
  };
}

export function registerBuffer(src, { s, tx, ty }) {
  const out = Buffer.alloc(NPIX * 3);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x;
    const X = Math.max(0, Math.min(W - 1, 360 + (x - 360) * s + tx));
    const Y = Math.max(0, Math.min(H - 1, 640 + (y - 640) * s + ty));
    const x0 = Math.min(W - 1, Math.floor(X)), y0 = Math.min(H - 1, Math.floor(Y));
    const x1 = Math.min(W - 1, x0 + 1), y1 = Math.min(H - 1, y0 + 1);
    const fx = X - x0, fy = Y - y0;
    for (let c = 0; c < 3; c++) {
      const o00 = (y0 * W + x0) * 3 + c, o10 = (y0 * W + x1) * 3 + c;
      const o01 = (y1 * W + x0) * 3 + c, o11 = (y1 * W + x1) * 3 + c;
      out[p * 3 + c] = Math.round(src[o00] * (1 - fx) * (1 - fy) + src[o10] * fx * (1 - fy)
        + src[o01] * (1 - fx) * fy + src[o11] * fx * fy);
    }
  }
  return out;
}

export function dogMaskFor(frame, dayReg, { threshold = 25, dilate = 3 } = {}) {
  const mask = new Uint8Array(NPIX);
  for (let p = 0; p < NPIX; p++) {
    const o = p * 3;
    const d = Math.max(
      Math.abs(frame[o] - dayReg[o]),
      Math.abs(frame[o + 1] - dayReg[o + 1]),
      Math.abs(frame[o + 2] - dayReg[o + 2]),
    );
    if (d > threshold) mask[p] = 1;
  }
  return dilate > 0 ? morph(mask, dilate, true) : mask;
}

function roundToEven(value) {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

export function blendRgb(original, canon, canonWeight) {
  if (canonWeight >= 1) return Buffer.from(canon);
  if (canonWeight <= 0) return Buffer.from(original);
  const out = Buffer.alloc(original.length);
  for (let c = 0; c < 3; c += 1) {
    let carry = 0;
    for (let i = c; i < original.length; i += 3) {
      const exact = canon[i] * canonWeight + original[i] * (1 - canonWeight) + carry;
      const rounded = Math.round(exact);
      out[i] = rounded;
      carry = exact - rounded;
    }
  }
  return out;
}

export function compactKeyFor(frame, keyIdx) {
  const out = new Uint8Array(keyIdx.length);
  for (let j = 0; j < keyIdx.length; j++) {
    const o = keyIdx[j] * 3;
    out[j] = Math.round(255 * keyPx(frame[o], frame[o + 1], frame[o + 2]));
  }
  return out;
}

export function buildRegistered({ day, target, gains, win, s, tx, ty }) {
  const ix = new Int32Array(NPIX), iy = new Int32Array(NPIX), fx = new Float32Array(NPIX), fy = new Float32Array(NPIX);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x;
    const X = Math.max(0, Math.min(W - 1, 360 + (x - 360) * s + tx));
    const Y = Math.max(0, Math.min(H - 1, 640 + (y - 640) * s + ty));
    const x0 = Math.min(W - 1, Math.floor(X)), y0 = Math.min(H - 1, Math.floor(Y));
    ix[p] = x0; iy[p] = y0; fx[p] = X - x0; fy[p] = Y - y0;
  }
  const bil = (buf, p) => {
    const x0 = ix[p], y0 = iy[p], x1 = Math.min(W - 1, x0 + 1), y1 = Math.min(H - 1, y0 + 1);
    const tx2 = fx[p], ty2 = fy[p];
    const o00 = (y0 * W + x0) * 3, o10 = (y0 * W + x1) * 3, o01 = (y1 * W + x0) * 3, o11 = (y1 * W + x1) * 3;
    return [0, 1, 2].map((c) => buf[o00 + c] * (1 - tx2) * (1 - ty2) + buf[o10 + c] * tx2 * (1 - ty2) + buf[o01 + c] * (1 - tx2) * ty2 + buf[o11 + c] * tx2 * ty2);
  };
  const bilF = (arr, p) => {
    const x0 = ix[p], y0 = iy[p], x1 = Math.min(W - 1, x0 + 1), y1 = Math.min(H - 1, y0 + 1);
    const tx2 = fx[p], ty2 = fy[p];
    return arr[y0 * W + x0] * (1 - tx2) * (1 - ty2) + arr[y0 * W + x1] * tx2 * (1 - ty2)
      + arr[y1 * W + x0] * (1 - tx2) * ty2 + arr[y1 * W + x1] * tx2 * ty2;
  };
  const dayReg = Buffer.alloc(NPIX * 3);
  const targetReg = Buffer.alloc(NPIX * 3);
  const alphaReg = new Float32Array(NPIX);
  const coreReg = new Uint8Array(NPIX);
  const binaryReg = new Uint8Array(NPIX);
  const windowMask = win.windowMask ?? win.binary;
  const gainsReg = {};
  for (const k of Object.keys(gains)) {
    gainsReg[k] = [new Float32Array(NPIX), new Float32Array(NPIX), new Float32Array(NPIX)];
  }
  for (let p = 0; p < NPIX; p++) {
    const o = p * 3;
    const d = bil(day, p), t = bil(target, p);
    for (let c = 0; c < 3; c++) { dayReg[o + c] = Math.round(d[c]); targetReg[o + c] = Math.round(t[c]); }
    alphaReg[p] = bilF(win.alpha, p);
    coreReg[p] = bilF(win.core, p) >= 0.5 ? 1 : 0;
    binaryReg[p] = bilF(windowMask, p) >= 0.5 ? 1 : 0;
    for (const [k, g] of Object.entries(gains)) for (let c = 0; c < 3; c++) gainsReg[k][c][p] = bilF(g[c], p);
  }
  // The per-frame key may reach 6 px outside the registered plate glass mask,
  // so antialiased mullion/frame edges are fully covered by the paste. The
  // target glass is sampled only from a 4 px-eroded core, so target structure
  // that does not line up with the plate is never pasted.
  const regionReg = morph(binaryReg, 6, true);
  const sourceReg = morph(binaryReg, 4, false);
  const fillReg = morph(binaryReg, 24, true);
  // Soft plate gate: allows 2 px of registration slack and a 2 px feather, but
  // stops the bright wall just outside the arch from being keyed as glass.
  const gateReg = boxBlurF(Float32Array.from(morph(binaryReg, 1, true)), 1);
  return { dayReg, targetReg, alphaReg, coreReg, binaryReg, regionReg, sourceReg, fillReg, gateReg, gainsReg, transform: { s, tx, ty } };
}

export function keyRegionFrom(binaryReg) {
  const region = morph(binaryReg, 12, true);
  const idx = [];
  for (let p = 0; p < NPIX; p++) if (region[p]) idx.push(p);
  return Int32Array.from(idx);
}

export function medianKey(keys, index, keyIdx, nFrames) {
  const out = new Uint8Array(NPIX);
  const tmp = new Uint8Array(9);
  for (let j = 0; j < keyIdx.length; j++) {
    for (let k = -4; k <= 4; k++) tmp[k + 4] = keys[Math.min(nFrames - 1, Math.max(0, index + k))][j];
    for (let a = 1; a < 9; a++) {
      const v = tmp[a];
      let b = a - 1;
      while (b >= 0 && tmp[b] > v) { tmp[b + 1] = tmp[b]; b--; }
      tmp[b + 1] = v;
    }
    out[keyIdx[j]] = tmp[4];
  }
  return out;
}

export function alphaFromFrame(frame, keyIdx) {
  const out = new Uint8Array(NPIX);
  for (let j = 0; j < keyIdx.length; j++) {
    const o = keyIdx[j] * 3;
    out[keyIdx[j]] = Math.round(255 * keyPx(frame[o], frame[o + 1], frame[o + 2]));
  }
  return out;
}

export async function fitClipTransformBuffers(buffers, day) {
  const dayL = new Float32Array(NPIX);
  for (let p = 0; p < NPIX; p++) { const o = p * 3; dayL[p] = lum(day[o], day[o + 1], day[o + 2]); }
  const dgx = new Float32Array(NPIX), dgy = new Float32Array(NPIX);
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
    const p = y * W + x;
    dgx[p] = (dayL[p + 1] - dayL[p - 1]) / 2;
    dgy[p] = (dayL[p + W] - dayL[p - W]) / 2;
  }
  const cgx = (L, p) => (L[p + 1] - L[p - 1]) / 2;
  const cgy = (L, p) => (L[p + W] - L[p - W]) / 2;
  const sample = (arr, x, y) => {
    if (x < 0 || y < 0 || x > W - 1 || y > H - 1) return 0;
    const x0 = Math.floor(x), y0 = Math.floor(y), tx = x - x0, ty = y - y0;
    const x1 = Math.min(W - 1, x0 + 1), y1 = Math.min(H - 1, y0 + 1);
    return arr[y0 * W + x0] * (1 - tx) * (1 - ty) + arr[y0 * W + x1] * tx * (1 - ty)
      + arr[y1 * W + x0] * (1 - tx) * ty + arr[y1 * W + x1] * tx * ty;
  };
  const regs = [[30, 392, 188, 780], [430, 400, 700, 700], [300, 20, 700, 300], [500, 350, 700, 500]];
  const clipL = [];
  for (const buf of buffers) {
    const L = new Float32Array(NPIX);
    for (let p = 0; p < NPIX; p++) L[p] = lum(buf[p * 3], buf[p * 3 + 1], buf[p * 3 + 2]);
    clipL.push(L);
  }
  const score = (s, tx, ty) => {
    let sm = 0, n = 0;
    for (const L of clipL) for (const [x0, y0, x1, y1] of regs) {
      for (let y = y0; y < y1; y += 3) for (let x = x0; x < x1; x += 3) {
        const X = 360 + (x - 360) * s + tx, Y = 640 + (y - 640) * s + ty;
        if (X < 1 || Y < 1 || X > W - 2 || Y > H - 2) continue;
        const p = y * W + x;
        sm += Math.abs(cgx(L, p) - sample(dgx, X, Y)) + Math.abs(cgy(L, p) - sample(dgy, X, Y));
        n++;
      }
    }
    return sm / n;
  };
  let best = { score: 1e9 };
  for (let s = 0.965; s <= 1.001; s += 0.0025) for (let ty = -3; ty <= 3; ty++) for (let tx = -3; tx <= 3; tx++) {
    const sc = score(s, tx, ty);
    if (sc < best.score) best = { s: +s.toFixed(4), tx, ty, score: sc };
  }
  const identity = score(1, 0, 0);
  return { best, identity };
}

export function mae(a, b, x0 = 0, y0 = 0, x1 = W, y1 = H) {
  let sum = 0, n = 0;
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    const o = (y * W + x) * 3;
    sum += (Math.abs(a[o] - b[o]) + Math.abs(a[o + 1] - b[o + 1]) + Math.abs(a[o + 2] - b[o + 2])) / 3;
    n++;
  }
  return sum / Math.max(1, n);
}
