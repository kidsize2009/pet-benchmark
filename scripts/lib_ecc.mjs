import sharp from "sharp";

export const W = 720;
export const H = 1280;

export function clamp(v, lo = 0, hi = 255) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function lum(r, g, b) {
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

export async function readRgb(file) {
  const { data, info } = await sharp(file).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  return { data, width: info.width, height: info.height, channels: info.channels };
}

export async function writeRgb(data, width, height, file) {
  await sharp(data, { raw: { width, height, channels: 3 } }).png({ compressionLevel: 6 }).toFile(file);
}

export async function writeMask(mask, width, height, file) {
  await sharp(mask, { raw: { width, height, channels: 1 } }).png({ compressionLevel: 6 }).toFile(file);
}

export function gray(data, width, height) {
  const out = new Float32Array(width * height);
  for (let p = 0; p < out.length; p += 1) {
    const o = p * 3;
    out[p] = lum(data[o], data[o + 1], data[o + 2]);
  }
  return out;
}

export function downsample2(src, width, height) {
  const w = Math.max(1, Math.floor(width / 2));
  const h = Math.max(1, Math.floor(height / 2));
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const x0 = Math.min(width - 1, x * 2);
      const x1 = Math.min(width - 1, x * 2 + 1);
      const y0 = Math.min(height - 1, y * 2);
      const y1 = Math.min(height - 1, y * 2 + 1);
      out[y * w + x] = (src[y0 * width + x0] + src[y0 * width + x1] + src[y1 * width + x0] + src[y1 * width + x1]) / 4;
    }
  }
  return { data: out, width: w, height: h };
}

export function bilinear(src, width, height, x, y) {
  if (x < 0 || y < 0 || x > width - 1.001 || y > height - 1.001) return null;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const tx = x - x0;
  const ty = y - y0;
  const a = src[y0 * width + x0];
  const b = src[y0 * width + x0 + 1];
  const c = src[(y0 + 1) * width + x0];
  const d = src[(y0 + 1) * width + x0 + 1];
  return a * (1 - tx) * (1 - ty) + b * tx * (1 - ty) + c * (1 - tx) * ty + d * tx * ty;
}

function sobel(src, width, height) {
  const gx = new Float32Array(width * height);
  const gy = new Float32Array(width * height);
  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const p = y * width + x;
      gx[p] = (src[p - width + 1] + 2 * src[p + 1] + src[p + width + 1]
        - src[p - width - 1] - 2 * src[p - 1] - src[p + width - 1]) / 8;
      gy[p] = (src[p + width - 1] + 2 * src[p + width] + src[p + width + 1]
        - src[p - width - 1] - 2 * src[p - width] - src[p - width + 1]) / 8;
    }
  }
  return { gx, gy };
}

function solve6(a, b) {
  const m = a.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < 6; col += 1) {
    let pivot = col;
    for (let row = col + 1; row < 6; row += 1) {
      if (Math.abs(m[row][col]) > Math.abs(m[pivot][col])) pivot = row;
    }
    if (Math.abs(m[pivot][col]) < 1e-12) return null;
    if (pivot !== col) [m[col], m[pivot]] = [m[pivot], m[col]];
    const div = m[col][col];
    for (let j = col; j < 7; j += 1) m[col][j] /= div;
    for (let row = 0; row < 6; row += 1) {
      if (row === col) continue;
      const f = m[row][col];
      if (!f) continue;
      for (let j = col; j < 7; j += 1) m[row][j] -= f * m[col][j];
    }
  }
  return m.map((row) => row[6]);
}

function pyramid(src, width, height, levels) {
  const list = [{ data: src, width, height }];
  let cur = list[0];
  for (let i = 1; i < levels; i += 1) {
    cur = downsample2(cur.data, cur.width, cur.height);
    list.push(cur);
  }
  return list;
}

function affineAt(p, x, y) {
  return [p[0] * x + p[1] * y + p[2], p[3] * x + p[4] * y + p[5]];
}

export function affineInvert(p) {
  const det = p[0] * p[4] - p[1] * p[3];
  if (Math.abs(det) < 1e-9) throw new Error("degenerate affine");
  const a = p[4] / det;
  const b = -p[1] / det;
  const c = -p[3] / det;
  const d = p[0] / det;
  return [a, b, -(a * p[2] + b * p[5]), c, d, -(c * p[2] + d * p[5])];
}

export function affineScale(p) {
  return Math.sqrt(Math.abs(p[0] * p[4] - p[1] * p[3]));
}

export function fitAffineEcc(template, input, mask, opts = {}) {
  const width = opts.width ?? W;
  const height = opts.height ?? H;
  const levels = opts.levels ?? 4;
  const maxIter = opts.maxIter ?? 80;
  const eps = opts.eps ?? 1e-7;
  if (template.length !== width * height || input.length !== width * height) {
    throw new Error("fitAffineEcc: size mismatch");
  }
  const tPyr = pyramid(template, width, height, levels);
  const iPyr = pyramid(input, width, height, levels);
  const mPyr = pyramid(mask, width, height, levels);
  let p = [1, 0, 0, 0, 1, 0];
  let cc = 0;
  let iterations = 0;
  for (let level = levels - 1; level >= 0; level -= 1) {
    const w = tPyr[level].width;
    const h = tPyr[level].height;
    const t = tPyr[level].data;
    const i = iPyr[level].data;
    const m = mPyr[level].data;
    if (level < levels - 1) {
      p[2] *= 2;
      p[5] *= 2;
    }
    const grad = sobel(i, w, h);
    for (let it = 0; it < maxIter; it += 1) {
      let n = 0;
      let st = 0;
      let si = 0;
      let stt = 0;
      let sii = 0;
      let sti = 0;
      const vals = new Float32Array(w * h);
      const samples = new Float32Array(w * h);
      const gxs = new Float32Array(w * h);
      const gys = new Float32Array(w * h);
      for (let y = 1; y < h - 1; y += 1) {
        for (let x = 1; x < w - 1; x += 1) {
          const q = y * w + x;
          if (!m[q]) continue;
          const [u, v] = affineAt(p, x, y);
          const iv = bilinear(i, w, h, u, v);
          if (iv == null) continue;
          const gx = bilinear(grad.gx, w, h, u, v);
          const gy = bilinear(grad.gy, w, h, u, v);
          if (gx == null || gy == null) continue;
          vals[q] = t[q];
          samples[q] = iv;
          gxs[q] = gx;
          gys[q] = gy;
          st += t[q];
          si += iv;
          stt += t[q] * t[q];
          sii += iv * iv;
          sti += t[q] * iv;
          n += 1;
        }
      }
      if (n < 500) return { p, cc, iterations, level, n };
      const mt = st / n;
      const mi = si / n;
      const vt = stt / n - mt * mt;
      const vi = sii / n - mi * mi;
      if (vt <= 1e-9 || vi <= 1e-9) return { p, cc, iterations, level, n };
      cc = (sti / n - mt * mi) / Math.sqrt(vt * vi);
      const H = Array.from({ length: 6 }, () => new Array(6).fill(0));
      const rhs = new Array(6).fill(0);
      const sdi = 1 / Math.sqrt(vi);
      const sdv = 1 / Math.sqrt(vt);
      for (let y = 1; y < h - 1; y += 1) {
        for (let x = 1; x < w - 1; x += 1) {
          const q = y * w + x;
          if (!m[q] || !samples[q] || (!gxs[q] && !gys[q])) continue;
          const gx = gxs[q] * sdi;
          const gy = gys[q] * sdi;
          const sd = [gx * x, gx * y, gx, gy * x, gy * y, gy];
          const r = (t[q] - mt) * sdv - (samples[q] - mi) * sdi;
          for (let a = 0; a < 6; a += 1) {
            rhs[a] += sd[a] * r;
            for (let b = a; b < 6; b += 1) H[a][b] += sd[a] * sd[b];
          }
        }
      }
      for (let a = 0; a < 6; a += 1) {
        for (let b = 0; b < a; b += 1) H[a][b] = H[b][a];
        H[a][a] = H[a][a] * 1.0001 + 1e-9;
      }
      const dp = solve6(H, rhs);
      if (!dp) break;
      const step = Math.hypot(...dp);
      const limit = 0.5 + 2 / (level + 1);
      const scale = step > limit ? limit / step : 1;
      for (let a = 0; a < 6; a += 1) p[a] += dp[a] * scale;
      iterations += 1;
      if (step * scale < eps) break;
    }
  }
  return { p, cc, iterations, level: 0 };
}

export function validMaskForAffine(p, width, height, outWidth = width, outHeight = height) {
  const valid = new Uint8Array(outWidth * outHeight);
  for (let y = 0; y < outHeight; y += 1) {
    for (let x = 0; x < outWidth; x += 1) {
      const u = p[0] * x + p[1] * y + p[2];
      const v = p[3] * x + p[4] * y + p[5];
      valid[y * outWidth + x] = u >= 0 && v >= 0 && u <= width - 1.001 && v <= height - 1.001 ? 1 : 0;
    }
  }
  return valid;
}

export function warpRgb(src, width, height, p, outWidth = width, outHeight = height) {  const out = Buffer.alloc(outWidth * outHeight * 3);
  for (let y = 0; y < outHeight; y += 1) {
    for (let x = 0; x < outWidth; x += 1) {
      const [u, v] = affineAt(p, x, y);
      const o = (y * outWidth + x) * 3;
      if (u < 0 || v < 0 || u > width - 1.001 || v > height - 1.001) {
        const sx = Math.min(width - 1, Math.max(0, Math.round(u)));
        const sy = Math.min(height - 1, Math.max(0, Math.round(v)));
        const so = (sy * width + sx) * 3;
        out[o] = src[so];
        out[o + 1] = src[so + 1];
        out[o + 2] = src[so + 2];
        continue;
      }
      const x0 = Math.floor(u);
      const y0 = Math.floor(v);
      const tx = u - x0;
      const ty = v - y0;
      for (let c = 0; c < 3; c += 1) {
        const a = src[(y0 * width + x0) * 3 + c];
        const b = src[(y0 * width + x0 + 1) * 3 + c];
        const d = src[((y0 + 1) * width + x0) * 3 + c];
        const e = src[((y0 + 1) * width + x0 + 1) * 3 + c];
        out[o + c] = clamp(Math.round(a * (1 - tx) * (1 - ty) + b * tx * (1 - ty) + d * (1 - tx) * ty + e * tx * ty));
      }
    }
  }
  return out;
}

export function warpMask(mask, width, height, p, outWidth = width, outHeight = height) {
  const out = new Uint8Array(outWidth * outHeight);
  for (let y = 0; y < outHeight; y += 1) {
    for (let x = 0; x < outWidth; x += 1) {
      const [u, v] = affineAt(p, x, y);
      if (u < 0 || v < 0 || u > width - 1 || v > height - 1) continue;
      const sx = Math.round(u);
      const sy = Math.round(v);
      out[y * outWidth + x] = mask[sy * width + sx] ? 1 : 0;
    }
  }
  return out;
}

export function distanceToSeed(mask, width, height) {
  const INF = 1e9;
  const D2 = Math.SQRT2;
  const d = new Float32Array(width * height);
  for (let p = 0; p < d.length; p += 1) d[p] = mask[p] ? 0 : INF;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const p = y * width + x;
      if (d[p] === 0) continue;
      let v = d[p];
      if (x > 0) v = Math.min(v, d[p - 1] + 1);
      if (y > 0) v = Math.min(v, d[p - width] + 1);
      if (x > 0 && y > 0) v = Math.min(v, d[p - width - 1] + D2);
      if (x < width - 1 && y > 0) v = Math.min(v, d[p - width + 1] + D2);
      d[p] = v;
    }
  }
  for (let y = height - 1; y >= 0; y -= 1) {
    for (let x = width - 1; x >= 0; x -= 1) {
      const p = y * width + x;
      if (d[p] === 0) continue;
      let v = d[p];
      if (x < width - 1) v = Math.min(v, d[p + 1] + 1);
      if (y < height - 1) v = Math.min(v, d[p + width] + 1);
      if (x < width - 1 && y < height - 1) v = Math.min(v, d[p + width + 1] + D2);
      if (x > 0 && y < height - 1) v = Math.min(v, d[p + width - 1] + D2);
      d[p] = v;
    }
  }
  return d;
}

export function dilate(mask, width, height, r) {
  const d = distanceToSeed(mask, width, height);
  const out = new Uint8Array(width * height);
  for (let p = 0; p < out.length; p += 1) out[p] = d[p] <= r ? 1 : 0;
  return out;
}

export function erode(mask, width, height, r) {
  const inv = new Uint8Array(width * height);
  for (let p = 0; p < inv.length; p += 1) inv[p] = mask[p] ? 0 : 1;
  const d = distanceToSeed(inv, width, height);
  const out = new Uint8Array(width * height);
  for (let p = 0; p < out.length; p += 1) out[p] = d[p] > r ? 1 : 0;
  return out;
}

export function ellipseMask(cx, cy, rx, ry, width = W, height = H) {
  const out = new Uint8Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const dx = (x - cx) / rx;
      const dy = (y - cy) / ry;
      if (dx * dx + dy * dy <= 1) out[y * width + x] = 1;
    }
  }
  return out;
}

export function smoothstep(t) {
  const x = Math.max(0, Math.min(1, t));
  return x * x * (3 - 2 * x);
}

export function highPassRatio(buf, width, height, ringMask, surroundMask, rad = 12) {
  const g = new Float32Array(width * height);
  for (let p = 0; p < g.length; p += 1) {
    const o = p * 3;
    g[p] = lum(buf[o], buf[o + 1], buf[o + 2]);
  }
  const tmp = new Float32Array(width * height);
  const low = new Float32Array(width * height);
  for (let y = 0; y < height; y += 1) {
    let s = 0;
    for (let x = -rad; x <= rad; x += 1) s += g[y * width + Math.min(width - 1, Math.max(0, x))];
    for (let x = 0; x < width; x += 1) {
      tmp[y * width + x] = s / (2 * rad + 1);
      s += g[y * width + Math.min(width - 1, x + rad + 1)] - g[y * width + Math.max(0, x - rad)];
    }
  }
  for (let x = 0; x < width; x += 1) {
    let s = 0;
    for (let y = -rad; y <= rad; y += 1) s += tmp[Math.min(height - 1, Math.max(0, y)) * width + x];
    for (let y = 0; y < height; y += 1) {
      low[y * width + x] = s / (2 * rad + 1);
      s += tmp[Math.min(height - 1, y + rad + 1) * width + x] - tmp[Math.max(0, y - rad) * width + x];
    }
  }
  let rs = 0;
  let rn = 0;
  let ss = 0;
  let sn = 0;
  for (let p = 0; p < g.length; p += 1) {
    const hp = Math.abs(g[p] - low[p]);
    if (ringMask[p]) {
      rs += hp;
      rn += 1;
    } else if (surroundMask[p]) {
      ss += hp;
      sn += 1;
    }
  }
  return {
    ring: rn ? rs / rn : 0,
    surround: sn ? ss / sn : 0,
    ratio: sn && ss ? (rs / rn) / (ss / sn) : 0,
    ringPixels: rn,
    surroundPixels: sn,
  };
}

export function maeOutside(a, b, width, height, exclude) {
  let sum = 0;
  let max = 0;
  let n = 0;
  for (let p = 0; p < width * height; p += 1) {
    if (exclude[p]) continue;
    const o = p * 3;
    let d = 0;
    for (let c = 0; c < 3; c += 1) d += Math.abs(a[o + c] - b[o + c]);
    d /= 3;
    sum += d;
    if (d > max) max = d;
    n += 1;
  }
  return { mae: n ? sum / n : 0, max, pixels: n };
}
