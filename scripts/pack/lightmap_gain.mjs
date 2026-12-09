/**
 * Per-clip low-frequency gain map (rule 23, glass-region follow-up).
 *
 * The room map is measured once per clip/channel as `canon / median body
 * frame` on the static room only (dog box, shadow and motion excluded), then
 * fitted on a 10x6 cell grid and smoothed with a sigma-8 feather. It is clamped
 * to 0.85..1.18 and applied identically to every frame before the ramp blend.
 *
 * The window is its own region: `grade/window_mask.png` is dilated 8 px to
 * include the mullions and the lower window, and the gain there is a per-pixel
 * `canon / temporal body median` field (normalized sigma-2 smooth, 0.90..1.12
 * clamp, 2 px feather at the region edge). Pixels whose canon/body difference
 * is more than 40 levels (dog/occlusion/strong cloud change) are outliers: they
 * are excluded from the field fit and keep the room map. The glass region is
 * also excluded from the room-cell fit so the wall gain cannot spread into it.
 */


const TWO_PI = Math.PI * 2;

function clamp(value, min, max) {
  return value < min ? min : value > max ? max : value;
}

export function roundToEven(value) {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

function median(values, count) {
  const a = values.subarray ? values.subarray(0, count) : values.slice(0, count);
  a.sort();
  const mid = count >> 1;
  return count % 2 ? a[mid] : (a[mid - 1] + a[mid]) / 2;
}

export function buildHardExcludeMask({ width, height, dogBox, extraMask = null }) {
  const n = width * height;
  const exclude = new Uint8Array(n);
  if (dogBox) {
    const [x0, y0, x1, y1] = dogBox;
    // The transition dog box is tight around the body; the map needs the tail,
    // paws and the contact shadow too, so widen it before measuring light.
    const ex0 = Math.max(0, Math.floor(x0) - 20);
    const ey0 = Math.max(0, Math.floor(y0) - 20);
    const ex1 = Math.min(width, Math.ceil(x1) + 90);
    const ey1 = Math.min(height, Math.ceil(y1) + 40);
    for (let y = ey0; y < ey1; y += 1) for (let x = ex0; x < ex1; x += 1) exclude[y * width + x] = 1;
    // Shadow zone: below the dog on the cushion, widened to cover the blur.
    const sx0 = Math.max(0, Math.floor(x0) - 30);
    const sx1 = Math.min(width, Math.ceil(x1) + 90);
    for (let y = Math.max(0, Math.floor(y1) - 10); y < height; y += 1) {
      for (let x = sx0; x < sx1; x += 1) exclude[y * width + x] = 1;
    }
  }
  if (extraMask) {
    for (let p = 0; p < n; p += 1) if (extraMask[p]) exclude[p] = 1;
  }
  return exclude;
}

export function buildMotionMask({ width, height, bodyFrames, temporalThreshold = 10 }) {
  const n = width * height;
  const motion = new Uint8Array(n);
  if (!bodyFrames || bodyFrames.length < 2) return motion;
  for (let p = 0; p < n; p += 1) {
    const o = p * 3;
    let min0 = 255, max0 = 0, min1 = 255, max1 = 0, min2 = 255, max2 = 0;
    for (const frame of bodyFrames) {
      const r = frame[o], g = frame[o + 1], b = frame[o + 2];
      if (r < min0) min0 = r; if (r > max0) max0 = r;
      if (g < min1) min1 = g; if (g > max1) max1 = g;
      if (b < min2) min2 = b; if (b > max2) max2 = b;
    }
    if (max0 - min0 > temporalThreshold || max1 - min1 > temporalThreshold || max2 - min2 > temporalThreshold) motion[p] = 1;
  }
  return motion;
}

export function dilateMask(mask, width, height, radius) {
  if (!radius || radius < 1) return Uint8Array.from(mask);
  const tmp = new Uint8Array(mask.length);
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      let hit = 0;
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(width - 1, x + radius);
      for (let xx = x0; xx <= x1; xx += 1) if (mask[row + xx]) { hit = 1; break; }
      tmp[row + x] = hit;
    }
  }
  for (let x = 0; x < width; x += 1) {
    for (let y = 0; y < height; y += 1) {
      let hit = 0;
      const y0 = Math.max(0, y - radius);
      const y1 = Math.min(height - 1, y + radius);
      for (let yy = y0; yy <= y1; yy += 1) if (tmp[yy * width + x]) { hit = 1; break; }
      out[y * width + x] = hit;
    }
  }
  return out;
}

/**
 * Build the window-glass region mask from the grade kit's precise glass PNG.
 * The mask is thresholded and dilated by `dilateRadius` px so the mullions
 * (the narrow frame bars between panes) are inside the glass region.
 */
export function buildGlassMask({ width, height, rawMask, threshold = 127, dilateRadius = 4, bottomY = null, rect = null }) {
  const n = width * height;
  if (!rawMask || rawMask.length < n) return null;
  const mask = new Uint8Array(n);
  for (let p = 0; p < n; p += 1) mask[p] = rawMask[p] > threshold ? 1 : 0;
  let out = dilateMask(mask, width, height, dilateRadius);
  // The precise glass PNG stops at the sill. The lower window in the fine
  // gate reaches `bottomY`; extend every glass column down to it so the sill
  // is corrected from its own pixels instead of the excluded dog/wall cells.
  if (rect) {
    const x0 = Math.max(0, Math.round(rect.x0));
    const y0 = Math.max(0, Math.round(rect.y0));
    const x1 = Math.min(width - 1, Math.round(rect.x1));
    const y1 = Math.min(height - 1, Math.round(rect.y1));
    for (let y = y0; y <= y1; y += 1) {
      for (let x = x0; x <= x1; x += 1) out[y * width + x] = 1;
    }
  }
  if (bottomY && bottomY > 0) {
    const limit = Math.min(height - 1, Math.round(bottomY));
    for (let x = 0; x < width; x += 1) {
      let lowest = -1;
      for (let y = limit; y >= 0; y -= 1) {
        if (out[y * width + x]) { lowest = y; break; }
      }
      if (lowest < 0) continue;
      for (let y = lowest; y <= limit; y += 1) out[y * width + x] = 1;
    }
  }
  return out;
}

export function buildExcludeMask({ width, height, dogBox, bodyFrames = null, extraMask = null, temporalThreshold = 10 }) {
  const hard = buildHardExcludeMask({ width, height, dogBox, extraMask });
  const motion = buildMotionMask({ width, height, bodyFrames, temporalThreshold });
  const exclude = new Uint8Array(hard.length);
  for (let p = 0; p < hard.length; p += 1) exclude[p] = hard[p] || motion[p] ? 1 : 0;
  return exclude;
}

function boxBlur1D(src, width, height, radius, horizontal, dst) {
  const size = radius * 2 + 1;
  if (horizontal) {
    for (let y = 0; y < height; y += 1) {
      const row = y * width;
      let sum = 0;
      for (let i = -radius; i <= radius; i += 1) sum += src[row + clamp(i, 0, width - 1)];
      for (let x = 0; x < width; x += 1) {
        dst[row + x] = sum / size;
        sum += src[row + Math.min(width - 1, x + radius + 1)] - src[row + Math.max(0, x - radius)];
      }
    }
  } else {
    for (let x = 0; x < width; x += 1) {
      let sum = 0;
      for (let i = -radius; i <= radius; i += 1) sum += src[clamp(i, 0, height - 1) * width + x];
      for (let y = 0; y < height; y += 1) {
        dst[y * width + x] = sum / size;
        sum += src[Math.min(height - 1, y + radius + 1) * width + x] - src[Math.max(0, y - radius) * width + x];
      }
    }
  }
}

// Three box passes approximate a Gaussian of the requested sigma.
function gaussianApprox(src, width, height, sigma) {
  const radius = Math.max(1, Math.round(Math.sqrt(4 * sigma * sigma + 1) / 2));
  let a = Float32Array.from(src);
  let b = new Float32Array(src.length);
  for (let pass = 0; pass < 3; pass += 1) {
    boxBlur1D(a, width, height, radius, true, b);
    boxBlur1D(b, width, height, radius, false, a);
  }
  return a;
}

/**
 * Build the per-clip low-frequency per-channel gain map.
 * canonStart/canonEnd: RGB buffers (start/end canon; the room is static).
 * bodyFrames: RGB buffers for the sampled body frames (already in the space
 * where the map is applied: raw for day/night, graded for phase copies).
 * excludeMask: Uint8Array 1 = excluded (dog box + shadow + extra).
 */
export function buildGainMap({
  width, height, canonStart, canonEnd, bodyFrames, excludeMask, motionMask = null,
  gridRows = 10, gridCols = 6, featherSigma = 8, min = 0.85, max = 1.18,
  glassMask = null, glassFeatherSigma = 2, glassSmoothSigma = 2,
  glassOutlierThreshold = 40, glassFieldMin = 0.9, glassFieldMax = 1.12,
}) {
  const n = width * height;
  const frames = bodyFrames ?? [];
  if (!frames.length) {
    const identity = new Float32Array(n * 3);
    identity.fill(1);
    return { data: identity, gridRows, gridCols, featherSigma, min, max, validPixels: 0, fallback: true, summary: null };
  }
  const bodyMedian = new Float32Array(n * 3);
  const values = new Float64Array(frames.length);
  for (let p = 0; p < n; p += 1) {
    const o = p * 3;
    for (let c = 0; c < 3; c += 1) {
      for (let k = 0; k < frames.length; k += 1) values[k] = frames[k][o + c];
      bodyMedian[o + c] = median(values, frames.length);
    }
  }
  const cellCount = gridRows * gridCols;
  const sumCanon = new Float64Array(cellCount * 3);
  const sumBody = new Float64Array(cellCount * 3);
  const cellPixels = new Uint32Array(cellCount);
  const cellHard = new Uint8Array(cellCount);
  let validPixels = 0;
  if (excludeMask) {
    for (let y = 0; y < height; y += 1) {
      const row = Math.min(gridRows - 1, Math.floor((y * gridRows) / height));
      for (let x = 0; x < width; x += 1) {
        if (!excludeMask[y * width + x]) continue;
        const col = Math.min(gridCols - 1, Math.floor((x * gridCols) / width));
        cellHard[row * gridCols + col] = 1;
      }
    }
  }
  for (let y = 0; y < height; y += 1) {
    const row = Math.min(gridRows - 1, Math.floor((y * gridRows) / height));
    for (let x = 0; x < width; x += 1) {
      const p = y * width + x;
      if (excludeMask && excludeMask[p]) continue;
      // The glass is its own region; do not let it bias the wall cells' fit.
      if (glassMask && glassMask[p]) continue;
      const col = Math.min(gridCols - 1, Math.floor((x * gridCols) / width));
      const cell = row * gridCols + col;
      // Cells that touch the dog use only their static pixels; room cells use
      // all pixels so their mean is removed exactly.
      if (cellHard[cell] && motionMask && motionMask[p]) continue;
      const o = p * 3;
      let ok = true;
      for (let c = 0; c < 3; c += 1) {
        const canon = (canonStart[o + c] + canonEnd[o + c]) / 2;
        const body = bodyMedian[o + c];
        if (canon <= 2 || body <= 2) { ok = false; break; }
        sumCanon[cell * 3 + c] += canon;
        sumBody[cell * 3 + c] += body;
      }
      if (!ok) continue;
      cellPixels[cell] += 1;
      validPixels += 1;
    }
  }
  // Cell ratio = ratio of channel sums, i.e. the exact least-squares scale
  // that removes the cell mean. Missing (dog) cells take the nearest valid
  // cell, so the wall/armchair level never leaks into the window or vice versa.
  const cellRatio = new Float64Array(cellCount * 3);
  const has = new Uint8Array(cellCount);
  for (let cell = 0; cell < cellCount; cell += 1) {
    if (cellPixels[cell] < 200) continue;
    has[cell] = 1;
    for (let c = 0; c < 3; c += 1) {
      cellRatio[cell * 3 + c] = clamp(sumCanon[cell * 3 + c] / Math.max(1, sumBody[cell * 3 + c]), min, max);
    }
  }
  for (let cell = 0; cell < cellCount; cell += 1) {
    if (has[cell]) continue;
    const row = Math.floor(cell / gridCols);
    const col = cell % gridCols;
    let best = -1;
    let bestDist = Infinity;
    for (let other = 0; other < cellCount; other += 1) {
      if (!has[other]) continue;
      const orow = Math.floor(other / gridCols);
      const ocol = other % gridCols;
      const dist = (orow - row) ** 2 + (ocol - col) ** 2;
      if (dist < bestDist) { bestDist = dist; best = other; }
    }
    if (best < 0) {
      for (let c = 0; c < 3; c += 1) cellRatio[cell * 3 + c] = 1;
      continue;
    }
    for (let c = 0; c < 3; c += 1) cellRatio[cell * 3 + c] = cellRatio[best * 3 + c];
  }
  let data = new Float32Array(n * 3);
  for (let y = 0; y < height; y += 1) {
    const row = Math.min(gridRows - 1, Math.floor((y * gridRows) / height));
    for (let x = 0; x < width; x += 1) {
      const col = Math.min(gridCols - 1, Math.floor((x * gridCols) / width));
      const cell = row * gridCols + col;
      const o = (y * width + x) * 3;
      for (let c = 0; c < 3; c += 1) data[o + c] = cellRatio[cell * 3 + c];
    }
  }
  if (featherSigma > 0) data = smoothGainMap(data, width, height, featherSigma, min, max);
  // Rule 23 follow-up: the glass gets its own gain, measured on the glass
  // pixels themselves. The broad wall map is only used outside a narrow
  // feather at the (dilated) glass edge, so neither level leaks across.
  let glass = null;
  if (glassMask) {
    // Per-pixel glass gain = canon / temporal body median, then a normalized
    // Gaussian smooth that only uses valid glass pixels. The temporal median
    // suppresses the moving sky/clouds; the spatial smooth removes residual
    // cloud noise without reaching outside the mask.
    const valid = new Uint8Array(n);
    const outlier = new Uint8Array(n);
    const ratio = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
    let glassPixels = 0;
    let glassMaskPixels = 0;
    for (let p = 0; p < n; p += 1) {
      if (!glassMask[p]) continue;
      glassMaskPixels += 1;
      const o = p * 3;
      let ok = true;
      let maxDiff = 0;
      for (let c = 0; c < 3; c += 1) {
        const canon = (canonStart[o + c] + canonEnd[o + c]) / 2;
        if (canon <= 2 || bodyMedian[o + c] <= 2) { ok = false; break; }
        const diff = Math.abs(canon - bodyMedian[o + c]);
        if (diff > maxDiff) maxDiff = diff;
      }
      // Dog, occlusion and strong cloud changes are outliers for the glass
      // fit; the field is interpolated from the remaining glass pixels and the
      // base map is left in place at those pixels.
      if (!ok || maxDiff > glassOutlierThreshold) { outlier[p] = 1; continue; }
      valid[p] = 1;
      glassPixels += 1;
      for (let c = 0; c < 3; c += 1) {
        const canon = (canonStart[o + c] + canonEnd[o + c]) / 2;
        ratio[c][p] = clamp(canon / bodyMedian[o + c], glassFieldMin, glassFieldMax);
      }
    }
    if (glassPixels >= 50) {
      const coverage = glassPixels / Math.max(1, glassMaskPixels);
      const gainField = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
      for (let c = 0; c < 3; c += 1) {
        if (glassSmoothSigma > 0) {
          const values = new Float32Array(n);
          const weights = new Float32Array(n);
          for (let p = 0; p < n; p += 1) {
            if (!valid[p]) continue;
            values[p] = ratio[c][p];
            weights[p] = 1;
          }
          const blurredValues = gaussianApprox(values, width, height, glassSmoothSigma);
          const blurredWeights = gaussianApprox(weights, width, height, glassSmoothSigma);
          for (let p = 0; p < n; p += 1) {
            gainField[c][p] = blurredWeights[p] > 1e-5
              ? clamp(blurredValues[p] / blurredWeights[p], glassFieldMin, glassFieldMax)
              : 1;
          }
        } else {
          for (let p = 0; p < n; p += 1) gainField[c][p] = valid[p] ? ratio[c][p] : 1;
        }
      }
      // If the dog occludes most of the window, do not extrapolate a noisy
      // field from a thin sliver; use the mean visible glass gain instead.
      if (coverage < 0.2) {
        const mean = [0, 0, 0];
        for (let p = 0; p < n; p += 1) {
          if (!valid[p]) continue;
          for (let c = 0; c < 3; c += 1) mean[c] += ratio[c][p];
        }
        for (let c = 0; c < 3; c += 1) mean[c] /= Math.max(1, glassPixels);
        for (let p = 0; p < n; p += 1) {
          if (!glassMask[p]) continue;
          for (let c = 0; c < 3; c += 1) gainField[c][p] = mean[c];
        }
      }
      const alphaSrc = new Float32Array(n);
      for (let p = 0; p < n; p += 1) alphaSrc[p] = glassMask[p] ? 1 : 0;
      const alpha = glassFeatherSigma > 0
        ? gaussianApprox(alphaSrc, width, height, glassFeatherSigma)
        : alphaSrc;
      if (process.env.DEBUG_GLASS) {
        for (const [x, y] of [[90, 840], [150, 700], [60, 600], [120, 880]]) {
          const p = y * width + x;
          const o = p * 3;
          console.log(`  GLASS ${x},${y} mask ${glassMask[p]} valid ${valid[p]} alpha ${alpha[p].toFixed(3)}`
            + ` ratio ${[0, 1, 2].map((c) => ratio[c][p].toFixed(4)).join(",")}`
            + ` field ${[0, 1, 2].map((c) => gainField[c][p].toFixed(4)).join(",")}`
            + ` canon ${[0, 1, 2].map((c) => ((canonStart[o + c] + canonEnd[o + c]) / 2).toFixed(1)).join(",")}`
            + ` body ${[0, 1, 2].map((c) => bodyMedian[o + c].toFixed(1)).join(",")}`);
        }
      }
      const stats = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity], sum: [0, 0, 0] };
      for (let p = 0; p < n; p += 1) {
        const a = clamp(alpha[p], 0, 1);
        if (a <= 0 || outlier[p]) continue;
        const o = p * 3;
        for (let c = 0; c < 3; c += 1) {
          const value = clamp(data[o + c] * (1 - a) + gainField[c][p] * a, min, max);
          data[o + c] = value;
          if (value < stats.min[c]) stats.min[c] = value;
          if (value > stats.max[c]) stats.max[c] = value;
          stats.sum[c] += value;
        }
      }
      glass = {
        gain: [0, 1, 2].map((c) => {
          let sum = 0;
          for (let p = 0; p < n; p += 1) if (valid[p]) sum += ratio[c][p];
          return Number((sum / Math.max(1, glassPixels)).toFixed(6));
        }),
        min: stats.min.map((v) => Number(v.toFixed(6))),
        max: stats.max.map((v) => Number(v.toFixed(6))),
        pixels: glassPixels,
        smoothSigma: glassSmoothSigma,
        featherSigma: glassFeatherSigma,
        dilated: true,
      };
    }
  }
  const stat = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity], sum: [0, 0, 0] };
  for (let p = 0; p < n; p += 1) {
    const o = p * 3;
    for (let c = 0; c < 3; c += 1) {
      const value = clamp(data[o + c], min, max);
      data[o + c] = value;
      if (value < stat.min[c]) stat.min[c] = value;
      if (value > stat.max[c]) stat.max[c] = value;
      stat.sum[c] += value;
    }
  }
  const summary = {
    gridRows,
    gridCols,
    featherSigma,
    clamp: [min, max],
    validPixels,
    meanRgb: stat.sum.map((sum) => Number((sum / n).toFixed(6))),
    minRgb: stat.min.map((v) => Number(v.toFixed(6))),
    maxRgb: stat.max.map((v) => Number(v.toFixed(6))),
    glass,
  };
  return { data, gridRows, gridCols, featherSigma, min, max, validPixels, fallback: false, summary };
}

function medianList(list) {
  const s = [...list].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

export function smoothGainMap(map, width, height, sigma, min = 0.85, max = 1.18) {
  const n = width * height;
  const out = new Float32Array(n * 3);
  for (let c = 0; c < 3; c += 1) {
    const src = new Float32Array(n);
    for (let p = 0; p < n; p += 1) src[p] = map[p * 3 + c];
    const blurred = gaussianApprox(src, width, height, sigma);
    for (let p = 0; p < n; p += 1) out[p * 3 + c] = clamp(blurred[p], min, max);
  }
  return out;
}

export function applyGainMap(frame, map, width, height, factor = null) {
  const n = width * height;
  const out = Buffer.allocUnsafe(n * 3);
  const factors = factor ?? [1, 1, 1];
  for (let c = 0; c < 3; c += 1) {
    let carry = 0;
    for (let p = 0, o = c; p < n; p += 1, o += 3) {
      const exact = frame[o] * map[o] * factors[c] + carry;
      const rounded = Math.round(exact);
      out[o] = Math.max(0, Math.min(255, rounded));
      carry = exact - rounded;
    }
  }
  return out;
}

export function divideCanonByGainMap(canon, map, width, height) {
  const n = width * height;
  const out = Buffer.allocUnsafe(n * 3);
  for (let p = 0, o = 0; p < n; p += 1, o += 3) {
    out[o] = Math.max(0, Math.min(255, Math.round(canon[o] / map[o])));
    out[o + 1] = Math.max(0, Math.min(255, Math.round(canon[o + 1] / map[o + 1])));
    out[o + 2] = Math.max(0, Math.min(255, Math.round(canon[o + 2] / map[o + 2])));
  }
  return out;
}

export function meanMapOverMask(map, mask, width, height) {
  const sum = [0, 0, 0];
  let count = 0;
  const n = width * height;
  for (let p = 0; p < n; p += 1) {
    if (mask && !mask[p]) continue;
    const o = p * 3;
    sum[0] += map[o];
    sum[1] += map[o + 1];
    sum[2] += map[o + 2];
    count += 1;
  }
  return count ? sum.map((value) => value / count) : [1, 1, 1];
}

export function gaussianKernelSigma(sigma) {
  // Exposed only for documentation/tests.
  return Math.sqrt(12 * sigma * sigma / 3 + 1);
}

export const LIGHTMAP_TWO_PI = TWO_PI;




