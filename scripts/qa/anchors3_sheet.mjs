#!/usr/bin/env node
/**
 * anchors3_sheet.mjs - contact sheet for the size-fixed Stage 3 anchors.
 * Each row: full frame, 2x crop, and the measured size vs the S18 reference.
 */
import path from "node:path";
import { fileURLToPath } from "node:url";
import { readFile, writeFile } from "node:fs/promises";
import sharp from "sharp";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const RUN = path.join(ROOT, "out", "loops-20");
const GATE = path.join(RUN, "size_gate.json");
const OUT = path.join(RUN, "anchors3_sheet.jpg");
const W = 720, H = 1280;

const IDS = [
  "MK-S-50 a (fixed)",
  "MK-S-50 b (fixed)",
  "MK-S-59 b (fixed)",
  "MK-S-63 b (fixed)",
  "MK-S-64 a (fixed)",
  "MK-S-60 (fixed)",
  "MK-S-61 (fixed)",
];

function bbox(mask) {
  let minx = W, miny = H, maxx = -1, maxy = -1;
  for (let i = 0; i < mask.length; i += 1) {
    if (!mask[i]) continue;
    const x = i % W, y = (i / W) | 0;
    if (x < minx) minx = x; if (x > maxx) maxx = x;
    if (y < miny) miny = y; if (y > maxy) maxy = y;
  }
  return maxx < 0 ? null : { minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1 };
}

function textSvg(x, y, lines, size = 22, color = "#f4f4f4") {
  const body = lines.map((line, i) => `<text x="${x}" y="${y + i * (size + 10)}" font-family="Arial, sans-serif" font-size="${size}" fill="${color}">${line.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</text>`).join("");
  return `<svg width="${1200}" height="420" xmlns="http://www.w3.org/2000/svg">${body}</svg>`;
}

const gate = JSON.parse(await readFile(GATE, "utf8"));
const rows = IDS.map((id) => gate.anchors.find((row) => row.id === id));
if (rows.some((row) => !row)) throw new Error("missing fixed anchor rows in size_gate.json");

const rowH = 430;
const headerH = 110;
const width = 1200;
const height = headerH + rows.length * rowH;
const composites = [];
const header = `<svg width="${width}" height="${headerH}" xmlns="http://www.w3.org/2000/svg"><rect width="${width}" height="${headerH}" fill="#101418"/><text x="24" y="44" font-family="Arial, sans-serif" font-size="30" fill="#ffffff">Loops-20 Stage 3 - size-fixed anchors</text><text x="24" y="80" font-family="Arial, sans-serif" font-size="18" fill="#b9c4cc">full frame | 2x crop | size gate vs accepted S18 preset (area +/-10%, head +/-7% where the head box is reliable)</text></svg>`;
composites.push({ input: Buffer.from(header), left: 0, top: 0 });

for (let i = 0; i < rows.length; i += 1) {
  const row = rows[i];
  const y0 = headerH + i * rowH;
  const image = await sharp(path.join(ROOT, row.image)).resize(225, 400, { fit: "cover" }).jpeg({ quality: 92 }).toBuffer();
  const maskFile = row.image.replace(/\.png$/, "_soft_mask.png");
  const maskRaw = await sharp(path.join(ROOT, maskFile)).toColourspace("b-w").raw().toBuffer({ resolveWithObject: true });
  const mask = new Uint8Array(W * H);
  for (let p = 0; p < mask.length; p += 1) mask[p] = maskRaw.data[p] > 0 ? 1 : 0;
  const box = bbox(mask) ?? { minx: 0, miny: 0, maxx: W - 1, maxy: H - 1, width: W, height: H };
  const cx = (box.minx + box.maxx) / 2, cy = (box.miny + box.maxy) / 2;
  const cropSize = Math.min(W, H, Math.round(Math.max(box.width, box.height) * 1.55));
  const left = Math.max(0, Math.min(W - cropSize, Math.round(cx - cropSize / 2)));
  const top = Math.max(0, Math.min(H - cropSize, Math.round(cy - cropSize / 2)));
  const crop = await sharp(path.join(ROOT, row.image)).extract({ left, top, width: cropSize, height: cropSize }).resize(300, 300, { fit: "fill" }).jpeg({ quality: 92 }).toBuffer();
  const area = row.bodyArea, areaRef = row.bodyAreaRef;
  const lines = [
    `${row.id}  [${row.family}]`,
    `area ${area.toLocaleString("en-US")} vs ${areaRef.toLocaleString("en-US")}  ${(row.areaDelta * 100).toFixed(1)}%`,
    row.headWidth == null ? "head n/a (segmentation failed)" : `head ${row.headWidth} px vs ${row.headRef} px  ${(row.headDelta * 100).toFixed(1)}%${row.headReliable ? "" : "  (n/a)"}`,
    `body (soft mask) ${row.bodyLength} px - pose-dependent, reported only`,
    `gate: ${row.pass ? "PASS" : "FAIL"}${row.failed.length ? `  [${row.failed.join(", ")}]` : ""}`,
  ];
  const text = `<svg width="600" height="390" xmlns="http://www.w3.org/2000/svg"><rect width="600" height="390" fill="#151a1f"/><text x="20" y="38" font-family="Arial, sans-serif" font-size="24" fill="#ffffff">${row.id}</text>${lines.map((line, idx) => `<text x="20" y="${78 + idx * 34}" font-family="Arial, sans-serif" font-size="19" fill="${idx === lines.length - 1 ? (row.pass ? "#7fe08a" : "#ff8a8a") : "#d8e0e6"}">${line.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</text>`).join("")}</svg>`;
  composites.push({ input: image, left: 24, top: y0 + 10 });
  composites.push({ input: crop, left: 272, top: y0 + 60 });
  composites.push({ input: Buffer.from(text), left: 590, top: y0 + 10 });
}

await sharp({ create: { width, height, channels: 3, background: { r: 8, g: 12, b: 16 } } })
  .composite(composites)
  .jpeg({ quality: 90 })
  .toFile(OUT);
console.log("wrote", path.relative(ROOT, OUT), width, height);
