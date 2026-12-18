#!/usr/bin/env node
/**
 * size_sheet.mjs - mandatory same-scale size sheet for every new anchor.
 *
 * Each row shows the new anchor next to the preset reference for the same place,
 * cropped with ONE identical window and composited at 1:1 pixels (no rescaling).
 * The fixed furniture in the window (cushion, door, bowls, window sill) is the
 * ruler, so the dog size can be judged without trusting cross-pose numbers.
 *
 * The automatic dog-mask area / bbox numbers printed under each row are HINTS
 * only: body length and visible area depend on the pose. They must not be used
 * as a pass/fail gate for anchors.
 *
 * Usage:
 *   node scripts/qa/size_sheet.mjs --spec=out/loops-20/size_sheet_3b.json
 *   node scripts/qa/size_sheet.mjs            (defaults to the spec above)
 */
import path from "node:path";
import { fileURLToPath } from "node:url";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import sharp from "sharp";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const args = process.argv.slice(2);
const arg = (name) => {
  const eq = args.find((item) => item.startsWith(`--${name}=`));
  if (eq) return eq.slice(name.length + 3);
  const idx = args.indexOf(`--${name}`);
  return idx >= 0 && args[idx + 1] && !args[idx + 1].startsWith("--") ? args[idx + 1] : null;
};

const SPEC = arg("spec") ?? "out/loops-20/size_sheet_3b.spec.json";
const spec = JSON.parse(await readFile(path.join(ROOT, SPEC), "utf8"));
const OUT = path.join(ROOT, spec.output ?? "out/loops-20/size_sheet.jpg");
await mkdir(path.dirname(OUT), { recursive: true });

const W = 720;
const H = 1280;
const abs = (file) => (path.isAbsolute(file) ? file : path.join(ROOT, file));
const rel = (file) => path.relative(ROOT, file).split(path.sep).join("/");

async function binaryMask(file) {
  const { data, info } = await sharp(abs(file)).toColourspace("b-w").raw().toBuffer({ resolveWithObject: true });
  const mask = new Uint8Array(info.width * info.height);
  for (let i = 0; i < mask.length; i += 1) mask[i] = data[i] > 0 ? 1 : 0;
  return { mask, width: info.width, height: info.height };
}
async function diffMask(image, plate, threshold = 60) {
  const a = await sharp(abs(image)).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const b = await sharp(abs(plate)).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const mask = new Uint8Array(a.info.width * a.info.height);
  for (let p = 0; p < mask.length; p += 1) {
    const o = p * 3;
    const d = Math.abs(a.data[o] - b.data[o]) + Math.abs(a.data[o + 1] - b.data[o + 1]) + Math.abs(a.data[o + 2] - b.data[o + 2]);
    mask[p] = d > threshold ? 1 : 0;
  }
  return { mask, width: a.info.width, height: a.info.height };
}
function measure(mask, width, win) {
  let area = 0;
  let minx = W, miny = H, maxx = -1, maxy = -1;
  for (let y = win.top; y < win.top + win.height; y += 1) {
    for (let x = win.left; x < win.left + win.width; x += 1) {
      if (x < 0 || y < 0 || x >= width || y >= H) continue;
      if (!mask[y * width + x]) continue;
      area += 1;
      if (x < minx) minx = x;
      if (x > maxx) maxx = x;
      if (y < miny) miny = y;
      if (y > maxy) maxy = y;
    }
  }
  if (maxx < 0) return { area: 0, box: null };
  return { area, box: { minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1 } };
}

async function tile(file, win) {
  return sharp(abs(file)).extract({ left: win.left, top: win.top, width: win.width, height: win.height }).png().toBuffer();
}

function textBlock(lines, width, height) {
  const body = lines.map((line, i) => `<text x="20" y="${26 + i * 19}" font-family="Arial, sans-serif" font-size="15" fill="#d8e0e6">${line.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</text>`).join("");
  return Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg"><rect width="${width}" height="${height}" fill="#151a1f"/>${body}</svg>`);
}
function caption(text, width) {
  return Buffer.from(`<svg width="${width}" height="26" xmlns="http://www.w3.org/2000/svg"><text x="6" y="19" font-family="Arial, sans-serif" font-size="15" fill="#9fb3c2">${text.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</text></svg>`);
}

const report = { generated_at: new Date().toISOString(), spec: SPEC, output: spec.output ?? null, rows: [] };
const composites = [];
let y = 0;
const canvasW = Math.max(...spec.rows.map((row) => row.window.width * 2 + 60)) + 40;
const headerH = 96;
composites.push({
  input: Buffer.from(`<svg width="${canvasW}" height="${headerH}" xmlns="http://www.w3.org/2000/svg"><rect width="${canvasW}" height="${headerH}" fill="#0b1014"/><text x="24" y="40" font-family="Arial, sans-serif" font-size="27" fill="#ffffff">${spec.title.replace(/&/g, "&amp;")}</text><text x="24" y="70" font-family="Arial, sans-serif" font-size="16" fill="#9fb3c2">${(spec.note ?? "").replace(/&/g, "&amp;")}</text></svg>`),
  left: 0,
  top: 0,
});
y = headerH;

for (const row of spec.rows) {
  const win = row.window;
  const anchorTile = await tile(row.anchor, win);
  const referenceTile = await tile(row.reference, win);
  const anchorMask = await binaryMask(row.anchor_mask);
  const referenceMask = row.reference_plate ? await diffMask(row.reference, row.reference_plate) : await binaryMask(row.reference_mask);
  const anchorMeasure = measure(anchorMask.mask, anchorMask.width, win);
  const referenceMeasure = measure(referenceMask.mask, referenceMask.width, win);

  const areaDelta = referenceMeasure.area ? (anchorMeasure.area / referenceMeasure.area - 1) * 100 : null;
  const fmt = (m) => (m.box ? `${m.area.toLocaleString("en-US")} px (${m.box.width}x${m.box.height})` : "n/a");
  const lines = [
    `${row.id}  [${row.place}${row.phase ? `, ${row.phase}` : ""}]  ${row.change ?? ""}`,
    `anchor dog mask ${fmt(anchorMeasure)}   |   ${row.reference_label} ${fmt(referenceMeasure)}`,
    `identical crop ${win.width}x${win.height} at ${win.left},${win.top}, 1:1 pixels, no rescaling; cross-pose numbers are hints only (see JSON report)`,
  ];
  const labelH = 76;
  const gap = 14;
  const rowH = labelH + 26 + win.height + 24;
  composites.push({ input: textBlock(lines, canvasW, labelH), left: 0, top: y });
  composites.push({ input: caption(`anchor: ${rel(abs(row.anchor))}`, win.width), left: 20, top: y + labelH });
  composites.push({ input: anchorTile, left: 20, top: y + labelH + 26 });
  composites.push({ input: caption(`reference: ${rel(abs(row.reference))} (${row.reference_label})`, win.width), left: 20 + win.width + gap, top: y + labelH });
  composites.push({ input: referenceTile, left: 20 + win.width + gap, top: y + labelH + 26 });
  report.rows.push({
    id: row.id, place: row.place, phase: row.phase ?? null, change: row.change ?? null,
    anchor: rel(abs(row.anchor)), reference: rel(abs(row.reference)), reference_label: row.reference_label,
    window: win, anchor_dog: anchorMeasure, reference_dog: referenceMeasure,
    area_hint_pct: areaDelta == null ? null : Number(areaDelta.toFixed(2)),
  });
  y += rowH;
}

const footerLines = [
  "Same crop window per row, 1:1 pixels, NO rescaling. Cushion / door furniture is the ruler.",
  "The area hints above are automatic cross-pose numbers and are unreliable across poses; they are not a gate.",
];
composites.push({ input: textBlock(footerLines, canvasW, 60), left: 0, top: y });

await sharp({ create: { width: canvasW, height: y + 60, channels: 3, background: { r: 8, g: 12, b: 16 } } })
  .composite(composites)
  .jpeg({ quality: 92 })
  .toFile(OUT);
report.width = canvasW;
report.height = y + 60;
report.sheet = rel(OUT);
await writeFile(OUT.replace(/\.jpg$/i, ".json"), `${JSON.stringify(report, null, 2)}\n`, "utf8");
console.log(`wrote ${rel(OUT)} ${canvasW}x${y + 60}`);
for (const row of report.rows) {
  const a = row.anchor_dog;
  const r = row.reference_dog;
  console.log(`${row.id}: anchor ${a.area} px vs ref ${r.area} px (${row.area_hint_pct == null ? "n/a" : row.area_hint_pct + "%"})`);
}



