#!/usr/bin/env node
/**
 * matte_fal.mjs - animal-aware soft alpha matte via fal BiRefNet v2 (model "Matting").
 * Promoted from build/matte_fal.mjs (stage 0, 24 Dec 2026).
 *
 * Paid matting is ALWAYS behind --cap: without --cap the script stops before any
 * network call. --dry-run prints the estimate and writes nothing to paid logs.
 * Key comes from FAL_KEY (environment or .env), never printed or logged.
 *
 * Usage:
 *   node scripts/anchors/matte_fal.mjs --animal mikki --dry-run
 *   node scripts/anchors/matte_fal.mjs --animal mikki --jobs build/matte_jobs.json \
 *        --out-dir out/<run>/mattes --cap 0.05 --tag matte-run --costs out/<run>/costs.csv
 * Jobs: {"items":[{"tag":"MK-S-61","src":"out/.../generated.png"}, ...]}
 *       or {"items":[{"tag":"...","src":"..."}]} or a bare array.
 */
import { appendFile, access, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import sharp from "sharp";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const args = process.argv.slice(2);
const arg = (name) => {
  const eq = args.find((item) => item.startsWith(`--${name}=`));
  if (eq) return eq.slice(name.length + 3);
  const idx = args.indexOf(`--${name}`);
  return idx >= 0 && args[idx + 1] && !args[idx + 1].startsWith("--") ? args[idx + 1] : null;
};
const has = (name) => args.includes(`--${name}`);
if (has("help") || has("h")) {
  console.log("Usage: node scripts/anchors/matte_fal.mjs --animal <id> --jobs <json> --out-dir <dir> --cap <usd> [--tag <run>] [--costs <csv>] [--dry-run]");
  process.exit(0);
}

const ANIMAL = arg("animal") ?? process.env.PAWSCREEN_ANIMAL ?? "mikki";
const JOBS_FILE = arg("jobs");
const OUT_DIR = path.resolve(ROOT, arg("out-dir") ?? "out/anchor-mattes");
const COSTS = path.resolve(ROOT, arg("costs") ?? "out/anchor-mattes-costs.csv");
const CAP = arg("cap") == null ? null : Number(arg("cap"));
const DRY = has("dry-run");
const RUN_TAG = arg("tag") ?? "anchor-matte";
const MODEL = "fal-ai/birefnet/v2";
const EST_PER_IMAGE = 0.002;

const passport = JSON.parse(await readFile(path.join(ROOT, "animals", ANIMAL, "animal.json"), "utf8"));
let items = [];
if (JOBS_FILE) {
  const raw = JSON.parse(await readFile(path.resolve(ROOT, JOBS_FILE), "utf8"));
  items = Array.isArray(raw) ? raw : (raw.items ?? Object.entries(raw).map(([tag, src]) => ({ tag, src })));
} else if (arg("tag") && arg("src")) {
  items = [{ tag: arg("tag"), src: arg("src") }];
}
if (!items.length) {
  console.error("No matte jobs. Pass --jobs <json> or --tag <tag> --src <png>. Nothing called.");
  process.exit(2);
}

const estimate = Number((items.length * EST_PER_IMAGE).toFixed(4));
if (DRY) {
  console.log(JSON.stringify({ dry_run: true, animal: ANIMAL, items: items.map((i) => i.tag), estimate_usd: estimate, cap: CAP, paid_call: false }, null, 2));
  process.exit(0);
}
if (CAP == null || !Number.isFinite(CAP) || CAP <= 0) {
  console.error("Paid matting requires --cap <usd>. Stopping before any network call.");
  process.exit(2);
}
if (estimate > CAP) {
  console.error(`Refusing: estimated $${estimate.toFixed(4)} exceeds cap $${CAP.toFixed(4)}.`);
  process.exit(2);
}
if (!process.env.FAL_KEY) {
  console.error("FAL_KEY is not set; stopping before any request.");
  process.exit(2);
}
fal.config({ credentials: process.env.FAL_KEY });

async function exists(p) { try { await access(p); return true; } catch { return false; } }
async function appendCost(row) {
  const keys = ["timestamp", "label", "provider", "model", "estimate_usd", "actual_usd", "job_id", "status", "output", "note"];
  if (!(await exists(COSTS))) await writeFile(COSTS, `${keys.join(",")}\n`, "utf8");
  const csv = (v) => { const s = String(v ?? ""); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  await appendFile(COSTS, `${keys.map((k) => csv(row[k])).join(",")}\n`, "utf8");
}
async function upload(file) {
  const buf = await readFile(path.resolve(ROOT, file));
  return fal.storage.upload(new Blob([buf], { type: "image/png" }));
}
async function download(url, dest) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download ${res.status}`);
  await writeFile(dest, Buffer.from(await res.arrayBuffer()));
}

await mkdir(OUT_DIR, { recursive: true });
let spent = 0;
for (const item of items) {
  const outFile = path.join(OUT_DIR, `${item.tag}_alpha_raw.png`);
  if (await exists(outFile)) { console.log(`[${item.tag}] matte exists; skip`); continue; }
  if (CAP != null && spent + EST_PER_IMAGE > CAP + 1e-9) {
    console.error(`Stopping before ${item.tag}: cap would be exceeded.`);
    break;
  }
  const url = await upload(item.src);
  const res = await fal.subscribe(MODEL, {
    input: {
      image_url: url,
      model: "Matting",
      operating_resolution: "1024x1024",
      mask_only: true,
      output_format: "png",
      output_mask: true,
      refine_foreground: false,
    },
    logs: false,
  });
  const maskUrl = res?.data?.mask_image?.url ?? res?.data?.image?.url;
  if (!maskUrl) throw new Error(`[${item.tag}] no mask url in fal response`);
  await download(maskUrl, outFile);
  const rel = path.relative(ROOT, outFile).replaceAll("\\", "/");
  const info = await sharp(outFile).metadata();
  spent += EST_PER_IMAGE;
  await appendCost({
    timestamp: new Date().toISOString(), label: `BiRefNet ${item.tag}`, provider: "fal", model: MODEL,
    estimate_usd: EST_PER_IMAGE, actual_usd: "", job_id: res.requestId ?? "", status: "ok", output: rel,
    note: `run=${RUN_TAG}; animal=${ANIMAL}; model=Matting; 1024x1024; mask_only; source=${item.src}`,
  });
  console.log(JSON.stringify({ tag: item.tag, request_id: res.requestId, output: rel, width: info.width, height: info.height, animal: ANIMAL }));
}
