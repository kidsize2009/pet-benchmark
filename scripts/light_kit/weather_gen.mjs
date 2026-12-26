#!/usr/bin/env node
// Part 3: generate day + night weather views behind the glass with
// fal-ai/nano-banana/edit. Logs every call to costs.csv BEFORE sending it,
// enforces the $2.00 hard cap, retries a rejected call once.
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import { createRequire } from "node:module";
import { appendFile, copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..", "..");
loadEnv({ path: path.join(ROOT, ".env") });

const MODEL = "fal-ai/nano-banana/edit";
const PRICE_KEPT = Number(process.env.NANO_BANANA_PRICE_USD || "0.0398");
const CAP_USD = 2.0;
const BUILD = path.join(ROOT, "build", "light_kit");
const KIT = path.join(ROOT, "out", "light_kit", "mikki_v1");
const REF = path.join(BUILD, "weather_ref");
const RAW = path.join(BUILD, "weather_raw");
const COSTS = path.join(KIT, "costs.csv");
const LOG = path.join(BUILD, "weather_calls.json");

const SHARED_NEG =
  "Keep the exact same landscape, same hills, same horizon height, same trees/road/buildings, same camera framing and the same cartoon 3D style as the source image. " +
  "Change ONLY the weather and sky atmosphere. Do NOT add any window frame, mullions, window bars, wall, interior, curtains, people, animals, pets, dogs, birds, or text. " +
  "Do NOT paint rain streaks, falling snowflakes, snow particles or lightning bolts into the image (motion is drawn by the app). ";

const PROMPTS = {
  overcast: {
    day: SHARED_NEG + "Overcast day: thick soft grey clouds covering the sky, diffuse flat daylight, no direct sun, no blue sky, no rain streaks.",
    night: SHARED_NEG + "Overcast night: thick grey clouds covering the night sky, dim blue-grey ambient light, no stars, no moon glare, no rain streaks.",
  },
  rain: {
    day: SHARED_NEG + "Rainy day: dark heavy grey rain clouds, wet surfaces and damp atmosphere, muted desaturated colours, no painted rain streaks.",
    night: SHARED_NEG + "Rainy night: dark wet storm clouds, damp glistening ground, deep blue-grey night atmosphere, no painted rain streaks.",
  },
  thunder: {
    day: SHARED_NEG + "Thunderstorm day: dark dramatic storm clouds, brooding grey-blue sky, dim stormy atmosphere; no lightning bolt, no flash, no rain streaks.",
    night: SHARED_NEG + "Thunderstorm night: very dark storm clouds, brooding deep blue-black sky, stormy night atmosphere; no lightning bolt, no flash, no rain streaks.",
  },
  snow: {
    day: SHARED_NEG + "Snowy day: bright cold pale-grey overcast sky, soft snow cover on the ground and hills, cool wintry light, no falling snowflakes painted.",
    night: SHARED_NEG + "Snowy night: cold blue-grey night sky, soft snow cover on the ground and hills, quiet wintry night light, no falling snowflakes painted.",
  },
  fog: {
    day: SHARED_NEG + "Foggy day: thick soft mist and haze, pale grey-white fog reducing visibility, soft diffuse light, muted colours, horizon still at the same height.",
    night: SHARED_NEG + "Foggy night: thick soft dark blue-grey mist and haze, dim night fog reducing visibility, muted cool colours, horizon still at the same height.",
  },
};

function csvEscape(v) {
  const s = String(v ?? "");
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
const HEADER = "timestamp,view,take,model,price_check_usd,planned_usd,actual_usd,status,request_id,output,error";

async function readCosts(costsPath = COSTS) {
  if (!existsSync(costsPath)) return [];
  const text = await readFile(costsPath, "utf8");
  const lines = text.split(/\r?\n/).filter(Boolean);
  if (!lines.length) return [];
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = [];
    let cur = "", q = false;
    for (let j = 0; j < lines[i].length; j++) {
      const ch = lines[i][j];
      if (q) {
        if (ch === '"' && lines[i][j + 1] === '"') { cur += '"'; j++; }
        else if (ch === '"') q = false;
        else cur += ch;
      } else if (ch === '"') q = true;
      else if (ch === ",") { cols.push(cur); cur = ""; }
      else cur += ch;
    }
    cols.push(cur);
    rows.push(cols);
  }
  return rows;
}
async function writeCosts(rows) {
  const lines = [HEADER];
  for (const r of rows) lines.push(r.map(csvEscape).join(","));
  await writeFile(COSTS, lines.join("\n") + "\n", "utf8");
}
function committedUsd(rows) {
  return rows.reduce((s, r) => s + (Number(r[6]) || Number(r[5]) || 0), 0);
}

function argValue(name) {
  const i = process.argv.indexOf(name);
  return i >= 0 ? process.argv[i + 1] : undefined;
}

async function main() {
  // Offline cap self-test: no key, no network, uses the same committedUsd + cap rule.
  if (process.argv.includes("--cap-check")) {
    const costsPath = argValue("--costs") || COSTS;
    const price = Number(argValue("--price") || PRICE_KEPT);
    const cap = Number(argValue("--cap") || CAP_USD);
    const rows = await readCosts(costsPath);
    const committed = committedUsd(rows);
    const allow = committed + price <= cap + 1e-9;
    console.log(JSON.stringify({ committed, price, cap, allow }));
    process.exit(allow ? 0 : 2);
  }
  if (!process.env.FAL_KEY) throw new Error("FAL_KEY missing (loaded via .env, never printed)");
  fal.config({ credentials: process.env.FAL_KEY });
  await mkdir(RAW, { recursive: true });
  await mkdir(path.dirname(COSTS), { recursive: true });
  if (!existsSync(COSTS)) await writeFile(COSTS, HEADER + "\n", "utf8");
  const priceNote = PRICE_KEPT;
  console.log(`[weather] ${MODEL} price checked $${priceNote}/image; cap $${CAP_USD}`);

  const sourceUrls = {};
  for (const phase of ["day", "night"]) {
    const buf = await readFile(path.join(REF, `${phase}_view_9x16.png`));
    sourceUrls[phase] = await fal.storage.upload(new Blob([buf], { type: "image/png" }));
    console.log(`[weather] uploaded ${phase} view ref`);
  }

  let rows = await readCosts();
  let calls = 0;
  const results = {};
  for (const weather of Object.keys(PROMPTS)) {
    for (const phase of ["day", "night"]) {
      const view = `${weather}_${phase}`;
      const rawOut = path.join(RAW, `${view}.png`);
      results[view] = { weather, phase, status: "pending" };
      for (let take = 1; take <= 2; take++) {
        // skip if a previous run already produced this candidate
        const done = rows.find((r) => r[1] === view && r[2] === String(take) && r[7] === "ok");
        if (done && existsSync(rawOut) && rawOut.endsWith(".png") && results[view].status === "pending") {
          // check that the ok row points at this take output
          if (done[9] === path.relative(ROOT, rawOut).replace(/\\/g, "/")) {
            results[view] = { weather, phase, status: "ok", take, request_id: done[8], reused: true, file: rawOut };
            break;
          }
        }
        const committed = committedUsd(rows);
        if (committed + priceNote > CAP_USD + 1e-9) {
          console.error(`[weather] STOP cap: committed $${committed.toFixed(4)} + $${priceNote} > $${CAP_USD}`);
          results[view] = { weather, phase, status: "cap_stop" };
          break;
        }
        const ts = new Date().toISOString();
        const outRel = path.relative(ROOT, rawOut).replace(/\\/g, "/");
        // LOG BEFORE SENDING
        const row = [ts, view, String(take), MODEL, String(priceNote), String(priceNote), "", "planned", "", outRel, ""];
        rows.push(row);
        await writeCosts(rows);
        try {
          calls++;
          const res = await fal.subscribe(MODEL, {
            input: {
              prompt: PROMPTS[weather][phase],
              image_urls: [sourceUrls[phase]],
              aspect_ratio: "9:16",
              output_format: "png",
              num_images: 1,
              safety_tolerance: "4",
            },
            logs: false,
          });
          const url = res?.data?.images?.[0]?.url;
          if (!url) throw new Error("no image in response");
          const resp = await fetch(url);
          if (!resp.ok) throw new Error(`download ${resp.status}`);
          const buf = Buffer.from(await resp.arrayBuffer());
          const takePath = take === 1 ? rawOut : path.join(RAW, `${view}_take${take}.png`);
          await writeFile(takePath, buf);
          if (take === 2) await copyFile(takePath, rawOut);
          row[6] = String(priceNote);
          row[7] = "ok";
          row[8] = res.requestId ?? "";
          row[9] = path.relative(ROOT, takePath).replace(/\\/g, "/");
          row[10] = "";
          await writeCosts(rows);
          results[view] = { weather, phase, status: "ok", take, request_id: row[8], file: takePath };
          console.log(`[weather] ok ${view} take${take} req=${row[8]} total=$${committedUsd(rows).toFixed(4)}`);
          break;
        } catch (err) {
          const msg = String(err?.message || err).slice(0, 300);
          row[6] = "0";
          row[7] = take === 1 ? "rejected_retry" : "failed";
          row[8] = err?.requestId ?? "";
          row[10] = msg;
          await writeCosts(rows);
          console.log(`[weather] ${take === 1 ? "rejected, retry once" : "failed"} ${view} take${take}: ${msg}`);
          if (take === 2) results[view] = { weather, phase, status: "failed", error: msg };
        }
      }
      // keep raw per-take files: if only take1 succeeded rawOut is take1
    }
  }
  await writeFile(LOG, JSON.stringify({ model: MODEL, price_usd: priceNote, cap_usd: CAP_USD, calls, results }, null, 1));
  console.log(`[weather] done, calls=${calls}, committed=$${committedUsd(rows).toFixed(4)}`);
}

main().catch((e) => { console.error("[weather] fatal", e?.message || e); process.exit(1); });
