#!/usr/bin/env node
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import { createHash } from "node:crypto";
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..", "..");
loadEnv({ path: path.join(ROOT, ".env") });

const MODEL = "fal-ai/nano-banana/edit";
const PRICE_CHECKED = 0.0398;
const PRICE_USD = Number(process.env.NANO_BANANA_PRICE_USD || String(PRICE_CHECKED));
const CAP_USD = 0.60;
const SRC = path.join(ROOT, "out", "exp", "e4b_raw_v2", "mikki_room_v2_2_4", "bg_day.png");
const OUT = path.join(ROOT, "out", "light_kit", "weather_rooms");
const RAW = path.join(OUT, "raw");
const COSTS = path.join(OUT, "costs.csv");
const PROMPTS_JSON = path.join(OUT, "prompts.json");
const CALLS_JSON = path.join(OUT, "calls.json");
const BUILD = path.join(ROOT, "build", "light_kit", "weather_rooms");

const WEATHERS = {
  overcast: {
    weather: "a soft grey overcast sky covers everything, no blue sky, no sun",
    light: "soft flat daylight, no sun patches on the floor and rug",
  },
  rain: {
    weather: "a rainy day, grey clouds, visible steady rain falling, a few raindrops on the glass, wet green hills",
    light: "dimmer cool daylight, no sun patches on the floor and rug",
  },
  thunder: {
    weather: "a dark thunderstorm sky with heavy blue-grey clouds, visible heavy rain, no lightning bolt",
    light: "dark cool daylight, no sun patches on the floor and rug, the room stays readable",
  },
  snow: {
    weather: "a calm snowy winter day, pale sky, soft snowflakes falling, the same hills covered with snow",
    light: "soft bright cool daylight, no sun patches on the floor and rug",
  },
  fog: {
    weather: "thick soft morning fog, the hills are only faintly visible",
    light: "soft pale diffuse daylight, no sun patches on the floor and rug",
  },
};

function promptA(w) {
  return `Change only the weather outside the arched window: ${w}. The hills, the horizon line and the camera stay exactly the same. Keep the room, its light, the window frame and every object with its position, size and shape exactly the same. Do not add or remove anything. No people, animals, houses, trees, roads or text outside.`;
}
function promptB(w, l) {
  return `Change the weather outside the arched window: ${w}. The light in the room matches this weather: ${l}. The hills, the horizon line and the camera stay exactly the same. Keep the window frame and every object with its position, size and shape exactly the same. Do not add or remove anything. No lamps are on. No people, animals, houses, trees, roads or text outside.`;
}

const PROMPTS = {};
for (const [name, def] of Object.entries(WEATHERS)) {
  PROMPTS[`${name}_A`] = promptA(def.weather);
  PROMPTS[`${name}_B`] = promptB(def.weather, def.light);
}

function csvEscape(v) {
  const s = String(v ?? "");
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
const HEADER = "timestamp,view,take,model,price_check_usd,planned_usd,actual_usd,status,request_id,output,error";

function parseCsvLine(line) {
  const cols = [];
  let cur = "", q = false;
  for (let j = 0; j < line.length; j++) {
    const ch = line[j];
    if (q) {
      if (ch === '"' && line[j + 1] === '"') { cur += '"'; j++; }
      else if (ch === '"') q = false;
      else cur += ch;
    } else if (ch === '"') q = true;
    else if (ch === ",") { cols.push(cur); cur = ""; }
    else cur += ch;
  }
  cols.push(cur);
  return cols;
}
async function readCosts() {
  if (!existsSync(COSTS)) return [];
  const lines = (await readFile(COSTS, "utf8")).split(/\r?\n/).filter(Boolean);
  return lines.slice(1).map(parseCsvLine);
}
async function writeCosts(rows) {
  const lines = [HEADER];
  for (const r of rows) lines.push(r.map(csvEscape).join(","));
  await writeFile(COSTS, lines.join("\n") + "\n", "utf8");
}
function committedUsd(rows) {
  return rows.reduce((s, r) => s + (Number(r[6]) || Number(r[5]) || 0), 0);
}

async function main() {
  if (!process.env.FAL_KEY) throw new Error("FAL_KEY missing (loaded via .env, never printed)");
  fal.config({ credentials: process.env.FAL_KEY });
  await mkdir(RAW, { recursive: true });
  await mkdir(BUILD, { recursive: true });

  const srcBuf = await readFile(SRC);
  const srcSha = createHash("sha256").update(srcBuf).digest("hex");
  const sourceUrl = await fal.storage.upload(new Blob([srcBuf], { type: "image/png" }));
  if (!existsSync(COSTS)) await writeFile(COSTS, HEADER + "\n", "utf8");
  await writeFile(PROMPTS_JSON, JSON.stringify({
    model: MODEL,
    source: path.relative(ROOT, SRC).replace(/\\/g, "/"),
    source_sha256: srcSha,
    aspect_ratio: "9:16",
    output_format: "png",
    price_checked_usd: PRICE_CHECKED,
    price_source: "https://fal.ai/models/fal-ai/nano-banana/edit (each image costs $0.0398)",
    prompts: PROMPTS,
  }, null, 2) + "\n", "utf8");
  console.log(`[weather_rooms] ${MODEL} price checked $${PRICE_CHECKED}/image; cap $${CAP_USD}; source sha256=${srcSha.slice(0, 12)}`);

  const rows = await readCosts();
  const results = {};
  let calls = 0;
  for (const view of Object.keys(PROMPTS)) {
    const rawOut = path.join(RAW, `${view}.png`);
    const outRel = path.relative(ROOT, rawOut).replace(/\\/g, "/");
    results[view] = { status: "pending" };
    const done = rows.find((r) => r[1] === view && r[7] === "ok" && r[9] === outRel);
    if (done && existsSync(rawOut)) {
      results[view] = { status: "ok", take: Number(done[2]), request_id: done[8], file: outRel, reused: true };
      console.log(`[weather_rooms] reuse ${view} (${outRel})`);
      continue;
    }
    for (let take = 1; take <= 2; take++) {
      const committed = committedUsd(rows);
      if (committed + PRICE_USD > CAP_USD + 1e-9) {
        console.error(`[weather_rooms] STOP cap: committed $${committed.toFixed(4)} + $${PRICE_USD} > $${CAP_USD}`);
        results[view] = { status: "cap_stop" };
        break;
      }
      const takePath = take === 1 ? rawOut : path.join(RAW, `${view}_take${take}.png`);
      const row = [new Date().toISOString(), view, String(take), MODEL, String(PRICE_CHECKED), String(PRICE_USD), "", "planned", "", path.relative(ROOT, takePath).replace(/\\/g, "/"), ""];
      rows.push(row);
      await writeCosts(rows);
      try {
        calls++;
        const res = await fal.subscribe(MODEL, {
          input: {
            prompt: PROMPTS[view],
            image_urls: [sourceUrl],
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
        await writeFile(takePath, buf);
        if (take === 2) await copyFile(takePath, rawOut);
        row[6] = String(PRICE_USD);
        row[7] = "ok";
        row[8] = res.requestId ?? "";
        row[10] = "";
        await writeCosts(rows);
        results[view] = { status: "ok", take, request_id: row[8], file: path.relative(ROOT, takePath).replace(/\\/g, "/") };
        console.log(`[weather_rooms] ok ${view} take${take} req=${row[8]} total=$${committedUsd(rows).toFixed(4)}`);
        break;
      } catch (err) {
        const msg = String(err?.message || err).slice(0, 300);
        row[6] = "0";
        row[7] = take === 1 ? "rejected_retry" : "failed";
        row[8] = err?.requestId ?? "";
        row[10] = msg;
        await writeCosts(rows);
        console.log(`[weather_rooms] ${take === 1 ? "rejected, retry once" : "failed"} ${view} take${take}: ${msg}`);
        if (take === 2) results[view] = { status: "failed", error: msg };
      }
    }
  }
  await writeFile(CALLS_JSON, JSON.stringify({
    model: MODEL,
    source_sha256: srcSha,
    price_checked_usd: PRICE_CHECKED,
    price_usd: PRICE_USD,
    cap_usd: CAP_USD,
    calls,
    committed_usd: Number(committedUsd(rows).toFixed(4)),
    results,
  }, null, 2) + "\n", "utf8");
  console.log(`[weather_rooms] done, calls=${calls}, committed=$${committedUsd(rows).toFixed(4)}`);
}

main().catch((e) => { console.error("[weather_rooms] fatal", e?.message || e); process.exit(1); });
