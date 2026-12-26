#!/usr/bin/env node
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..", "..");
loadEnv({ path: path.join(ROOT, ".env") });

const MODEL = "fal-ai/nano-banana/edit";
const PRICE_CHECKED = 0.0398;
const PRICE_USD = Number(process.env.NANO_BANANA_PRICE_USD || String(PRICE_CHECKED));
const CAP_USD = Number(process.env.ROOM_NOSUN_CAP_USD || "0.08");
const SRC = path.join(ROOT, "out", "exp", "e4b_raw_v2", "mikki_room_v2_2_4", "bg_day.png");
const OUT = path.join(ROOT, "out", "light_kit", "room_nosun");
const RAW = path.join(OUT, "raw");
const COSTS = path.join(OUT, "costs.csv");
const PROMPTS_JSON = path.join(OUT, "prompts.json");
const CALLS_JSON = path.join(OUT, "calls.json");

const TAKES = [
  {
    id: "nosun_1",
    file: "nosun_1.png",
    prompt: "Remove the direct sunlight from this room. The bright diagonal patch of sunlight on the round rug is gone: the whole rug is evenly lit in the same soft shade as its front edge, and its ring pattern continues unbroken. The sunlit spots on the wooden floor, on the striped cushion and on the armchair are gone too. Only soft even daylight remains, there are no sunbeams and no hard shadow edges. Keep the camera, the window and the view outside, the walls, the ceiling and every object with its position, size, shape and colour exactly the same. Do not add or remove any object.",
  },
  {
    id: "nosun_2",
    file: "nosun_2.png",
    prompt: "The same room at the same camera on a cloudy day: the sun is hidden, so no sunbeam enters the room. Repaint the round rug, the wooden floor, the striped cushion, the armchair and the plaid as they look in soft even shade, without any bright sunlit area and without any hard light edge. The rug keeps its brown, cream and tan rings, complete and unbroken. The window and the view outside, the walls, the ceiling and every object keep exactly the same position, size, shape and colour. Do not add or remove any object.",
  },
];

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
  if (!Number.isFinite(PRICE_USD) || PRICE_USD <= 0 || PRICE_USD > PRICE_CHECKED + 1e-9) {
    throw new Error(`price check failed: $${PRICE_USD} is higher than checked $${PRICE_CHECKED}`);
  }
  if (!process.env.FAL_KEY) throw new Error("FAL_KEY missing (loaded via .env, never printed)");
  fal.config({ credentials: process.env.FAL_KEY });
  await mkdir(RAW, { recursive: true });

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
    num_images: 1,
    price_checked_usd: PRICE_CHECKED,
    price_source: "https://fal.ai/models/fal-ai/nano-banana/edit (each image costs $0.0398)",
    cap_usd: CAP_USD,
    prompts: Object.fromEntries(TAKES.map((t) => [t.id, t.prompt])),
  }, null, 2) + "\n", "utf8");
  console.log(`[room_nosun] ${MODEL} price checked $${PRICE_CHECKED}/image; cap $${CAP_USD}; source sha256=${srcSha.slice(0, 12)}`);

  const rows = await readCosts();
  const results = {};
  let calls = 0;
  for (const take of TAKES) {
    const takePath = path.join(RAW, take.file);
    const outRel = path.relative(ROOT, takePath).replace(/\\/g, "/");
    const done = rows.find((r) => r[1] === take.id && r[7] === "ok" && r[9] === outRel);
    if (done && existsSync(takePath)) {
      results[take.id] = { status: "ok", request_id: done[8], file: outRel, reused: true };
      console.log(`[room_nosun] reuse ${take.id} (${outRel})`);
      continue;
    }
    const committed = committedUsd(rows);
    if (committed + PRICE_USD > CAP_USD + 1e-9) {
      console.error(`[room_nosun] STOP cap: committed $${committed.toFixed(4)} + $${PRICE_USD} > $${CAP_USD}`);
      results[take.id] = { status: "cap_stop" };
      break;
    }
    const row = [new Date().toISOString(), take.id, "1", MODEL, String(PRICE_CHECKED), String(PRICE_USD), "", "planned", "", outRel, ""];
    rows.push(row);
    await writeCosts(rows);
    try {
      calls++;
      const res = await fal.subscribe(MODEL, {
        input: {
          prompt: take.prompt,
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
      row[6] = String(PRICE_USD);
      row[7] = "ok";
      row[8] = res.requestId ?? "";
      row[10] = "";
      await writeCosts(rows);
      results[take.id] = { status: "ok", request_id: row[8], file: outRel, bytes: buf.length };
      console.log(`[room_nosun] ok ${take.id} req=${row[8]} bytes=${buf.length} total=$${committedUsd(rows).toFixed(4)}`);
    } catch (err) {
      const msg = String(err?.message || err).slice(0, 300);
      row[6] = "0";
      row[7] = "failed";
      row[8] = err?.requestId ?? "";
      row[10] = msg;
      await writeCosts(rows);
      results[take.id] = { status: "failed", error: msg };
      console.log(`[room_nosun] failed ${take.id}: ${msg}; stopping (no retry)`);
      break;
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
  console.log(`[room_nosun] done, calls=${calls}, committed=$${committedUsd(rows).toFixed(4)}`);
}

main().catch((e) => { console.error("[room_nosun] fatal", e?.message || e); process.exit(1); });
