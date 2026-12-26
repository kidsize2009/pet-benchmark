// Helper probe: ask a cheap VLM to describe the tank layout with normalized
// bounding boxes (cannot view images directly). Logged to ledger/costs.
import path from "node:path";
import {
  INPUTS, MODELS, OUT, BUILD, appendCost, ensureDir, loadLedger, log, money,
  recordSpend, repOutputUrl, repPoll, reserveBudget, saveLedger, toRepoPath, uploadToFal, writeJson,
} from "./common.mjs";

const ledger = await loadLedger();
const estimate = 0.01;
await reserveBudget(ledger, estimate, "qwen2-vl tank layout probe");
const imageUrl = await uploadToFal(path.join(INPUTS, "tank.jpeg"), "image/jpeg");
const prompt = `This is a vertical aquarium illustration (1530x2720). I need exact layout for splitting it into background water and a foreground layer containing plants/seaweed/coral, a ship (shipwreck), a castle, and a chest.
Give bounding boxes as fractions of image width/height (x0,y0,x1,y1; 0,0 is top-left; 1,1 is bottom-right), as precise as you can:
- ship / shipwreck
- castle
- chest / treasure chest
- large foreground plants, seaweed, coral clusters (each cluster separately, left/middle/right)
- any rock ledge or platform on the right side near 57% height (y around 0.57) where an animal could sit
- the sand floor line (y where open sand starts)
Also say in 2 sentences what the upper/background area looks like (water color, light rays, bubbles, rocks) and which objects clearly overlap each other. Be concise and numeric.`;

const input = { media: imageUrl, prompt, max_new_tokens: 512 };
log(`PAID VLM probe lucataco/qwen2-vl-7b-instruct estimate=$${money(estimate)} (spent=$${money(ledger.spent)})`);
const version = "bf57361c75677fc33d480d0c5f02926e621b2caa2000347cb74aeae9d2ca07ee";
let predId = "";
let pred = null;
try {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 30000);
  let res;
  try {
    res = await fetch("https://api.replicate.com/v1/predictions", {
      method: "POST",
      headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}`, "Content-Type": "application/json" },
      body: JSON.stringify({ version, input }),
      signal: ctrl.signal,
    });
  } finally { clearTimeout(timer); }
  const created = await res.json();
  if (!created.id) throw new Error(`create failed: ${JSON.stringify(created).slice(0, 300)}`);
  predId = created.id;
  for (let i = 0; i < 300; i++) {
    await new Promise((r) => setTimeout(r, 3000));
    try {
      pred = await repPoll(predId);
    } catch (e) { log(`poll transient: ${e.message}`); continue; }
    if (["succeeded", "failed", "canceled"].includes(String(pred.status).toLowerCase())) break;
  }
  log(`VLM status=${pred?.status} error=${pred?.error}`);
  const out = pred?.output;
  let text = typeof out === "string" ? out : JSON.stringify(out, null, 2);
  if (Array.isArray(out)) text = out.join("");
  await ensureDir(BUILD);
  await writeJson(path.join(BUILD, "tank_vlm.json"), { predictionId: predId, status: pred?.status, output: out, metrics: pred?.metrics });
  console.log("VLM_TEXT_BEGIN\n" + text + "\nVLM_TEXT_END");
  const actual = Number(pred?.metrics?.predict_time || 0) > 0 ? Number((Number(pred.metrics.predict_time) * 0.0009).toFixed(6)) : null;
  const entry = { timestamp: new Date().toISOString(), label: "VLM tank layout probe", model: "lucataco/qwen2-vl-7b-instruct@bf57361c7567", estimateUsd: estimate, jobId: predId, status: "ok", output: toRepoPath(path.join(BUILD, "tank_vlm.json")), note: "helper probe only; not a gate" };
  recordSpend(ledger, entry, actual ?? estimate);
  await saveLedger(ledger);
  await appendCost({ timestamp: entry.timestamp, label: entry.label, provider: "replicate", model: entry.model, estimate_usd: estimate, actual_usd: actual ?? "", job_id: predId, status: "ok", output: entry.output, note: "helper probe only; not a gate" });
  log(`VLM probe charged=$${money(entry.chargedUsd)} spent=$${money(ledger.spent)}`);
} catch (e) {
  log(`VLM probe failed: ${e.message}`);
  if (predId) {
    const entry = { timestamp: new Date().toISOString(), label: "VLM tank layout probe", model: "lucataco/qwen2-vl-7b-instruct@bf57361c7567", estimateUsd: estimate, jobId: predId, status: "failed", output: "", note: "helper probe only; not a gate", error: e.message };
    recordSpend(ledger, entry, null);
    await saveLedger(ledger);
    await appendCost({ timestamp: entry.timestamp, label: entry.label, provider: "replicate", model: entry.model, estimate_usd: estimate, actual_usd: "", job_id: predId, status: "failed", output: "", note: e.message.slice(0, 400) });
  }
  process.exitCode = 1;
}
