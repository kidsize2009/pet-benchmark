// Stage 5a: grounded segmentation masks for tank foreground objects
// (plants/seaweed/coral, ship, castle, chest) via Replicate schananas/grounded_sam.
// Output: out/aquarium-proto/split/gsam/*.png + meta/gsam.json
import path from "node:path";
import {
  INPUTS, OUT, BUILD, appendCost, loadLedger, log, money, recordSpend, repPoll,
  reserveBudget, saveLedger, toRepoPath, uploadToFal, writeJson, download, exists,
} from "./common.mjs";

const SPLIT = path.join(OUT, "split");
const GSAM = path.join(SPLIT, "gsam");
const META = path.join(OUT, "meta", "gsam.json");
if (await exists(META)) {
  log("SKIP exists out/aquarium-proto/meta/gsam.json");
  process.exit(0);
}

const VERSION = "ee871c19efb1941f55f66a3d7d960428c8a5afcb77449547fe8e5a3ab9ebc21c";
const PROMPTS = [
  {
    key: "all_foreground",
    mask_prompt: "ship, shipwreck, castle, treasure chest, plants, seaweed, coral, underwater plants",
    negative_mask_prompt: "water, sand, sky, bubbles, background",
  },
  {
    key: "ship",
    mask_prompt: "ship, shipwreck, boat",
    negative_mask_prompt: "water, castle, plants, chest, sand",
  },
  {
    key: "castle",
    mask_prompt: "castle, palace, tower",
    negative_mask_prompt: "water, ship, plants, chest, sand",
  },
  {
    key: "chest",
    mask_prompt: "treasure chest, chest, box",
    negative_mask_prompt: "water, ship, castle, plants, sand",
  },
  {
    key: "plants",
    mask_prompt: "seaweed, underwater plants, coral, algae",
    negative_mask_prompt: "water, ship, castle, chest, sand",
  },
];

const imageUrl = await uploadToFal(path.join(INPUTS, "tank.jpeg"), "image/jpeg");
log(`UPLOAD tank.jpeg -> ${imageUrl}`);
const ledger = await loadLedger();
const meta = { model: "schananas/grounded_sam", version: VERSION, imageUrl, runs: {} };
await writeJson(META, meta);

for (const p of PROMPTS) {
  const estimate = 0.05;
  await reserveBudget(ledger, estimate, `grounded_sam ${p.key}`);
  log(`PAID grounded_sam ${p.key}: estimate=$${money(estimate)} (spent=$${money(ledger.spent)} / cap $5)`);
  let predId = "";
  let pred = null;
  try {
    const r = await fetch("https://api.replicate.com/v1/predictions", {
      method: "POST",
      headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}`, "Content-Type": "application/json" },
      body: JSON.stringify({ version: VERSION, input: { image: imageUrl, mask_prompt: p.mask_prompt, negative_mask_prompt: p.negative_mask_prompt, adjustment_factor: 0 } }),
    });
    const created = await r.json();
    if (!created.id) throw new Error(`create ${r.status}: ${JSON.stringify(created).slice(0, 300)}`);
    predId = created.id;
    for (let i = 0; i < 200; i++) {
      await new Promise((res) => setTimeout(res, 3000));
      try { pred = await repPoll(predId); } catch (e) { log(`poll transient: ${e.message}`); continue; }
      const st = String(pred.status).toLowerCase();
      if (st === "succeeded" || st === "failed" || st === "canceled") break;
    }
    const st = String(pred?.status).toLowerCase();
    if (st !== "succeeded") throw new Error(`prediction ${st}: ${String(pred?.error || "")}`);
    const out = pred.output;
    const urls = Array.isArray(out) ? out : (typeof out === "string" ? [out] : []);
    meta.runs[p.key] = { predictionId: predId, prompt: p, urls, files: [] };
    await writeJson(META, meta);
    let idx = 0;
    for (const url of urls) {
      const file = path.join(GSAM, `${p.key}_${idx++}.png`);
      await download(url, file);
      meta.runs[p.key].files.push(toRepoPath(file));
    }
    const actual = Number(pred?.metrics?.predict_time) > 0 ? null : null;
    const entry = { timestamp: new Date().toISOString(), label: `grounded_sam ${p.key}`, model: "schananas/grounded_sam", estimateUsd: estimate, jobId: predId, status: "ok", output: (meta.runs[p.key].files[0] || ""), note: `prompt=${p.mask_prompt}` };
    recordSpend(ledger, entry, actual ?? estimate);
    await saveLedger(ledger);
    await appendCost({ timestamp: entry.timestamp, label: entry.label, provider: "replicate", model: entry.model, estimate_usd: estimate, actual_usd: actual ?? "", job_id: predId, status: "ok", output: entry.output, note: entry.note });
    log(`DONE grounded_sam ${p.key}: id=${predId} files=${meta.runs[p.key].files.length} spent=$${money(ledger.spent)}`);
  } catch (e) {
    log(`FAILED grounded_sam ${p.key}: id=${predId} ${e.message}`);
    meta.runs[p.key] = { predictionId: predId, prompt: p, error: e.message, files: [] };
    await writeJson(META, meta);
    if (predId) {
      const entry = { timestamp: new Date().toISOString(), label: `grounded_sam ${p.key}`, model: "schananas/grounded_sam", estimateUsd: estimate, jobId: predId, status: "failed", output: "", note: e.message.slice(0, 300) };
      recordSpend(ledger, entry, null);
      await saveLedger(ledger);
      await appendCost({ timestamp: entry.timestamp, label: entry.label, provider: "replicate", model: entry.model, estimate_usd: estimate, actual_usd: "", job_id: predId, status: "failed", output: "", note: e.message.slice(0, 400) });
    }
  }
}
await writeJson(META, meta);
log("GSAM DONE");
