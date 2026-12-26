// One-off recovery for predictions that were created but whose poll/download hit
// a network reset (fish, turtle). Polls the SAME prediction IDs (no resubmit),
// downloads the outputs, and reconciles ledger + meta/clips.json.
import path from "node:path";
import {
  OUT, exists, ensureDir, loadLedger, saveLedger, readJson, writeJson, toRepoPath,
  download, repPoll, repOutputUrl, repCost, log, money,
} from "./common.mjs";

const CLIPS_DIR = path.join(OUT, "clips");
const META_FILE = path.join(OUT, "meta", "clips.json");
await ensureDir(CLIPS_DIR);
const ledger = await loadLedger();
const meta = await exists(META_FILE) ? await readJson(META_FILE) : { model: "bytedance/seedance-2.0", clips: {} };

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function wait(id) {
  for (;;) {
    try {
      const p = await repPoll(id);
      const st = String(p.status ?? "").toLowerCase();
      if (st === "succeeded" || st === "failed" || st === "canceled") return p;
    } catch (e) {
      log(`poll ${id} transient: ${e.message}`);
    }
    await sleep(5000);
  }
}

for (const [key, rec] of Object.entries(meta.clips || {})) {
  if (rec.status === "ok" && rec.file && await exists(path.join(OUT, "..", "..", rec.file))) continue;
  const predId = (rec.attempts || []).map((a) => a.predictionId).find(Boolean);
  if (!predId) continue;
  log(`RECOVER ${key} prediction=${predId}`);
  const p = await wait(predId);
  const st = String(p.status ?? "").toLowerCase();
  if (st !== "succeeded") {
    log(`RECOVER ${key}: prediction ${st} error=${p.error}`);
    rec.status = /e005/i.test(String(p.error || "")) ? "blocked_e005" : "failed";
    rec.error = String(p.error || st);
    continue;
  }
  const outFile = path.join(CLIPS_DIR, `${key}.mp4`);
  await download(repOutputUrl(p), outFile);
  const actual = repCost(p);
  const charged = actual ?? 0.9;
  rec.status = "ok";
  rec.predictionId = predId;
  rec.file = toRepoPath(outFile);
  rec.costUsd = charged;
  rec.actualUsd = actual;
  rec.error = null;
  const entry = ledger.entries.find((e) => e.jobId === predId);
  if (entry) {
    entry.status = "ok";
    entry.output = toRepoPath(outFile);
    entry.actualUsd = actual;
    entry.chargedUsd = charged;
    entry.error = undefined;
    entry.note = `${entry.note || ""}; recovered by polling same prediction id`;
  }
  log(`RECOVERED ${key} -> ${toRepoPath(outFile)} charged=$${money(charged)}`);
}

// Recompute spent from chargedUsd; entries without chargedUsd (create never returned id) cost $0.
for (const e of ledger.entries) {
  if (e.chargedUsd == null) e.chargedUsd = 0;
}
ledger.spent = Number(ledger.entries.reduce((sum, e) => sum + Number(e.chargedUsd || 0), 0).toFixed(6));
await saveLedger(ledger);
await writeJson(META_FILE, meta);
log(`LEDGER spent=$${money(ledger.spent)} entries=${ledger.entries.length}`);
