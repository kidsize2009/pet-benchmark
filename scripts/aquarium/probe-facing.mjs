// Helper probe: which way do the fish (left panel) and turtle (right panel) face?
import path from "node:path";
import {
  BUILD, OUT, appendCost, loadLedger, log, money, recordSpend, repOutputUrl, repPoll,
  reserveBudget, saveLedger, uploadToFal, writeJson,
} from "./common.mjs";

const ledger = await loadLedger();
const estimate = 0.01;
const imageUrl = await uploadToFal(path.join(BUILD, "facing_probe.png"), "image/png");
await reserveBudget(ledger, estimate, "qwen2-vl facing probe");
log(`PAID VLM facing probe estimate=$${money(estimate)} (spent=$${money(ledger.spent)})`);
const version = "bf57361c75677fc33d480d0c5f02926e621b2caa2000347cb74aeae9d2ca07ee";
const prompt = "Two panels side by side on solid colors. Left panel: a fish on green. Right panel: a turtle on blue. Answer briefly: which direction is the fish's head pointing (left/right), and which direction is the turtle's head pointing (left/right)? Also is the turtle seen from the side or from the front/top?";
const res = await fetch("https://api.replicate.com/v1/predictions", {
  method: "POST",
  headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}`, "Content-Type": "application/json" },
  body: JSON.stringify({ version, input: { media: imageUrl, prompt, max_new_tokens: 128 } }),
});
const created = await res.json();
if (!created.id) throw new Error(JSON.stringify(created).slice(0, 300));
let pred = null;
for (let i = 0; i < 120; i++) {
  await new Promise((r) => setTimeout(r, 3000));
  try { pred = await repPoll(created.id); } catch (e) { log(`poll transient ${e.message}`); continue; }
  if (["succeeded", "failed", "canceled"].includes(String(pred.status).toLowerCase())) break;
}
const out = pred?.output;
const text = typeof out === "string" ? out : Array.isArray(out) ? out.join("") : JSON.stringify(out);
console.log("FACING_BEGIN\n" + text + "\nFACING_END");
await writeJson(path.join(BUILD, "facing_probe.json"), { predictionId: created.id, status: pred?.status, output: out, metrics: pred?.metrics });
const entry = { timestamp: new Date().toISOString(), label: "VLM facing probe", model: "lucataco/qwen2-vl-7b-instruct@bf57361c7567", estimateUsd: estimate, jobId: created.id, status: pred?.status === "succeeded" ? "ok" : "failed", output: "build/aquarium-proto/facing_probe.json", note: "helper probe only; not a gate" };
recordSpend(ledger, entry, estimate);
await saveLedger(ledger);
await appendCost({ timestamp: entry.timestamp, label: entry.label, provider: "replicate", model: entry.model, estimate_usd: estimate, actual_usd: "", job_id: created.id, status: entry.status, output: entry.output, note: entry.note });
log(`facing probe spent=$${money(ledger.spent)}`);
