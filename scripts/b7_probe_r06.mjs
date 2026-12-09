import path from "node:path";
import { fileURLToPath } from "node:url";
import { readFile, writeFile } from "node:fs/promises";
import { config as loadEnv } from "dotenv";
import { fal } from "@fal-ai/client";
import sharp from "sharp";
import { W, H } from "./lib_ecc.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
loadEnv({ path: path.join(ROOT, ".env") });
fal.config({ credentials: process.env.FAL_KEY ?? "" });
const REP = "https://api.replicate.com/v1";

async function main() {
  const frame = path.join(ROOT, "out/base-pack/b7/bookend/work/metrics/frames/MK-R-06_1.png");
  const buffer = await readFile(frame);
  const url = await fal.storage.upload(new Blob([buffer], { type: "image/png" }));
  const res = await fetch(`${REP}/predictions`, {
    method: "POST",
    headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}`, "Content-Type": "application/json" },
    body: JSON.stringify({
      version: "ee871c19efb1941f55f66a3d7d960428c8a5afcb77449547fe8e5a3ab9ebc21c",
      input: { image: url, mask_prompt: "dog", negative_mask_prompt: "cushion, armchair, blanket, bowls, door", adjustment_factor: 0 },
    }),
  });
  if (!res.ok) throw new Error(await res.text());
  const created = await res.json();
  let pred = null;
  for (let i = 0; i < 120; i += 1) {
    await new Promise((resolve) => setTimeout(resolve, 3000));
    const poll = await fetch(`${REP}/predictions/${created.id}`, { headers: { Authorization: `Bearer ${process.env.REPLICATE_API_TOKEN}` } });
    pred = await poll.json();
    if (pred.status === "succeeded" || pred.status === "failed" || pred.status === "canceled") break;
  }
  if (pred.status !== "succeeded") throw new Error(JSON.stringify(pred));
  const outputs = Array.isArray(pred.output) ? pred.output : [pred.output];
  const maskUrl = outputs[2] ?? pred.output?.individual_masks?.[0] ?? pred.output?.mask;
  if (!maskUrl) throw new Error(`no mask: ${JSON.stringify(pred.output)}`);
  const maskBuf = Buffer.from(await (await fetch(maskUrl)).arrayBuffer());
  const outFile = path.join(ROOT, "out/base-pack/b7/probe_r06_dog.png");
  await writeFile(outFile, maskBuf);
  const { data, info } = await sharp(maskBuf).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  let minx = W, miny = H, maxx = -1, maxy = -1, n = 0;
  for (let y = 0; y < H; y += 1) {
    for (let x = 0; x < W; x += 1) {
      const o = (y * W + x) * info.channels;
      const v = info.channels >= 3 ? 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2] : data[o];
      if (v > 127) {
        n += 1;
        if (x < minx) minx = x;
        if (x > maxx) maxx = x;
        if (y < miny) miny = y;
        if (y > maxy) maxy = y;
      }
    }
  }
  console.log(JSON.stringify({ mask: path.relative(ROOT, outFile).replaceAll("\\", "/"), area: n, bbox: { minx, miny, maxx, maxy, width: maxx - minx + 1, height: maxy - miny + 1 } }, null, 2));
}

await main();
