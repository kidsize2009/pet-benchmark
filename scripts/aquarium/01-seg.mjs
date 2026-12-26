// Stage 1: BiRefNet image cutouts for fish, turtle, axolotl.
// Output: out/aquarium-proto/seg/<key>_birefnet.png (RGBA, as returned by the model).
import path from "node:path";
import {
  INPUTS, MODELS, OUT, exists, log, paidReplicate, toRepoPath, uploadToFal, ensureDir,
} from "./common.mjs";

const CHARS = [
  { key: "fish", src: "fish.jpeg", mime: "image/jpeg" },
  { key: "turtle", src: "turtle.png", mime: "image/png" },
  { key: "axolotl", src: "axolotl.jpeg", mime: "image/jpeg" },
];

const SEG_DIR = path.join(OUT, "seg");
await ensureDir(SEG_DIR);

for (const ch of CHARS) {
  const outFile = path.join(SEG_DIR, `${ch.key}_birefnet.png`);
  if (await exists(outFile)) {
    log(`SKIP exists ${toRepoPath(outFile)}`);
    continue;
  }
  const srcFile = path.join(INPUTS, ch.src);
  if (!(await exists(srcFile))) throw new Error(`missing input ${srcFile}`);
  const imageUrl = await uploadToFal(srcFile, ch.mime);
  log(`UPLOAD ${ch.src} -> ${imageUrl}`);
  await paidReplicate({
    kind: "version",
    slug: MODELS.birefnetImage.slug,
    version: MODELS.birefnetImage.version,
    rateUsdS: MODELS.birefnetImage.rateUsdS,
    estimateUsd: MODELS.birefnetImage.estimateUsd,
    input: { image: imageUrl },
    label: `BiRefNet image ${ch.key}`,
    note: `src=inputs/aquarium/${ch.src}`,
    outFile,
  });
}
log("SEG DONE");
