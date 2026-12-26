// Stage 4: AI video matting through sprited/birefnet-video (transparent WebM).
// Output: out/aquarium-proto/matte/<key>.webm
import path from "node:path";
import {
  MODELS, OUT, exists, ensureDir, log, paidReplicate, uploadToFal, toRepoPath,
} from "./common.mjs";

const CLIPS_DIR = path.join(OUT, "clips");
const MATTE_DIR = path.join(OUT, "matte");
await ensureDir(MATTE_DIR);

for (const key of ["fish", "turtle", "axolotl"]) {
  const clipFile = path.join(CLIPS_DIR, `${key}.mp4`);
  const outFile = path.join(MATTE_DIR, `${key}.webm`);
  if (!(await exists(clipFile))) throw new Error(`missing clip ${clipFile}`);
  if (await exists(outFile)) {
    log(`SKIP exists ${toRepoPath(outFile)}`);
    continue;
  }
  const videoUrl = await uploadToFal(clipFile, "video/mp4");
  log(`UPLOAD ${toRepoPath(clipFile)} -> ${videoUrl}`);
  await paidReplicate({
    kind: "version",
    slug: MODELS.birefnetVideo.slug,
    version: MODELS.birefnetVideo.version,
    rateUsdS: MODELS.birefnetVideo.rateUsdS,
    estimateUsd: MODELS.birefnetVideo.estimateUsd,
    input: {
      video: videoUrl,
      variant: "general",
      output_format: "cutout",
      refine_fg: true,
      video_output_type: "webm",
      video_quality: "high",
    },
    label: `BiRefNet video ${key}`,
    note: "run=aquarium-proto; clip=clips/" + key + ".mp4",
    outFile,
    timeoutMs: 30 * 60 * 1000,
    throwOnError: false,
  });
}
log("MATTE DONE");
