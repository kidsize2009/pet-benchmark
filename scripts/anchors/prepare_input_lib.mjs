/**
 * Shared Node helpers for scripts/anchors/prepare_input.py.
 *
 * Prepared files are named <anchor>_<phase>_<sha8>_prepared.png with a sibling
 * <stem>.json. The anchor sha256 is part of the name, so two anchors with the
 * same basename, or one anchor in two phases, never overwrite each other.
 */
import crypto from "node:crypto";
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const PREPARE_SCRIPT = path.join(ROOT, "scripts", "anchors", "prepare_input.py");

export function toRepo(file) {
  const abs = path.isAbsolute(file) ? file : path.resolve(ROOT, file);
  return path.relative(ROOT, abs).replaceAll("\\", "/");
}

export function sha256File(file) {
  const abs = path.isAbsolute(file) ? file : path.resolve(ROOT, file);
  return crypto.createHash("sha256").update(readFileSync(abs)).digest("hex");
}

export function preparedStem(anchorFile, phase) {
  const sha8 = sha256File(anchorFile).slice(0, 8);
  const base = path.basename(anchorFile, path.extname(anchorFile));
  return `${base}_${phase}_${sha8}_prepared`;
}

export function preparedPaths(outRoot, anchorFile, phase) {
  const stem = preparedStem(anchorFile, phase);
  const png = path.join(outRoot, "inputs", `${stem}.png`);
  const json = path.join(outRoot, "inputs", `${stem}.json`);
  return { stem, png, json };
}

export function isPreparedName(file) {
  return /_prepared\.png$/i.test(String(file || ""));
}

/**
 * Read and verify an existing prepared file: *_prepared.png + sibling json with
 * matching output_sha256. Throws if the file is not a valid prepared input.
 */
export function verifyPrepared(preparedFile) {
  const absPng = path.isAbsolute(preparedFile) ? preparedFile : path.resolve(ROOT, preparedFile);
  if (!isPreparedName(absPng)) throw new Error(`not a *_prepared.png file: ${preparedFile}`);
  const absJson = absPng.replace(/\.png$/i, ".json");
  if (!existsSync(absJson)) throw new Error(`prepared json missing: ${toRepo(absJson)}`);
  const meta = JSON.parse(readFileSync(absJson, "utf8"));
  const actual = sha256File(absPng);
  if (!meta.output_sha256 || meta.output_sha256 !== actual) {
    throw new Error(`prepared sha256 mismatch for ${toRepo(absPng)}: json ${meta.output_sha256 || "missing"} vs file ${actual}`);
  }
  return {
    file: toRepo(absPng),
    absoluteFile: absPng,
    json: toRepo(absJson),
    absoluteJson: absJson,
    meta,
    case: meta.case,
    measured: meta.measured,
  };
}

/**
 * Run the real prepare_input.py once and return the prepared paths + metadata.
 */
export function runPrepareInput({ anchor, animal, phase, outRoot, jobId = "job", role = "start" }) {
  const absAnchor = path.isAbsolute(anchor) ? anchor : path.resolve(ROOT, anchor);
  if (!existsSync(absAnchor)) throw new Error(`[${jobId}] ${role} anchor not found: ${anchor}`);
  const res = spawnSync(process.env.PYTHON || "python", [
    PREPARE_SCRIPT,
    "--anchor", toRepo(absAnchor),
    "--animal", animal,
    "--phase", phase,
    "--out-root", outRoot,
  ], { cwd: ROOT, encoding: "utf8" });
  if (res.status !== 0) {
    throw new Error(`[${jobId}] prepare_input failed for ${role} ${anchor}: ${(res.stderr || res.stdout || "").trim()}`);
  }
  const paths = preparedPaths(outRoot, absAnchor, phase);
  if (!existsSync(paths.json) || !existsSync(paths.png)) {
    throw new Error(`[${jobId}] prepared output missing for ${anchor}: ${toRepo(paths.png)}`);
  }
  return verifyPrepared(paths.png);
}
