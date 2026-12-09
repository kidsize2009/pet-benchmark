#!/usr/bin/env node
import { composePrompt, exists, latestVersion, loadSuffixes, readEntryFile, writeEntryFile } from "./prompts/lib.mjs";

const suffixes = await loadSuffixes();
const specs = [
  {
    id: "MK-S-25",
    action: "The dog rests lying on the cushion with his head up, eyes half-closed, gazing calmly toward the window. Subtle, natural motion: slow breathing, one slow blink, a small ear twitch. He does not look at the viewer.",
    suffix_ids: ["idle_noviewer@2", "shared@3"],
    why: "v2: the action already contains the Subtle, natural motion sentence; idle_noviewer@2 avoids repeating it. v1 and its take are untouched.",
  },
  {
    id: "MK-S-28",
    action: "The dog sits half-turned on the cushion, calmly watching something outside the window. Subtle, natural motion: slow breathing, his ears move slightly, the tail sweeps slowly on the cushion. He keeps looking out of the window, not at the viewer.",
    suffix_ids: ["idle_noviewer@2", "shared@3"],
    why: "v2: the action already contains the Subtle, natural motion sentence; idle_noviewer@2 avoids repeating it. v1 and its take are untouched.",
  },
  {
    id: "MK-S-31",
    action: "The dog sleeps on his side on the cushion with his legs stretched out, eyes closed. Subtle, natural motion: his side rises and falls with slow breathing, one paw twitches slightly in his sleep.",
    suffix_ids: ["sleep@1", "shared@3"],
    why: "v2: sleeping canon; sleep@1 keeps the eyes closed and removes the blink. v1 and its take are untouched.",
  },
  {
    id: "MK-S-38",
    action: "The dog sleeps on his side on the cushion with his legs stretched out, eyes closed. Subtle, natural motion: his side rises and falls with slow breathing, one paw twitches slightly in his sleep.",
    suffix_ids: ["night@1", "sleep@1", "shared@3"],
    why: "v2 night: sleeping canon; sleep@1 keeps the eyes closed and removes the blink. v1 and its take are untouched.",
  },
];

for (const spec of specs) {
  const file = `prompts/library/mikki/${spec.id}.json`;
  if (!(await exists(file))) throw new Error(`missing ${file}`);
  const entry = await readEntryFile(file);
  const duplicate = entry.versions.find((version) => version.action === spec.action && JSON.stringify(version.suffix_ids) === JSON.stringify(spec.suffix_ids));
  if (duplicate) {
    console.log(`${spec.id}: v${duplicate.v} already matches`);
    continue;
  }
  const last = latestVersion(entry);
  const version = {
    v: (last?.v ?? 0) + 1,
    date: "2026-12-04",
    action: spec.action,
    suffix_ids: spec.suffix_ids,
    full_prompt: composePrompt(spec.action, spec.suffix_ids, suffixes),
    why: spec.why,
  };
  entry.versions.push(version);
  await writeEntryFile(file, entry);
  console.log(`${spec.id}: added v${version.v} ${spec.suffix_ids.join(", ")}; takes kept at ${entry.takes.map((take) => `v${take.v}`).join(", ")}`);
}
