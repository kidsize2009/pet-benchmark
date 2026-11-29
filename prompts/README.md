# Mikki prompt library

One JSON per clip under `prompts/library/mikki/`. The E3 family is one entry with versions v1-v4. The library stores prompts, prompt versions, takes, cost, Pavel's verdict and defect tags. It contains no media and no secrets. Media paths point into `out/`.

## Entry

`id`, `animal`, `type` (`idle|episode|transition|exit|enter|night`), `anchor`, `start`, `end`, `duration`, `family`, `status`, `registry` (registry ID or `null`), `versions[]`, `takes[]`.

A version is a prompt: `v`, `date`, `action`, `suffix_ids`, `full_prompt`, `why`. A take is a generation: `v`, `run`, `file`, `prediction_id`, `cost`, `verdict`, `defects[]`, `note`, `flags {jerks, ramp, cushion, return_to_anchor}`.

`registry_new: true` marks a new registry ID. `status` is the human state: `годен`, `с оговоркой`, `тест`, `не берём`.

## Shared tails

`prompts/suffixes.json` holds versioned tails. New entries use `shared@3`. `shared@1` and `shared@2` are history. `idle@1` is idle-only.

## Commands

```powershell
node scripts/prompts/new.mjs --id MK-G-10 --type episode --anchor day_standing --start out/base-v2/base_day_standing_S18.png --end out/base-v2/base_day_standing_S18.png --family look_window --action "The dog ..."
node scripts/prompts/lint.mjs --all
node scripts/prompts/generate.mjs --ids MK-G-10 --dry-run --cap 5
node scripts/prompts/generate.mjs --ids MK-G-10 --cap 5
node scripts/prompts/stats.mjs
```

`generate.mjs` writes each take back into its entry. It never logs keys. `apply_verdicts.mjs <run-folder>` copies Pavel's verdicts and defects into matching takes.

## Rules

Read `prompts/rules.md` before writing a prompt. A clip is accepted only after Pavel's verdict.
