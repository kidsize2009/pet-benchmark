# Providers

## Keys
- Scripts read keys from environment variables or the repo `.env` via dotenv (`REPLICATE_API_TOKEN`, `FAL_KEY`). Pavel sets them himself.
- Never print, log, echo, copy or commit a key; never open `.env` (it is denied in `.claude/settings.json`). If a key is missing, stop and tell Pavel which variable.

## Seedance 2.0 (video)
| | Replicate (primary) | fal (fallback) |
|---|---|---|
| model / endpoint | `bytedance/seedance-2.0` | `bytedance/seedance-2.0/image-to-video` (not fast/mini/enterprise) |
| price | $0.18/s, $0.90 per 5 s | $0.3034/s, $1.517 per 5 s |
| first / last frame | `image` + last-frame input of the model | `image_url` + `end_image_url` (upload to fal storage) |
| params | 720p, 9:16, duration 5 (or 8/12), no audio | `resolution: "720p"`, `aspect_ratio: "9:16"`, `duration: "5"`, `generate_audio: false` (default is true!), `codec: "H264"` |
| cost reported | no - log the estimate | no - log the estimate |

Output of both: 720x1280, 24 fps, 121 frames for 5 s, yuv420p, untagged colour. Same pack alignment (affine 0.979 + (7, 13) vs the plate). Pavel rated both providers good in 4 of 4 pairs (14 Dec); where both takes of one entry are good, both go into the pack as variants.

## Fallback flow (`scripts/providers/seedance_fallback.mjs`)
- `node scripts/providers/seedance_fallback.mjs --jobs <jobs.json> --tag <run> --cap <usd>`; `--dry-run --self-check` tests the logic with mocks (each self-check runs in an isolated `build/seedance_selfcheck/run-*` folder).
- New runs prepare start/end frames with `scripts/anchors/prepare_input.py` (one zoom rule; `--animal <id>` or job `animal`/`phase`); the prepared images are uploaded, the original anchor paths stay in the library entry, and both original and prepared paths are logged in the fallback log and pending entry.
- Replicate first; the prediction id goes into the pending file BEFORE polling.
- No output after 15 min -> try cancel once (Replicate's cancel can return 404 for a stuck prediction), log it, submit the same clip to fal (`scripts/providers/fal_seedance.mjs`). Never resubmit to Replicate.
- A late Replicate output is downloaded once and logged as an extra take (it may cost money even when abandoned).
- A provider rejection (not a hang) gets one retry; a content rejection (E005) is a character problem, not a retry.
- Resolution (Pavel's verdict, 24 Dec): SeedVR2 1080p looked best, 720p with sharper resampling + sharpening in the app second, the current pack third. Decision: 720p stays as the provider default; rebuild with sharper resampling and add sharpening in the app; SeedVR2 for the whole pack is decided later, after a 5-clip test inside the wallpaper.

## Images
- Seedream v4 edit on fal: `fal-ai/bytedance/seedream/v4/edit`, $0.03 per image.
- BiRefNet matting (fal `Matting` variant), ~$0.002 per image. Replicate `men1scus/birefnet` is the older cut-out.
- Grounded SAM (Replicate) for masks used in measurements only.
- GPT-4o / other VLM checks: allowed as a cheap pre-sort, never as a gate, never instead of your own look.

## Ledger
`costs.csv` in the run folder, one row per paid call: timestamp, entry, provider, model/endpoint, usd, actual?, request id, status, file, note (`run=<tag>; attempt=<n>; anchor=...; why=...`). The budget guard reads only rows with the current run tag. Stop before the cap, not after.
