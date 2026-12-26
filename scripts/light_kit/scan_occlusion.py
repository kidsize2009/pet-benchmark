"""Part 1: static glass mask + day-clip glass occlusion scan and tracks."""
from __future__ import annotations

import json
import struct
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

from . import common as C

THRESHOLD = 25
MIN_OCC_PX = 30
MIN_COMPONENT = 20
GLASS_BOX = C.GLASS_BOX
BOX_W = GLASS_BOX[2] - GLASS_BOX[0]
BOX_H = GLASS_BOX[3] - GLASS_BOX[1]
NBYTES = (BOX_W * BOX_H + 7) // 8


def _crop_slices():
    x0, y0, x1, y1 = GLASS_BOX
    return slice(y0, y1), slice(x0, x1)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    inv = (~mask).astype(np.uint8)
    if inv.sum() == 0:
        return mask
    h, w = mask.shape
    ff = inv.copy()
    pad = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 2)
    return mask | (ff == 1)


def clean_raw(raw: np.ndarray) -> np.ndarray:
    """Remove tiny specks and fill enclosed holes in the object silhouette."""
    out = np.zeros_like(raw)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_COMPONENT:
            out |= (lbl == i)
    if out.any():
        out = fill_holes(out)
    return out


def frame_diff_in_box(meta: dict, frame: np.ndarray, bg: np.ndarray, ispatch: bool) -> np.ndarray:
    """Max-channel abs diff vs bg_day on the glass crop (uint8, BOX_H x BOX_W)."""
    ys, xs = _crop_slices()
    diff = np.zeros((BOX_H, BOX_W), dtype=np.uint8)
    if ispatch:
        rx0, ry0, rx1, ry1 = meta["patch"]["rect"]
        x0, y0, x1, y1 = GLASS_BOX
        ix0, iy0, ix1, iy1 = max(rx0, x0), max(ry0, y0), min(rx1, x1), min(ry1, y1)
        if ix0 >= ix1 or iy0 >= iy1:
            return diff
        sub = frame[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0]
        d = cv2.absdiff(sub, bg[iy0:iy1, ix0:ix1])
        diff[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = np.max(d, axis=2)
    else:
        sub = frame[ys, xs]
        d = cv2.absdiff(sub, bg[ys, xs])
        diff[:] = np.max(d, axis=2)
    return diff


def scan_all_day(manifest: dict, alpha: np.ndarray, bg: np.ndarray) -> list[dict]:
    core = alpha >= 128
    ys0, xs0 = _crop_slices()
    mask_crop = core[ys0, xs0]
    bg_crop = bg[ys0, xs0]
    rows = []
    t0 = time.time()
    for idx, c in enumerate(manifest["clips"]):
        if c["phase"] != "day":
            continue
        base = c["id"].split("__")[0]
        if base in C.FORBIDDEN_CLIPS:
            continue
        path = C.PACK / c["file"]
        ispatch = c.get("mode") == "patch"
        if ispatch:
            rx0, ry0, rx1, ry1 = c["patch"]["rect"]
            w, h = rx1 - rx0, ry1 - ry0
            x0, y0, x1, y1 = GLASS_BOX
            ix0, iy0, ix1, iy1 = max(rx0, x0), max(ry0, y0), min(rx1, x1), min(ry1, y1)
            if ix0 >= ix1 or iy0 >= iy1:
                rows.append(dict(id=c["id"], file=c["file"], mode="patch", frames=0,
                                 max_px=0, frames_ge=0, max_mean=0.0, glass_rect=0,
                                 best_frame=-1, hit_dark=False, disabled=bool(c.get("disabled"))))
                continue
            msub = mask_crop[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
            bsub = bg_crop[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
            crop = (slice(iy0 - ry0, iy1 - ry0), slice(ix0 - rx0, ix1 - rx0))
        else:
            w, h = C.W, C.H
            msub = mask_crop
            bsub = bg_crop
            crop = (ys0, xs0)
        n = 0
        max_px = 0
        best_frame = -1
        best_dark = False
        best_hit = None
        max_mean = 0.0
        frames_ge = 0
        for fr in C.iter_frames(path, w, h):
            sub = fr[crop]
            d = cv2.absdiff(sub, bsub)
            d = np.max(d, axis=2)
            hit = (d > THRESHOLD) & msub
            px = int(hit.sum())
            mean = float(d[msub].mean()) if msub.any() else 0.0
            if mean > max_mean:
                max_mean = mean
            if px >= MIN_OCC_PX:
                frames_ge += 1
            if px > max_px:
                max_px = px
                best_frame = n
                if px:
                    hit_lum = float(sub.mean(axis=2)[hit].mean())
                    bg_lum = float(bsub.mean(axis=2)[hit].mean())
                    best_dark = hit_lum < bg_lum - 20.0
                    best_hit = (round(hit_lum, 1), round(bg_lum, 1))
                else:
                    best_dark = False
                    best_hit = None
            n += 1
        rows.append(dict(id=c["id"], file=c["file"], mode=c.get("mode", "fullframe"),
                         frames=n, max_px=max_px, frames_ge=frames_ge,
                         max_mean=round(max_mean, 2), glass_rect=int(msub.sum()),
                         best_frame=best_frame, hit_dark=bool(best_dark),
                         hit_lum=best_hit, disabled=bool(c.get("disabled"))))
        if idx % 10 == 0:
            print(f"  scan {idx} {c['id']} {time.time() - t0:.1f}s", flush=True)
    return rows


def is_static_mismatch(r: dict) -> bool:
    # Disabled retake clips whose window geometry differs from the plate show a
    # constant diff region on every frame of the clip (not an occlusion).
    return bool(r["disabled"]) and r["frames"] > 0 and r["frames_ge"] >= int(0.95 * r["frames"])


def classify_occlusion(rows: list[dict]) -> list[dict]:
    """Clips whose glass is covered by the dog / a foreground object.

    Disabled clips with a static room mismatch (S-16b/c/d, S-17b/c/d) are
    reported separately: their diff is constant over all frames and is a
    different window geometry, not an occlusion.  A brightness-only sky
    change (brighter than the plate) is not an occlusion either.
    """
    out = []
    for r in rows:
        if is_static_mismatch(r):
            continue
        if r["max_px"] >= MIN_OCC_PX and r["hit_dark"]:
            out.append(r)
    return out


def encode_track(masks: np.ndarray) -> bytes:
    """Bit-pack delta-encoded mask frames and zlib-compress them."""
    n = masks.shape[0]
    packed = np.packbits(masks.reshape(n, -1), axis=1, bitorder="little")
    deltas = np.empty_like(packed)
    prev = np.zeros(packed.shape[1], dtype=np.uint8)
    for i in range(n):
        deltas[i] = packed[i] ^ prev
        prev = packed[i]
    blob = zlib.compress(deltas.tobytes(), 9)
    header = b"POCC" + struct.pack("<BBHHHH", 1, BOX_W, BOX_H, n, 0, 0)
    return header + blob


def decode_track(data: bytes) -> np.ndarray:
    assert data[:4] == b"POCC", "bad occlusion track magic"
    ver, w, h, n, flags, _ = struct.unpack("<BBHHHH", data[4:14])
    assert (w, h) == (BOX_W, BOX_H), f"track size {w}x{h} != {BOX_W}x{BOX_H}"
    raw = np.frombuffer(zlib.decompress(data[14:]), dtype=np.uint8).reshape(n, -1)
    packed = np.bitwise_xor.accumulate(raw, axis=0)
    bits = np.unpackbits(packed, axis=1, bitorder="little")
    return bits[:, :w * h].reshape(n, h, w).astype(bool)


def build_track_for(meta: dict, alpha_crop: np.ndarray, bg: np.ndarray):
    path = C.PACK / meta["file"]
    ispatch = meta.get("mode") == "patch"
    ys, xs = _crop_slices()
    if ispatch:
        rx0, ry0, rx1, ry1 = meta["patch"]["rect"]
        w, h = rx1 - rx0, ry1 - ry0
        x0, y0, x1, y1 = GLASS_BOX
        ix0, iy0, ix1, iy1 = max(rx0, x0), max(ry0, y0), min(rx1, x1), min(ry1, y1)
        crop = (slice(iy0 - ry0, iy1 - ry0), slice(ix0 - rx0, ix1 - rx0))
    else:
        w, h = C.W, C.H
        crop = (ys, xs)
    raws = []
    for fr in C.iter_frames(path, w, h):
        diff = frame_diff_in_box(meta, fr, bg, ispatch)
        raw = diff > THRESHOLD
        raws.append(clean_raw(raw))
    n = len(raws)
    stack = np.stack(raws, axis=0)
    # temporal majority (3 frames): removes one-frame flicker; keeps moving edges
    out = np.empty_like(stack)
    for i in range(n):
        a = stack[max(0, i - 1)]
        b = stack[i]
        c = stack[min(n - 1, i + 1)]
        out[i] = (a.astype(np.uint8) + b.astype(np.uint8) + c.astype(np.uint8)) >= 2
    out &= alpha_crop[None, :, :] > 0
    # temporal despike: drop one-frame on blips, close one-frame holes
    for _ in range(3):
        prev = out.copy()
        for i in range(1, n - 1):
            out[i] &= ~((~prev[i - 1]) & (~prev[i + 1]))
            out[i] |= prev[i - 1] & prev[i + 1]
        out &= alpha_crop[None, :, :] > 0
    panes = alpha_crop > 0
    for i in range(n):
        out[i] = fill_holes(out[i]) & panes
    return out


def run(rescan: bool = False) -> dict:
    manifest = C.load_manifest()
    bg = C.load_rgb(C.PACK / "bg_day.png")
    binary, alpha = C.build_glass_masks(bg)
    C.TEX_DIR.mkdir(parents=True, exist_ok=True)
    C.OCC_DIR.mkdir(parents=True, exist_ok=True)
    C.save_gray(C.TEX_DIR / "glass_mask.png", alpha)

    scan_path = C.BUILD / "day_occlusion_scan.json"
    if scan_path.exists() and not rescan:
        rows = json.loads(scan_path.read_text(encoding="utf-8"))
        # recompute the classification fields on the cached rows
        scan_rows = []
        for r in rows:
            if "hit_dark" not in r:
                r["hit_dark"] = False
            scan_rows.append(r)
        rows = scan_rows
    else:
        rows = scan_all_day(manifest, alpha, bg)
        scan_path.write_text(json.dumps(rows, indent=1), encoding="utf-8")

    by_id = {c["id"]: c for c in manifest["clips"]}
    flagged = classify_occlusion(rows)
    ys, xs = _crop_slices()
    alpha_crop = alpha[ys, xs]
    tracks = {}
    total_bytes = 0
    for r in flagged:
        meta = by_id[r["id"]]
        masks = build_track_for(meta, alpha_crop, bg)
        data = encode_track(masks)
        # verify the decoder round-trips
        dec = decode_track(data)
        assert dec.shape == masks.shape and np.array_equal(dec, masks)
        rel = f"textures/occlusion/{r['id'].split('__')[0]}.occ"
        out_path = C.KIT_DIR / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(data)
        areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
        # flicker: pixels that toggle on-off-on across 3 consecutive frames
        flips = 0
        for i in range(1, masks.shape[0] - 1):
            flips += int(np.count_nonzero((~masks[i - 1]) & masks[i] & (~masks[i + 1])))
        # holes inside the silhouette measured on glass panes only
        holes = 0
        panes = alpha_crop > 0
        for m in masks:
            mp = m & panes
            f = fill_holes(mp) & panes
            holes += int((f & ~mp).sum())
        tracks[r["id"]] = dict(
            file=rel, width=BOX_W, height=BOX_H, frames=int(masks.shape[0]),
            bytes=len(data), area_mean=round(float(areas.mean()), 1),
            area_max=int(areas.max()), frames_nonempty=int((areas > 0).sum()),
            flicker_px=flips, holes_px=holes,
        )
        total_bytes += len(data)
        print(f"  track {r['id']}: {len(data)} B, frames={masks.shape[0]}, "
              f"area max={int(areas.max())}, flicker={flips}, holes={holes}", flush=True)

    summary = dict(
        threshold=THRESHOLD, min_occ_px=MIN_OCC_PX, glass_box=list(GLASS_BOX),
        glass_binary_area=int(binary.sum()),
        glass_alpha_nonzero=int((alpha > 0).sum()),
        glass_bbox=[int(np.where(binary)[1].min()), int(np.where(binary)[0].min()),
                    int(np.where(binary)[1].max()), int(np.where(binary)[0].max())],
        scanned_day_clips=len(rows),
        flagged=[r["id"] for r in flagged],
        static_mismatch_disabled=[r["id"] for r in rows if is_static_mismatch(r)],
        brighter_sky_only=[r["id"] for r in rows if (not r["disabled"]) and r["max_px"] >= MIN_OCC_PX and not r["hit_dark"]],
        tracks=tracks, total_track_bytes=total_bytes,
        scan=rows,
    )
    (C.BUILD / "occlusion_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import sys
    s = run(rescan="--rescan" in sys.argv)
    print(json.dumps({k: v for k, v in s.items() if k not in ("scan", "tracks")}, indent=1))
    print("tracks:", list(s["tracks"]))
