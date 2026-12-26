"""Better dog masks for the sun-patch clips (difference from bg_day + cleanup).

Stored only over the union of the sun map's active area so the tracks stay
small.  Used by the reference renderer for sun-map exclusion; glass occlusion
tracks remain separate (Part 1).
"""
from __future__ import annotations

import json
import struct
import time
import zlib

import cv2
import numpy as np

from . import common as C
from . import model as M
from . import scan_occlusion as S

DOG_CLIPS = ["MK-E-04_t2", "MK-E-05_t1", "MK-E-06_t1"]
WEAK_T = 16
STRONG_T = 40


def sun_active_full(kit_dir=None):
    import json as _json
    from PIL import Image
    d = kit_dir or C.KIT_DIR
    meta = _json.loads((d / "light_kit.json").read_text(encoding="utf-8"))["sun_map"]
    code = np.asarray(Image.open(d / meta["file"]).convert("RGB"))
    enc = meta["encoding"]
    sun = np.asarray(enc["offset"], np.float32) + code.astype(np.float32) / 255.0 * np.asarray(enc["scale"], np.float32)
    low = sun.mean(axis=2) < 0.999
    full = cv2.resize(low.astype(np.uint8), (C.W, C.H), interpolation=cv2.INTER_NEAREST) > 0
    ys, xs = np.where(full)
    return full, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def dog_mask_better(diff: np.ndarray) -> np.ndarray:
    """Weak difference connected to strong pixels, tiny specks removed, holes filled."""
    strong = diff > STRONG_T
    weak = (diff > WEAK_T).astype(np.uint8)
    weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    out = np.zeros(weak.shape, dtype=bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 50 and np.any(strong[lbl == i]):
            out |= (lbl == i)
    return S.fill_holes(out)


def build():
    C.OCC_DIR.mkdir(parents=True, exist_ok=True)
    dog_dir = C.TEX_DIR / "dog_tracks"
    dog_dir.mkdir(parents=True, exist_ok=True)
    sunfull, (x0, y0, x1, y1) = sun_active_full()
    w, h = x1 - x0, y1 - y0
    manifest = C.load_manifest()
    by = {c["id"]: c for c in manifest["clips"]}
    summary = []
    for base in DOG_CLIPS:
        meta = by[base + "__day"]
        t0 = time.time()
        prev = None
        deltas = []
        n = 0
        areas = []
        for fr in C.iter_frames(C.PACK / meta["file"], C.W, C.H):
            diff = np.max(np.abs(fr.astype(np.int16) - C.load_rgb(C.PACK / "bg_day.png").astype(np.int16)), axis=2)
            dog = dog_mask_better(diff) & sunfull
            sub = dog[y0:y1, x0:x1]
            areas.append(int(sub.sum()))
            bits = np.packbits(sub.ravel(), bitorder="little")
            deltas.append(bits if prev is None else (bits ^ prev))
            prev = bits
            n += 1
        blob = zlib.compress(b"".join(d.tobytes() for d in deltas), 9)
        data = b"PDOG" + struct.pack("<BBHHHH", 1, 0, w, h, n, 0) + blob
        rel = f"textures/dog_tracks/{base}.occ"
        (C.KIT_DIR / rel).write_bytes(data)
        summary.append({"id": base, "file": rel, "x0": x0, "y0": y0, "width": w, "height": h,
                        "frames": n, "bytes": len(data), "area_max": max(areas)})
        print(f"  dog track {base}: {len(data)} B, frames {n}, crop {w}x{h}, area max {max(areas)}, {time.time()-t0:.1f}s")
    (C.BUILD / "dog_tracks_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def decode_dog_track(data: bytes, full_shape=(C.H, C.W)):
    assert data[:4] == b"PDOG"
    ver, _pad, w, h, n, flags = struct.unpack("<BBHHHH", data[4:14])
    raw = np.frombuffer(zlib.decompress(data[14:]), dtype=np.uint8).reshape(n, -1)
    packed = np.bitwise_xor.accumulate(raw, axis=0)
    bits = np.unpackbits(packed, axis=1, bitorder="little")[:, :w * h].reshape(n, h, w).astype(bool)
    return bits


if __name__ == "__main__":
    build()
