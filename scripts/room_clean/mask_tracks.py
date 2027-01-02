"""Light and weather tracks straight from the one silhouette of a take (<take>_mask.npz of clean_take.py).

Until January 2027 the same dog was cut out five times by five methods (pack builder, clean room, sun tracks, window
silhouettes, size ruler) and each method had its own faults: white scraps on the rug, a lost tag, a ragged chin at the window.
A new animal is cut out once. These files have the formats the app already reads (POCC v3 and v2).

    python scripts/room_clean/mask_tracks.py --kit out/light_kit/<animal>_v1 --masks build/clean/<batch> [--ids A,B] --out <folder>

Writes textures/sun_tracks/<clip>.occ, textures/occlusion/<clip>.occ and tracks.json (entries for light_kit.json; merge them
with --write). Afterwards run light_kit.check_sun and look at rain, snow and dusk for every clip that got a window silhouette.
"""
from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np

W, H = 720, 1280


def disc(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def full(npz: Path) -> np.ndarray:
    z = np.load(npz)
    x0, y0, x1, y1 = (int(v) for v in z["box"])
    out = np.zeros((len(z["A"]), H, W), np.uint8)
    out[:, y0:y1, x0:x1] = z["A"]
    return out


def pack(data: np.ndarray, version: int, head: tuple) -> bytes:
    delta = data.copy()
    delta[1:] ^= data[:-1]
    return b"POCC" + struct.pack("<BBHHHH", version, *head) + zlib.compress(delta.tobytes(), 9)


def sun_track(a: np.ndarray, sun: np.ndarray, box, scale: int) -> np.ndarray | None:
    """0 room, 255 animal, 128 his edge. Both certain values hold for the frame before and after: the player is one off."""
    x0, y0, x1, y1 = box
    n, h, w = len(a), (y1 - y0) // scale, (x1 - x0) // scale
    part = a[:, y0:y1, x0:x1]
    inner = np.stack([cv2.erode((m > 127).astype(np.uint8), disc(7), borderValue=1) for m in part])
    outer = np.stack([cv2.dilate((m > 60).astype(np.uint8), disc(13)) for m in part])
    shrink = lambda m, f: f(m.reshape(h, scale, w, scale), axis=(1, 3))
    lit = shrink(sun[y0:y1, x0:x1].astype(np.uint8), np.max)
    out = np.zeros((n, h, w), np.uint8)
    for i in range(n):
        s, e = max(0, i - 1), min(n, i + 2)
        c, o = shrink(inner[s:e].min(0), np.min), shrink(outer[s:e].max(0), np.max)
        out[i] = np.where(c > 0, 255, np.where(o > 0, 128, 0))
    out[:, lit == 0] = 0
    return out if out.any() else None


def window_track(a: np.ndarray, box) -> np.ndarray | None:
    """The silhouette is one pixel wider than he is (good against the room, a hem against another sky): take it back here."""
    x0, y0, x1, y1 = box
    a = np.stack([cv2.erode(f, disc(3)) for f in a])
    m = np.stack([np.rint(cv2.GaussianBlur(f, (0, 0), .7)[y0:y1, x0:x1] / 17.0).astype(np.uint8) * 17 for f in a])
    return m if (m > 127).any() else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--write", action="store_true", help="also enter the tracks in light_kit.json of the kit")
    a = ap.parse_args(argv)
    kit, out = Path(a.kit), Path(a.out)
    path = kit / "light_kit.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    spec, glass = meta["sun_tracks"], meta["glass"]["mask"]["box"]
    sun_map = cv2.imread(str(kit / meta["sun_map"]["file"])).astype(np.float32) / 255
    sun = sun_map.min(2) < float(meta["sun_map"]["dog_weight"]["area_max_ratio"])
    wanted, done = set(filter(None, (a.ids or "").split(","))), {"sun_tracks": {}, "occlusion_tracks": {}}
    for npz in sorted(Path(a.masks).glob("*_mask.npz")):
        clip = npz.name[:-len("_mask.npz")]
        if wanted and clip not in wanted:
            continue
        m = full(npz)
        for key, folder, track in (("sun_tracks", "sun_tracks", sun_track(m, sun, spec["box"], spec["scale"])),
                                   ("occlusion_tracks", "occlusion", window_track(m, glass))):
            if track is None:
                continue
            n, h, w = track.shape
            data = pack(track, 3, (0, h, n, w, 0)) if key == "sun_tracks" else pack(track, 2, (w, h, n, 0, 0))
            rel = f"textures/{folder}/{clip}.occ"
            for root in [out] + ([kit] if a.write else []):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes(data)
            done[key][clip] = {"file": rel, "width": w, "height": h, "frames": n, "bytes": len(data)}
            if key == "occlusion_tracks":
                done[key][clip]["area_max"] = int((track > 127).reshape(n, -1).sum(1).max())
            print(clip, key, track.shape, len(data), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tracks.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    if a.write:
        spec["tracks"].update(done["sun_tracks"])
        meta["glass"]["occlusion_tracks"].update(done["occlusion_tracks"])
        path.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
