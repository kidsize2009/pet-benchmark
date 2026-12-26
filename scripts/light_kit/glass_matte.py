"""Soft dog mattes for the glass box (track format 2).

The first tracks were hard 1-bit masks clipped to the old pane mask, so a new
view behind the glass showed a bright rim and thin lines across the dog where
the window bars are.  Here the matte covers the whole box, has soft edges, and
the view is exchanged by difference:

    dog = clamp(lit_frame - (1 - matte) * lit_day_plate, 0, 255 * matte)
    out = mix(lit_frame, dog + (1 - matte) * view, glass)

so a half-covered edge pixel loses only its share of the old view, and codec
noise on the old view disappears with it.

Track file: the same 14-byte header as version 1 with version=2 (b"POCC", u8 version,
u8 w, u16 h, frames, flags, 0), then zlib of w*h bytes per frame (matte 0..255 in
16 steps, multiples of 17), XOR delta to the previous frame.
"""
from __future__ import annotations

import json
import struct
import sys
import zlib

import cv2
import numpy as np

from . import common as C
from . import scan_occlusion as S

X0, Y0, X1, Y1 = C.GLASS_BOX
BW, BH = X1 - X0, Y1 - Y0
CLIPS = ["MK-S-19", "MK-G-08", "MK-H-09", "MK-H-09-2x-all", "MK-G-09", "MK-H-03", "MK-S-41", "MK-V-10", "MK-S-63", "MK-S-54"]


def box_frames(meta: dict, bg: np.ndarray):
    """Yield the glass box of every composited day frame (uint8 RGB)."""
    path = C.PACK / meta["file"]
    base = bg[Y0:Y1, X0:X1]
    if meta.get("mode") != "patch":
        for fr in C.iter_frames(path, C.W, C.H):
            yield fr[Y0:Y1, X0:X1].copy()
        return
    rx0, ry0, rx1, ry1 = meta["patch"]["rect"]
    f = float(meta["patch"]["feather"])
    xs, ys = np.meshgrid(np.arange(X0, X1), np.arange(Y0, Y1))
    dx = np.minimum(xs - rx0 if rx0 > 0 else 1e9, (rx1 - 1) - xs if rx1 < C.W else 1e9)
    dy = np.minimum(ys - ry0 if ry0 > 0 else 1e9, (ry1 - 1) - ys if ry1 < C.H else 1e9)
    t = np.clip(np.minimum(dx, dy) / f, 0, 1)
    a = (t * t * (3 - 2 * t)).astype(np.float32)[..., None]
    for fr in C.iter_frames(path, rx1 - rx0, ry1 - ry0):
        full = base.copy()
        ax0, ay0, ax1, ay1 = max(rx0, X0), max(ry0, Y0), min(rx1, X1), min(ry1, Y1)
        full[ay0 - Y0:ay1 - Y0, ax0 - X0:ax1 - X0] = fr[ay0 - ry0:ay1 - ry0, ax0 - rx0:ax1 - rx0]
        yield np.rint(base + a * (full.astype(np.float32) - base)).astype(np.uint8)


def core_mask(frame: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Dog pixels: clearly darker than the plate, or tan. The pale halo that the
    video codec leaves on the sky and grass around him is neither."""
    f, b = frame.astype(np.float32), base.astype(np.float32)
    w = np.array([0.299, 0.587, 0.114], np.float32)
    dark = (f @ w) < 0.70 * (b @ w)
    tan = (f[..., 0] - f[..., 1]) - (b[..., 0] - b[..., 1]) > 18
    green = lambda c: c[..., 1] - 0.5 * (c[..., 0] + c[..., 2])
    grey = (green(b) > 18) & (green(f) < 0.45 * green(b)) & ((f @ w) < 0.95 * (b @ w))
    raw = (np.max(cv2.absdiff(frame, base), axis=2) > 32) & (dark | tan | grey)
    raw = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    n, lbl, st, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    out = np.zeros_like(raw)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 60:
            out |= lbl == i
    # eyes, collar studs and highlights are small holes; a gap where the view
    # shows through is larger and stays open
    n, lbl, st, _ = cv2.connectedComponentsWithStats((~out).astype(np.uint8), connectivity=4)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] <= 160:
            out |= lbl == i
    return out


def soft(frame: np.ndarray, base: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Matte 0..1: solid inside, projected colour mix in a 5 px edge band."""
    if not core.any():
        return np.zeros(core.shape, np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    inner = cv2.erode(core.astype(np.uint8), k, borderValue=1) > 0
    outer = cv2.dilate(core.astype(np.uint8), k) > 0
    a = inner.astype(np.float32)
    band = outer & ~inner
    if not inner.any():
        return core.astype(np.float32)
    _, lab = cv2.distanceTransformWithLabels((~inner).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(inner)
    look = np.zeros((lab.max() + 1, 3), np.float32)
    look[lab[ys, xs]] = cv2.blur(frame, (3, 3))[ys, xs]
    dog = look[lab]
    b = base.astype(np.float32)
    v = dog - b
    den = (v * v).sum(2)
    mix = ((frame.astype(np.float32) - b) * v).sum(2) / np.maximum(den, 1.0)
    mix = np.where(den > 35.0 ** 2, np.clip(mix, 0, 1), core.astype(np.float32))
    a[band] = mix[band]
    # codec noise next to the dog must not leave a veil of the old view
    a = cv2.GaussianBlur(a, (0, 0), 0.7)
    a = np.clip((a - 0.22) / 0.76, 0, 1)
    return a


def build(meta: dict, bg: np.ndarray) -> np.ndarray:
    base = bg[Y0:Y1, X0:X1]
    frames = list(box_frames(meta, bg))
    cores = np.stack([core_mask(f, base) for f in frames])
    n = len(cores)
    maj = np.stack([(cores[max(0, i - 1)].astype(np.uint8) + cores[i] + cores[min(n - 1, i + 1)]) >= 2 for i in range(n)])
    return np.stack([np.rint(soft(frames[i], base, maj[i]) * 15).astype(np.uint8) * 17 for i in range(n)])


def encode(m: np.ndarray) -> bytes:
    d = m.copy()
    d[1:] ^= m[:-1]
    return b"POCC" + struct.pack("<BBHHHH", 2, BW, BH, len(m), 0, 0) + zlib.compress(d.tobytes(), 9)


def decode(data: bytes) -> np.ndarray:
    ver, w, h, n, _, _ = struct.unpack("<BBHHHH", data[4:14])
    assert data[:4] == b"POCC" and ver == 2, "not a soft track"
    return np.bitwise_xor.accumulate(np.frombuffer(zlib.decompress(data[14:]), np.uint8).reshape(n, h, w), axis=0)


FORMAT = {
    "magic": "POCC", "version": 2,
    "header": "4s magic, u8 version, u8 width, u16 height, u16 frames, u16 flags, u16 reserved",
    "payload": "zlib(width*height bytes per frame, dog matte 0..255 in steps of 17, XOR delta from previous frame; frame -1 = 0)",
}
COMPOSITE = ("m = matte (or 1/0 from dog_mask when the clip has no track); plate = day_plate through the same look; "
             "dog = clamp(room_rgb - (1-m)*plate, 0, 255*m); rgb = mix(room_rgb, dog + (1-m)*view_rgb, mask/255)")


def track_meta(cid: str, m: np.ndarray, size: int) -> dict:
    return {"file": f"textures/occlusion/{cid}.occ", "width": BW, "height": BH, "frames": len(m),
            "bytes": size, "area_max": int((m > 127).reshape(len(m), -1).sum(1).max())}


def main(clips: list[str] | None = None) -> None:
    """Rebuild the tracks and enter them, with the v2 glass mask, in the kit."""
    kit_path = C.KIT_DIR / "light_kit.json"
    kit = json.loads(kit_path.read_text(encoding="utf-8"))
    man = {c["id"]: c for c in C.load_manifest()["clips"]}
    bg = C.load_rgb(C.PACK / "bg_day.png")
    for cid in clips or CLIPS:
        m = build(man[cid + "__day"], bg)
        data = encode(m)
        assert (decode(data) == m).all()
        out = C.OCC_DIR / f"{cid}.occ"
        out.write_bytes(data)
        kit["glass"]["occlusion_tracks"][cid] = track_meta(cid, m, len(data))
        print(cid, m.shape, len(data))
    kit["glass"]["occlusion_format"] = FORMAT
    kit["glass"]["composite"] = COMPOSITE
    mask = C.glass_mask_v2()
    C.save_gray(C.TEX_DIR / "glass_mask.png", mask)
    kit["glass"]["mask"]["binary_area_px"] = int((mask > 127).sum())
    kit_path.write_text(json.dumps(kit, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
