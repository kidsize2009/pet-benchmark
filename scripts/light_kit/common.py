"""Shared constants and helpers for the PawScreen light kit (mikki_v1)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]


def _accepted_pack() -> Path:
    """The pack named in the passport: silhouettes and sun tracks must come from the clips that the app really plays."""
    with open(REPO_ROOT / "animals" / "mikki" / "animal.json", encoding="utf-8") as fh:
        return REPO_ROOT / (json.load(fh).get("acceptedPack") or "out/exp/e4b_raw_v2/mikki_room_v2_2_4")


PACK = _accepted_pack()
OLD_GRADE = REPO_ROOT / "out" / "packs" / "mikki_room_v2" / "grade"
KIT_DIR = REPO_ROOT / "out" / "light_kit" / "mikki_v1"
TEX_DIR = KIT_DIR / "textures"
OCC_DIR = TEX_DIR / "occlusion"
BUILD = REPO_ROOT / "build" / "light_kit"
SHEETS = BUILD / "sheets"
VIDEOS = BUILD / "video"

W, H, FPS = 720, 1280, 24
NPIX = W * H
FORBIDDEN_CLIPS = {"MK-V-14"}

# The static glass pane mask is built from the day plate geometry (flood fill
# inside the brown window frame).  Its bounding box is the crop box used for
# the occlusion tracks and the glass view textures.
GLASS_BOX = (25, 385, 182, 897)  # x0, y0, x1, y1 (exclusive)


def load_manifest() -> dict:
    with open(PACK / "manifest.json", encoding="utf-8") as fh:
        return json.load(fh)


def load_rgb(path: Path | str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def save_rgb(path: Path | str, arr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), "RGB").save(path)


def save_gray(path: Path | str, arr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), "L").save(path)


def _decode_cmd(path: Path | str, w: int, h: int, indices: list[int] | None = None):
    vf = "scale=in_range=tv:out_range=pc:in_color_matrix=bt709:out_color_matrix=bt709,format=rgb24"
    if indices is not None:
        sel = "+".join(f"eq(n\\,{i})" for i in sorted(set(indices)))
        vf = f"select='{sel}'," + vf
    return [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", vf, "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]


def iter_frames(path: Path | str, w: int, h: int):
    """Yield decoded RGB uint8 frames (one at a time) in BT.709 limited range."""
    proc = subprocess.Popen(_decode_cmd(path, w, h), stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    try:
        nbytes = w * h * 3
        while True:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
    finally:
        proc.stdout.close()
        proc.wait()


def decode_frames_at(path: Path | str, w: int, h: int, indices: list[int]) -> list[np.ndarray]:
    """Decode only the requested frame indices (ascending unique)."""
    want = sorted(set(int(i) for i in indices))
    cmd = _decode_cmd(path, w, h, want)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"decode failed {path}: {proc.stderr.decode('utf8', 'replace')[-400:]}")
    nbytes = w * h * 3
    frames = []
    for k in range(len(want)):
        chunk = proc.stdout[k * nbytes:(k + 1) * nbytes]
        if len(chunk) < nbytes:
            break
        frames.append(np.frombuffer(chunk, dtype=np.uint8).reshape(h, w, 3).copy())
    return frames


def probe_nframes(path: Path | str) -> int:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        return int(proc.stdout.strip())
    except ValueError:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames", "-of", "default=nw=1:nk=1", str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return int(proc.stdout.strip())


def patch_alpha(rect, feather: int) -> np.ndarray:
    x0, y0, x1, y1 = rect
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    inf = 1e9
    dx0 = xs - x0 if x0 > 0 else inf
    dx1 = (x1 - 1) - xs if x1 < W else inf
    dy0 = ys - y0 if y0 > 0 else inf
    dy1 = (y1 - 1) - ys if y1 < H else inf
    d = np.minimum(np.minimum(dx0, dx1), np.minimum(dy0, dy1))
    t = np.clip(d / max(1, feather), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def composite_patch(frame: np.ndarray, meta: dict, plate: np.ndarray | None = None) -> np.ndarray:
    """Composite a decoded patch-clip frame onto its phase plate per APP_SPEC."""
    if meta.get("mode") != "patch":
        return frame
    if plate is None:
        plate = load_rgb(PACK / meta["patch"]["plate"])
    x0, y0, x1, y1 = meta["patch"]["rect"]
    a = patch_alpha(meta["patch"]["rect"], int(meta["patch"].get("feather", 0)))[..., None]
    out = plate.copy()
    p = frame.astype(np.float32)
    base = plate[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(np.rint(base * (1.0 - a) + p * a), 0, 255).astype(np.uint8)
    return out


def decode_clip_frame(meta: dict, index: int, plate: np.ndarray | None = None) -> np.ndarray:
    """Decode one frame of a clip, compositing patch clips onto the plate."""
    path = PACK / meta["file"]
    if meta.get("mode") == "patch":
        x0, y0, x1, y1 = meta["patch"]["rect"]
        fr = decode_frames_at(path, x1 - x0, y1 - y0, [index])[0]
        return composite_patch(fr, meta, plate)
    return decode_frames_at(path, W, H, [index])[0]


def decode_clip_frames_at(meta: dict, indices: list[int], plate: np.ndarray | None = None) -> list[np.ndarray]:
    """Decode sampled frames of a clip (patch composited on its plate)."""
    path = PACK / meta["file"]
    if meta.get("mode") == "patch":
        x0, y0, x1, y1 = meta["patch"]["rect"]
        frames = decode_frames_at(path, x1 - x0, y1 - y0, indices)
        return [composite_patch(fr, meta, plate) for fr in frames]
    return decode_frames_at(path, W, H, indices)


def frame_indices_for(nframes: int) -> list[int]:
    last = max(0, nframes - 1)
    return sorted(set([0, nframes // 4, nframes // 2, (3 * nframes) // 4, last]))


def glass_mask_v2() -> np.ndarray:
    """The accepted vector glass mask (made by glass_mask_v2.py)."""
    return np.asarray(Image.open(Path(__file__).parent / "data" / "glass_mask_v2.png").convert("L"), dtype=np.uint8)


def build_glass_masks(day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (binary panes-only mask, antialiased uint8 mask).

    Geometry comes from the brown frame outline of the day plate: flood the
    non-frame from the image border, the enclosed non-frame regions inside the
    window box are the glass panes (frame, mullions and transoms stay out).
    Anti-aliasing is one box-blur pixel multiplied by the binary mask, so the
    frame and bars remain exactly zero.
    """
    r, g, b = day[:, :, 0].astype(np.int16), day[:, :, 1].astype(np.int16), day[:, :, 2].astype(np.int16)
    lum = day.astype(np.float32).mean(axis=2)
    frame = ((((r > g + 8) & (r > b + 24) & (lum < 215)) | (lum < 95)).astype(np.uint8))
    frame_d = cv2.dilate(frame, np.ones((3, 3), np.uint8), iterations=1)
    outside = (1 - frame_d).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(outside, connectivity=8)
    border = set(lbl[0, :].tolist() + lbl[-1, :].tolist() +
                 lbl[:, 0].tolist() + lbl[:, -1].tolist())
    binary = np.zeros((H, W), dtype=bool)
    for i in range(1, n):
        if i in border:
            continue
        x, y, w, h, area = stats[i]
        if area < 100:
            continue
        if x < 20 or x + w > 190 or y < 380 or y + h > 900:
            continue
        binary |= (lbl == i)
    # Clean tiny isolated specks and fill holes smaller than 4 px.
    b8 = binary.astype(np.uint8)
    n2, lbl2, stats2, _ = cv2.connectedComponentsWithStats(b8, connectivity=8)
    clean = np.zeros_like(binary)
    for i in range(1, n2):
        if stats2[i, cv2.CC_STAT_AREA] >= 150:
            clean |= (lbl2 == i)
    inv = (~clean).astype(np.uint8)
    n3, lbl3, stats3, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    for i in range(1, n3):
        if stats3[i, cv2.CC_STAT_AREA] < 40:
            clean |= (lbl3 == i)
    blur = cv2.blur(clean.astype(np.float32), (3, 3))
    alpha = np.clip(blur, 0.0, 1.0) * clean.astype(np.float32)
    return clean, np.rint(alpha * 255.0).astype(np.uint8)


def sRGB_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_sRGB(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def ffmpeg_encode_video(frames, out_path: Path | str, w: int = W, h: int = H, fps: int = FPS):
    """Pipe RGB24 frames to H.264 BT.709 limited-range mp4."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv", "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg encode failed: {out_path}")
