"""Frames of a pack as the app shows them: patch clips on their room plate."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class Pack:
    """One or more pack folders (a full pack, or the base and plus halves of the split)."""

    def __init__(self, folders):
        self.folders = [Path(f) for f in folders]
        self.clips = []                                  # (folder, entry)
        for folder in self.folders:
            files = [p for p in (folder / "manifest.json", folder / "manifest_plus.json") if p.exists()]
            if not files:
                raise SystemExit(f"no manifest in {folder}")
            for file in files:
                data = json.loads(file.read_text(encoding="utf-8"))
                self.clips += [(folder, c) for c in data["clips"] if not c.get("disabled")]
        self._plates = {}

    def plate(self, name: str) -> np.ndarray:
        if name not in self._plates:
            path = next((f / name for f in self.folders if (f / name).exists()), None)
            if path is None:
                raise SystemExit(f"room plate {name} is in none of the folders")
            self._plates[name] = cv2.imread(str(path)).astype(np.float32)
        return self._plates[name]

    def frames(self, folder: Path, clip: dict, wanted=None):
        """Yield (index, BGR uint8 720x1280); wanted = a set of indices or None for all."""
        video = cv2.VideoCapture(str(folder / clip["file"]))
        alpha = plate = rect = None
        if clip.get("mode") == "patch":
            patch = clip["patch"]
            plate, rect = self.plate(patch["plate"]), patch["rect"]
            alpha = feather(rect, float(patch.get("feather", 32)), plate.shape)
        index = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if wanted is None or index in wanted:
                if rect is not None:
                    x0, y0, x1, y1 = rect
                    full = plate.copy()
                    full[y0:y1, x0:x1] += alpha * (frame.astype(np.float32) - full[y0:y1, x0:x1])
                    frame = np.rint(full).astype(np.uint8)
                yield index, frame
            index += 1
        video.release()

    def ends(self, folder: Path, clip: dict) -> tuple[np.ndarray, np.ndarray]:
        first = last = None
        video = cv2.VideoCapture(str(folder / clip["file"]))
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        video.release()
        for i, frame in self.frames(folder, clip, {0, count - 2, count - 1}):
            first = frame if i == 0 else first
            last = frame
        return first, last


def feather(rect, width: float, shape) -> np.ndarray:
    """Opacity of a patch: smoothstep on inner edges, solid on the border of the picture."""
    x0, y0, x1, y1 = rect
    h, w = shape[:2]
    xs, ys = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    far = np.full(xs.shape, 1e9)
    dx = np.minimum(xs - x0 if x0 > 0 else far, x1 - 1 - xs if x1 < w else far)
    dy = np.minimum(ys - y0 if y0 > 0 else far, y1 - 1 - ys if y1 < h else far)
    t = np.clip(np.minimum(dx, dy) / width, 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)[..., None]
