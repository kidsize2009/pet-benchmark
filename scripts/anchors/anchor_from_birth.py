#!/usr/bin/env python3
"""New pose anchor from the still end of an accepted birth clip.

Way of 31 Dec 2026 (Pavel): the animal takes a new pose itself in a Seedance clip
that starts from an accepted frame (tail pose_birth@1). This tool takes the still
end of that clip, registers it to the exact room plate, matches the colour with one
gain per channel (no offset: an offset would lift the black coat) and keeps only the
zone with the animal and its shadow. Everything outside the zone is the plate itself.

  python scripts/anchors/anchor_from_birth.py --take <raw.mp4> --animal mikki --phase night \
      --box 92,1004,372,1142 --seed 230,1100 --out <anchor.png> [--sheet <check.jpg>]

--box   x0,y0,x1,y1 around the animal and its contact shadow, plate coordinates
--seed  one point on the animal's body
Look at the sheet large before any generation: count tails, paws and ears.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def read_all(path):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def register(frame, plate, mask):
    sift = cv2.SIFT_create(6000)
    clahe = cv2.createCLAHE(3, (8, 8))
    gray = lambda x: clahe.apply(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY))
    k1, d1 = sift.detectAndCompute(gray(frame), mask)
    k2, d2 = sift.detectAndCompute(gray(plate), mask)
    good = [a for a, b in cv2.BFMatcher().knnMatch(d1, d2, k=2) if a.distance < .75 * b.distance]
    p = np.float32([k1[a.queryIdx].pt for a in good])
    q = np.float32([k2[a.trainIdx].pt for a in good])
    m, inl = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=1.0, maxIters=5000, confidence=.999)
    keep = inl[:, 0] > 0
    res = np.linalg.norm(p @ m[:, :2].T + m[:, 2] - q, axis=1)[keep]
    return m, int(keep.sum()), float(np.median(res))


def ellipse(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def build(take, plate, box, seed, thr=15, grow=17, feather=8):
    frames = read_all(take)
    if len(frames) < 60:
        raise SystemExit("take is too short")
    x0, y0, x1, y1 = box
    h, w = plate.shape[:2]
    still = [float(np.abs(frames[k + 1].astype(np.float32) - frames[k])[y0:y1, x0:x1].mean())
             for k in range(len(frames) - 25, len(frames) - 1)]
    mask = np.full((h, w), 255, np.uint8)
    mask[max(0, y0 - 20):y1 + 20, max(0, x0 - 20):x1 + 20] = 0
    m, inliers, med = register(frames[-4], plate, mask)
    scale = float(np.hypot(m[0, 0], m[1, 0]))
    if inliers < 150 or abs(scale - 1) > .004 or max(abs(m[0, 2]), abs(m[1, 2])) > 6:
        raise SystemExit(f"registration is not plausible: scale {scale:.4f} shift {m[:, 2]} inliers {inliers}")
    f = np.mean([x.astype(np.float32) for x in frames[-6:-2]], 0)
    if max(abs(m[0, 2]), abs(m[1, 2])) >= .1:
        f = cv2.warpAffine(f, m, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    p = plate.astype(np.float32)
    near = np.zeros((h, w), bool)
    near[max(0, y0 - 140):min(h, y1 + 90), max(0, x0 - 120):min(w, x1 + 120)] = True
    near[y0:y1, x0:x1] = False
    gains = []
    for c in range(3):
        a, b = f[..., c][near], p[..., c][near]
        ok = np.abs(a - b) < 14
        gains.append(float((a[ok] * b[ok]).sum() / (a[ok] ** 2).sum()))
    g = f * np.float32(gains)
    d = (cv2.GaussianBlur(np.abs(g - p).max(2), (0, 0), 3) > thr).astype(np.uint8)
    inside = np.zeros_like(d)
    inside[y0:y1, x0:x1] = 1
    d = cv2.morphologyEx(cv2.morphologyEx(d * inside, cv2.MORPH_CLOSE, ellipse(4)), cv2.MORPH_OPEN, ellipse(2))
    _, lab = cv2.connectedComponents(d)
    if lab[seed[1], seed[0]] == 0:
        raise SystemExit("the seed point is not on the animal")
    core = (lab == lab[seed[1], seed[0]]).astype(np.uint8)
    cnt, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(core, cnt, -1, 1, -1)
    zone = cv2.dilate(core, ellipse(grow))
    alpha = cv2.GaussianBlur(cv2.erode(zone, ellipse(feather)).astype(np.float32), (0, 0), feather / 2)
    alpha = np.clip(alpha, 0, 1) * zone
    out = np.clip(p * (1 - alpha[..., None]) + g * alpha[..., None] + .5, 0, 255).astype(np.uint8)
    info = {"take": take, "frames": len(frames), "still_motion_last_second": round(float(np.mean(still)), 3),
            "scale": round(scale, 5), "shift": [round(float(v), 2) for v in m[:, 2]], "inliers": inliers,
            "median_residual_px": round(med, 2), "gain_bgr": [round(v, 3) for v in gains],
            "zone_px": int((alpha > 0).sum()),
            "outside_max": int(np.abs(out.astype(int) - plate.astype(int))[alpha <= 0].max()),
            "box": list(box), "seed": list(seed)}
    return out, alpha, frames[-4], info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--take", required=True)
    ap.add_argument("--animal", required=True)
    ap.add_argument("--phase", required=True)
    ap.add_argument("--box", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet")
    a = ap.parse_args()
    with open(os.path.join(ROOT, "animals", a.animal, "animal.json"), encoding="utf-8") as fh:
        rel = json.load(fh)["plates"][a.phase]
    plate = cv2.imread(os.path.join(ROOT, rel))
    if plate is None:
        raise SystemExit(f"plate not found: {rel}")
    box, seed = [tuple(int(v) for v in s.split(",")) for s in (a.box, a.seed)]
    out, alpha, raw, info = build(a.take, plate, box, seed)
    if info["outside_max"]:
        raise SystemExit("pixels outside the zone differ from the plate")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cv2.imwrite(a.out, out)
    info["plate"] = rel
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)
    if a.sheet:
        x0, y0, x1, y1 = max(0, box[0] - 50), max(0, box[1] - 50), min(720, box[2] + 50), min(1280, box[3] + 50)
        line = out.copy()
        cnt, _ = cv2.findContours((alpha > .02).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(line, cnt, -1, (0, 255, 0), 1)
        cv2.imwrite(a.sheet, np.hstack([cv2.resize(v[y0:y1, x0:x1], None, fx=2.4, fy=2.4, interpolation=cv2.INTER_CUBIC)
                                        for v in (raw, out, line)]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
