#!/usr/bin/env python3
"""Prepare a Seedance start/end frame so the room matches the animal's pack plate.

One zoom rule (stage 0, 24 Dec 2026):
  Seedance 2.0 enlarges every 720x1280 input by ~1.021 around the centre.
  After that zoom the room must match the TARGET PACK PLATE of that animal.
  - anchor room is at the same scale as the pack plate  -> pre-shrink it (A2)
  - anchor room is already 1/1.021 of the pack plate (Mikki bases) -> send as is
  - anything else -> stop with an error

The tool measures the static room (animal masked out) against the pack plate
with SIFT + partial affine, picks the case itself and writes:
  <out-root>/inputs/<anchor>_prepared.png
  <out-root>/inputs/<anchor>_prepared.json
The JSON records measured scale/shift, the case, transform, both hashes.

The model is the tracked file scripts/anchors/seedance_zoom.json (mean of the
45 takes, f0+f60; the source field records the measurement file). OpenCV (cv2) is a required
installed package; if it is missing the tool stops with the install hint.

Output names include the phase and 8 hex characters of the anchor sha256, so two
anchors with the same basename or one anchor in two phases never collide:
  <out-root>/inputs/<anchor>_<phase>_<sha8>_prepared.png
  <out-root>/inputs/<anchor>_<phase>_<sha8>_prepared.json
The JSON records measured scale/shift, the case, transform, both hashes.

Usage:
  python scripts/anchors/prepare_input.py --anchor <png> --animal mikki --phase day \
      [--out-root out/<run>] [--mask <png>] [--simulate-out <png>]
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SEEDANCE_MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seedance_zoom.json")
SAME_SCALE_TOL = 0.0025
SEND_AS_IS_SCALE_TOL = 0.0012
MAX_RESIDUAL_SHIFT_PX = 0.3
MAX_RESIDUAL_SCALE = 0.0003
CV2_HINT = ("OpenCV (cv2) is required for room measurement. Install it with: "
            "python -m pip install opencv-python-headless")


def _import_cv2():
    try:
        import cv2
        return cv2
    except ImportError as exc:
        raise RuntimeError(CV2_HINT) from exc


def load_passport(animal_id):
    path = os.path.join(ROOT, "animals", animal_id, "animal.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def abs_path(value):
    return value if os.path.isabs(value) else os.path.join(ROOT, value)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seedance_zoom(model_file=SEEDANCE_MODEL_FILE):
    """Tracked measured Seedance 2.0 transform (mean over 45 takes, f0+f60)."""
    with open(model_file, encoding="utf-8") as fh:
        data = json.load(fh)
    for key in ("scale", "shift", "samples", "takes"):
        if key not in data:
            raise RuntimeError(f"{model_file}: missing {key}")
    out = dict(data)
    out["model_file"] = os.path.relpath(model_file, ROOT).replace("\\", "/") if model_file.startswith(ROOT) else model_file
    return out


def compose_input_transform(measured, seedance):
    """Forward affine input->prepared so Seedance(prepared) == plate.

    measured: plate = m * anchor + t_m   (anchor -> plate)
    seedance: frame = s * input  + t_s
    prepared = (plate - t_s) / s = (m/s) * anchor + (t_m - t_s)/s
    """
    m = float(measured["scale"])
    tmx, tmy = measured["shift"]
    s = float(seedance["scale"])
    tsx, tsy = seedance["shift"]
    return {
        "k": m / s,
        "tx": (tmx - tsx) / s,
        "ty": (tmy - tsy) / s,
    }


def classify_case(measured, seedance, transform, simulate=None):
    """Pick one of the two supported cases or return ('error', reason)."""
    m = float(measured["scale"])
    tx, ty = measured["shift"]
    s = float(seedance["scale"])
    tsx, tsy = seedance["shift"]
    # Residual of sending the anchor unchanged through Seedance.
    res_scale = m / s
    res_tx = (tmx := tx) - tsx
    res_ty = (tmy := ty) - tsy
    # Scale difference also moves points around the image centre.
    cx, cy = 359.5, 639.5
    res_dx = res_tx + (m - s) * cx
    res_dy = res_ty + (m - s) * cy
    res_shift = math.hypot(res_dx, res_dy)

    if abs(m - 1.0) <= SAME_SCALE_TOL and math.hypot(tx, ty) <= 1.5:
        return "preshrink", None
    if abs(m - s) <= SEND_AS_IS_SCALE_TOL and res_shift <= MAX_RESIDUAL_SHIFT_PX:
        return "send_as_is", None
    return "error", (
        f"anchor room is neither at the pack plate scale (m={m:.5f}, shift=({tx:+.2f},{ty:+.2f})) "
        f"nor at 1/1.021 of the plate (Seedance rescale check: scale {res_scale:.5f}, "
        f"residual shift {res_shift:.3f} px). Stop and fix the anchor."
    )


def _ellipse_mask(shape, passport):
    """Binary room mask with cushion/animal ellipse and 4 px border removed."""
    import numpy as np
    cv2 = _import_cv2()
    h, w = shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    cushion = passport.get("cushion") or {}
    center = cushion.get("center")
    ellipse = cushion.get("ellipse")
    if center and ellipse:
        cx, cy = center
        rx, ry = ellipse
        cv2.ellipse(mask, (int(round(cx)), int(round(cy + 4))),
                    (int(round(rx + 30)), int(round(ry + 30))), 0, 0, 360, 0, -1)
    mask[:4, :] = 0
    mask[-4:, :] = 0
    mask[:, :4] = 0
    mask[:, -4:] = 0
    return mask


def sift_affine(gray_a, gray_b, mask, cv2):
    import numpy as np
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.03, edgeThreshold=10)
    ka, da = sift.detectAndCompute(gray_a, mask)
    kb, db = sift.detectAndCompute(gray_b, mask)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        raise RuntimeError("not enough SIFT features")
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(da, db, k=2)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)
    if len(good) < 8:
        raise RuntimeError("not enough SIFT matches")
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                         ransacReprojThreshold=2.0,
                                         maxIters=10000, confidence=0.999)
    if M is None:
        raise RuntimeError("affine estimation failed")
    scale = math.hypot(float(M[0, 0]), float(M[1, 0]))
    rot = math.degrees(math.atan2(float(M[1, 0]), float(M[0, 0])))
    shift = [float(M[0, 2]), float(M[1, 2])]
    err = np.linalg.norm((cv2.transform(src, M) - dst).reshape(-1, 2), axis=1)
    inl_mask = inl.ravel().astype(bool)
    rms = float(np.sqrt(np.mean(err[inl_mask] ** 2))) if inl_mask.any() else None
    return {
        "scale": scale,
        "rot": rot,
        "shift": shift,
        "good": len(good),
        "inliers": int(inl.sum()) if inl is not None else 0,
        "rms": rms,
    }


def measure_anchor_vs_plate(anchor_path, plate_path, passport, extra_mask=None):
    """Measure the static room of an anchor against the pack plate.

    The animal is masked out: the cushion/animal ellipse from the passport and
    the frame border are excluded, and a second pass excludes pixels that
    differ from the aligned plate (the animal silhouette) after a first fit.
    """
    import numpy as np
    cv2 = _import_cv2()
    anchor = cv2.imread(abs_path(anchor_path), cv2.IMREAD_COLOR)
    plate = cv2.imread(abs_path(plate_path), cv2.IMREAD_COLOR)
    if anchor is None:
        raise RuntimeError(f"cannot open anchor {anchor_path}")
    if plate is None:
        raise RuntimeError(f"cannot open plate {plate_path}")
    if anchor.shape[:2] != plate.shape[:2]:
        raise RuntimeError(f"size mismatch: anchor {anchor.shape[:2]} vs plate {plate.shape[:2]}")
    ga = cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    mask = _ellipse_mask(anchor.shape, passport)
    if extra_mask:
        em = cv2.imread(abs_path(extra_mask), cv2.IMREAD_GRAYSCALE)
        if em is None or em.shape != mask.shape:
            raise RuntimeError(f"bad mask {extra_mask}")
        mask[em > 0] = 0
    first = sift_affine(ga, gb, mask, cv2)
    # Second pass: mask out the animal pixels (where the aligned anchor differs from plate).
    M = np.float32([[first["scale"], 0, first["shift"][0]],
                    [0, first["scale"], first["shift"][1]]])
    aligned = cv2.warpAffine(anchor, M, (anchor.shape[1], anchor.shape[0]),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    diff = np.abs(aligned.astype(np.float32) - plate.astype(np.float32)).mean(axis=2)
    moving = (diff > 28).astype(np.uint8) * 255
    moving = cv2.dilate(moving, np.ones((9, 9), np.uint8))
    mask2 = mask.copy()
    mask2[moving > 0] = 0
    if cv2.countNonZero(mask2) > 0.5 * cv2.countNonZero(mask):
        second = sift_affine(ga, gb, mask2, cv2)
        second["animal_mask_px"] = int(cv2.countNonZero(moving))
        second["passes"] = 2
        return second
    first["animal_mask_px"] = int(cv2.countNonZero(moving))
    first["passes"] = 1
    return first


def prepare(anchor, animal, phase, out_root=None, mask=None, simulate_out=None, stamp=None):
    import numpy as np
    passport = load_passport(animal)
    plate = (passport.get("plates") or {}).get(phase)
    if not plate:
        raise RuntimeError(f"animal {animal} has no plate for phase {phase}")
    zoom = seedance_zoom()
    measured = measure_anchor_vs_plate(anchor, plate, passport, extra_mask=mask)
    transform = compose_input_transform(measured, zoom)
    case, reason = classify_case(measured, zoom, transform)
    if case == "error":
        raise RuntimeError(reason)
    if out_root is None:
        out_root = os.path.join(ROOT, "out", stamp or "prepared-inputs")
    inputs_dir = os.path.join(out_root, "inputs")
    os.makedirs(inputs_dir, exist_ok=True)
    anchor_hash = sha256_file(abs_path(anchor))
    base = os.path.splitext(os.path.basename(anchor))[0]
    stem = f"{base}_{phase}_{anchor_hash[:8]}_prepared"
    out_png = os.path.join(inputs_dir, f"{stem}.png")
    out_json = os.path.join(inputs_dir, f"{stem}.json")
    cv2 = _import_cv2()
    if case == "send_as_is":
        # Byte-identical copy: no resampling at all.
        shutil.copyfile(abs_path(anchor), out_png)
    else:
        img = cv2.imread(abs_path(anchor), cv2.IMREAD_COLOR)
        M = np.float32([[transform["k"], 0.0, transform["tx"]],
                        [0.0, transform["k"], transform["ty"]]])
        prepared = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                                  flags=cv2.INTER_LANCZOS4,
                                  borderMode=cv2.BORDER_REFLECT_101)
        cv2.imwrite(out_png, prepared)
    sim = None
    if simulate_out:
        sim = simulate_seedance(out_png, zoom, simulate_out, plate, passport)
    meta = {
        "animal": animal,
        "phase": phase,
        "anchor": str(anchor).replace("\\", "/"),
        "anchor_sha256": anchor_hash,
        "anchor_sha8": anchor_hash[:8],
        "prepared_stem": stem,
        "plate": plate,
        "plate_sha256": sha256_file(abs_path(plate)),
        "frame": passport.get("frame"),
        "rule": "after Seedance's 1.021 zoom the room must match the target pack plate",
        "case": case,
        "measured": measured,
        "seedance": zoom,
        "transform": transform,
        "output": os.path.relpath(out_png, ROOT).replace("\\", "/") if out_png.startswith(ROOT) else out_png,
        "output_sha256": sha256_file(out_png),
        "simulation": sim,
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    return meta, out_png, out_json


def simulate_seedance(prepared_path, zoom=None, out_path=None, plate=None, passport=None):
    """Apply the measured Seedance transform to a prepared frame and report residual."""
    import numpy as np
    cv2 = _import_cv2()
    zoom = zoom or seedance_zoom()
    img = cv2.imread(abs_path(prepared_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot open prepared image {prepared_path}")
    M = np.float32([[zoom["scale"], 0.0, zoom["shift"][0]],
                    [0.0, zoom["scale"], zoom["shift"][1]]])
    sim = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                         flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cv2.imwrite(out_path, sim)
    result = {"zoom": zoom}
    if plate:
        pg = cv2.imread(abs_path(plate), cv2.IMREAD_GRAYSCALE)
        sg = cv2.cvtColor(sim, cv2.COLOR_BGR2GRAY)
        mask = _ellipse_mask(sim.shape, passport or {})
        rec = sift_affine(pg, sg, mask, cv2)  # plate -> simulated output
        result.update({
            "residual_scale": rec["scale"],
            "residual_shift": rec["shift"],
            "residual_shift_px": math.hypot(rec["shift"][0], rec["shift"][1]),
            "residual_scale_error": abs(rec["scale"] - 1.0),
            "inliers": rec["inliers"],
            "rms": rec["rms"],
            "target_shift_px": MAX_RESIDUAL_SHIFT_PX,
            "target_scale": MAX_RESIDUAL_SCALE,
            "pass": abs(rec["scale"] - 1.0) <= MAX_RESIDUAL_SCALE
                    and math.hypot(rec["shift"][0], rec["shift"][1]) <= MAX_RESIDUAL_SHIFT_PX,
        })
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--animal", default=os.environ.get("PAWSCREEN_ANIMAL", "mikki"))
    ap.add_argument("--phase", required=True)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--run", default=None)
    ap.add_argument("--mask", default=None)
    ap.add_argument("--simulate-out", default=None)
    ap.add_argument("--print-json", action="store_true")
    args = ap.parse_args(argv)
    try:
        meta, out_png, out_json = prepare(
            args.anchor, args.animal, args.phase,
            out_root=os.path.join(ROOT, "out", args.run) if args.run else args.out_root,
            mask=args.mask, simulate_out=args.simulate_out,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    if args.print_json:
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    else:
        print(f"{meta['case']}: {meta['output']} (measured scale {meta['measured']['scale']:.6f}, "
              f"shift {meta['measured']['shift'][0]:+.2f}/{meta['measured']['shift'][1]:+.2f}; "
              f"sha256 {meta['output_sha256'][:12]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
