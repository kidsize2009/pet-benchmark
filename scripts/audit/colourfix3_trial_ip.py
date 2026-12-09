#!/usr/bin/env python
"""Extra trial: equalise I/P/B quality to reduce the decoded end-vs-body gate."""
import argparse
import json
import os

import numpy as np

import colourfix3_common as C3
import colourfix3_trial as T

EXTRA = "ipratio=1.0:pbratio=1.0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chromas", default="-9")
    ap.add_argument("--crfs", default="19,20")
    ap.add_argument("--extra", default=EXTRA)
    args = ap.parse_args()
    T._CLIPS = {c["stem"]: c for c in C3.clip_list()}
    clips = T.trial_clips()
    chromas = [int(x) for x in args.chromas.split(",")]
    crfs = [int(x) for x in args.crfs.split(",")]
    settings = [(c, r) for c in chromas for r in crfs]
    builds = C3.load_build2()
    masks = C3.zones()
    dog_cache = {}
    for idx, stem in enumerate(clips, 1):
        rec = builds[stem]
        c = T.clips_by_stem()[stem]
        n = int(c["frames"])
        static = C3.load_static(stem)
        off_img, _, _, _ = C3.offset_map_for(rec, static, masks, dog_cache)
        a_s = C3.anchor_for(rec["phase"], rec.get("poseStart"), {})
        a_e = C3.anchor_for(rec["phase"], rec.get("poseEnd"), {})
        procs, tmps = [], []
        for chroma, crf in settings:
            sname = T.setting_name(chroma, crf) + "_ip"
            outdir = os.path.join(C3.WORK3, "trial_ip", sname)
            os.makedirs(outdir, exist_ok=True)
            tmp = os.path.join(outdir, stem + ".tmp.mp4")
            params = f"chroma-qp-offset={chroma}:aq-mode=3:{args.extra}"
            procs.append(C3.start_encoder(tmp, crf, params))
            tmps.append((os.path.join(outdir, stem + ".mp4"), tmp))
        t = 0
        for frame in C3.C2.decode_rgb(c["path"]):
            f = frame.astype(np.float32) + off_img
            np.clip(f, 0, 255, out=f)
            w = C3.C2.bookend_weight(t, n)
            if w > 0:
                tgt = a_s if t < C3.RAMP else a_e
                f = f * (1.0 - w) + tgt * w
            out = np.clip(np.rint(f), 0, 255).astype(np.uint8)
            raw = np.ascontiguousarray(out, np.uint8).tobytes()
            for p in procs:
                p.stdin.write(raw)
            t += 1
        for p, (out, tmp) in zip(procs, tmps):
            C3.finish_encoder(p, out, tmp)
        print(idx, "/", len(clips), stem, flush=True)

    rows = {}
    for chroma, crf in settings:
        sname = T.setting_name(chroma, crf) + "_ip"
        outdir = os.path.join(C3.WORK3, "trial_ip", sname)
        per, frames = {}, {}
        for stem in clips:
            rec = builds[stem]
            c = T.clips_by_stem()[stem]
            path = os.path.join(outdir, stem + ".mp4")
            res = T.measure(path, int(c["frames"]), C3.load_static(stem), masks, dog_cache, rec)
            res.pop("frame_bytes")
            frames[stem] = (res.pop("first"), res.pop("last"))
            per[stem] = {
                "gate": round(res["gate"]["value"], 4),
                "wrap": round(res["wrap"]["value"], 4),
                "bytes": os.path.getsize(path),
            }
        gates = [r["gate"] for r in per.values()]
        wraps = [per[s]["wrap"] for s in clips if builds[s].get("poseStart") == builds[s].get("poseEnd")]
        pmax = T.pair_max(clips, frames)
        rows[sname] = {
            "chroma_qp_offset": chroma,
            "crf": crf,
            "gate_median": round(float(np.median(gates)), 4),
            "gate_p90": round(float(np.percentile(gates, 90)), 4),
            "gate_max": round(float(np.max(gates)), 4),
            "wrap_max": round(float(max(wraps)), 4),
            "pair": pmax,
            "bytes": sum(r["bytes"] for r in per.values()),
            "clips": per,
        }
        print(sname, rows[sname]["gate_median"], rows[sname]["gate_p90"], rows[sname]["wrap_max"],
              pmax["value"], f"{rows[sname]['bytes']/1e6:.1f}MB", flush=True)
    out = os.path.join(C3.WORK3, "trial_ip", "trials_ip.json")
    C3.save_json(out, {"clips": clips, "extra": args.extra, "settings": rows,
                       "projected": {k: round(v["bytes"] / len(clips) * 221) for k, v in rows.items()}})
    print("wrote", out)


if __name__ == "__main__":
    main()
