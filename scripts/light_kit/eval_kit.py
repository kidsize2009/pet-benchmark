"""Final honest evaluation of the built kit (encoded light maps, renderer math)."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import common as C
from . import fit_looks as F
from . import render as R


def main(workers: int = 4):
    kit = R.Kit(C.KIT_DIR)
    # warm caches so worker threads only read decoded arrays
    d0 = list(kit.decode_frames("MK-S-01", [0]))[0][1]
    for look in ("day", "morning", "evening", "dusk", "lamp", "night"):
        kit.render_look("MK-S-01", 0, d0, look, "clear")
    manifest = C.load_manifest()
    bases = F.clip_pairs(manifest)
    plates = {p: C.load_rgb(C.PACK / f"bg_{p}.png") for p in ("day", "morning", "evening", "night")}
    alpha = kit.glass
    results = {}

    def eval_one(args):
        phase, base, pair = args
        dm, tm = pair["day"], pair[phase]
        bg_day = plates["day"]
        bg_tgt = plates[phase]
        n = min(C.probe_nframes(C.PACK / dm["file"]), C.probe_nframes(C.PACK / tm["file"]))
        indices = C.frame_indices_for(n)
        dfs, tfs = F.load_pair_frames(dm, tm, indices, plates)
        sums = {"room": 0.0, "dog": 0.0, "glass": 0.0}
        cnts = {"room": 0, "dog": 0, "glass": 0}
        for fi, d, t in zip(indices, dfs, tfs):
            glass, dog, room = F.masks_for(d, t, bg_day, bg_tgt, alpha)
            out = kit.render_look(base, fi, d, phase, "clear")
            err = np.abs(out.astype(np.float32) - t.astype(np.float32)).mean(axis=2)
            for name, m in (("room", room), ("dog", dog), ("glass", glass & ~dog)):
                if m.any():
                    sums[name] += float(err[m].sum())
                    cnts[name] += int(m.sum())
        row = {"id": base, "mode_day": dm.get("mode"), "mode_tgt": tm.get("mode"),
               "disabled": bool(dm.get("disabled")), "frames": len(indices)}
        for name in ("room", "dog", "glass"):
            row[name] = round(sums[name] / cnts[name], 3) if cnts[name] else None
        return row

    for phase in ("evening", "morning"):
        fit_set = set(F.FIT_CLIPS)
        test = [b for b in sorted(bases) if "day" in bases[b] and phase in bases[b] and b not in fit_set]
        t0 = time.time()
        tasks = [(phase, b, bases[b]) for b in test]
        rows = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for k, row in enumerate(ex.map(eval_one, tasks)):
                rows.append(row)
                if k % 20 == 0:
                    print(f"  [{phase}] {k+1}/{len(tasks)} {time.time()-t0:.1f}s", flush=True)
        def agg(name):
            vals = [r[name] for r in rows if r[name] is not None]
            return round(float(np.mean(vals)), 3) if vals else None
        def worst(name):
            return sorted([r for r in rows if r[name] is not None],
                          key=lambda r: r[name], reverse=True)[:10]
        res = {"phase": phase, "tested": len(rows),
               "mean": {k: agg(k) for k in ("room", "dog", "glass")},
               "worst": {k: worst(k) for k in ("room", "dog", "glass")},
               "rows": rows}
        results[phase] = res
        print(phase, "FINAL KIT mean", res["mean"], "tested", len(rows), flush=True)
        print(" worst room", [(r["id"], r["room"]) for r in res["worst"]["room"]])
        print(" worst dog", [(r["id"], r["dog"]) for r in res["worst"]["dog"]])
    C.BUILD.joinpath("eval_final.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
