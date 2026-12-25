"""Extract check_takes metric tables for rated Mikki library takes (B2)."""
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "pack_v2"))

OUT_DIR = os.path.join(ROOT, "build", "stage0_part2", "check_calib")
ALL_METRICS = os.path.join(OUT_DIR, "all_metrics.json")


def build_jobs():
    import check_takes as CT
    pp = CT._load_passport("mikki")
    entries, takes = CT._library_index()
    jobs = []
    seen = set()
    for (animal, stem), (entry, take) in sorted(takes.items()):
        if animal != "mikki":
            continue
        v = (take.get("verdict") or "").strip()
        if v in ("годен", "с оговоркой"):
            label = "accepted"
        elif v in ("брак", "не берём", "не берем"):
            label = "rejected"
        else:
            continue
        fp = take.get("file") or ""
        if not fp:
            continue
        fp = fp if os.path.isabs(fp) else os.path.join(ROOT, fp)
        if not os.path.exists(fp):
            continue
        real = os.path.realpath(fp)
        if real in seen:
            continue
        seen.add(real)
        meta = CT._meta_from_library(entry, take, pp)
        meta.update({"take": stem, "file": fp})
        jobs.append({"take": stem, "file": fp, "label": label,
                     "verdict": v, "entry_id": entry.get("id"),
                     "defects": take.get("defects") or [],
                     "note": take.get("note") or "",
                     "meta": meta})
    return jobs


def worker(job):
    import check_takes as CT
    pp = CT._load_passport("mikki")
    try:
        m = CT.compute_metrics(job["file"], job["meta"], pp)
        return {"job": job, "metrics": m, "error": None}
    except Exception as exc:
        return {"job": job, "metrics": None, "error": repr(exc)}


PARTIAL = os.path.join(OUT_DIR, "all_metrics.partial.json")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs = build_jobs()
    print("jobs", len(jobs), "accepted", sum(j["label"] == "accepted" for j in jobs),
          "rejected", sum(j["label"] == "rejected" for j in jobs), flush=True)
    results = []
    done = set()
    if os.path.exists(PARTIAL):
        try:
            old = json.load(open(PARTIAL, encoding="utf8"))
            results = old
            done = {r["job"]["file"] for r in results}
            print("resume", len(results), flush=True)
        except Exception:
            results = []
    todo = [j for j in jobs if j["file"] not in done]
    t0 = time.time()
    workers = int(os.environ.get("CALIB_WORKERS", "4"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(worker, j): j for j in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            tmp = PARTIAL + ".tmp"
            json.dump(results, open(tmp, "w", encoding="utf8"), ensure_ascii=False)
            os.replace(tmp, PARTIAL)
            if i % 5 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    results.sort(key=lambda r: (r["job"]["label"], r["job"]["take"]))
    json.dump(results, open(ALL_METRICS, "w", encoding="utf8"), ensure_ascii=False)
    print("wrote", ALL_METRICS, "errors", sum(1 for r in results if r["error"]))
    for r in results:
        if r["error"]:
            print(" ERR", r["job"]["take"], r["error"][:160])


if __name__ == "__main__":
    main()
