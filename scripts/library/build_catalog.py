"""Catalog of every take: pictures, verdict, date, price, is it in the app.

Reads build/library_sync/takes.json (from build_archive_plan.py). Writes
  made/Каталог.html + made/Каталог, картинки/   opens from the archive, a picture opens the video
  made/Каталог.csv                              the same as a table
  phone/index.html                              one file with the pictures inside, no video links (for a claude.ai page)
"""
import base64, csv, glob, html, json, os, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
WORK = "build/library_sync"; MADE = WORK + "/made"; PICS = "Каталог, картинки"; THUMBS = WORK + "/thumbs-v3"
D = json.load(open(WORK + "/takes.json", encoding="utf-8"))
NAMES = json.load(open("scripts/library/names_ru.json", encoding="utf-8"))
FF = shutil.which("ffmpeg") or next(iter(glob.glob("node_modules/ffmpeg-static/ffmpeg*")), "ffmpeg")
os.makedirs(THUMBS, exist_ok=True)


def length(p):
    r = subprocess.run([FF, "-hide_banner", "-i", p], capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    try:
        h, m, s = r.split("Duration: ")[1].split(",")[0].split(":"); return int(h) * 3600 + int(m) * 60 + float(s)
    except Exception:
        return 0.0


def thumb(t):
    """three frames side by side (the lower part of the room, where the dog is)"""
    out = f"{THUMBS}/{t['sha'][:12]}.jpg"; meta = out[:-4] + ".txt"
    if os.path.exists(out) and os.path.exists(meta):
        t["sec"] = float(open(meta).read()); return
    t["sec"] = s = length(t["src"])
    args = [FF, "-v", "error", "-y"]
    for k in (.12, .5, .86):
        args += ["-ss", f"{s * k:.2f}", "-i", t["src"]]
    f = ";".join(f"[{i}:v]scale=200:-2,crop=200:'min(ih,224)':0:'max(0,(ih-224)*0.8)',pad=200:224:0:(oh-ih)/2:black,setsar=1[a{i}]" for i in range(3))
    args += ["-filter_complex", f + ";[a0][a1][a2]hstack=3", "-frames:v", "1", "-q:v", "6", out]
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode:
        print("no picture", t["src"], r.stderr[-200:])
    else:
        open(meta, "w").write(f"{s:.2f}")


rows = D["takes"] + D["extra"]
with ThreadPoolExecutor(4) as ex:
    list(ex.map(thumb, rows))

SECT = [("idle loop", "Петли"), ("episode story", "Привычки и истории"), ("reaction", "Реакции на тебя"),
        ("transition", "Переходы"), ("enter exit", "Входы и уходы"), ("sleep night", "Сон и ночь")]
out = []
for key, title in SECT:
    clips = {}
    for t in D["takes"]:
        if t["type"] in key.split():
            clips.setdefault((t["shelf"], t["id"]), dict(id=t["id"], name=t["name"], takes=[]))["takes"].append(t)
    out.append(dict(title=title, clips=list(clips.values())))
for g in dict.fromkeys(t["group"] for t in D["extra"]):
    out.append(dict(title=g, clips=[dict(id="", name=t["name"], takes=[t]) for t in D["extra"] if t["group"] == g]))


def page(links):
    data = []
    for s in out:
        cl = []
        for c in s["clips"]:
            cl.append([c["id"], c["name"], [[t["sha"][:12], t.get("n", 0), t.get("verdict", ""), 1 if t.get("app") else 0, t["date"],
                       round(t.get("cost") or 0, 2), t.get("comment", ""), round(t["sec"]), t["dst"] if links else ""] for t in c["takes"]]])
        if cl:
            data.append([s["title"], cl])
    T = D["takes"]
    n = lambda v: sum(t["verdict"] == v for t in T)
    p = open("scripts/library/catalog_page.html", encoding="utf-8").read()
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    d = D["date"]
    inside = {} if links else {t["sha"][:12]: base64.b64encode(open(f"{THUMBS}/{t['sha'][:12]}.jpg", "rb").read()).decode() for t in rows}
    for k, v in {"@DATA@": js, "@INSIDE@": json.dumps(inside), "@PICS@": PICS, "@DATE@": f"{d[8:]}.{d[5:7]}.{d[:4]}", "@PACK@": html.escape(D["pack"]),
                 "@CLIPS@": str(len({t["id"] for t in T})), "@TAKES@": str(len(T)), "@GOOD@": str(n("годен")), "@BAD@": str(n("брак")),
                 "@APP@": str(sum(t["app"] for t in T)), "@SUM@": f"{sum(t['cost'] or 0 for t in T):.0f}",
                 "@HINT@": "Нажми на кадры, чтобы открыть видео." if links else "Видео лежат в папке PawScreen на Google Диске."}.items():
        p = p.replace(k, v)
    return p


os.makedirs(f"{MADE}/{PICS}", exist_ok=True); os.makedirs(WORK + "/phone", exist_ok=True)
for t in rows:
    f = f"{THUMBS}/{t['sha'][:12]}.jpg"
    if os.path.exists(f):
        shutil.copyfile(f, f"{MADE}/{PICS}/{t['sha'][:12]}.jpg")
open(f"{MADE}/Каталог.html", "w", encoding="utf-8", newline="\n").write(page(True))
open(f"{WORK}/phone/index.html", "w", encoding="utf-8", newline="\n").write(page(False))
with open(f"{MADE}/Каталог.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["ID", "Название", "Тип", "Дубль", "Вердикт", "В приложении", "Дата", "Секунды", "Цена, $", "Комментарий Павла", "Файл в архиве", "Исходник на компьютере"])
    for t in D["takes"]:
        w.writerow([t["id"], t["name"], NAMES["types"].get(t["type"], t["type"]), t["n"], t["verdict"], "да" if t["app"] else "",
                    t["date"], round(t["sec"]), f"{t['cost'] or 0:.2f}".replace(".", ","), t["comment"], t["dst"], t["src"]])
    for t in D["extra"]:
        w.writerow(["", t["name"], t["group"], "", "", "", t["date"], round(t["sec"]), "", "", t["dst"], t["src"]])
print("catalog:", len(D["takes"]), "takes,", len(D["extra"]), "other clips, phone page",
      round(os.path.getsize(WORK + "/phone/index.html") / 1e6, 1), "MB")
