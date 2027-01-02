"""Plan the PawScreen archive (Google Drive) from the prompt library.

Reads the library, the raw takes, the key pictures, the packs and the store
pictures. Writes only under build/library_sync/:
  plan.csv     src ; dst ; bytes ; sha256   (what SYNC_ARCHIVE.bat copies)
  made/        files made here: the catalog, its pictures, one text card per clip
  takes.json   every take with its verdict and its path in the archive
Nothing in out/ is moved or changed: the pack scripts use those paths.

Run from any folder:  python scripts/library/build_archive_plan.py
Then double-click     scripts/library/SYNC_ARCHIVE.bat
"""
import csv, datetime as dt, glob, hashlib, json, os, re, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
WORK = "build/library_sync"
MADE = WORK + "/made"
CACHE = WORK + "/sha_cache.json"
IMG = (".png", ".jpg", ".jpeg", ".webp")
VID = (".mp4", ".webm", ".mov")
NAMES = json.load(open("scripts/library/names_ru.json", encoding="utf-8"))
ANIMALS = {"mikki": "Mikki"}          # folder in prompts/library -> name on the shelf

D_TAKES, D_CHAR, D_PACKS = "01 Дубли", "02 Персонажи и комната", "03 Готовые паки"
D_PETS, D_STORE, D_AQUA = "04 Питомцы", "05 Магазин и реклама", "06 Аквариум, проба"
DROP = "/_to_delete/"

# Raw videos outside the library: folder -> shelf name. Duplicates are skipped by hash.
PROBES = [
    ("out/armchair-sleep-test/raw", "Сон на кресле, исходник"),
    ("out/episode-test/raw", "Первые привычки, старая комната"),
    ("out/seam-test/raw", "Первые переходы, старая комната"),
    ("out/loop-test/raw", "Первые петли, Kling и Seedance"),
    ("out/hub-test/bakeoff/raw", "Сравнение моделей"),
    ("out/quality-q1/takes", "Проба качества 1080p"),
    ("out/base-pack/b3-fix/h09", "Столбик, проба скорости"),
    ("out/base-pack/b4/seedance/side-sleep-seedance/raw", "Сон на боку, пробы"),
    ("out/base-pack/b6/poses/raw", "Позы у окна, двери и миски"),
    ("out/base-pack/b6/poses/retake/raw", "Позы у миски, пересъёмка"),
    ("out/base-pack/b7/poses/raw", "Поза с игрушкой"),
    ("out/base-pack/b7/retakes/raw", "Уходы и входы из сюрпризов"),
    ("out/onb-hero/raw", "Знакомство, исходники"),
]
M = D_CHAR + "/Mikki/"
R = D_CHAR + "/Комната/"
# Pictures: folder -> shelf folder (only the files of that folder; duplicates are skipped)
STILLS = [
    ("out/taksa2-base", M + "1 Портрет и первые позы"), ("out/taksa2-base/poses", M + "1 Портрет и первые позы/позы"),
    ("out/base-v2", M + "2 Позы S18"), ("out/base-v2/poses", M + "2 Позы S18/позы"),
    ("out/room-v2", R + "Комната 2, варианты"),
    ("out/room-v2/_scratch/raw", R + "Комната 2, варианты/исходники"),
    ("out/room-v2/plates", R + "Утро, день, вечер, ночь"), ("out/room-v2/plates/raw", R + "Утро, день, вечер, ночь/исходники"),
    ("out/light_kit/weather_rooms", R + "Погода"), ("out/light_kit/weather_rooms/raw", R + "Погода/исходники"),
    ("out/light_kit/room_nosun", R + "Без солнца"), ("out/light_kit/room_nosun/raw", R + "Без солнца/исходники"),
    ("out/room-v2/bases", M + "3 Опорные кадры/комната 2"),
]
STILLS += [(f"out/base-pack/{b}/bookend/canon", M + f"3 Опорные кадры/партия {b}, канон")
           for b in ("b1", "b2", "b3", "b3-fix", "b4", "b5", "b6", "b7")]
STILLS += [
    ("out/base-pack/b4/canon", M + "3 Опорные кадры/партия b4, канон"), ("out/base-pack/b4/poses", M + "3 Опорные кадры/партия b4, позы"),
    ("out/base-pack/b6/poses", M + "3 Опорные кадры/партия b6, позы"), ("out/base-pack/b6/poses/retake", M + "3 Опорные кадры/партия b6, позы"),
    ("out/base-pack/b7/poses", M + "3 Опорные кадры/партия b7, позы"),
    ("out/retakes-0138/anchors", M + "3 Опорные кадры/пересъёмка 0138"),
    ("out/onb-hero/anchors", M + "3 Опорные кадры/знакомство"), ("out/onb-hero/anchors/orig2k", M + "3 Опорные кадры/знакомство/2k"),
    ("out/onb-hero/anchors/raw720", M + "3 Опорные кадры/знакомство/720"),
]
STILLS += [(f"out/loops-20/{a}", M + "3 Опорные кадры/петли-20/" + a.replace("/", " "))
           for a in ("anchors", "anchors3", "anchors3b", "anchors3c", "anchors3c/generated", "anchors3d", "anchors3d/generated",
                     "anchors3e", "anchors3f", "anchors4c", "anchors4d", "anchors4d_seedance", "anchors4e", "anchors4f",
                     "bookend4d/canon", "bookend4e/canon", "bookend4f/canon")]
NOT_STILL = re.compile(r"(sheet|review|annotated|_zoom|paws_check|contact|guides|debug|mask)", re.I)
TREES = [   # whole folders, as they are
    ("out/cards/raw", D_PETS + "/Собаки/как сняли"), ("out/cards/master", D_PETS + "/Собаки/готовые"),
    ("out/cards-cats/raw", D_PETS + "/Кошки/как сняли"), ("out/cards-cats/master", D_PETS + "/Кошки/готовые"),
    ("inputs/breeds", D_PETS + "/Собаки/портреты"), ("inputs/cats", D_PETS + "/Кошки/портреты"),
    ("out/store", D_STORE),
    ("inputs/aquarium", D_AQUA + "/портреты"), ("out/aquarium-proto/base", D_AQUA + "/опорные кадры"),
    ("out/aquarium-proto/clips", D_AQUA + "/ролики"), ("out/aquarium-proto/matte", D_AQUA + "/ролики без фона"),
    ("out/aquarium-proto/preview", D_AQUA + "/как выглядит"),
    ("out/light_kit/weather_loops/raw", R + "Погода/ролики дождя и снега"),
]
FILES = [("inputs/taksa2.jpeg", M + "1 Портрет и первые позы/Mikki, исходное фото.jpeg"),
         ("out/taksa2-base/character.md", M + "1 Портрет и первые позы/описание персонажа, первое.txt"),
         ("out/base-v2/character.md", M + "2 Позы S18/описание персонажа.txt"),
         ("out/cards/cards.json", D_PETS + "/Собаки/карточки.json"), ("out/cards-cats/cats.json", D_PETS + "/Кошки/карточки.json")]
PACKS = [("out/exp/e4b_raw_v2/mikki_room_v2_3_0", "Mikki 0.1.38, пак 2.3.0")]     # the last one is in the app

os.makedirs(MADE, exist_ok=True)
cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}


def sha(p):
    st = os.stat(p); key = f"{st.st_size}:{int(st.st_mtime)}"
    c = cache.get(p)
    if c and c[0] == key:
        return c[1]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    cache[p] = [key, h.hexdigest()]
    return cache[p][1]


def safe(s, n=90):
    s = re.sub(r'[<>:"/\\|?*\[\]\x00-\x1f]', " ", s)
    return re.sub(r"\s+", " ", s).strip(" .")[:n].strip(" .")


# Early takes point at the processed copy; the archive keeps the raw file
RAW_OF = [("out/episode-test/bookend/clips/", "out/episode-test/raw/"), ("out/loop-test/clips/", "out/loop-test/raw/"),
          ("out/seam-test/bookend-v2/clips/", "out/seam-test/raw/"), ("/side-sleep-seedance/processed/", "/side-sleep-seedance/raw/"),
          ("out/armchair-sleep-test/bookend/MK-S-19.mp4", "out/armchair-sleep-test/raw/MK-S-19_pavel_v1.mp4")]

plan, by_dst, seen, where = [], {}, {}, {}


def add(src, dst, dedupe=False):
    """one file for the archive; returns its path there, or None when the same bytes are already in"""
    src = os.path.normpath(src).replace("\\", "/")
    h = sha(src)
    if dedupe and h in seen:
        where[src] = seen[h]; return None
    b, e = os.path.splitext(dst); k = 2
    while by_dst.get(dst.lower(), h) != h:
        dst = f"{b}, {k}{e}"; k += 1
    where[src] = dst
    if dst.lower() in by_dst:
        return dst
    by_dst[dst.lower()] = h; seen.setdefault(h, dst)
    plan.append((src, dst, os.path.getsize(src), h))
    return dst


def verdict(t):
    v = (t.get("verdict") or "").strip()
    return {"": "без вердикта", "ожидает": "без вердикта", "не смотрел": "без вердикта"}.get(v, v)


def note(t):
    s = (t.get("verdict_comment") or "").strip()
    return "" if re.search(r"Stage \d|^confirmed by", s) else s


def day(t, path):
    m = re.search(r"generated (\d{4}-\d\d-\d\d)", t.get("note") or "") or re.search(r"/(20\d{6})T\d{6}", path)
    if m:
        s = m.group(1); return s if "-" in s else f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return dt.date.fromtimestamp(os.path.getmtime(path)).isoformat()


# What the app's pack plays
in_pack = {}
for c in json.load(open(PACKS[-1][0] + "/manifest.json", encoding="utf-8"))["clips"]:
    stem = os.path.basename(c["file"])[:-4]
    in_pack.setdefault(stem, 1)
    in_pack.setdefault(re.sub(r"__(morning|day|evening|night|bedtime)$", "", stem), 1)
build_raw = {}      # clip id -> hashes of the raw files the base builds read
for p in glob.glob("out/base-pack/*/bookend/raw/*.mp4"):
    build_raw.setdefault(os.path.basename(p)[:-4], set()).add(sha(p.replace("\\", "/")))

takes, cards, missing = [], [], []
for animal in sorted(os.listdir("prompts/library")):
    folder = f"prompts/library/{animal}"
    if not os.path.isdir(folder):
        continue
    shelf = ANIMALS.get(animal, animal.capitalize())
    for f in sorted(glob.glob(folder + "/*.json")):
        d = json.load(open(f, encoding="utf-8"))
        cid = d["id"]
        d["_name"] = NAMES["clips"].get(cid) or safe(d["family"].replace("_", " "))
        d["_dir"] = f"{D_TAKES}/{shelf}/" + safe(f"{cid} {d['_name']}")
        rows = []
        for n, t in enumerate(d["takes"], 1):
            path = next((p for p in (t["file"], t["run"] + "/" + t["file"]) if os.path.exists(p)), None)
            if not path:
                missing.append(f"{cid} {t['file']}"); continue
            path = os.path.normpath(path).replace("\\", "/")
            stem, h0 = os.path.basename(path)[:-4], sha(path)      # the file the pack was built from
            for a, b in RAW_OF:
                if a in path and os.path.exists(path.replace(a, b)):
                    path = path.replace(a, b); break
            v, date = verdict(t), day(t, path)
            dst = add(path, f"{d['_dir']}/{cid} дубль {n} - {v} - {date}{os.path.splitext(path)[1]}")
            rows.append(dict(id=cid, name=d["_name"], shelf=shelf, type=d["type"], n=n, v=t.get("v"), src=path, dst=dst, sha=sha(path),
                             verdict=v, date=date, cost=t.get("cost") or 0, comment=note(t),
                             defects=t.get("defects") or [], stem=stem, h0=h0, app=False))
        good = [r for r in rows if r["verdict"] in ("годен", "с оговоркой")]
        if cid.startswith("MK-O"):                      # the onboarding clips are in the app itself
            hit = [r for r in rows if r["verdict"] == "годен"]
        else:
            hit = [r for r in rows if r["stem"] in in_pack and r["h0"] in build_raw.get(r["stem"], {r["h0"]})]
            if len(hit) > 1 and len({r["stem"] for r in hit}) == 1:
                hit = hit[-1:]
            if not hit and cid in in_pack:
                hit = good[-1:]
        for r in hit:
            r["app"] = True
        takes += rows
        if rows:
            cards.append((d, rows))

extra = []
for src, label in PROBES:
    for x in sorted(os.listdir(src)) if os.path.isdir(src) else []:
        if x.lower().endswith(VID):
            p = f"{src}/{x}"
            dst = add(p, f"{D_TAKES}/_Пробы вне библиотеки/{label}/{x}", dedupe=True)
            if dst:
                extra.append(dict(group="Пробы вне библиотеки", name=f"{label}: {x[:-4]}", src=p, dst=dst, sha=sha(p), date=day({}, p)))
for src, label in STILLS:
    for x in sorted(os.listdir(src)) if os.path.isdir(src) else []:
        if x.lower().endswith(IMG) and not NOT_STILL.search(x):
            add(f"{src}/{x}", f"{label}/{x}", dedupe=True)
for src, dst in FILES:
    if os.path.exists(src):
        add(src, dst)
for src, dst in TREES:
    for r, ds, fs in os.walk(src):
        for x in sorted(fs):
            p = (r + "/" + x).replace("\\", "/")
            if DROP in p:
                continue
            rel = os.path.relpath(p, src).replace("\\", "/")
            m = re.match(r"card_([a-z]+)(.*)(\.mp4)$", x)
            nm = m and m.group(1) in NAMES["pets"] and safe(NAMES["pets"][m.group(1)] + m.group(2).replace("_", " "))
            to = add(p, f"{dst}/{nm + m.group(3) if nm else rel}")
            if nm and src.endswith("/raw"):
                extra.append(dict(group="Карточки питомцев", name=nm, src=p, dst=to, sha=sha(p), date=day({}, p)))
for src, label in PACKS:
    for r, ds, fs in os.walk(src):
        for x in sorted(fs):
            p = (r + "/" + x).replace("\\", "/")
            add(p, f"{D_PACKS}/{label}/" + os.path.relpath(p, src).replace("\\", "/"))
json.dump(cache, open(CACHE, "w", encoding="utf-8"))

# one text card per clip: frames, verdicts, prompts
made = []
for d, rows in cards:
    L = [f"{d['id']}  {d['_name']}", f"Тип: {NAMES['types'].get(d['type'], d['type'])}, {d['duration']} с. Семейство: {d['family']}.", ""]
    for k, ru in (("start", "Первый кадр"), ("end", "Последний кадр")):
        if isinstance(d.get(k), str):
            L.append(f"{ru}: {where.get(d[k], d[k])}")
    L += ["", "ДУБЛИ"]
    for r in rows:
        L.append(f"  дубль {r['n']}: {r['verdict']}{', сейчас в приложении' if r['app'] else ''}. {r['date']}, промпт v{r['v']}, ${r['cost']:.2f}")
        if r["comment"]:
            L.append(f"     комментарий: {r['comment']}")
        if r["defects"]:
            L.append("     дефекты: " + ", ".join(map(str, r["defects"])))
        L.append(f"     исходник на компьютере: {r['src']}")
    L += ["", "ПРОМПТЫ"]
    for v in d["versions"]:
        L += [f"--- v{v.get('v')}, {v.get('date')}", v.get("full_prompt") or v.get("action") or ""]
        if v.get("why"):
            L.append(f"Зачем: {v['why']}")
        L.append("")
    rel = f"{d['_dir']}/{d['id']} промпты и вердикты.txt"
    os.makedirs(os.path.dirname(f"{MADE}/{rel}"), exist_ok=True)
    with open(f"{MADE}/{rel}", "w", encoding="utf-8-sig", newline="\r\n") as f:
        f.write("\n".join(L))
    made.append(rel)

json.dump(dict(date=dt.date.today().isoformat(), pack=PACKS[-1][1], takes=takes, extra=extra),
          open(WORK + "/takes.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
subprocess.run([sys.executable, "scripts/library/build_catalog.py"], check=True)
made += ["Каталог.html", "Каталог.csv"] + sorted({f"Каталог, картинки/{t['sha'][:12]}.jpg" for t in takes + extra})
for rel in made:
    p = f"{MADE}/{rel}"
    if os.path.exists(p):
        plan.append((p, rel, os.path.getsize(p), hashlib.sha256(open(p, "rb").read()).hexdigest()))
    else:
        print("NOT MADE", rel)
with open(WORK + "/plan.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";"); w.writerow(["src", "dst", "bytes", "sha256"]); w.writerows(plan)

top = {}
for s, d, b, h in plan:
    a = top.setdefault(d.split("/")[0], [0, 0]); a[0] += 1; a[1] += b
for k in sorted(top):
    print(f"{top[k][0]:5d} files {top[k][1] / 1e6:8.1f} MB  {k}")
print(len(plan), "files,", round(sum(b for _, _, b, _ in plan) / 1e6), "MB, longest path", max(len(d) for _, d, _, _ in plan))
print("library takes", len(takes), "| in the app", sum(t["app"] for t in takes), "| missing files:", missing)
have = {t["stem"] for t in takes if t["app"]} | {t["id"] for t in takes if t["app"]}
print("in the pack, no take marked:", sorted(k for k in in_pack if "__" not in k and k not in have))
