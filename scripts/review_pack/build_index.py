#!/usr/bin/env python3
"""index.json of the review page from the rendered videos and notes.json (titles and my remarks).

  python3 build_index.py <review folder>
"""
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
notes = json.loads((root / "notes.json").read_text(encoding="utf-8"))
boxes = notes["boxes"]
items = []
for n, folder in ((1, "pass1"), (2, "pass2")):
    for meta in sorted((root / folder).glob("*.json")):
        m = json.loads(meta.read_text(encoding="utf-8"))
        key = m["id"] if n == 1 else m["id"] + ".light"
        note = notes["notes"].get(key, {})
        items.append({"key": key, "pass": n, "id": m["id"], "title": notes["titles"].get(m["id"], m["id"]),
                      "file": f"{folder}/{m['id']}.mp4", "thumb": f"{folder}/{m['id']}.jpg", "frames": m["frames"],
                      "pre": m.get("pre", 0), "post": m.get("post", 0), "box": boxes.get(m["id"], [0, 560, 720]),
                      "rooms": m["rooms"] if n == 1 else [w if w != "clear" else look for look, w in m["views"]],
                      "clips": m.get("clips", []), "level": note.get("level", 0), "text": note.get("text", ""), "at": note.get("at", [])})
(root / "index.json").write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
print(len(items), "videos,", sum(bool(i["level"]) for i in items), "with a remark")
