# Material archive (Google Drive)

Shelf: `G:\Мой диск\PawScreen`. Originals stay in `out/`: the pack scripts read them there.

1. `python scripts/library/build_archive_plan.py` — needs Python 3 and ffmpeg. Writes only to `build/library_sync/` (plan, text cards, catalog).
2. Double-click `SYNC_ARCHIVE.bat` — copies new files, renames files whose verdict changed, checks every copy by SHA-256, deletes nothing. Result: `build/library_sync/report.txt`, must end with `failed=0`.

Run both after every accepted batch of clips.

- A new clip: add its Russian name to `names_ru.json` (`clips`). No name: the `family` of the entry is used.
- A new animal: its folder in `prompts/library/` is picked up by itself; add the shelf name to `ANIMALS` and its key pictures to `STILLS`.
- A new pack: append it to `PACKS`; the last one decides the mark "in the app".
- Raw takes outside the library: add the folder to `PROBES`.
- `build/library_sync/phone/index.html` is the same catalog as one file, for the private claude.ai page.
