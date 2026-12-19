"""Paths and config for the pack builder (no absolute paths in code/data)."""
import json
import os
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACK_DIR.parents[1]
DATA_DIR = PACK_DIR / "data"
CONFIG_DIR = PACK_DIR / "config"

_CFG = None
_ANIMAL = None


def load_config(animal=None):
    global _CFG, _ANIMAL
    name = animal or os.environ.get("PACK_V2_ANIMAL") or "mikki"
    if _CFG is None or name != _ANIMAL:
        with open(CONFIG_DIR / (name + ".json"), encoding="utf8") as fh:
            _CFG = json.load(fh)
        _ANIMAL = name
    return _CFG


def cfg():
    return load_config()


def repo_path(rel):
    return str(REPO_ROOT / rel.replace("/", os.sep))


def data_path(rel):
    p = Path(rel)
    if p.is_absolute():
        return str(p)
    return str(REPO_ROOT / rel.replace("/", os.sep))


def work_root():
    env = os.environ.get("PACK_V2_WORK_DIR")
    if env:
        return Path(env)
    return REPO_ROOT / "build" / "pack_v2_work"


def ffmpeg_path():
    return repo_path(cfg()["paths"]["ffmpeg"])
