"""Adapter for bpblakely's pinned environment. Gameplay state stays in the engine."""

import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(ROOT / "build"))
import sts_env as native

assert (native.OBS_VERSION, native.N_ACTIONS, native.OBS_SIZE) == (3, 146, 1761)
for key, offset in {
    "global": 0,
    "relics": 32,
    "map": 112,
    "choices": 322,
    "deck": 706,
    "player": 898,
    "monsters": 993,
    "hand": 1253,
    "draw": 1313,
    "discard": 1441,
    "exhaust": 1569,
    "class": 1697,
}.items():
    assert native.OBS_LAYOUT[key][0] == offset, key
assert native.CHOICE_KINDS[1:4] == ("CARD", "RELIC", "POTION")
ENGINE = "f45634933959aa2c8159cf4a7366190fbed3f8d2"


def make(n, asc, hero, threads=1, record=True, cap=4096):
    return native.VecEnv(n, asc, threads, cap, False, record, hero)
