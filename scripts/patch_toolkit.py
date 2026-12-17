"""Idempotent edits for the pinned toolkit. Never modifies an installed mod or Steam."""

from pathlib import Path

toolkit = Path(__file__).resolve().parents[1] / "vendor/toolkit"


def patch(file, pairs):
    path = toolkit / file
    src = path.read_text("utf8")
    for before, after in pairs:
        if src.count(after) == 1:
            continue
        if src.count(before) != 1:
            raise RuntimeError(f"Unexpected version of {file}: {before}")
        src = src.replace(before, after)
    path.write_text(src, encoding="utf8", newline="\n")


# Java Properties reads a Latin-1 stream with backslash-u escapes.
patch(
    "oracle/launch.py",
    [('"command=" + cmd + "\\n"', '"command=" + json.dumps(cmd, ensure_ascii=True)[1:-1] + "\\n"')],
)
patch(
    "verify/env_replay.py",
    [
        (
            """        if not run.get("final_act", True):
            raise SystemExit("final_act=False: no truth profile for it is set up (unlocked_act4 = final act)")""",
            '''        self.final_act = bool(run.get("final_act", True))
        self.profile = PROFILE if self.final_act else "unlocked"''',
        ),
        (
            '"character": self.character, "profile": PROFILE}',
            '"character": self.character, "profile": self.profile}',
        ),
        (
            """        if final_act_available(header) is not True:
            raise SystemExit(f"truth profile {PROFILE} does not have the final act available")""",
            """        if final_act_available(header) != self.final_act:
            raise SystemExit(f"wrong final act setting in profile {self.profile}")""",
        ),
        (
            "EnvSide(signed, self.asc, True, self.character)",
            "EnvSide(signed, self.asc, self.final_act, self.character)",
        ),
        (
            "self.module.reset(self.seed, self.asc, True, self.character)",
            "self.module.reset(self.seed, self.asc, self.final_act, self.character)",
        ),
        (
            '"profile": PROFILE, "playtime": 1000, "final_act": True',
            '"profile": conv.profile, "playtime": 1000, "final_act": conv.final_act',
        ),
    ],
)

# Standalone replay has no Steam profile. Only a header with no profile may
# carry the explicit three-act setting. Named game profiles keep their check.
patch(
    "verify/lightspeed_adapter.py",
    [
        (
            "    if not name:\n        return None\n    from oracle import config",
            '    if not name:\n        return False if header.get("offline_three_acts") is True else None\n    from oracle import config',
        )
    ],
)
patch(
    "verify/env_replay.py",
    [
        (
            "def __init__(self, run: dict, check_module: bool = True):",
            "def __init__(self, run: dict, check_module: bool = True, *, offline_three_acts: bool = False):",
        ),
        (
            "        if final_act_available(header) != self.final_act:",
            """        if offline_three_acts:
            if self.final_act:
                raise ValueError("standalone mode supports three acts")
            self.profile = header["profile"] = None
            header["offline_three_acts"] = True
        if final_act_available(header) != self.final_act:""",
        ),
    ],
)
