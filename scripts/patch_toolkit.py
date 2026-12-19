"""Idempotent edits for the pinned toolkit. Never modifies an installed mod or Steam."""

from pathlib import Path

toolkit = Path(__file__).resolve().parents[1] / "vendor/toolkit"


def patch(file, pairs):
    path = toolkit / file
    src = path.read_text("utf8")
    for before, after in pairs:
        if src.count(after) == 1:
            continue
        options = before if isinstance(before, tuple) else (before,)
        if sum(src.count(option) for option in options) != 1:
            raise RuntimeError(f"Unexpected version of {file}: {before}")
        src = src.replace(next(option for option in options if option in src), after)
    path.write_text(src, encoding="utf8", newline="\n")


# Limit stop-the-world pauses in the 4M spectator JVM only. Keep the
# existing heap limit and the stock VM arguments for all other traces.
patch(
    "oracle/launch.py",
    [
        (
            '    logf = open(log_path, "wb")',
            """    if os.environ.get("SPIRENET_DEMO_RATE") in ("1", "2", "3", "4") and os.environ.get("SPIRENET_DEMO_WINDOW"):
        argv[2:2] = ["-XX:+UseG1GC", "-XX:MaxGCPauseMillis=20", "-XX:+ExplicitGCInvokesConcurrent",
                     "-XX:ParallelGCThreads=4", "-XX:ConcGCThreads=2"]
    logf = open(log_path, "wb")""",
        )
    ],
)

# Only the interactive 4M policy provides controls. All other drivers
# keep their original wall-clock deadlines and command pacing.
patch(
    "oracle/run_trace.py",
    [
        (
            '    sess = TruthSession(profile=profile, run_dir=out.parent / (out.stem + ".logs"))',
            """    sess = TruthSession(profile=profile, run_dir=out.parent / (out.stem + ".logs"))
    sess.demo_controls = getattr(policy, "demo_controls", None)""",
        ),
        (
            "                if delay_s:\n                    time.sleep(delay_s)",
            """                if sess.demo_controls is not None:
                    sess.demo_controls.before_send(sess, state, cmd)
                elif delay_s:
                    time.sleep(delay_s)""",
        ),
    ],
)
patch(
    "oracle/driver.py",
    [
        (
            "        deadline = time.time() + self.reply_timeout_s",
            """        controls = getattr(self, "demo_controls", None)
        deadline = (controls.reply_deadline(self.reply_timeout_s) if controls is not None
                    else time.time() + self.reply_timeout_s)""",
        ),
        (
            "            remaining = deadline - time.time()",
            "            remaining = deadline() if callable(deadline) else deadline - time.time()",
        ),
    ],
)

# Java Properties reads a Latin-1 stream with backslash-u escapes.
patch(
    "oracle/launch.py",
    [('"command=" + cmd + "\\n"', '"command=" + json.dumps(cmd, ensure_ascii=True)[1:-1] + "\\n"')],
)
patch(
    "oracle/launch.py",
    [
        (
            (
                '    path.write_text(f"1280\\n720\\n{TRUTH_FPS}\\nfalse\\nfalse\\nfalse\\n", encoding="ascii")',
                (
                    '    width = 1080 if os.environ.get("SPIRENET_DEMO_RATE") in ("1", "2", "3", "4") else 1280\n'
                    '    path.write_text(f"{width}\\n720\\n{TRUTH_FPS}\\nfalse\\nfalse\\nfalse\\n", encoding="ascii")'
                ),
            ),
            (
                "    # Demo config was validated before restoring the private profile.\n"
                '    if os.environ.get("SPIRENET_DEMO_RATE") in ("1", "2", "3", "4") and path.is_file():\n'
                "        return path\n"
                '    path.write_text(f"1280\\n720\\n{TRUTH_FPS}\\nfalse\\nfalse\\nfalse\\n", encoding="ascii")'
            ),
        )
    ],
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

# The native Env and recorder both reset 26 + 7 tips. A tip reshuffle consumes
# collectionsRng, which is also used for end-of-turn ethereal card ordering.
patch(
    "verify/env_replay.py",
    [
        (
            '"character": character})["state"]',
            '"character": character, "game_tips": True, "speedrun_pace": False})["state"]',
        ),
        (
            "        self.cm.reset(header)",
            '        header.update(game_tips="reset_33", playtime="frozen_1000")\n        self.cm.reset(header)',
        ),
    ],
)
