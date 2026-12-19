"""Private 4M demonstration profile and ModTheSpire extension for the local game."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/demo/SpireNetSpeed.java"
SUPPORT = [SOURCE.with_name(name) for name in ("DemoWindow.java", "FramePacer.java", "Playback.java")]
WINDOW_FILE = ROOT / "results/4M-window.properties"
BUILD = ROOT / "build/demo"
PROFILE = "spirenet-zh-window"
# Safe startup canvas and fallback cap. The demo mod takes over after the
# graphics context exists and can read the actual monitor refresh rate.
DISPLAY_CONFIG = "1600\n900\n60\nfalse\nfalse\ntrue\n"
DELAYS = {1: 0.30, 2: 0.09, 3: 0.0, 4: 0.0}
ECJ_SHA = "ac0ba5876eaf7ebb47749a0d1be179c51f194b9dd0b875d1c09e1b530f5a2db5"


def describe_command(state, command):
    """Describe the actual pending command using the game's visible, localized labels."""
    gs = state.get("game_state") or {}
    combat = gs.get("combat_state") or {}
    parts = command.split()
    try:
        if parts[0] == "play":
            slot = int(parts[1])
            hand = combat["hand"]
            index = (slot or 10) - 1
            text = f"打出第 {index + 1} 张 {hand[index]['name']}"
            if len(parts) > 2:
                target = int(parts[2])
                text += f" → {target + 1} 号 {combat['monsters'][target]['name']}"
            return text
        if parts[0] == "choose":
            index = int(parts[1])
            choice = str(gs["choice_list"][index]).replace("\n", " ").strip()
            if gs.get("screen_type") == "COMBAT_REWARD":
                choice = {"gold": "金币", "card": "卡牌", "potion": "药水", "relic": "遗物"}.get(
                    choice.lower(), choice
                )
            return f"选择第 {index + 1} 项 {choice[:32]}"
    except (IndexError, KeyError, ValueError, TypeError):
        return command
    return {"end": "结束回合", "skip": "跳过", "proceed": "继续", "confirm": "确认", "cancel": "取消"}.get(
        command, command
    )


class DemoControls:
    """Per-trace spectator controls. The game owns playback.state, Python owns next.txt."""

    PAUSE, STEP = 1, 2

    def __init__(self, folder, rate, delay=None):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "playback.state"
        self.last = (rate, 0, 0, 0)
        self.delay = delay
        self.rates = {rate}

    def read(self):
        try:
            rate, phase, frozen, revision = map(int, self.path.read_bytes().split())
        except (FileNotFoundError, PermissionError):
            return self.last
        if rate not in DELAYS or phase not in (0, self.PAUSE, self.STEP) or frozen < 0:
            raise RuntimeError("演示控制状态无效，已停止发送指令。")
        self.rates.add(rate)
        self.last = rate, phase, frozen, revision
        return self.last

    def reply_deadline(self, timeout):
        """Count only unpaused time, including across multiple pauses during one command."""
        base = self.read()[2]
        end = time.monotonic() + timeout

        def remaining():
            _, phase, frozen, _ = self.read()
            if phase == self.PAUSE:
                return 1.0
            return end - time.monotonic() + (frozen - base) / 1e9

        return remaining

    def before_send(self, session, state, command):
        started = time.monotonic()
        previewed = None
        while True:
            rate, phase, _, revision = self.read()
            if phase == self.STEP:
                return
            if phase == self.PAUSE:
                if previewed != revision:
                    label = describe_command(state, command)
                    print(f"已暂停 · AI 下一步  {label}   [F5 继续 / F6 单步]", flush=True)
                    tmp = self.folder / "next.tmp"
                    try:
                        tmp.write_text(f"{revision} {label}", encoding="utf8")
                        tmp.replace(self.folder / "next.txt")
                        previewed = revision
                    except PermissionError:
                        pass
                wait = 0.04
            else:
                delay = DELAYS[rate] if self.delay is None else self.delay
                left = delay - (time.monotonic() - started)
                if left <= 0:
                    return
                wait = min(0.025, left)
            # Retain EOF, duplicate and unsolicited-message detection during
            # the human's pause. No extra state requests or policy calls.
            session._expect_quiet(wait, "waiting for demo playback")
            if not session.game.alive():
                raise RuntimeError("演示窗口已关闭。")


def build(launch):
    """Augment a private copy of the recorder. Leave the original build intact."""
    compiler = launch.REPO / "vendor/dl/ecj-3.26.0.jar"
    if launch.sha256_file(compiler) != ECJ_SHA:
        raise RuntimeError("演示编译器与本机已验证版本不一致。")
    original = launch.RECORDER_BUILD
    sources = [SOURCE, *SUPPORT]
    digest = hashlib.sha256(original.read_bytes())
    for source in sources:
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    key = digest.hexdigest()
    BUILD.mkdir(exist_ok=True, parents=True)
    dest = BUILD / f"stsrecorder-demo-{key[:16]}.jar"
    receipt = dest.with_suffix(".sha256")
    if dest.is_file() and receipt.is_file() and launch.sha256_file(dest) == receipt.read_text("ascii"):
        return dest
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        work = Path(temp)
        classes = work / "classes"
        classes.mkdir()
        cp = os.pathsep.join(str(launch.GAME_DIR / name) for name in ("ModTheSpire.jar", "desktop-1.0.jar"))
        subprocess.run(
            [
                launch.java_exe(),
                "-jar",
                compiler,
                "-8",
                "-nowarn",
                "-encoding",
                "UTF-8",
                "-cp",
                cp,
                "-d",
                classes,
                *sources,
            ],
            check=True,
            timeout=60,
            cwd=work,
            env=launch.child_env(),
        )
        jar = work / "demo.jar"
        shutil.copyfile(original, jar)
        entries = sorted(classes.rglob("*.class"))
        if not (classes / "spirenet/demo/SpireNetSpeed.class").is_file():
            raise RuntimeError("倍速模组编译失败。")
        with zipfile.ZipFile(jar, "a") as z:
            for file in entries:
                info = zipfile.ZipInfo(file.relative_to(classes).as_posix(), (2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, file.read_bytes())
        jar.replace(dest)
        receipt.write_text(launch.sha256_file(dest), encoding="ascii")
    return dest


def prepare_profile(launch):
    """Derive a display-only variant from the same unlocked, three-act profile."""
    base = launch.profile_dir("unlocked")
    demo = launch.profile_dir(PROFILE)
    prefs = Path("preferences/STSGameplaySettings")
    gameplay = json.loads((base / prefs).read_text(encoding="utf8"))
    gameplay.update(
        {"LANGUAGE": "ZHS", "Fast Mode": "true", "Screen Shake": "false", "Upload Data": "false"}
    )
    if not demo.exists():
        with tempfile.TemporaryDirectory(dir=base.parent) as temp:
            folder = Path(temp) / "profile"
            shutil.copytree(base, folder)
            (folder / prefs).write_text(json.dumps(gameplay, ensure_ascii=True, indent=2), encoding="ascii")
            (folder / "info.displayconfig").write_text(DISPLAY_CONFIG, encoding="ascii")
            folder.rename(demo)
    if (
        demo.is_symlink()
        or json.loads((demo / prefs).read_text(encoding="utf8")) != gameplay
        or (demo / "info.displayconfig").read_text("ascii") != DISPLAY_CONFIG
    ):
        raise RuntimeError("演示配置已变化，请检查独立中文测试档。")
    return PROFILE


@contextmanager
def enable(launch, rate, controls=None):
    """Scope the speed extension and child environment to a single 4M demo."""
    if (
        rate not in DELAYS
        or launch.current_instance() != 0
        or launch.TRUTH_ROOT.resolve() != (ROOT / "steam/sandbox").resolve()
        or launch.TRUTH_ROOT.is_symlink()
        or launch.GAME_DIR.is_symlink()
        or launch.GAME_DIR.resolve().parent != launch.TRUTH_ROOT.resolve()
    ):
        raise RuntimeError("演示仅允许使用项目中的独立游戏副本。")
    launch.verify_target()
    demo_jar = build(launch)
    profile = prepare_profile(launch)
    original = launch.RECORDER_BUILD
    WINDOW_FILE.parent.mkdir(exist_ok=True, parents=True)
    env = {"SPIRENET_DEMO_RATE": str(rate), "SPIRENET_DEMO_WINDOW": str(WINDOW_FILE)}
    if controls is not None:
        env["SPIRENET_DEMO_CONTROL"] = str(controls.folder.resolve())
    previous = {key: os.environ.get(key) for key in env}
    try:
        os.environ.update(env)
        launch.RECORDER_BUILD = demo_jar
        verified = launch.verify_target()
        if verified["stsrecorder@truth"]["sha256"] != launch.sha256_file(demo_jar):
            raise RuntimeError("测试副本未加载预期的演示扩展。")
        yield profile
    finally:
        launch.RECORDER_BUILD = original
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        launch.install_recorder()
