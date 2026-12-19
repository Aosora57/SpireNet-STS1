"""Private 4M demonstration profile and ModTheSpire extension for the local game."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/demo/SpireNetSpeed.java"
BUILD = ROOT / "build/demo"
PROFILE = "spirenet-zh-window"
# The recorder advances 1/60 s per update. The regular 240 Hz trace preset
# otherwise runs the 3x animation loop at up to 12x on a 60 Hz desktop.
DISPLAY_CONFIG = "1600\n900\n60\nfalse\nfalse\ntrue\n"
DELAYS = {1: 0.30, 2: 0.09, 3: 0.0, 4: 0.0}
ECJ_SHA = "ac0ba5876eaf7ebb47749a0d1be179c51f194b9dd0b875d1c09e1b530f5a2db5"


def build(launch):
    """Augment a private copy of the recorder. Leave the original build intact."""
    compiler = launch.REPO / "vendor/dl/ecj-3.26.0.jar"
    if launch.sha256_file(compiler) != ECJ_SHA:
        raise RuntimeError("演示编译器与本机已验证版本不一致。")
    original = launch.RECORDER_BUILD
    key = hashlib.sha256(original.read_bytes() + SOURCE.read_bytes()).hexdigest()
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
                SOURCE,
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
def enable(launch, rate):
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
    old_rate = os.environ.get("SPIRENET_DEMO_RATE")
    try:
        os.environ["SPIRENET_DEMO_RATE"] = str(rate)
        launch.RECORDER_BUILD = demo_jar
        verified = launch.verify_target()
        if verified["stsrecorder@truth"]["sha256"] != launch.sha256_file(demo_jar):
            raise RuntimeError("测试副本未加载预期的演示扩展。")
        yield profile
    finally:
        launch.RECORDER_BUILD = original
        if old_rate is None:
            os.environ.pop("SPIRENET_DEMO_RATE", None)
        else:
            os.environ["SPIRENET_DEMO_RATE"] = old_rate
        launch.install_recorder()
