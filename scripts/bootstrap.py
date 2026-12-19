"""Restore pinned open sources and optionally prepare the user's private game copy."""

import argparse, sys, os, json, subprocess, tarfile, zipfile, tempfile
from pathlib import Path
from fetch_file import retrieve

root = Path(__file__).resolve().parents[1]
vendor = root / "vendor"
vendor.mkdir(exist_ok=True)
items = json.loads((root / "config/sources.json").read_text("utf8"))


def install(name):
    url, sha, subdir = items[name]
    path = vendor / name
    if not path.exists():
        print("Fetching", name, flush=True)
    retrieve(url, path, sha)
    print("OK", name)
    if not subdir or (vendor / subdir).exists():
        return
    with tempfile.TemporaryDirectory(dir=vendor) as temp:
        if name.endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                z.extractall(temp)
        else:
            with tarfile.open(path) as t:
                if any(
                    m.issym()
                    or m.islnk()
                    or ".." in Path(m.name).parts
                    or m.name.startswith("/")
                    or ":" in m.name
                    for m in t
                ):
                    raise ValueError("unexpected path in pinned source")
                if hasattr(tarfile, "data_filter"):
                    t.extractall(temp, filter="data")
                else:
                    t.extractall(temp)
        (folder,) = Path(temp).iterdir()
        if not folder.is_dir():
            raise ValueError("source must have one root")
        folder.rename(vendor / subdir)


def run(*args):
    subprocess.run([sys.executable, "-X", "utf8", *map(str, args)], cwd=root, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--training-only", action="store_true", help="Only the three pinned native build inputs")
    p.add_argument("--bridge", action="store_true", help="Only install the optional, pinned live/replay toolkit")
    p.add_argument("--reference-weights", action="store_true")
    p.add_argument("--compiler", action="store_true")
    p.add_argument("--game", action="store_true")
    p.add_argument("--steamapps", type=Path, default=Path("C:/Program Files (x86)/Steam/steamapps"))
    args = p.parse_args()
    if args.training_only:
        if args.reference_weights or args.game or args.bridge:
            p.error("--training-only excludes game and external reference assets")
        for name in ("engine.tar.gz", "bind.tar.gz", "json.hpp"):
            install(name)
        if args.compiler:
            install("llvm.zip")
        return
    if args.bridge and (args.reference_weights or args.compiler):
        p.error("--bridge expects an existing native build")
    # Check local prerequisites before downloading anything for live playback.
    if args.game:
        if os.name != "nt":
            raise RuntimeError("the official game launcher in this project requires Windows")
        if " " in str(root) or " " in sys.executable:
            p.error("CommunicationMod needs a project and Python path without spaces.")
        if any(x.is_symlink() or getattr(x, "is_junction", lambda: False)()
               for x in (root / "steam", root / "steam/sandbox", root / "steam/sandbox/game")):
            p.error("Use a private directory in this project for steam/sandbox.")
        path = vendor / "toolkit/sts.config.json"
        cfg = dict(
            steam_game_dir=(args.steamapps / "common/SlayTheSpire").resolve().as_posix(),
            steam_workshop_dir=(args.steamapps / "workshop/content/646570").resolve().as_posix(),
            truth_dir=(root / "steam/sandbox").as_posix(),
        )
        game = Path(cfg["steam_game_dir"])
        workshop = Path(cfg["steam_workshop_dir"])
        for entry in (game / "desktop-1.0.jar", workshop / "1605060445/ModTheSpire.jar",
                      workshop / "1605833019/BaseMod.jar"):
            if not entry.is_file():
                p.error(f"Missing {entry}. Check the Steam library and Workshop subscriptions before setup.")
    for name in items:
        if args.bridge and name != "toolkit-pinned.tar.gz":
            continue
        if name.endswith(".zip") and not args.compiler:
            continue
        if name.endswith(".pt") and not args.reference_weights:
            continue
        install(name)
    run("scripts/patch_toolkit.py")
    if args.game:
        if path.exists():
            old = json.loads(path.read_text("utf8"))
            if any(old[k] != v for k, v in cfg.items()):
                raise ValueError(f"Existing path configuration differs. Check {path}")
        else:
            path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf8")
        os.environ["STS_CONFIG"] = str(path)
        run("vendor/toolkit/scripts/setup_game.py")


if __name__ == "__main__":
    main()
