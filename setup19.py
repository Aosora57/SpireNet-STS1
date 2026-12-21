"""Create an isolated Python environment, compile the pinned engine and check the release."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", action="store_true", help="Check and evaluate only, without CUDA packages")
    args = p.parse_args()
    if sys.version_info[:2] not in ((3, 10), (3, 11), (3, 12)):
        p.error("Use CPython 3.10–3.12 (recommended 3.12)")
    os.chdir(Path(__file__).resolve().parent)
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1")
    win = os.name == "nt"
    env = Path(".venv19-cpu" if args.cpu else ".venv19")
    py = env / ("Scripts/python.exe" if win else "bin/python")
    if not py.is_file():
        venv.create(env, with_pip=True)

    def run(*cmd):
        subprocess.run([str(py), *cmd], check=True)

    wheel = "cpu" if args.cpu else "cu128"
    run("-m", "pip", "install", "numpy==2.2.6", "pybind11==2.13.6")
    run("-m", "pip", "install", "torch==2.11.0+" + wheel,
        "--index-url", "https://download.pytorch.org/whl/" + wheel)
    if win:
        run("scripts/bootstrap.py", "--training-only", "--compiler")
        run("scripts/build_windows.py")
    else:
        subprocess.run(["bash", "scripts/build_linux.sh"], check=True,
                       env=dict(os.environ, PYTHON=str(py.absolute())))
    run("training19.py", "fetch")
    run("training19.py", "check")
    print("Ready:", py)


if __name__ == "__main__":
    main()
