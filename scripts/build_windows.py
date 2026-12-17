"""Optional portable Windows build of the same public environment. Run with .venv Python."""

import sys
import subprocess
import sysconfig
import os
import shutil
import concurrent.futures
import pybind11
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.chdir(root)
build = Path("build")
build.mkdir(exist_ok=True)
(build / "nlohmann").mkdir(exist_ok=True)
shutil.copy2("vendor/json.hpp", build / "nlohmann/json.hpp")
compiler = Path("vendor/llvm/bin/clang++.exe").resolve()
assert compiler.is_file()
py = Path(sys.base_prefix)
pylib = py / "libs" / ("python%d%d.lib" % sys.version_info[:2])
assert pylib.is_file(), pylib


def compile_obj(src):
    obj = build / ("_".join(src.parts) + ".o")
    if not obj.exists() or obj.stat().st_mtime < src.stat().st_mtime:
        print("compile", src, flush=True)
        subprocess.run(
            [
                compiler,
                "-O2",
                "-std=c++17",
                "-DNDEBUG",
                "-DNOMINMAX",
                "-DMS_WIN64",
                "-w",
                "-include",
                "vector",
                "-include",
                "algorithm",
                "-include",
                "numeric",
                "-include",
                "cstdint",
                "-include",
                "sstream",
                "-Ivendor/engine/include",
                "-Ibuild",
                "-I" + pybind11.get_include(),
                "-I" + str(py / "include"),
                "-c",
                src,
                "-o",
                obj,
            ],
            check=True,
        )
    return obj


files = [Path("vendor/engine/bindings/sts_env.cpp")] + sorted(Path("vendor/engine/src").rglob("*.cpp"))
with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get("JOBS", "2"))) as pool:
    objs = list(pool.map(compile_obj, files))
lib = build / ("sts_env" + sysconfig.get_config_var("EXT_SUFFIX"))
subprocess.run([compiler, "-shared", "-static", "-o", lib, *objs, pylib], check=True)
print("Built", lib)
for program in ("replay", "env_check"):
    app = compile_obj(Path("vendor/engine/apps") / (program + ".cpp"))
    subprocess.run(
        [compiler, "-static", "-o", build / ("sts_" + program + ".exe"), app, *objs[1:]], check=True
    )
sys.path.insert(0, str(build.resolve()))
import sts_env

print(sts_env.OBS_VERSION, sts_env.N_ACTIONS, sts_env.OBS_LAYOUT)
