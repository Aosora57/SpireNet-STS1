#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python3}
"$P" scripts/bootstrap.py --training-only
mkdir -p build vendor
for item in engine bind; do
  if [ ! -e "vendor/$item" ]; then
    mkdir "vendor/$item"
    tar xzf "vendor/$item.tar.gz" --strip-components=1 -C "vendor/$item"
  fi
done
mkdir -p build/nlohmann
cp vendor/json.hpp build/nlohmann/
export pyinc=$("$P" -c "import sysconfig; print(sysconfig.get_path('include'))")
suffix=$("$P" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
export CXX=${CXX:-g++}
(find vendor/engine/src -name '*.cpp' -print0; printf '%s\0' vendor/engine/bindings/sts_env.cpp) | xargs -0 -n1 -P "${JOBS:-4}" bash -c '
obj="build/${0//\//_}.o"
if [ ! -e "$obj" ] || [ "$0" -nt "$obj" ]; then
"$CXX" -std=c++17 -O3 -DNDEBUG -Wno-shift-count-overflow -fPIC -fopenmp -fvisibility=hidden -I"$pyinc" -Ivendor/engine/include -Ibuild -Ivendor/bind/include -c "$0" -o "$obj"
fi'
"$CXX" -fopenmp -shared -o "build/sts_env$suffix" build/*.o
"$CXX" -std=c++17 -O3 -DNDEBUG -Wno-shift-count-overflow -fopenmp -Ivendor/engine/include -Ibuild vendor/engine/apps/env_check.cpp build/vendor_engine_src*.o -o build/check
PYTHONPATH=build "$P" -c 'import sts_env as s; print(s.OBS_LAYOUT,s.N_ACTIONS,s.OBS_SIZE)'
