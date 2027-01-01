#!/usr/bin/env bash
# Create two private environments. The caller's environment is never a pip target.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
root="$here/.venv"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo "MAGI-2 setup targets Linux x86_64 with NVIDIA GPUs." >&2
    exit 1
fi
if [[ -e "$root" || -L "$root" ]]; then
    echo "$root already exists. Refusing to change an existing environment." >&2
    exit 1
fi
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER VIRTUAL_ENV UV_TARGET UV_PREFIX UV_PROJECT_ENVIRONMENT UV_SYSTEM_PYTHON
export PIP_CONFIG_FILE=/dev/null PIP_REQUIRE_VIRTUALENV=1
command -v uv >/dev/null
command -v git >/dev/null
python3.12 -I -c 'import venv'
mkdir "$root"
python3.12 -I -m venv "$root/runtime"
python3.12 -I -m venv "$root/codec"
runtime="$root/runtime/bin/python"
codec="$root/codec/bin/python"
"$runtime" -I -m pip wheel --no-deps --wheel-dir "$root/dist" "$here"
wheels=("$root"/dist/codecopsd_magi2-*.whl)
uv --no-config pip install --python "$runtime" --prerelease=allow "${wheels[0]}[runtime]"
"$runtime" -I -m pip check
"$codec" -I -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0'
"$codec" -I -m pip install "${wheels[0]}[codec]"
"$codec" -I -m pip check
"$codec" -I -c 'from codecopsd_magi2_core.codec_pruning import codec; import codecopsd_codec'
"$runtime" -I -c 'from importlib.util import find_spec; assert find_spec("sglang") and find_spec("codecopsd_magi2")'
echo "MAGI-2 ready. Run $runtime -I $here/generate.py --help"
