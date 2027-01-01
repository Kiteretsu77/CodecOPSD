#!/usr/bin/env bash
# Run the Virginia example from either the model bundle or the project checkout.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
project="$(cd "$here/../.." && pwd -P)"
variant="${1:-baseline}"
if [[ ! "$variant" =~ ^(baseline|compress|2|3|4)$ ]] || (( $# > 2 )) || [[ -n "${2:-}" && "$2" != --dry-run ]]; then
    echo "Usage: bash inference/magi2/virginia.sh [baseline|compress|2|3|4] [--dry-run]" >&2
    exit 2
fi
inputs="${MAGI2_EXAMPLE:-$project/examples/virginia}"
if [[ -z "${MAGI2_EXAMPLE:-}" && ! -d "$inputs" ]]; then
    inputs="$project/assets/readme/vis/virginia"
fi
for file in prompt.txt ref_1.jpg ref_2.jpg ref_3.jpg ref_4.mp4; do
    if [[ ! -s "$inputs/$file" ]]; then
        echo "Missing $inputs/$file. Set MAGI2_EXAMPLE to the Virginia input directory." >&2
        exit 2
    fi
done
extra=()
python="$here/.venv/runtime/bin/python"
if [[ "${2:-}" == --dry-run ]]; then
    python=python3
    extra+=(--dry-run)
    : "${MAGI2_MODEL:=/path/to/MAGI-2-int4}"
    : "${MAGI2_LORA:=/path/to/codecopsd_magi2_v0.1.safetensors}"
    : "${MAGI2_DMD2:=/path/to/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors}"
else
    : "${MAGI2_MODEL:?Set MAGI2_MODEL to the assembled GPTQ INT4 V1 model directory}"
    if [[ ! -x "$python" ]]; then
        echo "Run bash inference/magi2/setup.sh first." >&2
        exit 2
    fi
fi
steps=16
case "$variant" in
    baseline) mode=baseline; label=teacher ;;
    compress) mode=compress; label=student ;;
    2) mode=baseline; label=2_int4 ;;
    3) mode=baseline; label=3_dmd2; steps=6 ;;
    4) mode=compress; label=4_dmd2_codec; steps=6 ;;
esac
if (( steps == 6 )); then
    : "${MAGI2_DMD2:?Set MAGI2_DMD2 to the revised DMD2 v3 g0042 adapter}"
    extra+=(--dmd2 "$MAGI2_DMD2")
fi
if [[ "$mode" == compress ]]; then
    : "${MAGI2_LORA:?Set MAGI2_LORA to a local MAGI-2 adapter}"
    extra+=(--lora "$MAGI2_LORA" --video-drop 0.70)
fi
exec "$python" -I "$here/generate.py" --mode "$mode" --model "$MAGI2_MODEL" \
    --prompt-file "$inputs/prompt.txt" --reference "$inputs/ref_1.jpg" \
    --reference "$inputs/ref_2.jpg" --reference "$inputs/ref_3.jpg" --reference "$inputs/ref_4.mp4" \
    --width 896 --height 512 --frames 242 --fps 25 --steps "$steps" --seed 202 \
    --out "${MAGI2_OUTPUT:-outputs}/virginia_${label}.mp4" "${extra[@]}"
