#!/bin/bash
# Compare local llama-completion builds on identical prompts.
set -euo pipefail
mixed=0
if [[ ${1:-} == --mixed ]]; then
    mixed=1
    shift
elif [[ ${1:-} == --resident ]]; then
    mixed=2
    shift
fi
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 [--mixed|--resident] /path/to/old/llama-completion model.gguf [more-models...]" >&2
    exit 2
fi
export LC_ALL=C
here="$(cd "$(dirname "$0")" && pwd)"
old=$1
shift
new="$here/../build/mavericks/bin/llama-completion"
out="$here/logs/compare-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
prompt=$(printf 'This is a short story about a little dog that lived by the sea. %.0s' {1..8})
if ((mixed)); then
    prompt='The capital of France is'
fi
for model in "$@"; do
    for ((rep=1; rep<=${REPS:-3}; rep++)); do
        order=(cuda opencl)
        if ((rep%2 == 0)); then order=(opencl cuda); fi
        for backend in "${order[@]}"; do
            if [[ $backend == cuda ]]; then bin=$old; else bin=$new; fi
            log="$out/$(basename "$model")-$backend-$rep.log"
            echo "$log"
            params=(-ngl "${GPU_LAYERS:-99}" -c 1024 -n 64)
            if ((mixed==2)); then
                # Set the total layer count identically. Only OpenCL exposes two
                # partitions on this Mac. Supply their split as TENSOR_SPLIT.
                params=(-c 512 -b 128 -ub 128 -n 32 -lm mmap+mlock --no-repack -v -ngl "${GPU_LAYERS:-13}" -fit off)
                if [[ -n ${CPU_MOE_LAYERS:-} ]]; then params+=(-ncmoe "$CPU_MOE_LAYERS"); fi
                if [[ $backend == opencl ]]; then params+=(-ts "${TENSOR_SPLIT:?Set TENSOR_SPLIT for the two partitions}"); fi
            elif ((mixed)); then
                # Same total headroom on CUDA and the two OpenCL partitions.
                params=(-c 512 -b 128 -ub 128 -n 12 --no-repack -v)
                if [[ $backend == cuda ]]; then
                    params+=(--mmap -fitt 384)
                else
                    params+=(-lm mmap -fitt 192)
                fi
            fi
            "$bin" -m "$model" -p "$prompt" --ignore-eos -no-cnv -s 1 --temp 0 \
                "${params[@]}" -t 4 --offline >"$log" 2>&1 || {
                    tail -20 "$log" >&2
                    exit 1
                }
            if grep -qi 'no usable GPU found' "$log"; then
                echo "No GPU active in $log" >&2
                exit 1
            fi
            if ((mixed==2)) && ! grep -Eq "offloaded ${GPU_LAYERS:-13}/" "$log"; then
                echo "Unexpected offload count in $log" >&2
                exit 1
            fi
            grep 'eval time =' "$log"
        done
    done
done
"${PYTHON3:-python3}" - "$out" <<'PY'
import re
import statistics
import sys
from pathlib import Path

groups = {}
for log in sorted(Path(sys.argv[1]).glob("*.log")):
    model, backend, rep = log.stem.rsplit("-", 2)
    rates = re.findall(r"eval time = .*?([0-9.]+) tokens per second", log.read_text(errors="replace"))
    if len(rates) != 2:
        sys.exit(f"Missing timing data in {log}")
    groups.setdefault((model, backend), []).append(tuple(map(float, rates)))
print("Median tokens/s (prompt, generation)")
for (model, backend), trials in sorted(groups.items()):
    pp, tg = map(statistics.median, zip(*trials))
    print(f"{model}  {backend:6}  {pp:8.2f}  {tg:8.2f}")
PY
