#!/bin/bash
set -euo pipefail
if [ "$#" -gt 0 ]; then
    model="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
fi
cd "$(dirname "$0")/.."
export LC_ALL=C
bin=build/mavericks/bin
logs=MavericksSupport/logs
mkdir -p "$logs"
MavericksSupport/scripts/check-backport-markers.sh
for target in spir spir64; do
    MavericksSupport/toolchain/build/clang/bin/clang -target "$target" -x cl -cl-std=CL1.2 -Werror -fsyntax-only build/mavericks/mavericks/kernels.cl
done
for level in ssse3 avx f16c avx2; do
    obj="build/mavericks/mavericks/mavericks-cpu-$level.o"
    # A global initializer could run optimized code before CPU detection.
    otool -l "$obj" | awk '/sectname __mod_init_func/ {print; exit 1}'
    test "$(nm -gU "$obj" | awk '{print $3}')" = "_mavericks_cpu_$level"
done
for exe in llama llama-simple llama-completion llama-cli llama-server llama-bench llama-quantize test-backend-ops test-opencl-weights; do
    file="$bin/$exe"
    otool -L "$file" | awk 'NR>1 && $1 !~ /^\/(usr\/lib|System\/Library\/Frameworks)\// {print; exit 1}'
    otool -l "$file" | awk '/cmd LC_VERSION_MIN_MACOSX/ {getline; getline; ok=($2=="10.9")} /cmd LC_RPATH/ {bad=1} END {exit !ok || bad}'
    nm -gU "$file" | awk '$3 ~ /^_mavericks_cpu_(sse2|ssse3|avx|f16c|avx2)$/ {n++} END {exit n != 5}'
done
previous=
for level in sse2 ssse3 avx f16c avx2; do
    log="$logs/cpu-$level.log"
    GGML_OPENCL_DISABLE=1 GGML_MAVERICKS_CPU_MAX="$level" "$bin/llama-bench" --list-devices > "$log" 2>&1
    selected=$(sed -n 's/^Mavericks CPU backend: //p' "$log")
    test -n "$selected"
    if [ "$selected" != "$level" ]; then
        test "$selected" = "$previous"
        break
    fi
    previous=$level
    if [ "$#" -gt 0 ]; then
        GGML_OPENCL_DISABLE=1 GGML_MAVERICKS_CPU_MAX="$level" "$bin/llama-simple" -m "$model" -ngl 0 -n 4 "The capital of France is" >> "$log" 2>&1
    fi
    echo "CPU $level passed"
done
if [ "${GGML_OPENCL_DISABLE:-}" = 1 ]; then exit 0; fi
"$bin/llama-completion" --list-devices > "$logs/devices.log" 2>&1
cat "$logs/devices.log"
grep -q 'OpenCL0:' "$logs/devices.log" || { echo "No compatible OpenCL GPU" >&2; exit 1; }
test_ops() {
    local log="$logs/$1.log"
    shift
    if ! "$bin/test-backend-ops" -b "$device" "$@" > "$log" 2>&1 || ! grep -Eq '[1-9][0-9]*/[1-9][0-9]* tests passed' "$log"; then
        tail -30 "$log" >&2
        exit 1
    fi
    grep 'tests passed' "$log"
}
"$bin/test-opencl-weights"
device=OpenCL0
test_ops matrix -o MUL_MAT -p 'type_a=(q[456]_K|q4_0|q8_0|f16|f32),type_b=f32,(m=(16|32|64),n=(1|2|4|8|16|32),k=(256|512|1024)|m=100,n=33,k=(16|32|48)|m=1025,n=383,k=1024|m=128,n=(128|256),k=4096|m=32,n=509,k=2112),'
test_ops attention -o FLASH_ATTN_EXT -p 'hsk=(64|128|256|512),hsv=(64|128|256|512),nh=(8|4),nr23=\[4,1\],kv=(512|1024),nb=(1|32),mask=1,sinks=0,max_bias=0.*type_K=f16,type_V=f16'
for device in OpenCL0 OpenCL0b; do
    if grep -q "$device:" "$logs/devices.log"; then
        test_ops "experts-$device" -o MUL_MAT_ID -p 'type_a=(q4_K|q6_K|q4_0|q8_0),type_b=f32,n_mats=(4|8|16|512),n_used=(2|4|10),b=.,m=(72|202|128|256),n=(1|4|13|24),k=(128|256|512|2048),'
    fi
done
device=OpenCL0
test_ops norm-graphs -o 'RMS_NORM_MUL_ROPE,RMS_NORM_MUL_ADD,ADD_RMS_NORM_MUL'
test_ops operators -o 'ARGSORT,SUM_ROWS,CLAMP,DIV,RMS_NORM,GELU,SILU,TANH,ROPE,SOFT_MAX,SET_ROWS,GET_ROWS,SWIGLU,GEGLU,ADD,MUL,SCALE,CONT,CPY,DUP'
if [ "$#" -gt 0 ]; then
    gpu_layers="${GPU_LAYERS:-99}"
    for layers in 0 "$gpu_layers"; do
        "$bin/llama-simple" -m "$model" -ngl "$layers" -n 16 "The capital of France is" 2>"$logs/model-$layers.log"
    done
    grep -E 'OpenCL0b? model buffer|offloaded [1-9]' "$logs/model-$gpu_layers.log"
    grep -q 'OpenCL0b\{0,1\} model buffer' "$logs/model-$gpu_layers.log"
fi
