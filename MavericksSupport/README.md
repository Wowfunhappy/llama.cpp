# llama.cpp on OS X Mavericks

This x86-64 port uses Apple's OpenCL 1.2 framework, Accelerate and the ggml
CPU backend. It was built and tested on OS X 10.9.5 with a Core i7-4790K
and a GeForce GTX TITAN Black. The initial upstream base is
`5090ef2882aa8c665218b633b840ef48afd186c0` (b13710).

## Build

Install Apple's Mavericks Command Line Tools and Python 3. The build uses
the system Python 2 for Ninja's bootstrap and Python 3 for the LLVM runtime
build and checks. Set `PYTHON3` to its absolute path if needed. From the
repository root run

```sh
./MavericksSupport/build.sh
build/mavericks/bin/llama-cli --list-devices
```

The first build unpacks the Clang 22.1.1 toolchain, builds Ninja 1.11.1 and
CMake 3.19.8 with Apple's tools, then builds MacPorts Legacy Support and the
LLVM 14.0.6 C++ runtimes locally. All inputs are in `toolchain/vendor` and
`deps/vendor`. The scripts need no downloads, CUDA installation, Homebrew,
or system library changes. Use `JOBS=4` to limit parallelism. Extra arguments
to `build.sh` go to CMake. To check vendored inputs independently, run
`LC_ALL=C shasum -a 256 -c MavericksSupport/SHA256SUMS`.

The build caches its results in `MavericksSupport/toolchain/build`,
`MavericksSupport/deps/build` and `build/mavericks`. Remove those generated
directories to reset the build, including after moving the checkout.

## Portable executables

Copy any tool from `build/mavericks/bin` to another Intel Mac running
Mavericks. Each tool embeds its OpenCL kernels, CPU backends and C++
runtime. It loads only system libraries and frameworks. The model file
is separate. The toolchain and build dependencies are only used at build
time. Testing so far used the Mac listed above.

The default build targets baseline x86-64 (SSE2). At startup the CPU
registry selects the highest supported level in the table. AVX paths
also require the OS to save both XMM and YMM state. No code is compiled
on the destination Mac apart from OpenCL driver compilation of GPU kernels.

| Level | CPU requirements in addition to the previous row |
| --- | --- |
| `sse2` | Baseline x86-64 |
| `ssse3` | SSE3 and SSSE3 |
| `avx` | SSE4.1, SSE4.2, POPCNT, XSAVE and AVX |
| `f16c` | F16C |
| `avx2` | AVX2, FMA and BMI2 |

For diagnostics, `GGML_MAVERICKS_CPU_MAX=sse2` restricts the CPU backend to
the baseline. Any level in the table can be used as a ceiling. The selected
level is printed to stderr when the variable is set. Leave it unset for
automatic selection. GPU support still depends on the installed OpenCL
driver. Use `GGML_OPENCL_DISABLE=1` to run entirely on the CPU.

`cpu/variants.cmake` builds the upstream CPU sources once per level.
The Mavericks linker combines each optimized variant into a relocatable
object with one exported registration function. This prevents optimized
functions from replacing baseline functions at link time. The Wuffs image
decoder uses its portable implementation because its own AVX2 check
does not test OS support for YMM state.

## Run with a local GGUF

```sh
model=/path/to/model.gguf
bin=build/mavericks/bin
"$bin/llama-cli" -m "$model" -c 2048 -p "What is the capital of France?" -st
"$bin/llama-server" -m "$model" -c 2048 --host 127.0.0.1 --port 8080
```

The CLI and server fit layers to the available GPU budget automatically.
Use `-ngl 0` for CPU inference or set `GGML_OPENCL_DISABLE=1` to skip
OpenCL discovery entirely. Use `-ngl 16` to request 16 layers. If allocation
fails, lower the layer count or context length. Leave Flash Attention on auto to use the fused
F16 K/V kernel when supported, or specify `-fa off`. The default build omits OpenSSL and the browser UI.
Use local models and access the server through its HTTP API on localhost.

The build also produces the unified `llama` binary, `llama-completion`,
`llama-simple`, `llama-bench`, `llama-quantize`, `test-backend-ops` and
`test-opencl-weights`.

### Memory and the NVIDIA driver

On the TITAN Black, `OpenCL0` and `OpenCL0b` are two partitions of **one
physical GPU**. Each reports 3072 MiB total. Its 2560 MiB budget includes
96 MiB of reusable scratch space, leaving 2464 MiB for tensors. This leaves
1024 MiB of the 6 GiB for the driver, display and other applications.
The reported free figure tracks this backend's remaining budget. Other applications can still use some of the same physical memory.

In a standalone allocation test on Mavericks, one process failed at about
3552 MiB, including with two OpenCL contexts or OpenGL-shared buffers.
Mistral 7B uploads could crash inside NVIDIA's `gldLoadBuffer` even though
`clCreateBuffer` succeeded. Two processes held 4608 MiB simultaneously.
The 2560 MiB limit per process provides headroom below that observed limit.
It applies to weights, KV cache and scratch space combined. Allocation
groups are 32 MiB, with larger individual tensors allowed up to the
device's single-allocation limit.

On NVIDIA cards with at least 4 GiB, ggml splits whole layers between the
main process and a worker. The worker starts on the first allocation for
the second partition and exits when the parent closes the connection.
The programs use a private socket pair and an 8 MiB shared memory region.
Each side keeps its own weights and KV state in GPU memory. No daemon,
network service or additional binary is required. Set
`GGML_OPENCL_SINGLE_PROCESS=1` to disable the worker. For a model that fits
in 2464 MiB including the context and compute buffers, `--device OpenCL0` also avoids the worker.

### Computation

For eligible Q4_K, Q6_K and Q4_0 weights, the backend interleaves groups of 32 rows in
place. Adjacent lanes read adjacent words during generation. This permutation
leaves the quantized data intact and is reversed for readback, modification
or use in the standard layout. The prompt kernels expand only the current
slab into scratch. The width of the reduction slices depends on the matrix
shape. It determines how many independent products the GPU can schedule
before combining their partial sums. Short Q4_K and Q6_K inputs share
decoded weights between pairs of tokens. The last partial prompt tile can
use a 16, 32 or 64 column product instead of padding to 128 columns.
For 9 to 32 tokens, the Q4_K product can decode the weights directly into
workgroup memory, skipping the expanded weight slab. For single-token
Q4_K and Q6_K products with many input features and few output rows,
the GPU splits the dot products into independent groups and sums their
partial results. The number of groups depends on the compute-unit count,
matrix dimensions and scratch space. For wide Q4_K projections with at
least 8,192 rows and 3,072 input features, the kernel factors the scale
and minimum out of each 32-value dot product. This lets all rows reuse
the same activation sums. The weight representation stays unchanged.

When a per-feature multiply is the only consumer of an RMS normalization,
the GPU can apply the weight during normalization. If a residual addition
immediately precedes the normalization, the same kernel can also perform
the addition. It writes the residual for any later branches that need it.

Attention has separate paths for short queries and prompts. The decoder
computes partial softmax results over groups of keys and combines them with
a shared maximum. For larger prompts, the GPU batches groups of heads and
slices queries to fit scratch. The converted keys and values stay in
scratch across query slices. Softmax reuses the score buffer and the value
product transposes small tiles locally. For selected short query batches
and irregular key lengths, a single kernel processes 16 queries and 16
keys per tile. It computes the running softmax and weighted output without
writing scores to global memory. The build specializes this kernel for
64- and 128-element heads. Dispatch checks the compiled kernel's group
limit and local memory usage on the selected device. The kernels use F32
arithmetic with F16 storage conversions.

The scheduler can submit a GPU graph and start independent CPU work
while the GPU runs. In particular, the first CPU layers of a new prompt
microbatch can overlap the final GPU layers of the preceding one. The
in-order queue preserves device dependencies. Events fence reads into
host memory, and reads through the worker finish before its shared
staging area is reused. Single-token graphs finish synchronously because
generating the next token depends on the result.

Matrix multiplication supports F32, F16, Q4_0, Q8_0, Q4_K, Q5_K and Q6_K
weights. The backend implements indexed expert products for Q4_0, Q8_0,
Q4_K and Q6_K, including per-expert and per-channel scales. Small router
sorts, row sums, gathers and broadcast arithmetic can run on the GPU so
the scheduler only needs to send expert inputs to the CPU when the weights
reside there. It also supports RMS normalization, standard and NeoX RoPE,
masked softmax, F16 KV Flash Attention, gather/scatter, copies, arithmetic
and common feed-forward activations. Other types and operations can run on
the CPU via ggml's scheduler. The backend serializes kernels on integrated
GPUs as a precaution for the Mavericks Intel driver. Only the TITAN Black
was tested here.

### Models larger than a single partition

Use a local SSD. For models that exceed the combined budget, leave the GPU
layer count unset and use `-fitt 192` to reserve 192 MiB per partition
during fitting. The upstream default of 1024 MiB applies to each logical
device separately. Reduce batch and context size to leave room for weights.

On the TITAN Black, the following settings keep Mistral 7B entirely on the
GPU and use a mix of CPU and GPU layers for Gemma 4. These commands assume
the GGUF files are in the current directory and `bin` points to the build's
`bin` directory.

```sh
"$bin/llama-cli" -m Mistral-7B-Instruct-v0.3-Q4_K_M.gguf -ngl 99 -c 1024
"$bin/llama-cli" -m gemma-4-26B_q4_0-it.gguf -c 512 -b 128 -ub 128 -ngl 13 -ts 9,4 -ncmoe 22 -lm mmap --no-repack
"$bin/llama-cli" -m gemma-4-31B_q4_0-it.gguf -c 512 -b 128 -ub 128 -ngl 13 -ts 8,5 -lm mmap --no-repack
```

With ample free RAM, use `-lm mmap+mlock` in place of `-lm mmap` for the
two Gemma models. This keeps the CPU weights resident for the life of the
process and avoids waiting for storage when a different expert is selected.
Leave enough RAM for other applications. On a busy machine, use ordinary
`mmap` and a smaller model if necessary. Avoid combining a second CPU
weight representation with locked mappings when RAM is tight.

* The 13.4 GiB Gemma 4 26B model is a mixture of experts. `-ncmoe 22`
  keeps the first 22 layers' expert matrices on the CPU. The GPU can
  still handle shared work in some of those layers. The 9,4 split leaves
  extra space for the output matrix on the second partition.
* The 16.4 GiB Gemma 4 31B model is dense. Every generated token visits
  almost all the weights. With heavy memory pressure we saw a single
  decode step take 42 seconds as the system reread weights from storage.
  The benchmark below used the same Mac with more RAM available.
* For a different quantization, batch size or context size, start with
  automatic fitting. The explicit counts above are specific to these GGUFs.

## Verify

```sh
./MavericksSupport/test.sh
./MavericksSupport/test.sh "$model"
GGML_OPENCL_DISABLE=1 ./MavericksSupport/test.sh "$model"
GPU_LAYERS=16 ./MavericksSupport/test.sh "$model"
build/mavericks/bin/llama-bench -m "$model" -ngl 0,99 -p 128 -n 64 -r 3
```

The test script checks source markers, deployment targets, dynamic
dependencies, CPU backend isolation and CPU feature selection. A model
argument exercises every CPU level supported by the host. Use a small
model for this check. With `GGML_OPENCL_DISABLE=1` the script stops after
the CPU checks. Otherwise it also tests GPU discovery and selected upstream
CPU-reference cases.
It uses the bundled Clang to check OpenCL 1.2 syntax for 32-bit and
64-bit SPIR targets before compiling the kernels with the GPU driver.
`test-opencl-weights` checks each partition against double-precision dot
products on dequantized data, applies a partial update, switches between
prompt and decode shapes and checks exact byte recovery. It also tests
expert selection, skipped slots and three scale layouts. The attention
tests compare sampled results to an independent CPU calculation across
head and query boundaries, including padded queries, fully masked rows,
broadcast masks and logit soft-capping. The normalization graph tests
cover RoPE at 65,536 positions. The asynchronous read test reuses both
the tensor buffers and the event and verifies the results of both graphs.

A model argument also runs greedy inference with CPU and GPU and checks
that model data went to OpenCL. The default smoke test requests 99 layers,
so set `GPU_LAYERS` for larger models. Logs go under `MavericksSupport/logs`.
The benchmark above is for a model that fits entirely. It runs CPU first.

### Reproduce the CUDA comparison

The old CUDA build and this fork use different llama.cpp revisions. These
tests compare the actual executables on the same machine. The script
alternates run order for three repetitions and takes the median of each
timing. It saves raw logs, including generated text, in
`MavericksSupport/logs`. Set `REPS` to change the number of repetitions.

```sh
old=../llama.cpp-old.cpp/build-manual/llama-completion
./MavericksSupport/compare.sh "$old" \
    Llama-3.2-1B-Instruct-Q4_K_M.gguf Llama-3.2-3B-Instruct-Q4_K_M.gguf Mistral-7B-Instruct-v0.3-Q4_K_M.gguf
CPU_MOE_LAYERS=22 TENSOR_SPLIT=9,4 ./MavericksSupport/compare.sh --resident "$old" gemma-4-26B_q4_0-it.gguf
TENSOR_SPLIT=8,5 ./MavericksSupport/compare.sh --resident "$old" gemma-4-31B_q4_0-it.gguf
```

* The first command requests all layers on the GPU. It uses a 122-token
  prompt, a 1024-token context and 64 generated tokens (63 timed decode
  steps). Use `GPU_LAYERS` to override the layer count.
* `--resident` locks the CPU weights for the duration of the process.
  Only use it with enough free RAM. It requests 13 layers on the GPU
  on both builds, with the same CPU expert placement, no CPU repacking,
  a 512-token context, 128-token batches, six prompt tokens and 32
  generated tokens (31 timed decode steps). The split ratios apply only
  to the two OpenCL partitions. The CUDA build uses one device.
* `--mixed` is an alternative diagnostic for systems with less free
  RAM. It uses ordinary memory mapping with automatic fitting, six prompt
  tokens and 12 generated tokens. Expert paging, filesystem caching and
  different automatic layer placements can dominate this result.

### Earlier CUDA comparison on the TITAN Black

Median tokens per second, with four CPU threads, greedy decoding and auto
Flash Attention. The first three models fit in VRAM. Both Gemma models
used `--resident`. These results predate the fused Q4_K product and
asynchronous graph submission. The Gemma 31B results also predate the
first round of OpenCL changes below. Compare the two backends within a
row. These timings exclude model loading and warmup.

| Model | CUDA prompt | OpenCL prompt | CUDA generation | OpenCL generation |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.2 1B Instruct | 379.92 | 565.82 | 54.67 | 65.37 |
| Llama 3.2 3B Instruct | 172.38 | 206.27 | 20.82 | 29.47 |
| Mistral 7B Instruct v0.3 | 76.64 | 79.93 | 10.72 | 16.18 |
| Gemma 4 26B MoE | 11.58 | 18.38 | 9.87 | 12.93 |
| Gemma 4 31B | 1.87 | 2.51 | 1.46 | 1.67 |

The 7B prompt result is close enough to change with GPU clocks and
background load. The OpenCL build reported higher median load times in
this comparison. Filesystem cache state can substantially affect this
measurement. Long-running CLI sessions and servers amortize this cost.

| Model | CUDA load (s) | OpenCL load (s) |
| --- | ---: | ---: |
| Llama 3.2 1B | 0.60 | 1.18 |
| Llama 3.2 3B | 1.11 | 2.54 |
| Mistral 7B | 1.82 | 3.97 |
| Gemma 4 26B | 3.70 | 8.11 |
| Gemma 4 31B | 5.88 | 10.38 |

The generated text matched between builds in the smaller Llama runs checked.
Mistral's greedy continuation diverged after the first part of the story.
These performance checks do not establish identical logits or quality.

The expanded suite passed 244 matrix tests, 33 attention tests, 18 indexed
expert tests on each partition, 275 normalization graph cases and 681
other operator cases. The port tests cover eight matrix shapes,
three expert scaling modes, six attention shapes and one asynchronous
read test per partition.

### First OpenCL comparison

These measurements compare two builds of the Mavericks backend at
`5090ef2` on the same TITAN Black. The baseline predates the narrower
prompt tiles, paired token products, Q6_K packing, fused RMS scaling and
batched attention. All dispatch choices added here depend on tensor
shapes, data types and workspace capacity. Other GPU models remain untested.

The table gives tokens per second for Q4_K_M weights. Each cell shows the
baseline followed by the new build. A dash means the case was skipped.
Each value averages two three-repetition runs, reversing the order of
the builds for the second run. The 2,048-token case used a single
three-repetition run per build, new build first. Generation used 64 tokens
for Llama and 32 for Mistral.

| Test | Llama 3.2 1B | Llama 3.2 3B | Mistral 7B |
| --- | ---: | ---: | ---: |
| Prompt 6 | 118.5 to 149.0 | - | - |
| Prompt 12 | 68.3 to 123.9 | - | - |
| Prompt 24 | 81.6 to 257.3 | 23.5 to 70.8 | 10.6 to 34.5 |
| Prompt 32 | 155.8 to 322.9 | - | - |
| Prompt 64 | 304.0 to 350.2 | 96.8 to 126.6 | - |
| Prompt 128 | 579.3 to 540.4 | 185.9 to 187.5 | 81.1 to 81.8 |
| Prompt 160 | 409.1 to 509.3 | - | - |
| Prompt 512 | 643.5 to 601.7 | 203.8 to 204.7 | - |
| Prompt 1,024 | 322.8 to 586.3 | - | - |
| Prompt 2,048 | 185.6 to 551.4 | - | - |
| Generation | 57.5 to 63.7 | 25.5 to 28.7 | 14.3 to 16.2 |

The 1B results at 128 and 512 tokens varied with run order. The first
baseline run reached 620 and 691 tokens/s, and the second reached 538
and 596. A separate check using only those lengths and generation
(baseline, new, new, baseline) gave 535 to 546 and 596 to 602 tokens/s,
respectively. Treat performance at these lengths as roughly unchanged.

Run the same commands with each build's `llama-bench` and the corresponding
model paths. The generation test in `llama-bench` runs separately from the
prompt test, so these numbers differ from the `llama-completion` comparison.

```sh
bench() {
    "$bin/llama-bench" -m "$1" -ngl 99 -fa on -ub 512 -t 4 -r 3 -p "$2" -n "$3"
}
bench "$llama1" 6,12,24,32,64,128,160,512,1024 64
bench "$llama1" 2048 0
bench "$llama3" 24,64,128,512 64
bench "$mistral" 24,128 32
```

### Fused products, tiled attention and asynchronous execution

The baseline for this comparison includes the first round of OpenCL
changes. Both builds used the same upstream revision and Q4_K_M files
on the TITAN Black. Each cell gives tokens per second before and after,
averaged over two runs of two repetitions. Generation used 64 tokens.
A dash indicates a case that was skipped. Timings exclude model loading.

| Test | Llama 3.2 1B | Llama 3.2 3B | Mistral 7B |
| --- | ---: | ---: | ---: |
| Prompt 8 | 175.84 to 188.89 | - | - |
| Prompt 12 | 126.65 to 194.38 | 31.36 to 62.36 | 16.02 to 30.94 |
| Prompt 16 | 170.49 to 256.60 | - | - |
| Prompt 24 | 260.19 to 306.91 | 70.96 to 105.43 | 34.39 to 45.91 |
| Prompt 32 | 338.16 to 401.29 | - | - |
| Prompt 64 | 394.92 to 389.46 | - | - |
| Prompt 128 | 598.75 to 573.36 | 188.15 to 189.23 | 81.25 to 82.07 |
| Generation | 69.66 to 70.28 | 28.81 to 29.16 | 15.68 to 16.51 |

Run the commands twice per build with the corresponding binary and model
paths. The Llama 1B runs used new, baseline, baseline, new order. For 3B
and 7B, both baseline runs preceded the two measurements with the separate
kernel for wide projections. The 1B sweep preceded that kernel change.
Its projections do not meet the size threshold. Small differences are
sensitive to GPU clocks and background load.

```sh
bench_opencl() {
    "$bin/llama-bench" -m "$1" -ngl 99 -fa on -ub 512 -t 4 -r 2 -p "$2" -n 64
}
bench_opencl "$llama1" 8,12,16,24,32,64,128
bench_opencl "$llama3" 12,24,128
bench_opencl "$mistral" 12,24,128
```

The largest gains were on short prompts. The 1B results at 64 and 128
tokens were lower in this sweep. A separate check using
`-p 512,64,128 -n 0 -r 6` and reversing the order of the builds gave
355.9 to 357.0 at 64 tokens and 544.6 to 549.3 at 128 tokens. Each of
these sizes uses the same matrix product in both builds.

For a mixed CPU/GPU test, Llama 1B used 13 GPU layers, a 512-token prompt
split into eight microbatches and one OpenCL partition. Throughput averaged
250.1 to 282.6 tokens/s across two runs of three repetitions in each build.
Independent microbatches allow the CPU and GPU to work concurrently.

```sh
GGML_OPENCL_SINGLE_PROCESS=1 "$bin/llama-bench" -m "$llama1" -ngl 13 -fa on -ub 64 -p 512 -t 4 -n 0 -r 3
```

Gemma 4 26B Q4_0 used the resident settings above with 96 generated tokens
(95 timed decode steps). Across two runs per build, the six-token prompt
averaged 19.18 to 21.10 tokens/s and generation averaged 13.14 to 13.07.
This test used the revised synchronous decode path. It preceded the final
Q4_K kernel change, which does not apply to these Q4_0 matrices.

## Keep upstream changes visible

`mavericks.cmake` uses CMake's project include hook and a deferred call to
attach the backend to the existing ggml target. Upstream's registry already
supports `GGML_USE_OPENCL`. Keep stock `GGML_OPENCL` off in this build,
since its kernels require OpenCL 2.0 and FP16 arithmetic. The regular
upstream build remains unchanged.

Keep port code here. When a change elsewhere is unavoidable, put a
`// MAVERICKS: reason` comment in each divergent hunk or within three lines
above it, using the file's comment syntax. Keep disabled upstream lines in
place behind a guard or as comments. The checker flags missing markers,
pure deletions, deleted files, whitespace-only changes and unmarked new
files, including untracked files visible to Git.

```sh
./MavericksSupport/scripts/check-backport-markers.sh
./MavericksSupport/scripts/check-backport-markers.sh upstream/master
```

The default compares the working tree to the merge base of HEAD and
`upstream/master`. Pass a revision explicitly while merging or if the
remote is named differently. The original port has zero changes outside
this directory.

## Provenance

The bootstrap scripts, compiler bundle, dependency sources and the initial
tiled matrix kernel were adapted from the local NeMo-Speech.cpp Mavericks
port. The OpenCL backend uses ggml device buffers and a separate kernel
implementation for quantized decoding. The marker rules follow the
WFH-Wineskin and AquaWebKit support trees. See `licenses/`, the compiler
bundle's `LICENSE.TXT` and the licenses in each source archive. Retain the
applicable notices when distributing binaries.
