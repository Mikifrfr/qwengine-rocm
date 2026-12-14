<p align="center">
  <img src="docs/assets/project-moonshot-creed.png" alt="The Eternal Creed of Project Moonshot — The Hardware Remained Unchanged. The Ambition Did Not. Ad Astra Per Inferentiam." width="680" />
</p>

# qwengine-rocm

C++20/HIP inference engine for **Qwen4-35B-A3B** on Windows and AMD RDNA3 (`gfx1101`).
It loads native **EXL3** checkpoints as well as GGUF weights, keeps the 10.7 GiB PLE n-gram
engram host-mapped, supports a Q4_0 paged KV cache, ordered-GR long-chunk prefill, native **MTP
speculative decoding** (including exact lossless Temperature 1.0 tree verification with PLE) and
**DFlash2** drafting, and serves an OpenAI-compatible HTTP API. There is no CUDA in this tree.

Targets: `qwengine-rocm.exe`, `qwengine-rocm-serve.exe`, `qwengine-rocm-bench.exe`.

## Status

The engine is functional on the reference platform: EXL3 + PLE loading, Qwen4 MoE, QSA/GDN/GR
kernels, paged KV, ordered-GR long-chunk prefill, native MTP and DFlash2 speculative decoding,
HIP-graphed device-resident step execution, streaming chat completions, and tool calling are
implemented. The default path is the validated bit-exact baseline; newer fused RDNA3 kernels and
speculative tree modes sit behind opt-in `QWR_*` environment flags (default OFF) documented next to
their sources. Unsupported shapes fall back explicitly.

The current reference stack pairs the ordered-GR prefill kernels with the sampled Temperature 1.0
Tree4 MTP path: about **130-140 t/s decode** in live multi-turn Discord chats and **2,265-2,567
t/s prefill** depending on chunk size (see [Performance](#performance)).

Reference results on an **RX 7800 XT 16 GB (`gfx1101`)** are listed in
[Performance](#performance). They are measurements from the reference system, not guarantees.

## Requirements

- Windows 10/11 x64.
- AMD RDNA3 GPU; the build defaults to `gfx1101`. Override with `-DCMAKE_HIP_ARCHITECTURES=...`.
- ROCm SDK with HIP clang. The build expects the SDK layout used by the ROCm Python packages
  (`_rocm_sdk_devel/include/hip`, `_rocm_sdk_devel/lib/llvm/bin/clang++.exe`); a system ROCm
  installation that exports a standard `hip-config.cmake` also works.
- CMake 3.28+, Ninja, and Visual Studio 2022 Build Tools for the host toolchain.
- Python 3.10+ only for the helper scripts (model download, GGUF inspection).

## Third-party sources

The audited third-party payload is vendored under `third_party/` (about 5.2 MB). A separate tree
can be used instead by setting `QWR_THIRD_PARTY`. The build uses:

| library | used by |
|---|---|
| `cpp-httplib` | HTTP server |
| `llama-jinja` | chat templates |
| `nlohmann/json` | protocol and metadata |
| `spdlog` | logging |
| `utf8proc` | tokenizer / unicode |

Override with `QWR_THIRD_PARTY` only if you keep a separate copy. The configure fails with an
explicit message if no tree is found.

## Build

Run these commands from an **x64 Native Tools Command Prompt for VS 2022**, or call
`vcvars64.bat` first so clang can find the MSVC linker and resource compiler.
`build-local.bat` does that automatically.

```bat
set QWR_ROCM_SDK=C:\path\to\_rocm_sdk_devel
cmake --preset sdk
cmake --build --preset sdk -j 6
ctest --preset sdk
```

Without presets:

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQWR_BUILD_TESTS=ON ^
  -DCMAKE_PREFIX_PATH="%QWR_ROCM_SDK%" ^
  -DCMAKE_C_COMPILER="%QWR_ROCM_SDK%\lib\llvm\bin\clang.exe" ^
  -DCMAKE_CXX_COMPILER="%QWR_ROCM_SDK%\lib\llvm\bin\clang++.exe" ^
  -DCMAKE_HIP_COMPILER="%QWR_ROCM_SDK%\lib\llvm\bin\clang++.exe" ^
  -DCMAKE_HIP_ARCHITECTURES=gfx1101
cmake --build build -j 6
ctest --test-dir build --output-on-failure
```

`cmake --preset dev` can be used when the ROCm SDK is already found by CMake's normal search
paths. The `sdk` preset reads `QWR_ROCM_SDK` from the environment.

## Models

Model weights are not part of this repository. The engine accepts:

- **EXL3 checkpoint** — `Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB` directory with the 13 safetensors
  shards and tokenizer files. `tools/download_mia_exl3_16gb.py` downloads the required shards.
- **PLE engram** — `Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf` (IQ4_NL n-gram table), passed
  with `--ple`. It stays host-mapped; it is not copied into VRAM.
- **GGUF shard 1** — the `00001-of-00002.gguf` file for the GGUF weight path.
- **DFlash2 drafter** (optional) — `dflash2-Qwen4-35B-A3B-Q8_0.gguf`, passed with `--dflash`.

Keep checkpoints under `models/` or pass absolute paths. Large weights are ignored by git.

## Run

```bat
qwengine-rocm-serve.exe ^
  --exl3  C:\models\qwen4_exl3_16gb ^
  --ple   C:\models\Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf ^
  --gguf  C:\models\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf ^
  --host 127.0.0.1 --port 8092 --ctx 131072 --prefill-chunk 512
```

The server exposes `/health`, `/v1/models` and `/v1/chat/completions` (streaming and
non-streaming, OpenAI tool calling). The default bind address is loopback only; pass `--host`
and `--port` explicitly to expose it elsewhere.

Native MTP (exact lossless Temperature 1.0 tree-of-4 verification + ordered-GR RDNA3 decode stack;
see [Performance](#performance) for the measured result):

```bat
set QWR_ASTRA_RESIDENT=3
set QWR_ASTRA_ROOT_COLS=131072
set QWR_DRAFT_VOCAB=65536
set QWR_EXL3_GEMV_PAIR=1
set QWR_EXL3_T1_DEEP=1
set QWR_MOE_FUSE_T1=1
set QWR_MOE_UP_SLICES=2
set QWR_MTP=1
set QWR_MTP_DRAFT_FAST=1
set QWR_MTP_DRAFT_TEMP=0.85
set QWR_MTP_K=2
set QWR_MTP_TREE4=1
set QWR_ROUTER_BF16=1
set QWR_ROUTER_WIDE=1
set QWR_SPEC_SAMPLED=1
set QWR_SPEC_T1_SAMPLER=1
set QWR_SUP12_COMBINE_64=1
set QWR_SUP12_GDN_NORM_ROT=1
set QWR_SUP12_GR_NOWRITE=1
set QWR_SUP12_ROT_DEDUP=1
set QWR_SUP2_FLOAT_BATCH=1
set QWR_SUP2_MOE_DOWN=1
set QWR_SUP6_SHARED_FUSE=1
set QWR_SUP7_QSA_KVI_FUSE=1
set QWR_SUP7_ROUTER_GATE=1
set QWR_SUP7_TREE4_FAST=1
set QWR_SUP8_PLE_MAPPED=1
set QWR_SUP8_SLICE1_FUSE=1
set QWR_SUP9_MOE_DN_S1=1
set QWR_SUP_DENSE=1
set QWR_SUP_MOE_ONESHOT=1
set QWR_TRELLIS_REPACK=1
set QWR_W11_GEMV_FIX=1
set QWR_W12_ASC_MOE_T3_FAST=1
set QWR_W12_CM1_MOE_SUB6MS=1
set QWR_W12_CM1_POLSKI_MALL=1
set QWR_W12_CM1_QSA_GDN_T4=1
set QWR_W12_CP1_MTP_PREFILL=1
set QWR_W12_INF_MTPGRAPH=1
set QWR_W12_MB_ATTN_GDN_T8=1
set QWR_W12_MB_MOE_DEDUP=1
set QWR_W12_MEGAMTP=1
set QWR_W12_MIX=1
set QWR_W12_MOON_SHORTHEAD=1
set QWR_W12_MOON_TREE16=1
set QWR_W12_OV2_VRAM_CUT=1
set QWR_W12_RAIL_MIXBASE=1
set QWR_W12_RAIL_VERHEAD=1
set QWR_W12_SUP1_STEPMAPPED=1
set QWR_W12_VERIFYT4=1
set QWR_ASTRA_GR=1
set QWR_ASTRA_TREE_INDEX=1
set QWR_ASTRA_INDEX=4
set QWR_SHEXP_BW=1
set QWR_SUP9_SHORTHEAD_FUSE=1
set QWR_PLE_PREWARM=1
set QWR_C14_SPIN_SYNC=1
set QWR_C14_FLOAT_WMMA=1
set QWR_C14_MOE_PREFILL=1
set QWR_C14_MOE_HORIZ=1
set QWR_C14_MOE_DN4=1
set QWR_SUP4_RAIL_U2=1
set QWR_C14_GDN_PRE_FUSE=2
set QWR_C14_ROUTER_TOPK_FUSE=1
set QWR_C14_WS_U2=1
set QWR_C14_GR_PREFILL=1
set QWR_C14_PLE_ASYNC=1
set QWR_ASTRA_OVERLAY=1
set QWR_ASTRA_TAIL=1
set QWR_ASTRA_LONG_CHUNK=1
set QWR_ASTRA_ARENA=1
set QWR_ASTRA_GR_ORDER=1
qwengine-rocm-serve.exe ... --ctx 32768 --prefill-chunk 512 --spec mtp
```

To maximise long-prompt prefill, use `QWR_ASTRA_LONG_CHUNK=1` with `--prefill-chunk 1024`
(see [Performance](#performance)).
DFlash2:

```bat
qwengine-rocm-serve.exe ... --dflash C:\models\dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec dflash
```

Benchmark:

```bat
qwengine-rocm-bench.exe --exl3 C:\models\qwen4_exl3_16gb ^
  --ple  C:\models\Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf ^
  --gguf C:\models\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf ^
  -p 512 -n 128 --ctx 131072
```

## Tests

`ctest` runs the unit, numerical and bit-exactness suites. `tests/test_exl3.cpp` and
`tests/test_exl3_ws.cpp` assert memcmp-level equality on the accumulation paths, and
`tests/test_gdn.cpp` does the same for the recurrent kernels. `tools/` contains the GGUF
inspection helpers and the golden/DFlash token scripts used by the merge gates.

GGUF tests require the real shard files; the EXL3 tests synthesise their trellis data and need no
checkpoint.

## Performance

Reference system: **AMD Radeon RX 7800 XT 16 GB (`gfx1101`, 60 CUs, 624 GB/s)**, Windows 11 (WDDM),
EXL3 16 GB checkpoint + host-mapped PLE engram, `0/96` golden parity verified on the reference stack.

| path | measured |
|---|---|
| **lossless Temperature 1.0 multilingual chat (32K ctx, MTP `T=4` tree, ordered-GR stack)** | **~130-140 t/s decode in live multi-turn Discord chats** (125-149 t/s across requests; 5-chat lab harness **114.4-115.3 t/s median / 117.4-117.8 t/s weighted**, 8.49-8.52 ms per emitted token) |
| **lossless Temperature 1.0 sampled decode, 64K / 128K (CLI, `-p 512 -n 64 --seed 73`)** | **146.6-151.6 t/s** (15.88-16.42 ms/round) / **141.4-143.5 t/s** (16.78-17.02 ms/round) |
| **prefill, 64K / 128K (`--prefill-chunk 512`)** | **2,265-2,317 t/s** / **2,213-2,234 t/s** (1.8-2.3k t/s depending on run state) |
| **prefill, long-chunk (`QWR_ASTRA_LONG_CHUNK=1 --prefill-chunk 1024`, P2048)** | **2,407-2,567 t/s** |
| 256K archive validation (ordered GR) | 1,507-1,559 t/s cold prefill, 66-79 t/s decode, 3/3 retrieval cold and warm |

Earlier Cycle 7 measurements on the same reference system (pre-ordered-GR stack, kept for
reference): greedy MTP (`K=2`) decode 64K **163.01 t/s** (17.07 ms/round, `0/96` golden drift);
greedy DFlash2 decode 128K 145-150 t/s (45.5-46.4 ms/round); plain `T=1` decode 64K / 128K
**78.62 / 77.34 t/s**; 512-token-chunk prefill 64K / 128K **1,657.7 / 1,630.9 t/s**.

Key verified architectural wins in the current `master` stack (all opt-in, default OFF):
- **Ordered-GR and long-chunk prefill:** `QWR_ASTRA_GR` distributes the six independent split waves across workgroups (+3.09% chat weighted, 109.42 -> 112.81 in 10 T1 chats); `QWR_ASTRA_GR_ORDER` reuses prefill activations across four projections in registers while preserving stride-32 FMA order (P2048 cold 2334.9 -> 2528.2 t/s at chunk 2048 and 2212.6 -> 2287.2 at 1024, 33/33 tokens matching the reference); `QWR_ASTRA_LONG_CHUNK` widens chunked routing and GR grids (256K archive cold 1122.8 -> 1559.4 t/s); `QWR_ASTRA_TAIL` checkpoints the final complete prefill chunk for appended turns (prefix KV reuse, TTFT ~0.1-0.8 s on reused turns).
- **Exact lossless Temperature 1.0 MTP tree (`QWR_MTP_TREE4` + `QWR_SUP7_TREE4_FAST`):** 2-branch speculative tree with full PLE n-gram and Branch B MTP state fidelity, 1-launch `float4` 4-column verifier, widened sampled root proposal (`QWR_ASTRA_ROOT_COLS=131072`), independent sparse attention state for siblings (`QWR_ASTRA_TREE_INDEX` + `QWR_ASTRA_INDEX=4`), sibling bonus/target-draw penalties (`QWR_ASTRA_OVERLAY`), 64K draft shortlist (`QWR_DRAFT_VOCAB=65536`), and proposal-only temperature sharpening (`QWR_MTP_DRAFT_TEMP=0.85`) preserving the exact Temperature 1.0 target distribution.
- **Fused RDNA3 verify and C14 zero-fence kernels:** LDS-staged MoE oneshot (`QWR_SUP_MOE_ONESHOT`, `QWR_SUP2_MOE_DOWN`), batched float GEMV + fused shared-expert gate (`QWR_SUP2_FLOAT_BATCH`, `QWR_SUP7_ROUTER_GATE`), zero-fence 3-launch 40-layer shared expert (`QWR_SUP6_SHARED_FUSE`), horizontally fused QSA `k || v || idx_qk` (`QWR_SUP7_QSA_KVI_FUSE`), and the `QWR_C14_*` split-wave router/MoE/GDN/GR/PLE kernels (including `QWR_C14_GDN_PRE_FUSE=2` and `QWR_C14_GR_PREFILL=1`).
- **Residency and sync elimination:** host-mapped embed plus 10.7 GiB PLE engram (`QWR_ASTRA_RESIDENT=3`), BF16 router (`QWR_ROUTER_BF16=1`), shared attention/expert arena (`QWR_ASTRA_ARENA=1`, workspace 0.43 -> 0.36 GiB at 1024 and 0.83 -> 0.71 GiB at 2048), `QWR_W12_OV2_VRAM_CUT=1` (0.23 GiB workspace, well under the 2.1 GiB WDDM demotion cliff at 32K ctx), and zero-stall host-mapped step telemetry (`QWR_W12_SUP1_STEPMAPPED=1`).

These are reference measurements. Throughput depends on context length, sampling, prompt
predictability, chunk size and driver state; the visible benchmark output is the authority for a
given run.


## Layout

```
CMakeLists.txt  CMakePresets.json  cmake/{hip,Dependencies}.cmake
include/qwr/     frozen C++ ABI
src/core/        HIP device/arena/graphs, Win32 host memory, dtype/tensor/log
src/io/          GGUF, PLE store, positional reads
src/text/        tokenizer, chat templates, tool-call parsing
src/serve/       OpenAI protocol and Winsock HTTP transport
src/kernels/      linear, head, moe, gdn, gr, ple, qsa, mtp, dflash
src/model/        weights, runtime, KV cache, step graph
src/engine/       session and speculative scheduling
apps/             CLI, server, benchmark
tests/            unit / numerical / bit-exactness suites
tools/            GGUF and model helper scripts
```

## Safety

The server binds loopback by default. It does not launch or manage other services. LLM output can
be wrong; validate it before using it for decisions.

## License and provenance

Apache-2.0. See `LICENSE` and `NOTICE`. The tree is ported from `ext/qwengine`; copied files keep
their original headers, and the shared namespace is `qwr`. Vendored third-party components retain
their own licenses.
