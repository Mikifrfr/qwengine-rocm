<p align="center">
  <img src="docs/assets/project-moonshot-creed.png" alt="The Eternal Creed of Project Moonshot — The Hardware Remained Unchanged. The Ambition Did Not. Ad Astra Per Inferentiam." width="680" />
</p>

# qwengine-rocm

C++20/HIP inference engine for **Qwen4-35B-A3B** on Windows and AMD RDNA3 (`gfx1101`).
It loads native **EXL3** checkpoints as well as GGUF weights, keeps the 10.7 GiB PLE n-gram
engram host-mapped, supports a Q4_0 paged KV cache, native **MTP speculative decoding** (including
exact lossless Temperature 1.0 tree verification with PLE) and **DFlash2** drafting, and serves
an OpenAI-compatible HTTP API. There is no CUDA in this tree.

Targets: `qwengine-rocm.exe`, `qwengine-rocm-serve.exe`, `qwengine-rocm-bench.exe`.

## Status

The engine is functional on the reference platform: EXL3 + PLE loading, Qwen4 MoE, QSA/GDN/GR
kernels, paged KV, native MTP and DFlash2 speculative decoding, HIP-graphed device-resident step
execution, streaming chat completions, and tool calling are implemented. The default path is the
validated bit-exact baseline; newer fused RDNA3 kernels and speculative tree modes sit behind
opt-in `QWR_*` environment flags (default OFF) documented next to their sources. Unsupported shapes
fall back explicitly.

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

Native MTP (exact lossless Temperature 1.0 tree-of-4 verification + fused RDNA3 decode stack):

```bat
set QWR_TRELLIS_REPACK=1
set QWR_MOE_FUSE_T1=1
set QWR_ROUTER_WIDE=1
set QWR_EXL3_T1_DEEP=1
set QWR_EXL3_GEMV_PAIR=1
set QWR_SPEC_T1_SAMPLER=1
set QWR_W11_GEMV_FIX=1
set QWR_W12_MIX=1
set QWR_MTP=1
set QWR_MTP_K=2
set QWR_SPEC_SAMPLED=1
set QWR_MTP_DRAFT_FAST=1
set QWR_DRAFT_VOCAB=32768
set QWR_MTP_TREE4=1
set QWR_MTP_DRAFT_TEMP=0.70
set QWR_W12_VERIFYT4=1
set QWR_W12_MEGAMTP=1
set QWR_W12_MOON_SHORTHEAD=1
set QWR_W12_MOON_TREE16=1
set QWR_W12_RAIL_MIXBASE=1
set QWR_W12_RAIL_VERHEAD=1
set QWR_W12_INF_MTPGRAPH=1
set QWR_W12_MB_ATTN_GDN_T8=1
set QWR_W12_MB_MOE_DEDUP=1
set QWR_W12_ASC_MOE_T3_FAST=1
set QWR_W12_OV2_VRAM_CUT=1
set QWR_W12_CM1_MOE_SUB6MS=1
set QWR_W12_CM1_QSA_GDN_T4=1
set QWR_W12_CM1_POLSKI_MALL=1
set QWR_W12_SUP1_STEPMAPPED=1
set QWR_SUP_MOE_ONESHOT=1
set QWR_SUP2_MOE_DOWN=1
set QWR_SUP_DENSE=1
set QWR_SUP2_FLOAT_BATCH=1
set QWR_ROUTER_BF16=1
set QWR_SUP6_SHARED_FUSE=1
set QWR_SUP7_ROUTER_GATE=1
set QWR_SUP7_QSA_KVI_FUSE=1
set QWR_SUP7_TREE4_FAST=1
qwengine-rocm-serve.exe ... --ctx 32768 --prefill-chunk 512 --spec mtp
```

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
EXL3 16 GB checkpoint + host-mapped PLE engram, `0/96` golden parity verified.

| path | measured |
|---|---|
| **lossless Temperature 1.0 multilingual chat (32K ctx, MTP `T=4` tree)** | **108.00 t/s sustained median / 104.04 t/s weighted** (9.61 ms/tok; 92.7–113.8 t/s across 5 English + Polish multi-turn chats, 119.5 t/s peak) |
| **greedy MTP (`K=2`) decode, 64K** | **163.01 t/s** (17.07 ms/round, `0/96` golden drift) |
| greedy DFlash2 decode, 128K | 145–150 t/s (45.5–46.4 ms/round, 6.74 tok/round) |
| plain `T=1` decode, 64K / 128K | **78.62 t/s** (12.72 ms/round) / **77.34 t/s** (12.93 ms/round) |
| prefill, 512-token chunk (64K / 128K) | **1,657.7 t/s** / **1,630.9 t/s** (up to 1,714.8 t/s with `QWR_RDNA3_TURBO=ON`) |

Key verified architectural wins in the current `master` stack (all opt-in, default OFF):
- **Fused RDNA3 verify kernels:** LDS-staged MoE oneshot (`QWR_SUP_MOE_ONESHOT`, `QWR_SUP2_MOE_DOWN`), batched float GEMV + fused shared-expert gate (`QWR_SUP2_FLOAT_BATCH` `-2.06 ms/rd`, `QWR_SUP7_ROUTER_GATE`), zero-fence 3-launch 40-layer shared expert (`QWR_SUP6_SHARED_FUSE` `-0.51 ms/rd`, `-160` WDDM launches/rd), and horizontally fused QSA `k ∥ v ∥ idx_qk` (`QWR_SUP7_QSA_KVI_FUSE`).
- **Exact lossless Temperature 1.0 MTP tree (`QWR_MTP_TREE4` + `QWR_SUP7_TREE4_FAST`):** 2-branch speculative tree with full PLE n-gram and Branch B MTP state fidelity, 1-launch `float4` 4-column verifier, 32K MALL draft shortlist (`QWR_DRAFT_VOCAB=32768`), and proposal-only temperature sharpening (`QWR_MTP_DRAFT_TEMP=0.70`) preserving the exact Temperature 1.0 target distribution.
- **WDDM residency & sync elimination:** `0.23 GiB` workspace (`QWR_W12_OV2_VRAM_CUT`, staying well under the 2.1 GiB WDDM demotion cliff at 32K ctx) and zero-stall host-mapped step telemetry (`QWR_W12_SUP1_STEPMAPPED`).

These are reference measurements. Throughput depends on context length, sampling, prompt
predictability and driver state; the visible benchmark output is the authority for a given run.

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
