# qwengine-rocm

C++20/HIP inference engine for **Qwen4-35B-A3B** on Windows and AMD RDNA3 (`gfx1101`).
It loads native **EXL3** checkpoints as well as GGUF weights, keeps the 10.7 GiB PLE n-gram
engram host-mapped, supports a Q4_0 paged KV cache and DFlash2 speculative decoding, and serves
an OpenAI-compatible HTTP API. There is no CUDA in this tree.

Targets: `qwengine-rocm.exe`, `qwengine-rocm-serve.exe`, `qwengine-rocm-bench.exe`.

## Status

The engine is functional on the reference platform: EXL3 + PLE loading, Qwen4 MoE, QSA/GDN/GR
kernels, paged KV, DFlash2 drafting, streaming chat completions and tool calling are implemented.
The default path is the validated one; newer kernels and speculative variants are opt-in through
environment flags documented next to their sources. Unsupported shapes fall back explicitly.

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

This repository does not vendor the third-party payload. The build needs:

| library | used by |
|---|---|
| `cpp-httplib` | HTTP server |
| `llama-jinja` | chat templates |
| `nlohmann/json` | protocol and metadata |
| `spdlog` | logging |
| `utf8proc` | tokenizer / unicode |

Point `QWR_THIRD_PARTY` at a directory that contains those trees, or place them under
`third_party/`. The CMake configure fails with an explicit message if neither is present.

## Build

Run these commands from an **x64 Native Tools Command Prompt for VS 2022**, or call
`vcvars64.bat` first so clang can find the MSVC linker and resource compiler.
`build-local.bat` does that automatically.

```bat
set QWR_ROCM_SDK=C:\path\to\_rocm_sdk_devel
set QWR_THIRD_PARTY=C:\path\to\qwengine\third_party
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
  -DCMAKE_HIP_ARCHITECTURES=gfx1101 ^
  -DQWR_THIRD_PARTY="%QWR_THIRD_PARTY%"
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

Reference system: RX 7800 XT 16 GB, `gfx1101`, Windows, 128K context unless noted.

| path | measured |
|---|---|
| greedy DFlash2 decode, 128K | 145-150 t/s (45.5-46.4 ms/round, 6.74 tok/round) |
| plain T=1 decode, 64K | 63-75 t/s depending on prompt/tool load |
| prefill, 512-token chunk | 1,600-1,650 t/s |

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
