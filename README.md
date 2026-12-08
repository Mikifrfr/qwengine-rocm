# qwengine-rocm

Clean-room C++20 / HIP port of `qwengine` for **Windows + AMD RX 7800 XT (`gfx1101`)**.
This tree contains **no CUDA**: every device translation unit is compiled by the ROCm clang
(HIP language) and every host TU includes `<hip/hip_runtime.h>`.

Target: `qwengine-rocm.exe`, `qwengine-rocm-serve.exe`.

## Wave 1 status (this tree)

QR1 (platform, GGUF, app tier) is landed. Gates G0 and G1 pass on this machine:

| gate | command | result |
|---|---|---|
| G0 | `cmake` configure + `qwengine-rocm --version` + `qwengine-rocm-serve --selftest-http` | green |
| G1 | `ctest -R gguf` on the three real assets | green |

`src/kernels/*`, `src/model/*` and `src/engine/*` are **stub directories**: each has a
`CMakeLists.txt` that builds whatever `.cpp`/`.cu` files appear (CONFIGURE_DEPENDS) and is an
INTERFACE placeholder until then. Wave-2 owners (QR2..QR6) only drop sources in — no CMake edits
and no conflicts with QR1's files.

## Build (this machine)

```bat
build-local.bat configure
build-local.bat build
build-local.bat test
```

Equivalently:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set SDK=C:\Users\brawl\llm\rocm-venv\Lib\site-packages\_rocm_sdk_devel
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQWR_BUILD_TESTS=ON ^
  -DCMAKE_C_COMPILER="%SDK%\lib\llvm\bin\clang.exe" ^
  -DCMAKE_CXX_COMPILER="%SDK%\lib\llvm\bin\clang++.exe" ^
  -DCMAKE_HIP_COMPILER="%SDK%\lib\llvm\bin\clang++.exe" ^
  -DCMAKE_PREFIX_PATH="%SDK%" -DCMAKE_HIP_ARCHITECTURES=gfx1101
cmake --build build -j 6
ctest --test-dir build --output-on-failure
```

## Layout

```
CMakeLists.txt  CMakePresets.json  cmake/{hip,Dependencies}.cmake
include/qwr/{types.h,engine.h,version.h}      frozen ABI
src/core/     HIP device/arena/graph, Win32 host memory, dtype/tensor/log
src/io/       gguf.{h,cpp}, pread_win.{h,cpp}, ple_store.{h,cpp}
src/text/     19-file verbatim port of ext/qwengine/src/text (namespace qwr)
src/serve/    OpenAI protocol port + http_transport_win.cpp (Winsock keep-alive)
src/kernels/  stub areas: common linear head moe gdn gr ple qsa mtp dflash (loop optional)
src/model/    stub: qwr_model_weights (QR2), qwr_model_runtime (QR6)
src/engine/   stub (QR6)
apps/cli/     qwengine-rocm.exe: --version, --selftest-gguf
apps/serve/   qwengine-rocm-serve.exe: stub OpenAI server, --selftest-http, default port 8092
tests/        test_gguf.cpp (G1), test_text_and_spec.cpp
tools/        dump_gguf.py, sum_gguf.py, reference_ngram.py
third_party/  README only; CMake reuses ../ext/qwengine/third_party in place
```

## Measured GGUF facts (tools/sum_gguf.py)

| asset | tensors | header end | data offset | data bytes |
|---|---:|---:|---:|---:|
| `RDNA3-WMMA-IQ2 …00001-of-00002.gguf` | 911 | 11,006,534 | **11,006,560** | 11,612,253,696 |
| `UD-IQ2_XXS …00002-of-00002.gguf` | 1 | 173 | 192 | 11,520,258,048 |
| `dflash2-…-Q8_0.gguf` | 81 | 10,951,694 | 10,951,712 | 420,172,800 |

Note: the blueprint's §2.3.1 states `data_offset = 11,006,534`; that is the *unaligned* header
end. The actual GGUF v3 data offset is `align_up(11,006,534, 32) = 11,006,560`, which is what the
loader and `test_gguf` assert (data end then equals the 11,623,260,256-byte file exactly).

## Threading / I/O

* `RandomAccessFile` opens with `FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS` and performs
  positional reads through `OVERLAPPED.Offset/OffsetHigh`, so 8 loader threads can stream
  disjoint tensors concurrently.
* The 11.5 GB PLE engram is never uploaded: `CreateFileMappingW` + `MapViewOfFile` gives a
  zero-copy view, and `PleStore` gathers 16 × 72 B IQ4_NL rows per token into staging.
* Host-tier regions use `VirtualAlloc` (2 MiB aligned, optional `MEM_LARGE_PAGES` behind
  `QWR_LARGE_PAGES=1`) and `hipHostRegister(portable|mapped)`.

## Native EXL3 checkpoint

`qwengine-rocm-bench --exl3 <dir> --ple <engram.gguf> [--dflash <drafter.gguf>]` and
`qwengine-rocm-serve --exl3 <dir> --ple <engram.gguf>` load
`Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB` directly (no requantization). The 12.88 GiB EXL3 arena plus
the 10.73 GiB host-mapped IQ4_NL PLE, 64K Q4_0 KV and DFlash2 fit in 14.2 GiB on the 16 GB card.
The GGUF paths are unchanged when `--exl3` is absent. The DFlash2 weights are allocated *before*
the EXL3 arena: on this WDDM driver an allocation made after the 12.9 GiB one can land in shared
system memory (Q8 GEMV 9.7 vs 137 GB/s), even though `hipMemGetInfo` still reports free VRAM.

## Safety

`qwengine-rocm-serve` defaults to **127.0.0.1:8092**. Port 8091 belongs to the user's
`llama-server.exe` and is never touched by anything in this tree.

## Provenance

Ported from `ext/qwengine` (Apache-2.0). See `NOTICE` and `LICENSE`. Files copied from the source
project keep their header notes; the only global edit is the namespace/include rename
(`qwengine` → `qwr`). One POSIX-only symbol in vendored llama-jinja (`localtime_r`) is supplied
by `src/text/win32_compat.h` via `-include`; upstream files are not modified.
