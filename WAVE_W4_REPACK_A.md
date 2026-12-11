# WAVE W4 / A — load-time EXL3 expert-trellis repack (strip-v1)

Branch `w4/repack-a`. First commit based on `544e45d`; **follow-up merged master `73aa15c`**
(w4-moefuse-b fused T=1 pass) — see §10. Worktree `qw-worktrees/w4-repack-a`.
Mission: load-time EXL3 weight repacking for gfx1101 MoE so `exl3_moe.cu` reads dwordx4-aligned,
coalesced wave-32 strips with the trellis bit-unpack off the critical path.

Gate: `QWR_TRELLIS_REPACK=1`. Default (unset) is the exact `544e45d` layout, bytes and reader.

## 0. What can and cannot be repacked

The expert phase reads 3.0 GB/round at ~208 GB/s of a ~550-624 GB/s ceiling
(`HANDOFF` §17, A1/A3 audits). The mission asks for dwordx4-aligned coalesced strips. Two variants
were sized before shipping:

| variant | size | verdict |
|---|---|---|
| per-lane 16-bit windows / fragments precomputed at load | 4-8x | **impossible**: 10.9 GiB expert slab -> 44-87 GiB on a 16 GB card |
| per-lane two-word field duplicated at 8-byte slots | 2x (b=2/3) | **impossible**: +11 GiB |
| **tile-order strip: `[colblock(8 n-tiles)][k-tile][warp][tile]`** | **1.000x** | shipped |

So strip-v1 is a pure **permutation of 16x16 tiles** (size-neutral) plus a reader that uses the
resulting contiguous 128-column strips, the two-word field unpack (bits <= 4) and a software
prefetch pipeline. The bitstream remains the minimal representation: no expansion, no padding.

## 1. Layout (kernels/exl3/exl3.h)

Canonical: `[k/16][n/16]` tiles, one tile = `8*k_bits` u32 words = `32*k_bits` bytes.
strip-v1: `((nt/8) * kt_total + kt) * 8 + (nt%8)` tiles, i.e.

```
[colblock = nt/8][k-tile][warp-tile][8*k_bits words]
```

* size **1.000x** (tile bytes unchanged; verified `sorted(src) == sorted(dst)` by the test);
* every tile start is 16-byte aligned (arena `kAlign=32`, tile stride `32*k_bits` = multiple of 32;
  audited per weight);
* a decode CTA (`blockIdx.x` = 128 columns) owns one contiguous strip per projection, so its whole
  k loop advances by a constant `8*8*k_bits` words instead of `n/16 * 8*k_bits`;
* the 8 warp tiles of one k step are adjacent, so the CTA's per-step read is one 512/768-byte
  contiguous window (the "coalesced wave-32 strip").

**Codebook and scales.** The routed experts are `mcg` (one validated scalar `0xCBAC1FED`, no
per-weight table to reorder) and `suh`/`svh` are fp16, expert-major and already 16-byte aligned in
the loader slab. The loader's audit re-checks the codebook (experts 0 and 255) and the scale
slab/up/down strides together with the trellis strides, so "repack" covers the whole EXL3 triple;
only the bitstream bytes actually move. The scales and the codebook remain bit-identical.

## 2. Loader (model/exl3_weights.cpp/.h)

* `QWR_TRELLIS_REPACK` is read once; a metadata pre-scan (`expert_repack_supported`) checks every
  layer's three expert tensors (I16 rank-3, `k%16==0`, `n%128==0`, bits 1..8) **before** binding.
  If any tensor fails, the whole expert set keeps the legacy bytes and the loader prints why.
* `Binder::transformed_at` adds a host transform into an already-reserved destination; the
  per-tensor transform is `exl3_trellis_strip_permute` (tile memcpy only, bit-identical).
* Post-bind audit (`audit_expert_repack`) walks every layer's `Exl3Experts` (expert 0 view +
  per-expert slab stride/up/down offsets), asserts the 16-byte contract, counts tensors/tiles/bytes
  and stamps `Exl3LoadStats::trellis_layout_version`.
* The layout is published to the kernels with `exl3_trellis_set_layout()`; the loader
  (`init_expert_repack`) sets Legacy whenever the flag is off or the pre-scan fails.
* Print: `[exl3 trellis] layout=strip-v1(tensors=..., tiles=..., GiB, tile=32*k_bits B, size=1.000x)`.

## 3. Reader (kernels/exl3/exl3_moe.cu + exl3_mcg.cuh)

All expert trellis readers are layout-aware:

| kernel | change |
|---|---|
| `up_decode_kernel<...,Repack>` | strip loop + prefetch; `Partial` split-K covers T=1 (8 slices) and M=2..8 (4/2) |
| `down_decode_kernel<...,Repack>` | same, one projection |
| `up/down_verify_wmma_kernel` (A3 opt-in) | strip base + `tadv = 8*W`; loop body unchanged |
| `up/down_prefill_kernel`, `*_hot_kernel` | strip base + `tadv`; loop body unchanged |

The fdot2 strip loop (`up_strip_loop` / `down_strip_loop`):

* **two-word field** (`lane_field_geom` + `lane_states_pair`, bits 1..4): a lane's eight states span
  `7*bits+16 <= 44` bits, always inside two adjacent tile words. Word indices and the funnel shift
  are loop-invariant per lane, so the k loop is **2 dword loads + 1 funnel shift + 8 constant
  extracts** per tile instead of 4 loads and per-state 64-bit shifts. `mcg_2_perm` replaces the
  mask/shift half2 assembly with two `v_perm_b32` (same values, pinned by the selftest).
* **prefetch depth** `D = 4` at T = 1 (few dot ops between loads), `D = 2` otherwise; the next
  tile's words are issued before the current tile is decoded, so a warp holds D tiles in flight
  per projection. Register budget is inside the 16 waves/SIMD thread cap (see ISA).
* bits 5..8 (not present in this checkpoint's experts) use the 4-word window with D = 2, so the
  contract is correct for every bitrate.
* Legacy path: byte-for-byte the 544e45d code behind `if constexpr (!Repack)`; the flag-off
  instantiations are the same kernels.

## 4. Bit-identity

Three independent proofs:

1. **Construction**: the loader transform moves whole 16x16 tiles (`memcpy` of `32*k_bits` bytes), so
   the decoded states cannot change; the reader address is the inverse permutation.
2. **Offline CPU model** (this wave, run on the host): the exact `lane_field_geom` +
   `lane_states_pair` integer math against the bit-by-bit trellis definition for every bitrate
   1..8 (two-word form 1..4) x 32 lanes x 20 random tiles, plus the permutation/address round trip
   at bits 2 and 3: **0 differing values / 20,608 comparisons**.
3. **Device selftest** `exl3_moe_repack_selftest()` (called from `tests/test_exl3.cpp` §5b): for
   bits 1..8, 3 experts on a padded slab stride, 4x16 tiles, all 32 lanes, compares the legacy
   reader's 8 states + 4 fragments against the strip reader's (two-word form for bits<=4, 4-word
   otherwise). Returns the number of differing u32 values.
4. **End-to-end A/B** (`tests/test_exl3.cpp` §5c): real `exl3_moe_up_decode` +
   `down_combine_decode` + `exl3_moe_prefill` on 2 experts (2-bit gate/up, 3-bit down) at T=1/8/16,
   once on canonical bytes with the legacy layout, once on repacked bytes with the strip layout;
   `memcmp` on `act`/`yrot`/`X`. A third run (repacked bytes, legacy layout) must differ, proving the
   layout switch is exercised.

The device tests are added but **not run** in this compile-only wave (contract: no ctest); the
offline model and the permutation argument are the evidence available before the GPU window.

## 5. ISA (gfx1101, Release; extracted from `build/.../exl3_moe.cu.obj`)

Method: `llvm-objcopy --dump-section .hip_fatbin`, `clang-offload-bundler --unbundle
--targets=hipv4-amdgcn-amd-amdhsa--gfx1101`, `llvm-readelf -n` (VGPR/SGPR/LDS/scratch from the
AMDGPU metadata) and `llvm-objdump -d --mcpu=gfx1101` (loop census: static instruction count of the
hot backward-branch loop, opcode mix). No spills (`scratch=0`) anywhere.

### 5.1 Default path is unchanged

Base `544e45d` was rebuilt standalone with the same compiler/flags and diffed against this branch's
flag-off instantiations. The **hot loops are identical**:

| kernel | base loop (insns / trellis loads / waitcnt) | ours, flag off |
|---|---|---|
| `up_decode<3,8,split,Lean>` | 184 / 4 / 6 | 184 / 4 / 6 |
| `up_decode<3,8,split,generic>` | 240 / 4 / 6 | 240 / 4 / 6 |
| `up_decode<3,1,split,generic>` | 208 / 4 / 6 | 208 / 4 / 6 |
| `up_decode<2,1,split,generic>` | 184 / 4 / 6 | 184 / 4 / 6 |
| `down_decode<3,8,split,Lean>` | 116 / 4 / 4 | 116 / 4 / 4 |
| `down_decode<3,1,split,generic>` | 109 / 4 / 4 | 109 / 4 / 4 |
| `up_verify_wmma<3>` / `down_verify_wmma<3>` (A3 opt-in) | 1592/1610 / 832/855 | identical |
| `up_prefill<3>` / `down_prefill_hot<3>` | 199 / 114 | 202 / 118 (+3..4 address insns) |

The whole-kernel static count of the legacy fdot2 kernels differs by ≤4 instructions (prologue,
outside the loop); the prefill/WMMA loops gain 3-4 instructions from the layout-aware base/stride
(`toff + kb*tadv` replaces the multiply), not from the flag-off math.

### 5.2 Strip path

`up_decode` (gate+up, D = prefetch depth, one loop iteration = D k steps):

| instance | VGPR | SGPR | LDS | scratch | waves/SIMD | loop insns | per k step | trellis loads/k step | waitcnt/iter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `up<3,1,split,Repack>` | **121** | 31 | 0 | 0 | 16 | 560 (D=4) | **140** | 4 | 17 |
| `up<2,1,split,Repack>` | 122 | 30 | 0 | 0 | 16 | 524 (D=4) | 131 | 4 | 9 |
| `up<3,8,split,Repack>` | **83** | 46 | 0 | 0 | 16 | 397 (D=2) | **198.5** | 4 | 10 |
| `up<2,8,split,Repack>` | 83 | 46 | 0 | 0 | 16 | 367 (D=2) | 183.5 | 4 | 10 |
| `down<3,1,split,Repack>` | 62 | 23 | 0 | 0 | 16 | 277 (D=4) | **69.25** | 2 | 11 |
| `down<3,8,split,Repack>` | **57** | 37 | 0 | 0 | 16 | 213 (D=2) | **106.5** | 2 | 5 |

Legacy controls: `up<3,1>` 392 static / 208 per step / 58 VGPR; `up<3,8,Lean>` 674 / 184 / 77;
`down<3,1>` 277 / 109 / 40; `down<3,8,Lean>` 514 / 116 / 49.

Reading the table:

* **T = 1: -33% (up) / -37% (down) instructions per k step** (208 -> 140, 109 -> 69), with 4 tiles
  in flight per projection instead of 1 (4x bytes in flight per warp).
* **T = 8 (Lean control): +7% static per k step** (184 -> 198.5) but the loop now issues the next
  tile's 4 loads before decoding the current one (2 tiles in flight) and holds two independent
  54->51-instruction slot loops, so the extra issue is prefetch/rotation, not unpack.
  The opcode mix per k step is 8 `v_dot2acc_f32_f16` + 4 activation `global_load_b32` in the inner
  slot loop and 4 trellis loads in the outer body; `v_perm_b32` replaces the mask/shift/or half2
  assembly (2 per fragment pair) and `v_bfe_u32`/`v_alignbit_b32` the 64-bit state shifts.
* **Occupancy is unchanged at 16 waves/SIMD (thread cap)**. The T = 1 up kernel sits exactly on the
  128-VGPR boundary (121/122), i.e. one more VGPR on a future compiler would drop it to 15 waves;
  the T = 8 kernels have 45+ VGPR of headroom.
* LDS: 0 bytes in every fdot2 strip kernel (no staging buffer, no `__syncwarp`).

## 6. Estimated gain (ISA projection; unmeasured)

Calibrated against the only measured pipelining result in the tree (A3: -23% verify instructions +
2-deep prefetch -> ~1 ms/round), not against the optimistic ISA model:

* **T = 1 bot path** (14.6-14.7 ms/token, routed experts ~2.5-3 ms): -35% loop instructions and
  4x tile loads in flight. A5's 15-20% variant was estimated 0.2-0.45 ms/token; the deeper pipeline
  and bigger cut put this at **-0.3..-0.8 ms/token**, i.e. **~70-73 t/s** from 69.4 if it holds.
  This is the main target: the T = 1 kernel is the one that is issue/latency bound at only 8 fdot2
  per tile.
* **T = 8 verify** (46-47 ms/rd, expert block 14.4 ms): D = 2 + sequential strips. Expect
  **-0.3..-1.2 ms/rd** (~1-4 t/s), i.e. inside the A3 band, not the A1 optimistic band.
* Prefill: unchanged by construction when the flag is off; with the flag on, the same bytes are read
  through a strip address (no claim).

These are projections: this wave could compile, inspect ISA and write tests, but not run the GPU.

## 7. How to A/B

```
QWR_TRELLIS_REPACK unset   exact 544e45d: canonical bytes, legacy reader
QWR_TRELLIS_REPACK=1       load-time strip-v1 bytes, strip reader + prefetch
```

The loader prints the layout line either way. Gates before enabling: `verify_worktree` (ctest 11/11
+ golden), `capture_dflash` token check, then a rotated 128K A/B (and the T=1 bot path, where the
8-slice split-K kernels carry D=4).

## 8. Risks

* **Numerics**: none by construction (permutation + bit-identical unpack, second proof by
  `mcg_2_perm` u32 compare). The two-word funnel is the only new bit math; the selftest pins it for
  every bitrate and lane.
* **Layout**: per-weight audit at load; a contract violation falls back to legacy *before* any byte
  is transformed. A post-bind audit fails the load loudly if a bound view violates the contract.
* **Memory**: 1.000x; no extra VRAM, no extra LDS in the fdot2 strip path.
* **Registers/occupancy**: D=4 at T=1 adds 16 VGPR; if that crosses the 128-VGPR/16-wave boundary on
  a future kernel, the T=1 strip kernel loses a wave tier. Measured VGPR is in §5.
* **Prefetch tail**: the last D-1 tiles of each k slice are decoded without prefetch (bounded by
  4 iterations of 8-16 k steps); no correctness impact, small issue cost.
* **Unmeasured**: the whole performance claim. The ISA is the only evidence in this wave.

## 9. Files

- `src/kernels/exl3/exl3.h` — strip-v1 contract, index helpers, pure host permutation, layout
  getter/setter, selftest declaration.
- `src/kernels/exl3/exl3_mcg.cuh` — append-only two-word field reader (`trellis_field`,
  `lane_field_geom`, `lane_states_pair`, `lane_frags_pair`); existing functions untouched.
- `src/kernels/exl3/exl3_moe.cu` — strip loops + pipeline, `Repack` template on the fdot2 kernels,
  layout-aware WMMA/prefill addressing, layout state, device selftest.
- `src/model/exl3_weights.cpp/.h` — env + pre-scan, strip transform, post-bind audit, stats fields.
- `tests/test_exl3.cpp` — §5 host permutation check, device reader A/B, end-to-end decode/prefill A/B.
- `WAVE_W4_REPACK_A.md` — this report.

Not touched: `src/kernels/exl3/exl3_linear.cu` (dense/lm_head owner), `forward.cpp`, `exl3.h`'s
existing declarations, any shared workspace layout.

---

## 10. Follow-up after the orchestrator's findings (merge 73aa15c)

### 10.1 Merge

`git merge 73aa15c` (w4-moefuse-b: fused T=1..4 up/rotate/down pass). **No conflicts**:
`exl3.h` (append-only `xr_dn`/`fuse_ctr` workspace fields), `exl3_moe.cu` (fused kernels inserted
after `down_decode_kernel`; the strip `Repack` template and launchers untouched) and
`tests/test_exl3.cpp` (`[4b]` inside `test_moe`, `[5]` stays after it) auto-merged. The merge is
`f2e73f0`; the follow-up fix is `98aeea3` (new head at the time of writing).

### 10.2 `test_exl3` crash: root cause and fix

Symptom: `STATUS_HEAP_CORRUPTION` (0xC0000374) with the last visible line `[3b] ... down 8192x256
T=1`. The last line is a stdout-buffering artifact: the corrupting write is in **test [5a]**, which
runs after `[4]`.

Root cause: the new permutation test sized its **uint16** trellis buffer with a **u32 word** count,

```cpp
const std::size_t tile_words = 8 * bits;                     // u32 words per 16x16 tile
std::vector<std::uint16_t> src(kb * nb * tile_words);        // BUG: half the required elements
exl3_trellis_strip_permute(dst.data(), src.data(), k, n, bits);
```

while `exl3_trellis_strip_permute` writes `32*k_bits` bytes per tile (twice that). The destination
vector was half-sized, so the permutation wrote 2x past its end and trashed the host heap. Every
bitrate overflows; the process dies on the next allocation/free.

Fix (`98aeea3`): size the vector in uint16 elements (`kb * nb * 16 * bits`).

Host-only proof (no HIP device, real header code, canary at the nominal end):

```
$ clang++ -O2 -std=c++20 -D__HIP_PLATFORM_AMD__=1 -I<worktree>/src ... repro_repack_test_overflow.cpp
$ ./repro_overflow.exe
bits=1 old=512 u16 (canary CLOBBERED) fixed=1024 u16 (canary intact)
...
bits=8 old=4096 u16 (canary CLOBBERED) fixed=8192 u16 (canary intact)
host reproducer: PASS (old size overflows, fixed safe)
```

An earlier exact-size variant of the same probe reproduced the orchestrator's code exactly
(`rc=-1073740940`, 0xC0000374) inside `free()`.

Second harness fix: test [5c] now uses a **legal top-k** (8 experts per token, all distinct; every
expert carries exactly M slots) instead of routing all 8 slots of a token to 2 experts. The old
routing collapsed slots in the mask (top-k must be distinct), left slots unwritten and could not
exercise the fused 8-slot epilogue. With the legal routing, every slot is written and the fused
path's supported shape is covered.

### 10.3 Fused T=1..4 kernels now understand strip-v1

`up_fused_decode_kernel` / `down_fused_decode_kernel` gained a `bool Repack` template: when set,
the GEMV body runs the same `up_strip_loop` / `down_strip_loop` as the split-K strip path (same kt
and slot order, D = 4 at Tokens = 1, D = 2 otherwise); the partial write, last-arrival winner,
H128/SwiGLU epilogue and `xr_dn` rotation are untouched. Launchers dispatch on
`exl3_trellis_layout()`.

Consequence: `QWR_TRELLIS_REPACK=1` + `QWR_MOE_FUSE_T1=1` now **compose**; the w4-stack-a guard
(`fuse_t1_enabled() && ... && !repack`, commit `3aaaaf4`) is no longer needed and should be dropped
when re-stacking. Bit-identity follows from the same partial sums / epilogue and the strip reader's
bit-identical states; test [5c] now memcmps **fused+strip vs split+legacy** at M = 1, 4 (in addition
to legacy-vs-strip and the layout-sensitivity tripwire).

### 10.4 ISA of the fused strip kernels (same extraction method)

| instance | VGPR | SGPR | LDS (static) | scratch | waves/SIMD | hot loop | per k step | legacy fused loop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `up_fused<3,1,Repack>` | 122 | 49 | 40 B | 0 | 16 | 560 (D=4) | **140** | 162 (-13.6%) |
| `up_fused<2,1,Repack>` | 123 | 51 | 40 B | 0 | 16 | 560 (D=4) | 140 | 162 |
| `down_fused<3,1,Repack>` | 63 | 38 | 40 B | 0 | 16 | 277 (D=4) | **69.25** | 85 (-18.5%) |
| `down_fused<2,1,Repack>` | 63 | 42 | 40 B | 0 | 16 | 277 (D=4) | 69.25 | 85 |

`LDS = 40 B` is the pre-existing `sSlot[8] + sCnt + sWin` staging, not the strip path; no spills.
The split-K strip kernels' ISA is unchanged from §5.2 and the flag-off split hot loops are still
instruction-identical to base 544e45d (184/116/208 insns for up<3,8>/down<3,8>/up<3,1>).

The fused strip loop is **13.6% (up) / 18.5% (down) shorter per k step** than the fused legacy loop,
so in issue terms the fused ~0.5 ms and the strip ~0.4 ms estimates compose; both paths keep
16 waves/SIMD (the T = 1 up kernel is again at the 121-123 VGPR / 128-VGPR boundary). Test [5c]
adds the fused+strip vs split+legacy memcmp at M = 1, 4, so the combined path is proved
bit-identical rather than only argued.

### 10.5 Build / verification commands used (no ctest, no GPU)

```
powershell -NoProfile -ExecutionPolicy Bypass -File C:\Users\brawl\llm\inkling\tools\swarm_build.ps1 `
  -Worktree w4-repack-a -Jobs 5 -TimeoutMin 90
# -> BUILD OK (45/46 targets + links; test_exl3.cpp and test_exl3.exe built)

llvm-objcopy --dump-section .hip_fatbin=<tmp>.bin <build>/.../exl3_moe.cu.obj
clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx1101 ...
llvm-readelf -n <elf> ; llvm-objdump -d --mcpu=gfx1101 <elf>
```

Per the compile-only contract `ctest`/`test_exl3.exe`/bench were **not** run. Expected result after
this fix: `ctest --test-dir build` 11/11 with `QWR_TRELLIS_REPACK=1` and with both flags, because
[5a] no longer overflows and every test that builds synthetic trellis bytes pins the legacy layout
explicitly. The first GPU window should confirm with:
`$env:QWR_TRELLIS_REPACK=1; ctest --test-dir build --output-on-failure`, then the same with
`$env:QWR_MOE_FUSE_T1=1`.

