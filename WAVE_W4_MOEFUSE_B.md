# WAVE 4 / B — fused small-MoE expert pass (QWR_MOE_FUSE_T1, M = 1..4)

Branch `w4/moefuse-b`, worktree `qw-worktrees/w4-moefuse-b`, base master `544e45d`.
Files: `src/kernels/exl3/exl3_moe.cu`, `src/kernels/exl3/exl3.h`, `tests/test_exl3.cpp`.
Gate: **`QWR_MOE_FUSE_T1=1`** (presence/non-zero). Default unset: master path, unchanged.

This is the M = 1..4 half of the T=1/hot-path fusion. Agent 5 owns the M = 5..8 fused pass; the
region markers and the exact split are listed in §9 so the two diffs can be recombined by hand.

---

## 1. Headline

The split-K expert block at T=1 runs the same GEMV with a **generic four-word trellis unpack**
(`decode_frags<..., false>`), while the verify widths M >= 2 already use the bit-identical
single-window unpack. This branch (a) enables the window unpack on the T=1 hot path and (b) folds
the up/down reduce + the down-input rotation into the last-arriving k-slice CTA:

| per MoE layer | master | fused (`QWR_MOE_FUSE_T1=1`) |
|---|---|---|
| launches | 8 (rot_up, dedup, up×S, up_reduce, rot_down, down×S, down_reduce, combine) | **5** (rot_up, dedup, up_fused, down_fused, combine) |
| up GEMV body, bits=2, M=1 | 184 insn / 49 VGPR | **148 insn / 43 VGPR** (−20 %) |
| down GEMV body, bits=3, M=1 | 109 insn / 33 VGPR | **85 insn / 26 VGPR** (−22 %) |
| SwiGLU activation | written by up_reduce, re-read by rot_down | stays in the winner's registers; act is written for the API but never read back |
| down input | rot_down → global `xr` | winner writes `xr_dn` directly |

Nothing about the slot mask, the k-slice geometry, the per-lane `fdot2` order or the fixed-order
partial sum changes, so the result is **bit-identical to the split block** at the same slice counts.

## 2. Mechanism

`up_fused_decode_kernel<bits, Tokens>` and `down_fused_decode_kernel<bits, Tokens>` keep the split
kernel's grid `(128-column tiles, nslots, S)` and its GEMV body. After a CTA stores its slice
partials it executes `__threadfence()` + `__syncthreads()`, then one lane does

```
old = atomicInc(&ctr[y * tiles + tile], S - 1);   // returns S-1 to the last slice, wraps to 0
```

The last CTA of that `(unique expert, tile)`:

* up: sums the S partial planes **in ascending slice order** (exactly `up_reduce_kernel`), runs
  `H128 → ×svh → SwiGLU → bf16 round`, writes `ws.act[slot][tile]`, keeps the bf16 value in
  registers, multiplies by `suh_down`, runs `H128` and writes the fp16 down input
  `ws.xr_dn[slot][tile]` — i.e. `rot_down_kernel`'s work, without the global act round trip;
* down: sums the S planes in order, runs `H128 → ×svh` and writes `ws.yrot[slot][tile]` — the
  `down_reduce_kernel` epilogue.

Every masked slot of the unique expert is handled by one warp of the winner (`cnt <= Tokens <= 4`),
so repeated experts pay one weight decode for all their slots (`mask_slots` unchanged).

There is **no spin and no grid barrier**: the winner does extra work after its atomic; no CTA waits
for another. The pass therefore cannot deadlock even if the grid is not fully resident (the failure
mode A1 documented for its persistent schedule).

`exl3_moe_down_combine_decode` consumes a host-side handoff (`g_fuse_up_ran`) from the up call, so
both entry points always take the same path. Under the gate the down call skips `rot_down`, reads
`ws.xr_dn`, and runs `combine_kernel` as before.

## 3. What the gate changes, exactly

* `exl3_moe_up_decode`: after `rot_up` + `dedup`, if `M <= 4` and `QWR_MOE_FUSE_T1` is on and the
  same split-K geometry master would use is available (`S > 1`, bits <= 4), launch
  `up_fused_decode_kernel` with grid `(4, nslots, S)` and return. Otherwise the master
  WMMA/split/fused dispatch is untouched.
* `exl3_moe_down_combine_decode`: if the up call used the fused path, launch
  `down_fused_decode_kernel` with grid `(16, nslots, S)` against `ws.xr_dn`, then `combine`. Else
  `rot_down` + the master dispatch, untouched.
* Any fallback condition (M > 4, bits > 4, `S == 1`, `QWR_MOE_TK_SPLIT=0`, `QWR_MOE_T1_SPLIT=0`)
  keeps both entry points on the master path.
* A3's `QWR_MOE_WMMA_VERIFY=1` is not consulted while this gate serves M <= 4; with the gate off,
  A3 behaves exactly as merged.

Workspace is append-only (`src/kernels/exl3/exl3.h`): `xr_dn` (32 KB, sized for M <= 4) and
`fuse_ctr` (10 KB, `(4 up + 16 down) * 128` `uint32` arrival counters), zeroed once by
`make_exl3_moe_workspace`. The legacy fields keep their offsets and meaning.

## 4. Numerics — bit-exact, not tolerance

The fused GEMV is the split kernel's code: same slot list, same k range per slice, same
`fdot2` operand order and accumulator chain, same partial layout. The winner sums planes
`0..S-1` in order, matching `up_reduce_kernel` / `down_reduce_kernel` exactly. The up winner
computes `bf16_bits_of(silu(gv) * uv)`, then `bf16_dev_from_bits(bits)` for the rotation —
the same bf16 round trip `rot_down_kernel` performs when it reads `ws.act` — and applies the same
`H128 / suh_down / __float2half_rn` per 128-column chunk. The M = 1 window unpack is bit-exact to
the generic four-word form for bits <= 3 (`exl3_mcg.cuh`); bits = 4 falls back to the generic
decode inside the same template.

`tests/test_exl3.cpp` gains section **[4b]**: for M = 1..4 it runs the split block
(`QWR_MOE_FUSE_T1=0`) and the fused block (`=1`) on the same input and compares `ws.act`,
`ws.yrot` and `X` with `memcmp`. M > 1 repeats token 0's experts for every token, so each unique
expert carries M slots and the winner's multi-slot epilogue is exercised. The gate is read per call
(no cached static) so the test can toggle it; the env is cleared afterwards. If
`QWR_MOE_WMMA_VERIFY=1` is set externally the section prints a skip, because A3 deliberately uses a
different fp32 accumulation order and is not the bit-exact reference.

Not run here: GPU ctest/bench are orchestrator-only (see §8). The bit-exact argument is by
construction; [4b] is the mechanical proof.

## 5. ISA (built object, gfx1101, llvm-objdump / amdhsa metadata)

`build/src/kernels/exl3/.../exl3_moe.cu.obj`, `--save-temps` dump in `build/isa/`
(`exl3_moe-hip-amdgcn-amd-amdhsa-gfx1101.s`). Production bitrates: gate/up 2-bit, down 3-bit.

| kernel | VGPR | SGPR | LDS | scratch | waves/SIMD | CTAs/CU | hot-loop insn |
|---|---:|---:|---:|---:|---:|---:|---:|
| master `up_decode<2,1,true,generic>` | 49 | 26 | 0 | 0 | 8 (cap) | 4 | 184 |
| **`up_fused_decode<2,1>`** | **43** | 45 | 40 B | 0 | **8 (cap)** | **4** | **148** |
| master `down_decode<3,1,true,generic>` | 33 | 20 | 0 | 0 | 8 (cap) | 4 | 109 |
| **`down_fused_decode<3,1>`** | **26** | 30 | 40 B | 0 | **8 (cap)** | **4** | **85** |
| `up_fused_decode<2,2>` | 43 | 52 | 40 B | 0 | 8 (cap) | 4 | 232 (master 225) |
| `up_fused_decode<2,4>` | 48 | 49 | 40 B | 0 | 8 (cap) | 4 | 184 (master 184) |
| `down_fused_decode<3,2>` | 30 | 42 | 40 B | 0 | 8 (cap) | 4 | 143 (master 143) |
| `down_fused_decode<3,4>` | 35 | 44 | 40 B | 0 | 8 (cap) | 4 | 113 (master 112) |

Occupancy: `waves/SIMD = min(8, floor(512 / round_up_4(VGPR)))`; 43 and 26 VGPR both land at the
8-wave cap, so the fused kernels run at the hardware thread limit (4 CTAs/CU x 8 warps = 32
warps/CU, 1024 threads/CU). This is the point the previous fusions missed: A6 needed 180 VGPR
(1 CTA/CU) and A8's up kernel needed 90 (20 warps/CU). Here the register count is *lower* than
master's because the window unpack replaces the four-word funnel.

Loop instruction counts are the backward-branch bodies (one 16-k step, both gate+up for `up`,
one projection for `down`), counted with `loops.ps1` on the dump. The 40 B LDS is
`sSlot[8] + sCnt + sWin`; the winner epilogue reads partials from global (L2-hot), not LDS.

Static function size grows (up 1023 insn, down 438) because the winner epilogue is inlined; those
instructions execute only in the per-(expert,tile) winner, not in the GEMV loop.

## 6. Time model (unmeasured; GPU runs are the orchestrator's)

Anchor: graph-clock T=1 profile, experts = 0.067 ms/layer x 40 = **2.68 ms/token** (MoE total
5.87). The per-layer code is:

* up GEMV: 256 CTAs x 8 warps x 16 kt x 184 = 6.03 M warp-insn -> 4.85 M with the fused loop
  (−1.18 M, −20 %);
* down GEMV: 512 x 8 x 8 x 109 = 3.57 M -> 2.79 M (−0.78 M, −22 %);
* the three removed kernels (up_reduce, rot_down, down_reduce) are ~0.1 M warp-insn and 120 graph
  nodes/token (~0.17 ms at the measured 1.43 us/node), plus their launch tails.

If the expert phase converted instructions at its measured ~50 % issue efficiency, the GEMV cut is
worth ~0.25–0.45 ms/token; the launch/teardown removal adds ~0.2 ms. Central estimate
**−0.5 ms/token** (band −0.25 to −0.8): **14.5 → ~14.0 ms/token, 69 → ~71–72.5 t/s (+3–5 %)**
for the plain T=1 bot. The honest counterweight is the A8 lesson: at T=8 a 15–25 % loop cut did not
convert because the kernel lost a CTA tier. This path does not lose a tier (43/26 VGPR vs 49/33,
both at the 8-wave cap) and it removes launches, but a latency-bound phase can still absorb part of
the instruction win; that is why the band starts at −0.25 ms.

At M = 2..4 the GEMV loop is already the lean window form in master, so the fused loop is at parity
(up +3 % at Tokens=2, equal at 4; down equal). The gain there is the 2 removed launches + the act
round trip, expected ~0.1–0.2 ms/token at the verify widths. M = 5..8 is Agent 5's pass.

## 7. Rejected alternatives

* **One CTA per (expert, 128-column tile), full k, activation in LDS** (A6's shape restricted to
  the up half). Rejected on parallelism: at M=1 that is 32 CTAs of 8 warps (half the device's
  issue capacity), and a 2-wave tail on a 30-CU report. The last-arrival scheme keeps the tuned
  256/512-CTA split-K grid and still removes the global activation round trip.
* **Replacing the split-K partials with atomics into the fp32 output.** Nondeterministic
  accumulation order; violates the bit-exact contract and the engine's determinism tests.
* **Folding `combine` into the down winner with a second counter.** Needs the eight slots' yrot
  in global anyway and saves one 16-CTA launch (~0.06 ms/token); not worth the extra
  cross-slot wait.
* **Enabling the window unpack on the default T=1 path without fusion.** The instruction cut is
  available alone, but the branch's contract is opt-in; this gate is the vehicle so the default
  path stays byte-identical.
* **Fusing `dedup` into `rot_up`.** One more launch saved (~0.06 ms/token) but adds a divergent
  prologue to a pure rotate kernel; left out of this change set.

## 8. Validation protocol (orchestrator, closed GPU)

```
# build (already PASS here; log logs/swarm_build_w4-moefuse-b.log)
powershell -NoProfile -ExecutionPolicy Bypass -File tools\swarm_build.ps1 -Worktree w4-moefuse-b -Jobs 5

# 1. default ctest: 11/11. test_exl3 [4b] internally runs fused-vs-split memcmp at M=1..4.
# 2. fused ctest: set QWR_MOE_FUSE_T1=1 -> 11/11; the same test now takes the fused path for both
#    runs and still memcmps, and the CPU-reference checks at the top of [4] cover M=1 (act/yrot/X).
# 3. golden tokens: 0/96 with QWR_MOE_FUSE_T1=1 (expected: bit-identical path).
# 4. T=1 A/B (plain, no DFlash), ctx 65536 or 131072, -p 512 -n 128, same binary:
#        unset  vs  QWR_MOE_FUSE_T1=1
#    Accept if >= 2 % faster. QWR_MOE_DEC_PROFILE=1 should show experts= lower per layer and the
#    graph should carry 120 fewer nodes/token.
# 5. Optional per-width check: M=2..4 is the DFlash verify path; measure with QWR_MOE_WMMA_VERIFY
#    off and on (the gate takes priority for M <= 4 when on).
```

No GPU binary, ctest, token check, or serve/bot touch was performed by this agent; the live
service was not disturbed.

## 9. Coordination with Agent 5 (M = 5..8)

Everything this branch adds is inside these regions, all marked `w4-moefuse-b`:

| file | region | content |
|---|---|---|
| `exl3_moe.cu` | 76–108 | constants `kFuseMaxTokens=4`, counter geometry, `fuse_t1_enabled`, `fuse_t1_shape_ok`, `g_fuse_up_ran` |
| `exl3_moe.cu` | 507–810 | `up_fused_decode_kernel`, `down_fused_decode_kernel` |
| `exl3_moe.cu` | 1988–2040 | `launch_{up,down}_fused_small` + dispatch |
| `exl3_moe.cu` | 2104–2160 | workspace carve + counter memset |
| `exl3_moe.cu` | 2201–2214 | up dispatch (`M <= 4`, gate, `split_k`) |
| `exl3_moe.cu` | 2314–2333 | down dispatch (`g_fuse_up_ran`, `split_k`) |
| `exl3.h` | 194–197 | appended `xr_dn`, `fuse_ctr` fields |

The M = 5..8 pass should add its own gate + kernel + launcher + dispatch **after** the M <= 4
branch (`if (fuse_a5 && M >= 5 && M <= 8)`) and append its workspace fields after `fuse_ctr`.
No shared symbol besides `Exl3MoeWorkspace`; the two gates are orthogonal.

## 10. Files and artifact hashes

```
M src/kernels/exl3/exl3.h        (+4)
M src/kernels/exl3/exl3_moe.cu   (+465/−15)
M tests/test_exl3.cpp            (+89)
```
ISA dump: `build/isa/exl3_moe-hip-amdgcn-amd-amdhsa-gfx1101.s` (untracked build artifact).
Build log: `logs/swarm_build_w4-moefuse-b.log` — **BUILD OK** (final run after the workspace-sizing
fix and the test edit).

## 11. Risks

1. **Memory ordering of the last-arrival reduction.** Standard split-K pattern: every writer lane
   does `__threadfence()`, a block barrier, then one `atomicInc`; the winner fences again and reads
   the other planes. The winner CTA never read those addresses before, so there is no stale L1 line
   within the launch; the kernel boundary makes `xr_dn` visible to the down launch. If anything is
   off, `test_exl3 [4b]` produces a hard memcmp failure, not silent drift. No spin, no deadlock.
2. **Counter lifetime.** `atomicInc(val = S-1)` wraps the counter to 0 on the winner, so the
   creation-time memset is the only initialisation. This holds for any sequence of S values across
   calls and any M. Any future code that touches `fuse_ctr` must preserve the 0-at-entry
   invariant.
3. **Fallback coherence.** Both entry points must agree. `g_fuse_up_ran` is the handoff; any fallback
   on the up side keeps the down side on master (which reads `ws.act` via `rot_down`). If only the
   down side's `split_k` is off, the down falls back too and ignores `xr_dn` — correct, just slower.
4. **M = 2..4 loop parity.** Up `Tokens=2` is +7 instructions in the loop; nothing at 4. The gain at
   those widths is launch/act only, so measure per width before enabling in the verify path.
5. **A3 composition.** The two gates are not additive for M = 2..4: this one wins when both are set.
   The test skips [4b] when A3 is externally on, because A3 is intentionally not bit-exact.
6. **Default path.** The device work outside the gate is unchanged (same launches, same kernels,
   same order); the only non-gated changes are appended workspace fields, a one-time 10 KB
   `hipMemset` at model load, and the test section.
