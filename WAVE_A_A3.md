# WAVE A / A3 — verify-width WMMA for the MoE expert pass

Branch `w3-a3-wmma` from `61f4a0e`. Files: `src/kernels/exl3/exl3_moe.cu`, `src/kernels/exl3/exl3_mcg.cuh`.
Opt-in only: `QWR_MOE_WMMA_VERIFY=1`. Default (unset) is the master fdot2 path, byte for byte.

## 1. What the flag changes

`exl3_moe_up_decode` / `exl3_moe_down_combine_decode` at the verify widths `M >= 2` swap the
routed-expert GEMM for a new WMMA family:

| | master (fdot2) | A3 (`QWR_MOE_WMMA_VERIFY=1`) |
|---|---|---|
| up gate+up | `up_decode_kernel<b,8,true>` sliced 4x + `up_reduce_kernel` | `up_verify_wmma_kernel<b>` (one launch) |
| down | `down_decode_kernel<b,8,true>` sliced 2x + `down_reduce_kernel` | `down_verify_wmma_kernel<b>` (one launch) |
| per-CTA state | 2 x Tokens x 2 fp32 accumulators, 8 KB `sY` | 2 x 8 fp32 MMA fragments, 16 KB `sA/sB` union `sY` |
| k step (16 k) | 186 slot-independent + 54 x cnt instructions | 199 instructions, independent of cnt |
| epilogue | separate reduce launch reads `up_part`/`down_part` | fused H128 + svh + SwiGLU, no partials |
| trellis in flight / warp | one 16 B tile (load -> decode -> fdot2 chain) | two 16 B tiles per projection (ping-pong) |

Everything else — `rot_up`, `dedup`, `rot_down`, `combine`, the workspace layout, the prefill
tiles, `hot_min` — is untouched. Nothing allocates, so both kernels stay hipGraph-capture safe.

## 2. Design

**One CTA per (unique expert, 128-column output tile), 8 warps, one 16-column n-tile per warp.**
This is the prefill expert tile, moved onto the verify width. `uniq`/`uniq_mask` are already built
by `dedup_kernel`, so the expert's weight band is streamed exactly once for all of its masked
tokens; the mask is expanded into `sSlot[16]` in LDS by one lane (no private scratch, no
per-thread slot array) and `cnt <= top_k = 8..16` always fits the 16 MMA rows.

**M = 16 rows padded, rows >= cnt zeroed once.** The activation stage is `sA[proj][16][136]` fp16
(pitch 136 halves = 272 B, 16 B aligned, bank-conflict padding identical to the prefill kernels).
Only rows `< cnt` are rewritten per 128-k block, so at the observed 1.14 slots/expert the stage
costs 2 uint4 per active thread and 14/16 of the tile stays zero. WMMA rows are independent, so
the padded rows can never contaminate a live row.

**Trellis decode is the prefill decode.** The lane window (`lane_states`: four wrapped words at
`i0 = (lane*8*bits + bits - 16) >> 5`) is split into a per-lane constant part (`lane_window`:
four wrapped word indices + the bit offset, computed once per kernel) and a per-tile part
(`lane_frags_from4`: same `p01/p12/p23` funnel + `mcg_2` codebook as `lane_frags`). The decoder is
therefore bit-identical to the fdot2 path: the fp16 weights are the same 16-bit values. The weight
tile is scattered as four 32-bit LDS stores per lane (`{2a,2a+1}` and `{2a+8,2a+9}` at `n = g` and
`n = g+8`), which is `sB[warp][16][24]` exactly as `up_prefill_kernel` builds it.

**MMA.** `wmma::mma_f32` -> `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` ->
`v_wmma_f32_16x16x16_f16` (fp16 A/B, fp32 accumulate, wave32). A = the weight tile `[n][k]`,
B = the activation tile `[slot][k]`, D = `[slot][n]`; one MMA per (16-k tile, projection).

**Pipeline.** Ping-pong over the k loop: tile `kt` is decoded and MMA'd while tiles `kt+1` (the
other half of the pair) and the refills for `kt+2`/`kt+3` are in flight. The refill writes the
registers the decode just consumed, so the 2-deep pipeline costs 16 VGPR and zero register moves.
2 barriers per 128-k block (stage -> sync -> compute -> sync), same as prefill.

**Epilogue in-kernel.** `store_c_rows` (row-bounded `store_c`) writes the 16x128 fp32 tile into
`sY`, which aliases `sA/sB` in a union (16 KB for up, 10.5 KB for down). Two rows per warp then
run `had128_wave_scaled` + `svh` + SwiGLU (up, bf16 bits into `act`) or `svh` (down, fp32 into
`yrot`) — the same arithmetic, and the same order, as `up_reduce_kernel`/`down_reduce_kernel`,
just without the partial buffer and the extra launch.

## 3. Launch table (T = 8 verify, `nslots = 64`, `uniq_n ~ 56`, `bits = 3`)

`U = 256 * (1 - (255/256)^64) = 56.5` unique experts per layer is the expected value for top-8 /
256 experts / 64 slots, which is what the profile reports (40-55).

| pass | kernel | grid | block | LDS | live blocks | k iters |
|---|---|---|---:|---:|---:|---:|
| rotate | `rot_up_kernel` | (16, 8) | 256 | 0 | 128 | - |
| dedup | `dedup_kernel` | (1) | 32 | 0 | 1 | - |
| **up A3** | `up_verify_wmma_kernel<3>` | (4, 64) | 256 | 16384 | 224 | 16 x 128k |
| **down A3** | `down_verify_wmma_kernel<3>` | (16, 64) | 256 | 10496 | 904 | 4 x 128k |
| rotate | `rot_down_kernel` | (4, 8) | 256 | 0 | 32 | - |
| combine | `combine_kernel` | (16, 1) | 256 | 0 | 16 | - |
| up master | `up_decode_kernel<3,8,true>` | (4, 64, 4) | 256 | 0 | 896 | 32 kt |
| up master | `up_reduce_kernel` | (4, 64) | 32 | 0 | 256 | - |
| down master | `down_decode_kernel<3,8,true>` | (16, 64, 2) | 256 | 0 | 1792 | 16 kt |
| down master | `down_reduce_kernel` | (16, 64) | 32 | 0 | 1024 | - |

A3 removes 2 launches per layer (80 per round) and the `up_part`/`down_part` round trip; the up
grid is 4x smaller and each block 4x longer (no split-K), the down grid 2.3x smaller.

## 4. ISA (measured, `gfx1101`, `llvm-objdump` on the unbundled code object)

Kernel-descriptor decode: `group_segment_fixed_size` = LDS, `compute_pgm_rsrc1` = VGPR/SGPR.

| kernel | VGPR | SGPR | LDS | scratch | text B |
|---|---:|---:|---:|---:|---:|
| `up_decode_kernel<2,8,false>` (master verify) | 88 | 8 | 8192 | 0 | 7592 |
| `up_decode_kernel<3,8,false>` | 96 | 8 | 8192 | 0 | 7840 |
| `up_decode_kernel<3,8,true>` (split-K) | 96 | 8 | 0 | 0 | 4788 |
| `down_decode_kernel<3,8,false>` | 64 | 8 | 4096 | 0 | 4216 |
| `down_decode_kernel<3,8,true>` | 64 | 8 | 0 | 0 | 3396 |
| `up_decode_kernel<3,16,false>` (T=16 old dispatch) | 136 | 8 | 16384 | 80 | 8296 |
| `up_prefill_kernel<3>` (WMMA reference) | 88 | 8 | 16384 | 0 | 8248 |
| `down_prefill_kernel<3>` | 56 | 8 | 10496 | 0 | 3628 |
| `up_prefill_hot_kernel<3,true>` | 128 | 8 | 23552 | 32 | 8768 |
| `up_verify_wmma_kernel<3>` | 136 | 8 | 16384 | 0 | @@UP_TEXT@@ |
| `down_verify_wmma_kernel<3>` | 72 | 8 | 10496 | 0 | @@DN_TEXT@@ |

Inner-loop instruction counts (counted from the disassembly, one warp, one 16-k step):

| loop | instructions | of which |
|---|---:|---|
| `up_decode_kernel<3,8,false>` kt body | 240 | 186 decode/2 tiles + 54 per slot, 8 x `v_dot2acc_f32_f16`, 8 x `ds_bpermute_b32` in the reduce |
| `down_decode_kernel<3,8,false>` kt body | 152 | 115 decode + 37 per slot, 4 x `v_dot2acc_f32_f16` |
| `up_prefill_kernel<3>` kk body (gate+up) | 199 | 2 x `v_wmma_f32_16x16x16_f16`, 8 x `ds_load_b128`, 4 x `ds_store_2addr_b32` |
| `down_prefill_kernel<3>` kk body | 102 | 1 x `v_wmma_f32_16x16x16_f16`, 4 x `ds_load_b128` |
| `up_verify_wmma_kernel<3>` kk body | @@UP_LOOP@@ | 2 MMA + 8 LDS loads + 8 LDS stores + 8 trellis words |
| `down_verify_wmma_kernel<3>` kk body | @@DN_LOOP@@ | 1 MMA + 4 LDS loads + 4 LDS stores + 8 trellis words |

Occupancy at 256 threads/block: `blocks/CU = min(65536 / (256 * VGPR), 64 KB / LDS)`.
Master up = 2 blocks/CU (96 VGPR), master down = 4 (64 VGPR); A3 up = @@UP_OCC@@,
A3 down = @@DN_OCC@@. Waves per SIMD = 4 x blocks/CU.

## 5. Why this can help: the loop is issue-bound, not MMA-bound

Per (expert, 128-column tile) the up tile processes 128 k-steps x 8 warps. Measured cost:

* fdot2: `128 * 240 = 30.7k` warp-instructions per warp, 4 CTAs per expert (gate+up = 1024 cols)
  -> `983k` warp-instructions per expert; down `16 CTAs * 32 kt * 152 = 623k` -> **1.61M/expert**.
* WMMA: up `128 * 199 = 25.5k` -> `815k`; down `16 * 32 * 102 = 418k` -> **1.23M/expert** (-23%).

Issue capacity is 60 CU x 2 SIMD x 2.43 GHz = 291.6 G warp-inst/s, so:

| case | instructions/round | issue floor | measured/est | efficiency |
|---|---:|---:|---:|---:|
| master fdot2 (T=8) | 56.5 x 40 x 1.61M = 3.63G | 12.5 ms | **14.4 ms** | 87% |
| A3 (`cnt` = 1.14) | 56.5 x 40 x 1.28M = 2.89G | 9.9 ms | 10.6 ms @ 90% | - |

Bytes/cycle: a 16-k step reads two trellis tiles = 192 B. fdot2 = 0.80 B/instruction,
WMMA = 0.97 B/instruction, so at the issue floor the A3 path demands 283 GB/s of trellis
bandwidth - below the 367 GB/s effective-matvec rate of this card (624 GB/s peak), i.e. the A3
path stays issue-bound and does not become HBM-bound. That is the whole point of the change: it
buys instructions, not bytes.

Trellis traffic itself is identical in both paths: 3 x 393 KB + scales = 1.195 MB/expert,
56.5 experts x 40 layers = **2.70 GB/round**, which is 187 GB/s at today's 14.4 ms.

At `cnt = 8` (an expert routed by all 8 tokens) fdot2 becomes `186 + 54*8 = 618` per step vs 199:
A3 is 3.1x cheaper there, which is why the same kernel is the right shape for prefill-adjacent
widths and why the flag should be tuned per verify width, not switched on globally.

## 6. Time model, 128K T=8, 6.74 tok/round

Round = 43.3 ms GPU (layers 38.5 incl. experts 14.4, draft 2.49, lm_head 1.08, mixer 0.37,
accept 0.50) + ~2.8 ms host.

| step | experts | layer block | round | t/s |
|---|---:|---:|---:|---:|
| master 61f4a0e (measured) | 14.4 | 38.5 | 43.3 | 141 (47.2 measured) |
| A3 pessimistic (80% eff) | 11.9 | 36.0 | 40.8 | 166 |
| **A3 central (90% eff + launch/partial savings)** | **10.6** | **34.2** | **39.0** | **173** |
| A3 optimistic (95% eff, prefetch absorbs the residual stall) | 9.5 | 33.1 | 37.9 | 178 |

Central estimate: `-4.3 ms/round` = `14.4 -> 10.6` on the expert pass (-3.8 from instructions,
-0.5 from the two reduce launches and ~160 MB/round of fp32 partial traffic), i.e. **141 -> ~170
t/s** if nothing else moves. Not a 2x: at the verify width the EXL3 trellis decode is ~55% of the
loop and is codebook-bound (0.36 warp-instructions per weight for the `mcg` codebook), so no MMA
can go below the ~9.9 ms issue floor without a cheaper decoder.

## 7. A/B protocol

Bit-exactness is not claimed: the MMA sums 16 k values per instruction in hardware order, the
fdot2 path sums 4 lanes x 2 k then a shuffle tree. Both accumulate in fp32 and the weights
themselves are identical, so the difference per output element is at the fp32-rounding level;
`act` is bf16-rounded afterwards (as in both paths) and `H128` is a 128-term fp32 sum, so the
expected `rel_rms` vs the CPU reference is the same 1e-3 class the test already enforces for the
prefill WMMA path. A WMMA verify row is bit-identical to the same row through
`up_prefill_kernel`, so verify and prefill stay consistent with each other.

```
# 1. build (swarm gate)
powershell -NoProfile -ExecutionPolicy Bypass -File C:\Users\brawl\llm\inkling\tools\swarm_build.ps1 ^
  -Worktree C:\Users\brawl\llm\inkling\qw-worktrees\w3-a3-wmma -Jobs 5

# 2. numeric parity (CPU reference, T = 1/8/16, rel_rms <= 1e-3 + per-row tripwire)
$env:QWR_MOE_WMMA_VERIFY=1; ctest -R exl3 --output-on-failure
Remove-Item Env:\QWR_MOE_WMMA_VERIFY

# 3. golden tokens + Stage-1 A/B at 128K, Q8 DFlash, -p 512 -n 128 (orchestrator only)
#    control: no env          -> master path
#    A3:      QWR_MOE_WMMA_VERIFY=1
```

Accept if: ctest green, golden 0/96 (or <=3/96 with the drift documented), and >=3% on the
128K T=8 round. `QWR_MOE_WMMA_VERIFY` composes with `QWR_MOE_TK_SPLIT` (A3 takes priority for
M >= 2, so the split-K knob only affects M = 1 while A3 is on).

## 8. Risks

* **fp16/fp32 drift.** Different accumulation grouping (see §7); bounded by the fp32 intermediate
  and the bf16 rounding of `act`, but a bf16 tie can flip. Watch golden tokens.
* **MMA throughput at small cnt.** The 16-row tile is 93% padding at 1.14 slots/expert. The MMA
  pipe cost is ~16 cycles/instruction and does not shrink with `cnt`; at M = 2..4 the A3 path can
  be *slower* than split-K fdot2 (fewer experts, same MMA issue). Measure per width; if M=2/4
  regress, gate the flag to `M >= 5` (one line in `exl3_moe_up_decode`).
* **Alignment.** The kernel assumes the trellis base is 4-byte aligned (all strides are even in
  uint16 elements) and `xr` rows are 16-byte aligned (`k = 2048/512` halves, workspace 256-byte
  aligned). Both are already contracts of the prefill kernels; a future loader change must keep
  them.
* **Rows >= cnt.** Garbage in the padded MMA rows is harmless (row-independent), but they must
  never be read by the epilogue - `store_c_rows` and the epilogue loop share `cnt`.
* **Occupancy.** VGPR count (`@@UP_VGPR@@`/`@@DN_VGPR@@`) decides 2 vs 3 blocks/CU; if it lands
  above 85 the up kernel drops to 2 blocks/CU and the prefetch depth is what keeps the loop fed.
* **`cnt == 16`.** Covered (test `split-half` routes all 16 tokens to 4 experts); no row is
  dropped, and 16 is the hard bound because a token routes to an expert at most once.

## 9. Where the next 30% is

The remaining loop is the `mcg` decode: ~93-115 instructions per 16x16 tile, i.e. 0.36-0.45
warp-instructions per weight, independent of the MMA. Options, in expected-value order:
1. decode two n-tiles per lane by loading a *pair* of tiles (needs a trellis layout change:
   interleave n-tile pairs so one 8-word load feeds both);
2. a `v_perm`/`v_alignbit` window path that drops the per-state 64-bit funnel and the
   p01/p12/p23 select (~2 instructions per state, 16 per tile = 8%);
3. fold the up and down passes into one launch at T <= 2 where the k loop of down is only 32 steps
   and the launch/tail dominates.
