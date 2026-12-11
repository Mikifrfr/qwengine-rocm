# WAVE W4 / C — matched-support sampling math for exact temp-1.0 speculation

Branch `w4/spec-c`, base `544e45d`, worktree `w4-spec-c`, compile-only wave. Scope: the sampling
helpers in `src/model/step_kernels.{h,cu}` that the verifier (`w4-spec-a`) and the engine policy
(`w4-spec-b`) need for exact stochastic speculative decoding at temperature 1.0 / top_k 20.

**Verdict: the exactness surface is complete and compiles. Default decode is untouched; the new
path is inert unless a caller invokes it. There is no direct throughput claim — the gain depends
on the acceptance the matched support buys, which is a GPU measurement.**

---

## 1. Mechanism

Both sides of a round must describe the **same kind of distribution**. This branch makes that
object explicit and reusable:

1. **Canonical support** (`spec_normalize_sorted`, `step_spec_build_support`): deterministic
   top-k selection (score descending, lower id on exact ties, +0/-0 tied), exponentiated at the
   configured temperature, min_p/top_p pruned, renormalized. The arithmetic order matches
   `sample_kernel`: `exp((v-max)/T)`, divide by the top-k sum, min_p relative to the max, top_p
   over the descending list, renormalize. At `top_k=20` this is the plain sampler's p, not an
   approximation of it (verified by static ISA equality of `sample_kernel`, §4).
2. **Sorted candidate union** (`spec_union_build`, `step_spec_build_union`): every id in
   `p ∪ q` appears once, ordered by descending `p+q`, lower id on exact ties. q-only ids are
   retained with `p=0`; p-only ids have `q=0`. The union is the complete support for the
   residual and the lookup table for acceptance.
3. **Residual sampler** (`spec_pick_residual`, `step_spec_sample_residual`): normalized
   `max(0, p-q) / Z`, `Z = Σ max(0,p-q) = TV(p,q)`, inverse-CDF with the plain sampler's
   counter RNG. `q = delta_d` is the point-mass case (`residual = p` with d removed); `q = p`
   has zero mass and returns the caller's fallback.
4. **Acceptance** (`spec_accept_token`): `u * q(d) < p(d)`, i.e. accept with probability
   `min(1, p(d)/q(d))`. `q(d)=0` is treated as the extended ratio +inf (always accept); under
   matched sampling it is unreachable and indicates a contract violation.
5. **RNG key discipline**: `spec_uniform01(seed, absolute_position, purpose)` is now the single
   implementation used by `sample_kernel` and by the new sampler. Keys are
   `(seed, L+i+1, kSamplePurposeSpeculativeAccept=2/Correction=3/Bonus=4, sub=0)`; draft draws
   use `kSamplePurposeDraft=5`. Positions and purposes are both mixed, so accept and correction
   at the same produced position are independent draws. This is the existing verifier's key
   discipline with the plain sampler's hash. Flipping between plain and speculative decode
   changes the stream (plain keys on the input position/purpose 1) but not the distribution; this
   is the same documented caveat as WAVE B1 §3.11.

The fixed-draft contract (`q = delta_greedy`, `DraftDistribution::n = 0` in the old drafter) needs
no special path: `spec_point_mass` + the union/residual produces exactly "p conditioned on not d".

---

## 2. API for w4-spec-a / w4-spec-b

All declarations are in `src/model/step_kernels.h`; the pure math is `__host__ __device__` so it
can be used inside a verifier kernel and in host reference tests.

| surface | use |
|---|---|
| `kernels::DraftDistribution` | reused as the support object (20 sorted ids/probs); it is already the draft/q snapshot type |
| `spec::spec_order_key` / `spec_key_value` / `spec_key_id` | deterministic total order and inverse |
| `spec::spec_candidate_cap` / `spec_adjusted_logit` | top-k cap and the plain sampler's presence/frequency adjustment with the round-local overlay |
| `spec::spec_normalize_sorted[_to]` | canonical p/q from sorted top-k values; `_to` takes caller scratch (the device builder passes shared memory) |
| `spec::spec_pick_support` / `spec_sample_support` | inverse-CDF draw from a normalized support with a counter key |
| `spec::spec_point_mass` | q = delta_d |
| `spec::spec_union_build` / `SpecCandidateUnion` | sorted union, `p`, `q`, normalized `residual`, `residual_mass` |
| `spec::spec_accept_token` | exact acceptance test |
| `spec::spec_pick_residual` | inverse-CDF residual draw |
| `step_spec_sampled_enabled()` | shared `QWR_SPEC_SAMPLED` gate (default off; `0` disables) |
| `step_spec_support_bytes` / `step_spec_union_bytes` | workspace sizing (176 B/support, 656 B/union at this ABI) |
| `step_spec_build_support` | one launch, one 1024-thread workgroup per row: logits -> DraftDistribution |
| `step_spec_build_union` | one launch, one CTA per row: (p,q) -> SpecCandidateUnion |
| `step_spec_sample_residual` | one launch: union + positions + seed -> correction token; correction purpose key built in |

These launchers are HIP-graph capturable (no allocation, no sync, device config/positions).

---

## 3. Exactness condition

Let p and q be the normalized supports built by `spec_normalize_sorted`, d ~ q, and u ~ U[0,1)
independent of d. Accept d iff `u < min(1, p(d)/q(d))`; otherwise emit X from
`r(x) = max(0, p(x)-q(x)) / Z`. Then:

```
P(X=x) = q(x) min(1, p(x)/q(x)) + [1 - Σ_y q(y) min(1, p(y)/q(y))] r(x)
       = min(p(x), q(x)) + Z * max(0, p(x)-q(x)) / Z
       = p(x),                    because 1 - Σ min(p,q) = Σ max(0,p-q) = Z.
```

The identity holds for the *truncated* p and q (both sum to 1 over their declared supports) and
for q support extending outside p; q-only ids enter the union with p=0 and residual 0.

Exactness requires:

1. p and q are the distributions actually used to draw/verify: same top-k cap, same temperature,
   same penalty counts/overlay, same min_p/top_p. The builder reproduces `sample_kernel`'s
   arithmetic; at `top_k=20` it is the plain sampler's support. `sample_kernel` ignores `top_k<20`
   (it always keeps 20 candidates), so a `top_k<20` config is matched-support-exact but not
   byte-stream-identical to the plain sampler. The live bot uses top_k 20.
2. Every proposed d has q(d)>0. If a caller hands in a support that does not contain d, the
   acceptance helper takes the mathematically consistent +inf ratio (accept); this is a contract
   violation, not a distribution result.
3. The accept, correction and bonus draws use distinct purposes at the produced token position;
   no draw is reused. The helper enforces the convention but cannot prevent a caller from passing
   the same purpose twice.
4. Floating point: device `__expf` differs from host `std::exp` by ~1e-7 relative; min_p/top_p
   threshold comparisons are not bit-stable at the boundary; the residual mass and the rejection
   mass `1-Σmin` can differ by a few ulp. Exactness is in exact arithmetic; the realized TV error
   is at the 1e-7 level. For a byte-identical stream use the same builder on both sides with
   top_k=20 and penalties off/consistent.

The RNG hash itself is unchanged from the plain sampler: `sample_kernel` still compiles to the same
1424 instructions and the same 97 VGPR / 38 SGPR / 8448 B LDS as the master object in the same
build tree (the helper is the single source of the function).

---

## 4. ISA (built object, gfx1101, `llvm-readelf` metadata + `llvm-objdump`)

Object: `build/src/model/CMakeFiles/qwr_model_runtime.dir/step_kernels.cu.obj`, gfx1101 code
object (`.hip_fatbin` unbundled). "waves" is the CTA size / 32 (wave32).

| kernel | VGPR | SGPR | LDS | private | static insns | text |
|---|---:|---:|---:|---:|---:|---:|
| `spec_build_support_kernel` | 30 | 48 | 5,360 B | 0 | 1,802 | 11,264 B |
| `spec_build_union_kernel` | 8 | 34 | 0 | 0 | 434 | 2,304 B |
| `spec_sample_residual_kernel` | 10 | 14 | 0 | 0 | 135 | 1,024 B |
| `sample_kernel` (unchanged reference) | 97 | 38 | 8,448 B | 0 | 1,424 | 7,680 B |

Wave geometry: builder 1024 threads = 32 waves/CTA (one CTA fills a gfx1101 CU's wave slots; 30
VGPR is well below the occupancy limit); union 32 threads = 1 wave; residual 128 threads = 4 waves.
Spills: 0 VGPR and 0 SGPR in all three.

Cost notes:

* The 31-warp merge in the builder is deliberately **rolled**; unrolling it produced 14,067 static
  instructions for a 31-iteration loop and would thrash the instruction cache. The current 1,802
  instructions include the 63-instruction scan-loop body; at 248,320 vocab / 1024 threads that is
  243 iterations per lane. The scan reads one FP32 logit per key and does the exact warp-bitonic
  top-cap merge; it is the same algorithm as the speculative partial scan, but one workgroup per
  row instead of 64 tiles per column.
* Union is a 40-slot insertion sort on one thread; residual is a 40-step CDF. Both are launch- and
  L1-bound, not compute-bound.
* The existing sampled verifier path is partial top-k (~0.14 ms measured in WAVE B2) + group
  finalize/normalize/accept (~0.50 ms in the accept bucket). A replacement with builder + union +
  residual is estimated at 0.07-0.16 ms for T=8 if the builder reads the same FP32 logits; the
  honest saving is **0.2-0.5 ms/round** once the finalize is removed (0.4-1.1% at 47 ms/rd,
  ~141 -> 142-144 t/s), not a headline win. If the verifier reuses the head chunk lists instead of
  the full row, the builder cost moves and only the union/residual saving remains.

**No direct default-path gain.** The helpers are not called by `step_graph`; default greedy and
plain sampled T=1 are byte-identical to master (RNG refactor statically identical). The value is
the exact temp-1.0 verification surface; per WAVE B1, sampled speculation only beats plain T=1 at
acceptance ≥0.50 (T=2) / ≥0.66 (T=8), so the acceptance measurement decides whether this branch
turns into t/s.

---

## 5. Tests

`tests/test_spec_sampling.cpp` (host, pure math; built, not executed by this compile-only agent):

* order-key ties, +0/-0, id/score ordering and key round-trip;
* counter RNG against an independent splitmix64 reference for negative/zero/large positions and
  all five purposes, plus purpose/position separation;
* top_k cap 0 / negative / 1 / 7 / 20 / >20 / vocab-smaller;
* top-k truncation, renormalization, min_p, top_p, greedy point mass;
* inverse-CDF support pick at u = 0, .25, .75, .9 and the empty-support case;
* union ordering by p+q with id tie-break, shared/p-only/q-only ids, q=p, q=delta, q=0;
* residual never re-proposes the fixed draft token and q=0 reproduces the target pick;
* acceptance edges (q=0, p=q=0, u=0, u above p/q);
* analytic `P(X=x)=p(x)` over a 5-vs-4-token p/q pair, including q support outside p.

`tests/test_spec_sampling_device.cpp` (host C++ that calls HIP, built, not executed):

* `step_spec_build_support` vs a CPU brute-force reference for 4 rows x 37 vocab, exact-tie row,
  top_k 1/5/20/37, temperature 0, and a min_p=.15/top_p=.95 gap row; ids exact and probs ≤3e-5
  (the tolerance is `__expf` vs `std::exp`);
* `step_spec_build_union` and the residual pick bitwise against the host helper for overlapping,
  disjoint and q=p supports;
* a 64-position residual-sampler sweep that exercises the device correction key against the host
  `spec_uniform01` + `spec_pick_residual`;
* skips cleanly when `hipGetDeviceCount` reports no GPU.

Compile-only status: `swarm_build.ps1 -Worktree w4-spec-c -Jobs 5 -TimeoutMin 90` -> **BUILD OK**
(all test binaries link). `ctest`, golden tokens, DFlash tokens and any GPU run were not executed
by this agent, per the wave rules.

---

## 6. Gates and integration notes

1. Build PASS is the only gate this agent could run. First GPU action for the orchestrator:
   `test_spec_sampling` (host math) and `test_spec_sampling_device` (GPU) in a GPU window; the
   device test skips if no card is present.
2. w4-spec-a should feed `step_spec_build_support` (or its own partial top-k + `spec_normalize_sorted_to`)
   and `step_spec_build_union`, then walk the chain with `spec_accept_token` and
   `spec_pick_residual`. Key positions: accept/correction at `L+i+1`, bonus at `L+extent+1`.
3. w4-spec-b should gate drafting and the step dispatch on `step_spec_sampled_enabled()`; the
   helper alone does not enable speculation.
4. Default expected regressions: none. `sample_kernel` is statically identical to master in the
   same object (same instruction count and register/LDS footprint). With the flag off, no new
   kernel is launched. With the flag on, the token distribution is p, not a greedy approximation.
5. Before enabling in the live bot: compare a fixed prompt/seed at temp 1.0 with speculation
   forced off vs on over enough rounds to measure acceptance; the B1 break-even is the decision
   point, not the ISA count.
6. Merge risk: w4-spec-a/b also touch `step_kernels.{h,cu}` in their branches. The additions here
   are append-only (no existing declaration or kernel changed except the `uniform01` body moving
   to the header with identical arithmetic), so a textual union should be straightforward; do not
   let a later branch re-implement a second RNG hash.

## 7. Files

```
src/model/step_kernels.h            spec namespace + DraftDistribution support/union/API
src/model/step_kernels.cu           3 kernels + launchers; uniform01 single source
tests/test_spec_sampling.cpp        host exactness/edge tests
tests/test_spec_sampling_device.cpp device launcher tests (host C++ + HIP)
WAVE_W4_SPEC_C.md                   this report
```

## 8. Risks

* **Exactness**: only exact if p/q are the distributions that drew/verified the tokens and q(d)>0.
  top_k<20 diverges from the plain sampler's fixed 20; min_p/top_p boundaries and fast exp add
  ~1e-7 float noise. Do not claim bit-identical token streams from speculation.
* **RNG**: same hash as the plain sampler, but the speculative keys use produced positions and
  purposes 2/3/4; plain decode keys on its input position/purpose 1. Distribution-exact,
  stream-different across mode switches.
* **Fallback**: `q = p` gives zero residual mass and `spec_pick_residual` returns the caller's
  fallback; the verifier must not reach that branch (all drafts accepted). A mismatched q support
  missing d is accepted as +inf; that is a caller contract bug, not a safe fallback.
* **Not wired**: no engine/verifier change here. The branch is a library surface; its throughput
  claim is zero until a/b connect it.
* **Merge**: step_kernels API is shared with a/b; append-only intent, but coordinate the final
  union. Device test is unrun in this wave.
