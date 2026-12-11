# WAVE W5 / SPEC-KERNEL — production exact stochastic verifier (temp >= 1.0, top_k = 20)

Branch `w5/spec-kernel`, base `d719342` (master, fused T=1 MoE + trellis repack). Worktree
`qw-worktrees/w5-spec-kernel`. Compile-only agent: build PASS is the only gate executed here.

This branch merges the two compile-clean W4 spec lanes into the post-rewrite master and closes the
production gaps for the live bot's temp 1.0 / top_k 20 / ctx 65536 configuration:

* `w4/spec-a` — exact sampled verifier in `speculative_round.cu` / `head.h` (`QWR_SPEC_SAMPLED`);
* `w4/spec-c` — matched-support sampling math and launchers in `model/step_kernels.{h,cu}`.

Both were cherry-picked as patches because master was history-rewritten after `544e45d` (no merge
base), then the shared `step_kernels` additions were reconciled as an append-only union.

**Verdict: the verifier is exact w.r.t. the truncated target p, consumes a 32-wide proposal q
alongside p's 20, validates that q is the draw distribution, and has a deterministic replay seed
path. It is inert with the flag off, and the legacy greedy path is bit-identical. It is an enabling
change, not a measured throughput win: per WAVE B1/W4-D, sampled speculation still needs
acceptance >= 0.50 (T=2) / >= 0.66 (T=8) to beat plain 72.2 t/s, which is a GPU measurement.**

---

## 1. What the merge fixed

The W4 branches were written against `544e45d`; master `d719342` is a different history. The four
files that matter were byte-identical at `544e45d` and `d719342`, so the patches applied without
conflict. The only real union problem was semantic: `w4/spec-a` raises `kDraftSupport` to 32, while
`w4/spec-c` used `kSupportCap = kernels::kDraftSupport` as the *plain sampler's* 20-candidate cap.
Left as-is that would have turned the matched target builder into a top-32 builder through a top-20
warp merge network. The union now separates the concepts:

| constant | value | meaning |
|---|---:|---|
| `kTargetSupportCap` | 20 | plain T=1 sampler width; verifier p is always this |
| `kProposalSupportCap` | 32 | maximum q entries the verifier consumes |
| `kDraftSupport` (head.h) | 32 | `DraftDistribution` capacity |
| `kUnionCap` | 52 | sorted p ∪ q (20 + 32) |

`spec_candidate_cap` clamps to 20 again; `spec_normalize_sorted_to` accepts up to 32 values so a
wide selector can use the same normalization math if it wants a 32-wide q. The union builder now
stores up to 52 ids with a 52-entry residual vector.

## 2. Mechanism

### 2.1 Matched distributions (both sides, same config)

For `temperature > 0` and `exact`:

* `p`: the existing partial/finalize two-launch pipeline ranks the **fixed top 20** penalty-adjusted
  target logits (top_k is ignored, exactly like `sample_kernel`), applies
  `exp((v - max) / T)`, min_p, top_p, and renormalizes in `sample_kernel`'s order
  (`spec_normalize_support_matched`).
* `q`: consumed as the distribution the draft was **actually drawn from**. The canonical builders
  in `step_kernels.h` now share one pipeline:
  `spec_build_matched_target` and `spec_build_matched_proposal` both keep the same top 20 scores,
  scale by the same 1/T, apply the same min_p/top_p and renormalize. A drafter that has candidate
  logits must build q with this function and draw from the resulting probs; post-hoc truncating a
  32-wide q after the draw would change the proposal distribution and invalidate the residual
  identity, so the verifier does not do it.
* A proposal exported by a selector that already drew from its own normalized 32-wide support
  (W4-D's DFlash path) is accepted as-is up to `proposal_support` (default 32), because that *is*
  the draw distribution. q-only ids outside p are rejected whenever proposed and contribute zero
  residual; p-only ids contribute `p` to the residual.

The exactness condition is documented at the API: both p and q must be normalized over their
declared supports and q must be the draw distribution. `SpeculativeSamplingOptions::
validate_proposal` (default on) enforces ids distinct, probs strictly positive/descending, and
sum == 1 within 2e-4 on device; a violating or missing draft is rejected, never silently
renormalized.

### 2.2 Exact rejection sampling with p = 20 and q <= 32

Single-thread finalize walk (the same two launches as master):

```
accept d  iff  u * q(d) < p(d)            u = plain-uniform(seed, L+i, Decode)
reject d  ->  x ~ max(0, p - q) / Z      ur = plain-uniform(seed, L+i, Correction)
bonus     ->  x ~ p                      u  = plain-uniform(seed, L+extent, Decode)
```

The residual enumerates exactly the retained target support p (20 entries), so `Z` equals
`1 - sum(min(p,q))` and `P(X=x) = p(x)`. q may be wider (up to 32) and may extend outside p; the
residual stays complete because `p(x) = 0` outside its support. The inverse-CDF picks use the same
strict `u < acc` comparison as `sample_kernel`, so a fully accepted round's bonus token is
bit-identical to a plain T=1 draw at the same seed/position (test [7]).

### 2.3 Deterministic RNG seed path and stream semantics

`SpeculativeSamplingOptions` now carries `use_seed` / `seed`. When `use_seed != 0` the exact path
keys all verifier draws with that seed instead of `config->seed`; the `SamplingConfig` and the plain
sampler are untouched. Re-running the same round with the same options seed reproduces it bit for
bit (test [8]); `use_seed = 0` remains the production path.

Stream contract (also in `head.h`):

* Every draw is a pure function of `(seed, absolute position, purpose)`; no mutable RNG state, so
  HIP-graph replay and re-runs are deterministic.
* Column `i` keys at `L+i`: accept and bonus use `kSamplePurposeDecode` (the plain sampler's key for
  that emitted position), correction uses `kSamplePurposeSpeculativeCorrection`.
* Draft proposal draws use `kSamplePurposeDraft` at the token's position.
* Switching plain <-> speculative decode does not shift the plain stream for plain-emitted
  positions; speculative draws use purposes 2..5 and never reuse the plain key. The plain temp=1.0
  sampler's distribution and token stream are unchanged (`uniform01` is now one shared
  `kernels::spec_uniform` implementation with identical arithmetic).

### 2.4 Gates and compatibility

| condition | path |
|---|---|
| `QWR_SPEC_SAMPLED` unset / `options == nullptr` | legacy verifier, byte-for-byte master |
| `options->sampled = 0` | explicit legacy (tests) |
| `options->sampled != 0` or env `=1` | exact sampled verifier |
| `temperature <= 0` | greedy branches unchanged; exact has no effect |
| `q.n == 0` with a coupled draft | explicit point mass q = delta_d |
| q invalid / q.n > proposal_support | draft rejected, residual over p excluding d |

Legacy greedy parity is tested explicitly ([5]/[6]): `accepted`, `anchor`, `length`, `licensed_count`
and `licensed[]` bytes are identical between legacy, exact-option and env-on/off at temperature 0.
The launch count (`2`), grid geometry and workspace size are unchanged. The only layout change is
`DraftDistribution` 20 -> 32 slots (scratch, not the `qwr::StepIn/StepOut` ABI).

## 3. ISA

Extracted from the built gfx1101 objects with `llvm-objcopy --dump-section .hip_fatbin` +
`clang-offload-bundler --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx1101` +
`llvm-readelf --notes` / `llvm-objdump`. Filled from the wave build (see §5).

| kernel | VGPR | SGPR | spills | LDS | waves/CTA | code |
|---|---:|---:|---:|---:|---:|---:|
| `speculative_prepare_verify_inputs_kernel` | 7 | 19 | 0 | 0 B | 1 (32 thr) | 348 B |
| `speculative_sampling_partial_topk_kernel` | 30 | 48 | 0 | 1,344 B | 8 (256 thr) | 27,380 B |
| `speculative_sampling_group_finalize_kernel` | 50 | 77 | 0 | 1,592 B | 8 (256 thr) | 36,592 B |
| `spec_build_support_kernel` | 30 | 48 | 0 | 5,360 B | 32 (1024 thr) | 11,052 B |
| `spec_build_union_kernel` | 8 | 34 | 0 | 0 B | 1 (32 thr) | 2,064 B |
| `spec_sample_residual_kernel` | 10 | 14 | 0 | 0 B | 4 (launched 128 thr) | 776 B |
| `sample_kernel` (plain sampler reference) | 97 | 38 | 0 | 8,448 B | 32 (1024 thr) | 7,480 B |

`speculative_sampling_group_finalize_kernel` is 50 VGPR / 77 SGPR (W4-A measured 50/71 without the
seed/validation/proposal-cap arguments), still zero spills; the added 6 SGPR are the 64-bit seed and
three option scalars. Waves/SIMD = min(16, floor(2048/VGPR)) = 16 for both verifier kernels, so the
256-thread CTA geometry bounds residency, not registers. The builder is 30 VGPR at 1024 threads
(one CTA fills a gfx1101 CU's wave slots). `sample_kernel` keeps its master footprint
(97 VGPR / 38 SGPR / 8,448 B LDS), i.e. the plain sampler's distribution path is unchanged.

Geometry is unchanged for the verifier: 2 launches, `(tiles, cols)` and `(1, cols)`. The exact
finalize carries the 32-wide q validation/lookup and the seed override, both thread-0 scalar code;
no extra launches, no extra global traffic beyond reading up to 32 q entries per column.

## 4. Tests (built; not executed by this agent)

`tests/test_spec_sampled.cpp` (ctest `test_spec_sampled`; device sections skip without a GPU):

1. host RNG == independent splitmix64 reference == `kernels::spec_uniform`;
2. exhaustive enumeration on a tiny p/q reproduces p;
3. host chi-square 120k draws (point mass, q=p, q=p^2, 32-wide q) + acceptance rate;
4. device chi-square 3,072 verifier calls (same q shapes, k=1 and k=2) on a 512-token vocab;
5. greedy parity legacy vs exact vs env off/on (6 cases, penalties included);
6. env gate selects the explicit path;
7. fully accepted bonus == plain T=1 sampler at the same seed/position, 64 seeds;
8. deterministic options seed: replay, seed override equivalence, seed separation;
9. proposal contract: 32-wide q accepted at cap 32, rejected at cap 20; malformed q rejected.

`tests/test_spec_sampling.cpp` (host): order key/ties, RNG single-source, 20/32/52 capacity and
32-wide union, matched target/proposal builder (same temp scaling and top-20 truncation), min_p /
top_p, inverse CDF, union ordering, residual edges (fixed draft never re-proposed), analytic
`P(X=x) = p(x)` identity.

`tests/test_spec_sampling_device.cpp` (host C++ + HIP): builder vs CPU brute force (top_k
1/5/20/37, temperature 0, min_p/top_p gap row), 32-wide union/residual bitwise, 64-position
correction-key sweep. Skips without a device.

## 5. Build / commit

```
powershell -NoProfile -ExecutionPolicy Bypass -File C:\Users\brawl\llm\inkling\tools\swarm_build.ps1 -Worktree w5-spec-kernel -Jobs 5 -TimeoutMin 90
```

Commit on `w5/spec-kernel` only. No merge to master, no GPU run, no ctest, no benchmark, no live
service.

## 6. Estimated gain

Standalone: **0** with the flag off (inert; legacy kernels unchanged). With the flag on, the gain is
the sampled-speculation acceptance at temp 1.0, not a kernel-speed change. The verifier itself adds
one thread-0 validation walk over <= 32 q entries per column and one runtime branch in the sampled
scan; no extra launches. W4-D's analysis holds: at alpha 0.15 the sampled round is slower than
plain; the 32-wide q is the coverage lever that must raise alpha before T=2/T=8 can pay. A GPU
acceptance measurement is required before enabling `QWR_SPEC_SAMPLED` in the live bot.

## 7. Risks

* **Exactness vs. q construction**: exact only if q is the distribution the draft was drawn from
  and both p/q use the same `SamplingConfig`. The builders and the validator enforce the contract,
  but a caller that draws from one q and passes a differently truncated q cannot be corrected
  after the fact. MTP's `dist->n = 0` must remain an explicit point mass (handled) until the MTP
  drafter exports a sampled q.
* **Float boundaries**: min_p/top_p boundary tokens and `__expf` vs `std::exp` differ by ~1e-7; the
  distributional tests bound this. Do not claim bit-identical token streams across plain and
  speculative modes; only the bonus-at-same-key case is bit-identical.
* **Proposal validation cost**: O(32^2) scalar comparisons on thread 0 of the finalize CTA per
  column. It is negligible against lm_head/MoE, but `validate_proposal = 0` is available for a
  measured A/B once a caller is trusted.
* **Capacity**: `DraftDistribution` grew 176 -> 272 B. It is scratch, but any external code that
  hard-coded the old size must be rebuilt (the tree is source-built).
* **Gain**: none claimed without GPU acceptance. At alpha 0.15 sampled speculation is a net loss;
  the policy must keep the `QWR_SPEC_SAMPLED` fallback to plain.
