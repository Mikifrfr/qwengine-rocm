# WAVE W4 / SPEC-A — exact stochastic verify, matched top-20 target, 32-wide proposals

Branch `w4/spec-a`, base `544e45d`. Scope: `src/kernels/head/speculative_round.cu` and
`src/kernels/head/head.h`, plus `tests/test_spec_sampled.cpp`. Gate: `QWR_SPEC_SAMPLED=1`
(per-call `SpeculativeSamplingOptions` for tests and for callers that cannot use env).
Default (flag unset) is byte-for-byte the legacy path — the same kernels with `exact = 0`, the same
greedy branches, the same launch geometry.

**This branch is an exactness/enabling change, not a speed win.** The verifier still truncates the
target at the plain sampler's semantic top-20; the new capability is that the caller's proposal may
retain up to 32 candidates (`kDraftSupport = 32`), which is the coverage lever B1 identified. No
throughput number is claimed without the selector expansion and a GPU measurement.

---

## 1. What was wrong with the inherited verifier

`speculative_round.cu` already implemented Leviathan acceptance + residual + bonus. Audited against
the deployed plain T=1 sampler (`src/model/step_kernels.cu: sample_kernel`), four exactness gaps
remained:

1. **Target support was not the plain sampler's support.** The verifier used
   `sampling_candidate_cap(cfg, vocab)` = `min(top_k, 20)`. The plain T=1 sampler always ranks
   **K = 20** and ignores `top_k` (`sample_kernel: constexpr int K = 20`). With a request of
   `top_k < 20` the verifier's `p` was a different (wider per-token) distribution than the target's.
2. **Truncation arithmetic differed.** `sampling_normalize_support` normalizes by the untruncated
   sum first, compares `prob[j] < min_p * e0`, and uses `cum >= top_p * sum`; `sample_kernel`
   divides by z, compares normalized probabilities, accumulates the normalized cumulative, then
   divides by the retained sum. Mathematically the same, but a token exactly on a min-p/top-p
   boundary can land on different sides of the comparison. That is a *support* difference, not an
   ulp of probability.
3. **Proposal width was capped at 20.** `kDraftSupport` was 20, so a selector retaining 32
   candidates (the B1 follow-up) could not even be represented, let alone consumed.
4. **The RNG stream did not match the plain sampler.** Accept/correction/bonus used
   `sampling_uniform(seed, L + i + 1, purpose, 0)` (a different splitmix key composition, keyed one
   position past the plain draw). The plain T=1 path keys
   `uniform01(seed, position, purpose) = splitmix64(seed ^ (pos << 32) ^ purpose)`. B1 flagged this
   as a stream difference; the exact path now removes it.

The greedy path had no defect and is untouched.

## 2. Mechanism

`speculative_accept(..., const SpeculativeSamplingOptions* options = nullptr)`:

* `options != nullptr` → `options->sampled` selects exact (1) / legacy (0).
* `options == nullptr` → `QWR_SPEC_SAMPLED=1` selects exact, anything else is legacy. The env is
  read per launch (graph capture sees a stable value; tests can flip it between calls).

When exact and `temperature > 0`:

| step | implementation |
|---|---|
| target top-20 | same threshold-filtered warp-bitonic scan; cap is fixed to `min(20, token_domain)` (top_k ignored) |
| penalties | `spec_adjusted_logit_exact`: `counts[v] + round-local overlay`, then one fused `x -= presence + frequency*cnt` — the plain sampler's expression |
| normalization | `spec_normalize_support_matched`: `__expf((val - max) * 1/T)`, divide by z, min-p on normalized p, top-p on the normalized cumulative, divide by retained sum — the plain sampler's order |
| acceptance | `u = spec_uniform(seed, L+i, kSamplePurposeDecode)`, accept d iff `u * q(d) < p(d)` |
| rejection | `ur = spec_uniform(seed, L+i, kSamplePurposeSpeculativeCorrection)`; `x ~ max(0,p-q)/Z` over the retained support (fixed draft: p with d excluded) |
| bonus | `spec_uniform(seed, L+extent, kSamplePurposeDecode)`; inverse-CDF over the retained p |
| proposal q | `DraftDistribution` up to `kDraftSupport = 32` ids/probs; q need not be full-vocab |

The exact mode is a **mode of the same two kernels** (`exact` argument), so:
- greedy verification goes through the same greedy branches as master (results bit-identical;
  test [5] checks legacy-vs-exact and env-off-vs-env-on);
- the launch count is unchanged: **2 launches** per verify step
  (`partial top-k: (tiles, cols)`, `finalize+accept: (1, cols)`);
- the workspace layout and `speculative_accept_workspace_bytes()` are unchanged.

The only memory-layout change is `kDraftSupport = 20 → 32` in `head.h` (DraftDistribution is
scratch, not the public `qwr::StepIn/StepOut` ABI).

## 3. Acceptance math

Let `p` be the target over its retained support `S` (top-20 after penalties/min-p/top-p), `q` the
proposal over its listed support `Q` (`|Q| <= 32`), both normalized. Draft `d ~ q`,
`U ~ U[0,1)` independent. Accept iff `U <= min(1, p(d)/q(d))`; otherwise emit
`X ~ r(x) = max(0, p(x)-q(x)) / Z`, `Z = sum_z max(0, p(z)-q(z))`.

```
P(X=x) = q(x)*min(1, p(x)/q(x)) + [1 - sum_y q(y)*min(1,p(y)/q(y))] * r(x)
       = min(p(x), q(x)) + [1 - sum_y min(p(y), q(y))] * r(x)
       = min(p(x), q(x)) + max(0, p(x) - q(x))            (Z = 1 - sum min, see below)
       = p(x).
```

`Z = sum_y max(0, p(y)-q(y))` and `1 - sum_y min(p,q) = sum_y max(0,p-q)` because
`sum_y (p(y)-q(y)) = 0`. Since `p(x) = 0` outside `S`, the positive residual is contained in `S`;
the kernel enumerates exactly `S`, so `Z` is complete. Proposals in `Q \ S` have `p(d) = 0` and are
always rejected; they add rejection mass but zero residual, which the identity absorbs.

Special cases:

* **Point mass / fixed draft** (`draft_kind = 0`, or `DraftDistribution.n = 0`): `q = delta_d`,
  `alpha = p(d)`, residual `= p` conditioned on `!= d` (the kernel's `exclude = d` pick).
  This is B1's measured ~15% path.
* **q = p**: `alpha = 1`, all drafts accepted.
* **q wider than the target support**: still exact w.r.t. the truncated target; this is the
  "matched top-20" semantic, *not* the untruncated softmax. That must be stated in any caller
  documentation: the emitted marginal is the same truncated p the plain sampler emits.

Acceptance is bounded by the target mass on q's support:
`alpha = sum_c min(p,q) <= sum_{c in S ∩ Q} p(c)`. A 32-wide selector can only help by covering
more of `S`; the *distribution shape* still has to be right. B1's negative result stands: at
temp 1.0 the DFlash-augmented drafter has `p_max ~ 0.15`, so:
- T=8 chain `E[tok] = sum_{j=0..7} alpha^j`: alpha 0.15 → 1.17 tok/round;
- B1's cost model `round(T) = 16.6 + 2.9 + 3.93*(T-1) ms` needs `E >= 3.01` at T=8 → alpha >= 0.66;
- the 32-wide proposal is the precondition for raising alpha, **not evidence that it is raised**.

## 4. Exactness contract (documented for the caller)

1. `q.ids[0..n)` are distinct; `sum(q.probs) == 1` over those entries; the proposed token appears
   with `q.probs > 0` (guaranteed by drawing from q). A coupled draft missing from q is a contract
   violation; the exact path rejects it instead of pretending q(d) = 1.
2. The target support is the plain sampler's top-20 (`kSpecTargetSupport = 20`). `top_k` is ignored
   on purpose; lowering `target_support` is allowed for experiments, widening it is not (it would
   change the marginal).
3. `length` passed to `speculative_accept` must be the input position of the anchor column
   (`in.length == in.positions[0]`), because the exact RNG keys the plain-sampler stream by absolute
   position. Column `i` keys at `length + i`; the bonus column keys at `length + extent`.
4. Penalties: `token_counts` is the committed count; the verifier adds the round-local
   `drafts[0..col-1]` overlay. With the offsets above it matches what the plain path would have
   counted at the moment that token is emitted.
5. The sufficient coverage condition is `S ⊆ Q` (q covers the retained target support): then
   `p/q` is defined for every retained token and the residual is directly computable. The
   implementation additionally handles `Q ⊄ S` exactly (tokens outside `S` are rejected and add no
   residual), because `p` is zero there. Residuals are always taken over `S`, never over the raw
   vocab.

## 5. Test: `tests/test_spec_sampled.cpp` (ctest `spec_sampled`)

| section | checks |
|---|---|
| [1] host RNG | `spec_uniform` == independent reimplementation of `sample_kernel`'s `uniform01` bit-for-bit over seeds/positions/purposes; stream keys unique per (position, purpose); Decode draw at a position equals the plain sampler's draw for that token |
| [2] host enumeration | tiny 4-token p, q over 2 tokens: analytic accept/reject enumeration reproduces p within 1e-12 |
| [3] host chi-square | 120,000 draws per case (point mass, q=p, q=p^2, 32-wide q on a 512-token target with p_max 0.147): emitted histogram vs p, chi-square p-value > 1e-3; empirical acceptance == `sum min(p,q)` within 5 sigma |
| [4] device chi-square | the real kernels on a 512-token vocab (route minimum is >256), k=1 and a k=2 chain, 3,072 verifier calls per case, same four q shapes; first-token histogram vs p, chi-square + acceptance-rate checks |
| [5] greedy parity | 6 cases (all-accept, mid-chain mismatch, presence/frequency penalties): explicit legacy vs explicit exact produce identical `accepted`, `anchor`, `length`, `licensed_count`, `licensed[]` bytes |
| [6] env gate | `QWR_SPEC_SAMPLED` on/off through the null-options call produces exactly the explicit exact/legacy result |
| [7] plain-sampler bonus | q chosen so column 0 accepts with probability 1; for 64 seeds the fully-accepted round's bonus token is bit-identical to `qwr::model::step_sample` run at the same seed/position (the plain T=1 path) |

The device sections skip cleanly when `hipGetDeviceCount` finds no device; sections [1]-[3] are
host-only and always run. The test compiles on the normal `QWR_BUILD_TESTS=ON` build via the
tests/ glob — no CMake edit.

Expected CPU output (deterministic): point-mass alpha ~0.147, q=p alpha 1.0, q=p^2 alpha ~0.774,
32-wide alpha ~0.747. These synthetic q's are chosen to exercise the code paths; they are not the
real drafter's q.

## 6. ISA (gfx1101, wave32, built object)

Extracted from `build/src/kernels/head/CMakeFiles/qwr_kernels_head.dir/speculative_round.cu.obj`
via `llvm-objcopy --dump-section .hip_fatbin` + `clang-offload-bundler --unbundle
--targets=hipv4-amdgcn-amd-amdhsa--gfx1101` + `llvm-readelf --notes`:

| kernel | VGPR | SGPR | spills | LDS (static) | waves/CTA | code |
|---|---:|---:|---:|---:|---:|---:|
| `speculative_prepare_verify_inputs_kernel` | 7 | 19 | 0 | 0 | 1 (32 thr) | 348 B |
| `speculative_sampling_partial_topk_kernel` | 30 | 48 | 0 | 1,344 B | 8 (256 thr) | 27,380 B |
| `speculative_sampling_group_finalize_kernel` | 50 | 71 | 0 | 1,592 B | 8 (256 thr) | 36,020 B |

Both sampled kernels are far below the VGPR limit (`waves/SIMD = min(16, floor(2048/VGPR))` =
16 for 30 and 50 VGPR), so the 256-thread CTA geometry — not registers — bounds residency. vs
B1's master objects (partial 31/45, finalize 41/66): the partial is unchanged in spirit (30/48, the
`exact/target_support` arguments folded into spare SGPRs); the finalize carries the exact walk
(32-wide q lookup loop, matched normalization, extra mode arguments) and grows 41→50 VGPR / 66→71
SGPR, still 0 spills. LDS is unchanged (partial 1,344 B top-20 staging; finalize 1,592 B
cand/prob/merge). Launch geometry is unchanged: 2 launches, `(tiles, cols)` and `(1, cols)`.

## 7. Risks

* **Exactness**: proven distributionally; probabilities use `__expf`/fp32 exactly like the plain
  sampler (same support set). The only remaining difference from the plain path's emitted token is
  the inverse-CDF accumulation (`acc += p_j` over pre-divided probabilities vs `acc += p_j/sum` per
  element in `sample_kernel`), a <= a few ulp effect; the distributional test bounds it. Greedy is
  bit-identical by shared code.
* **RNG**: the exact path deliberately reuses `kSamplePurposeDecode` for the accept and bonus draws
  at a token's position — the same uniform the plain sampler would use there. Accept and correction
  are different purposes, so they are independent; positions are distinct across columns. Because
  the retained-support probabilities are bit-identical to `sample_kernel`'s and `spec_pick_bonus`
  uses the same CDF comparison, a fully-accepted bonus token is bit-identical to a plain T=1 draw at
  that position (test [7]). Switching from speculative to plain decode mid-stream therefore keeps
  the plain positions' stream stable.
* **Fallback**: env unset or `options.sampled = 0` is the legacy verifier; greedy is never routed
  through the sampled branch. `target_support` out of `[1,20]` throws on the exact path.
* **Performance**: the exact mode adds one runtime branch in the sampled scan (cap/penalty choice)
  and the 32-wide q lookup only on thread 0 of the finalize CTA. No extra launches, no extra
  workspace, no extra global traffic beyond reading up to 32 q entries per column. A measured
  regression is not expected, but nothing is claimed until the orchestrator can run the GPU gate.
* **Integration**: the live engine still never keeps drafts at temp>0 (no host plumbing in this
  branch); this branch only makes the kernel contract ready. Enabling it before a selector that
  emits up to 32 candidates would be a no-op at best.

## 8. Build / commit

```
powershell -NoProfile -ExecutionPolicy Bypass -File C:\Users\brawl\llm\inkling\tools\swarm_build.ps1 -Worktree w4-spec-a -Jobs 5 -TimeoutMin 90
```

Commit on `w4/spec-a` only; no merge, no GPU run, no service touch.
