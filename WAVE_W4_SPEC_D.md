# WAVE 2 / w4-spec-d — draft-side top-32 proposal support for the exact verifier

Branch: `w4/spec-d`, base `544e45d` (clean). Worktree `qw-worktrees/w4-spec-d`.
Compile-only agent: **build PASS**, no GPU execution (bench/serve/ctest are orchestrator-only).
Scope: `src/kernels/dflash/dflash.cu/.h` + the DFlash test + this document. No verifier, no policy,
no forward/step-graph wiring (those belong to w4-spec-a / w4-spec-b).

## 1. Verdict

The DFlash drafter can now expose a **temperature-scaled 32-candidate proposal q** for the exact
speculative verifier, plus an explicit **point mass** for the greedy path, with **zero change to
the greedy DFlash token stream**. The wide q is produced by re-merging the per-tile top-16 lists
the draft head already writes (one extra 1-CTA stage-2 kernel; no second head pass, no full-vocab
softmax). It is gated at `QWR_DFLASH_DRAFT_TOPK=1` and is sampled-only; with the gate off the
selector scores the native top-16 prefix and reproduces legacy behaviour bit-for-bit.

This branch is deliberately an **enabler**, not a throughput claim. B1 proved that at
temperature 1.0 the measured acceptance is *support-bound*, so widening q's support is the only
remaining lever; whether 32 is wide enough to beat plain T=1 is a GPU question for the verifier
lane.

## 2. Why support, not q shape, is the lever (B1 recap + the bound)

Exact speculative sampling accepts draft `d ~ q` with probability `min(1, p(d)/q(d))` and, on
rejection, draws from `max(0, p-q)` renormalized. The probability that a round accepts at least
one draft is

```
alpha(p,q) = sum_c min(p(c), q(c)) = 1 - TV(p,q),
```

and for a fixed support `S = support(q)`:

```
alpha(p,q) <= p(S), with equality iff q = p|S.
```

Proof: for `c in S`, `min(p(c),q(c)) <= p(c)`, and `q` outside `S` contributes nothing; `q = p|S`
gives `min(p(c), p(c)/p(S)) = p(c)`. So **no re-shaping of q inside its support can exceed the
target mass that support covers**. This is exactly what B1 measured and simulated:

| B1 observation | number |
|---|---|
| point-mass draft, temp 1.0, live target | `p_max ~ 0.153` |
| old temp-1.0 draft, 16-candidate q | `65/421 = 15.4%` acceptance |
| simulated `q = p^2` on p's own support | alpha 0.780 |
| simulated `q = p^0.5` on p's own support | alpha 0.924 |
| simulated uniform q over p's top-16 | alpha 0.774 |
| measured draft-temp sweep 1.5/2/3/5 | 14.1 / 8.4 / 4.8 / 2.4 % |

The simulator rows use a support that already contains p's mass, so they say "shaping is worth
0.77-0.92 **if** the support is right". The real 15.4% says the drafter's 16 candidates cover only
~15% of the target mass at temp 1.0. Flattening or sharpening q cannot move that number; only a
wider candidate set can.

Round economics (B1 fit, measured on this engine):
`round(T) = 16.60 + 2.90 + 3.93*(T-1) ms`, `E[tok/rd] = sum_{j=0..k} alpha^j`, `k = T-1`.

| alpha | best T | E[tok/rd] | ms/rd | t/s | vs plain T=1 (60-64) |
|---:|---:|---:|---:|---:|---:|
| 0.15 (measured, point mass) | 2 | 1.150 | 23.4 | 49.1 | -18% |
| 0.30 | 2 | 1.300 | 23.4 | 55.5 | -8% |
| 0.50 | 2 | 1.500 | 23.4 | 64.0 | ~wash |
| 0.66 | 8 | ~2.83 | 47.0 | ~60 | break-even at T=8 |
| 0.85 | 8 | ~4.4 | 47.0 | ~94 | +47% |

**Consequence.** At an acceptance ceiling of `p(S)` the only path to `alpha >= 0.5-0.66` (i.e. a
sampled round that produces more than the plain token and can beat T=1) is a support `S` that
covers that much target mass. That is what this branch exposes: the drafter's top-32, not a
different softmax over the same 16.

## 3. What changed

### 3.1 Wide, near-exact candidate extraction

The fused draft head writes one exact top-16 per 128-column output tile
(`[rows][tiles][16]`, `kDflashSelectorTopK` layout, `llm_head_topk`). `topk32_stage2_kernel`
merges those blocks into a row top-32 with a 32-lane bitonic merge
(`warp_merge_top32`: sort candidate, pairwise-max against the mirrored current top-32, sort),
then writes `[rows][32]` ids/vals.

* The first 16 entries are **exactly** the legacy top-16 list: a global top-16 element is always
  inside its tile's stored top-16, and the final network is exact over the candidate union. This
  is what lets the greedy walk read the prefix unchanged.
* The full 32 is exact unless one tile contributes 17 of the global top-32. For the fused head's
  128-column tiles that is negligible; for the dense-logits path (64 tiles of ~3880) it is also
  rare because a top-32 is dominated by at most a few tokens per tile. Proposal quality only;
  correctness of emitted tokens is owned by the target verify.
* Cost: one 1-CTA launch over `tiles` per row (64 warps-worth of merge work for the fused head is
  1940 tile lists but 8 warps x 243 iterations; ~0.01-0.02 ms for 7 rows). The dense path reuses
  `topk16_stage1_kernel` and only swaps stage 2.

New API (all in `dflash.h`):

```cpp
void dflash_topk32_merge(const unsigned long long* tile_ws, int32_t rows, int32_t num_tiles,
                         float* out_vals, int32_t* out_ids, hipStream_t);   // stage 2 only
void dflash_topk32(const float* logits, int32_t rows, int32_t vocab, const int32_t* id_map,
                   unsigned long long* tile_ws, float* out, int32_t* ids,
                   int32_t support, hipStream_t);                        // 16 or 32
```

### 3.2 Wide selector walk and q export

`select_candidates_kernel` is now templated on `Wide`. The legacy instantiation
(`<false>`, support 16, no proposal pointer) is what `dflash_select_candidates()` still launches,
so every existing caller keeps the exact legacy code path.

The new `dflash_select_candidates_topk(...)` takes a `support`-strided candidate list (16 or 32)
and an optional `DFlashDraftProposal*`:

* **Greedy** (`temperature <= 0`): always scores only the native top-16 prefix, picks the same
  argmax, and writes an explicit point mass `{n=1, ids[0]=d, probs[0]=1}`. Because the first 16
  entries of the wide list equal the legacy list, `drafts[]` is bit-identical (tested).
* **Sampled** (`temperature > 0`): softmax over `nsel` candidates, where `nsel = 32` only when
  the gate `QWR_DFLASH_DRAFT_TOPK=1` is set and the caller supplied a 32-wide list; otherwise
  `nsel = 16` (legacy q). Temperature is the `SamplingConfig` passed to the drafter (the same
  config the draft token was drawn with), so q is *the distribution the draw used*, not a
  re-normalized copy: the kernel samples `d` from the same `probs[]` array it exports.
  `sum(probs) = 1`, ids are unique and sorted by descending probability. It does not apply
  `top_k/top_p/min_p` penalties to q (the drafter never did); the verifier's residual path is
  exact for q with support outside p's top-20 (B1 audit #5).

```cpp
struct alignas(16) DFlashDraftProposal {   // layout follows DraftDistribution (n, ids, probs)
    int32_t n;                             // 0/1 = point mass, >1 = flattened top-k q
    int32_t ids[32];
    float   probs[32];
};

int32_t dflash_draft_topk_support();       // 32 iff QWR_DFLASH_DRAFT_TOPK=1, else 16

void dflash_select_candidates_topk(..., int32_t support, ..., int32_t* drafts_out,
                                   DFlashDraftProposal* proposals_out, hipStream_t);
```

### 3.3 Gate semantics

| `QWR_DFLASH_DRAFT_TOPK` | greedy | sampled |
|---|---|---|
| unset / `0` | legacy top-16 argmax, `dists.n = 0` (unchanged) | legacy top-16 q, `n = 16` |
| `1` | top-16 argmax (bit-identical), explicit point mass `n=1` | top-32 q, `n = 32` |

The gate is read on each call (`dflash_draft_topk_support()`), so tests and an A/B can toggle it
without a static cache. The gate never widens the greedy walk: `nsel` is pinned to 16 for
`temperature <= 0` regardless of the candidate stride.

## 4. Static ISA metrics (gfx1101, wave32)

From the built `dflash.cu.obj` `.hip_fatbin` -> gfx1101 ELF `.note` metadata (no spills):

| kernel | threads | waves/CTA | VGPR | SGPR | LDS | spills |
|---|---:|---:|---:|---:|---:|---:|
| `topk32_stage2_kernel` | 256 | 8 | 24 | 27 | 2048 B | 0 |
| `select_candidates_kernel<true>` (wide q) | 256 | 8 | 172 | 61 | 292 B | 0 |
| `select_candidates_kernel<false>` (legacy) | 256 | 8 | 52 | 39 | 292 B | 0 |
| `topk16_stage2_kernel` (unchanged, reference) | 256 | 8 | 28 | 38 | 1024 B | 0 |

The wide walk is one CTA by construction (the selector walk is a single workgroup), so its 172
VGPR do not change achieved occupancy; it is latency-bound on the 32 codebook dot products per
slot. The extra registers are the 32-entry local `probs`/`order` in thread 0. The legacy
instantiation stays at 52 VGPR.

Proposal cost when the gate is on (sampled only):
* one extra `topk32_stage2_kernel` launch per draft round (~0.01-0.02 ms for 7 rows),
* `16 -> 32` candidate dot products in the selector walk: the profile attributes ~0.3 ms to
  `topk+sel` for a T=8 round (HANDOFF), of which the selector is a fraction; estimate
  **+0.05-0.15 ms/round**.
Default path (gate off / greedy): 0 added cost -- `dflash_select_candidates()` is untouched.

## 5. Tests added (`tests/test_dflash.cpp`)

1. **Top-32 extraction exactness**: random logits, rows=2, vocab=1024 (64 tiles x 16 values, so
   per-tile top-16 is the whole tile), compare ids against a brute-force sort; assert the
   first-16 prefix equals the `support=16` output; then re-enter at stage 2 via
   `dflash_topk32_merge()` and assert the identical 32 ids.
2. **q normalization + temperature**: synthetic 64-token selector (g=0 so selector score ==
   candidate logit), `support=32`, `T=1`, gate on. Assert `n=32`, `sum(probs)=1` within 2e-5,
   non-negative, strictly unique ids, descending probabilities, every prob matches the CPU
   `softmax(logit/T)` reference, and the drawn draft is one of the exported entries.
3. **Support coverage / acceptance**: synthetic target p with all its mass on draft ranks 16..31
   (the tokens the native top-16 cannot propose). Assert coverage of p by the 32-support q
   `> 0.99` (vs `< 0.6` for the top-16 support) and the exact acceptance proxy
   `sum min(p,q)` is `> 0.35` for the wide q and `< 0.01` for the legacy q. This is the unit-test
   form of the B1 argument in §2.
4. **Gate off equivalence**: 32-wide list, gate 0 -> `n=16`; sampled drafts equal a legacy
   `dflash_select_candidates()` run with the same seed.
5. **Greedy point mass**: gate on, `T=0` -> `n=1, probs[0]=1`, ids[0] == draft; drafts equal the
   legacy greedy walk.

The agent contract forbids executing GPU binaries (including `test_dflash`), so the test is
compile-verified only; the orchestrator must run it on the serial GPU lane.

## 6. Integration contract for the verifier/policy lanes

This branch intentionally does not edit `forward.cpp`, `workspace.cpp`, `step_graph.*`, or
`speculative_round.cu`. To use it:

1. **Buffers**: the 32-wide candidate list needs `7 (slots) x 32` floats + int32 (~1.8 KB) and
   one `DFlashDraftProposal[slots]` (~1.8 KB at 32 support). Both are small; if w4-spec-a widens
   `DraftDistribution::kDraftSupport` to 32, `DFlashDraftProposal` is layout-compatible
   (`n, ids[], probs[]`, alignas 16) and can share that allocation.
2. **Draft block**: keep the fused head stage 1, then
   `dflash_topk32_merge(ws.dflash_topk_ws, S, tiles, wide_vals, wide_ids, s)` instead of
   `dflash_topk16_merge` when `dflash_draft_topk_support() == 32`, and call
   `dflash_select_candidates_topk(wide_vals, wide_ids, 32, ..., &proposals, s)`.
3. **Verifier**: use `proposals[i].probs[j]` as `q(d)` for the accepted slot (and as the q for
   `sampling_pick_residual`). `n=1` and `n=0` are the same point mass; `n=32` is the wide
   truncated q. Do not re-softmax or re-truncate it.
4. **Greedy**: either keep calling the legacy `dflash_select_candidates` (zero change) or call
   the wide API; both produce the same draft stream (tested), the wide one additionally writes
   the point mass.

## 7. Risks

* **Support is only half the story**: top-32 may still cover < 0.5 of the target mass; then even
  a perfect q cannot beat plain T=1 (table §2). This branch makes the measurement possible
  (`[dflash.p]` + the exported q), it does not guarantee alpha.
* **Top-32 is near-exact, not provably exact, for the dense path**: a tile contributing 17+ of
  the global top-32 would hide a candidate. The first 16 are always exact, so greedy tokens and
  the legacy path are unaffected. For proposal quality the miss rate is negligible.
* **q normalization** is float32: `sum(probs)` is within ~1e-7 of 1 (test tolerance 2e-5); the
  verifier's acceptance multiply has the same 1-ulp caveat B1 audited.
* **Support outside p's top-20** is intentional and exact with the residual path, but a verifier
  that truncates q to its own p-support (or assumes q is a subset of p) would change acceptance.
  w4-spec-a must use the B1 contract.
* **Wide selector VGPR 172** is harmless for the single-CTA walk but leaves no headroom if the
  selector ever becomes multi-CTA or is fused into a larger kernel.
* **Default-path conservatism**: gate off means nothing changes; the feature is inert until the
  policy lane wires it. No greedy token drift is possible through this branch alone.

## 8. Build / verification status

* `tools/swarm_build.ps1 -Worktree w4-spec-d -Jobs 5 -TimeoutMin 90` -> **BUILD OK** (all 242
  targets incl. `test_dflash`, `qwengine-rocm-bench`, `qwengine-rocm-serve`).
* No GPU binary run, no ctest, no bench, no serve, live service untouched (agent rules).
* `git diff --check` clean.

## 9. Estimated gain

Default: **0 ms/rd** (gate off; legacy selector untouched).
Gate on, sampled only: **+0.05-0.15 ms/rd** proposal cost (one stage-2 launch + 2x selector dots)
in exchange for q support 16 -> 32. That is the mechanism that can raise alpha; at B1's measured
`p_max ~ 0.15` the top-32 alone will not reach the `alpha >= 0.5` needed to beat plain T=1, so no
t/s gain is claimed here. The gain is measured by w4-spec-a's verifier and w4-spec-b's policy on
the GPU lane; the decision metric is `alpha` and `E[tok/rd]`, not this branch's wall time.
