# WAVE W5 / SPEC-POLICY — confidence/entropy-adaptive draft length (host side)

Branch `w5/spec-policy`, base master `d719342`. Compile-only: no GPU run, no CTest, no live
service. Device code, `engine.cpp`, `step_graph.cpp` and all kernels are untouched.

## Result

A new pure-host policy module, `src/engine/draft_policy.{h,cpp}`, decides how many freshly
sampled DFlash drafts are worth verifying. It walks the proposed chain in draft order and keeps
the longest prefix whose cumulative `q(top1)` is at least `QWR_DRAFT_MIN_PROB` (default 0.35),
clamped by the verifier width (`T-1`), the KV/context budget and `QWR_SPEC_MAX_DRAFTS`. Each
position's normalized entropy discounts the expected-acceptance estimate, and the optional rate
gate can shrink the chain further when extra verify rows do not beat plain decode.

`SpeculationController::decide_sampled(...)` is the engine-facing seam. With
`QWR_SPEC_SAMPLED` off or `QWR_DRAFT_MIN_PROB` unset it returns the ordinary `decide()`
proposal unchanged, so `engine.cpp` can call it unconditionally once the sampled verify path
lands. Telemetry records drafted/plain rounds, proposed/offered/accepted drafts, per-position
acceptance and every abort reason.

This branch does not merge `w4/spec-b`: that history has no merge base with this master and its
engine-side wiring edits `engine.cpp`, which this workstream must not touch. The two host
contracts compose: feed the sampled capability's `max_verify_width`/`max_draft_width` and
`QWR_SPEC_MAX_DRAFTS` into `DraftPolicyConfig`, and pass the per-position `q` statistics that
`w4/spec-b`/`w4-spec-c` already need for exact verification.

## Files

- `src/engine/draft_policy.h` / `draft_policy.cpp` — new pure policy (no I/O, no device, no
  clock, no RNG).
- `src/engine/speculation.h` / `speculation.cpp` — include the policy, add
  `decide_sampled`, `DraftPolicyStats`, `record_sampled_outcome`, `set_draft_policy`, and
  factor `decide()` into a stats-recording wrapper (`decide_impl`) so the new path does not
  double-count decisions.
- `src/engine/CMakeLists.txt` — one line: add `draft_policy.cpp` to `qwr_engine`.
- `tests/test_draft_policy.cpp` — host-only tests, picked up by the existing test glob.
- `WAVE_W5_SPEC_POLICY.md` — this file.

`engine.cpp`, `step_graph.cpp`, `src/kernels/**` and `src/model/**` are unchanged.

## Mechanism

For each draft position `i` the engine already has a truncated `q_i` (20 candidates, descending
probability). Copy three host-side numbers per position — `top1`, normalized entropy
`H(q_i)/ln(support)`, and optionally an observed accept rate — into `DraftPositionStats`:

```cpp
float probs[20] = {...};                       // host copy of the draft q
auto stats = engine::DraftPositionStats::from_probs(probs, 20);
```

Policy walk:

1. `prefix *= q_i(top1)`; the first position where `prefix < QWR_DRAFT_MIN_PROB` aborts the
   chain. Equality is kept; a 1e-9 epsilon only absorbs float→double boundary rounding.
2. A hard cap is `min(proposals, verify_width - 1, context_drafts, 14)` and, when non-zero,
   `QWR_SPEC_MAX_DRAFTS`.
3. Expected accepted drafts use `a_i = accept_i * (1 - entropy_weight * H_norm_i)`, so a
   confident but flat-tail distribution is not credited like a one-hot one.
4. Expected tok/rd is `(1 + Σ prefix a_i) / step_latency(1+k)` using the controller's learned
   base/token share (and CPU terms), directly comparable with `expected_value()`.
5. With `rate_gate` on (default), the policy keeps the prefix length with the best expected
   tok/rd above plain × `(1 + rate_margin)`; this is where entropy can shorten a chain that
   still passes the hard threshold. `QWR_DRAFT_RATE_GATE=0` restores pure threshold behaviour.

`SpeculationController::decide_sampled(mtp_available, positions, count, max_verify_width,
context_drafts)`:

- policy inactive → returns `decide()`'s `SpecDecision` untouched (same source, `k`, `value`);
- active but no model proposal / no q stats → plain (`SpecSource::None`, `k=0`) and counts the
  abort reason;
- active with q → `k` from the policy, `value` from the policy's expected tok/rd;
- fills missing per-position `acceptance` from accumulated `record_sampled_outcome` telemetry,
  so observed acceptance refines future rate estimates without changing the hard threshold.

The engine owner only needs to:

```cpp
auto config = engine::DraftPolicyConfig::from_env();      // once at startup
controller.set_draft_policy(config);                      // or pass as 4th ctor arg
// per sampled round, after copying q stats:
auto d = controller.decide_sampled(available, stats, n, verify_width, context_budget);
// execute d.spec; afterwards:
controller.record_sampled_outcome(d.spec.k, accepted_drafts);
```

Lookup proposals carry no `q` and stay on `decide()`.

## Env contract

| env | default | meaning |
|---|---|---|
| `QWR_SPEC_SAMPLED` | off | opt into sampled drafting; without it the policy is inert |
| `QWR_DRAFT_MIN_PROB` | unset | minimum cumulative `q(top1)`; unset keeps master behaviour; valid `(0,1]` |
| `QWR_SPEC_MAX_DRAFTS` | 0 | extra draft cap; 0 uses the verifier/context width; clamped to 14 |
| `QWR_DRAFT_ENTROPY_WEIGHT` | 0.5 | acceptance discount from normalized entropy, `[0,1]` |
| `QWR_DRAFT_RATE_GATE` | on | set `0`/`off` to keep the pure threshold prefix |

`QWR_SPEC_SAMPLED=1` alone does nothing; `QWR_DRAFT_MIN_PROB` alone does nothing. Both are
required before any width can change.

## Telemetry

`DraftPolicyStats` exposes:

- `decisions`, `drafted_rounds`, `plain_rounds`, `proposed_drafts`;
- `aborted(DraftAbortReason)` for `unset`, `no_proposal`, `missing_stats`, `width_limited`,
  `prefix_below_threshold`, `rate_limited`;
- outcome counters `rounds`, `drafts_offered`, `drafts_accepted`, `acceptance()`,
  `acceptance(position)`, `tokens_per_round()`.

`record_sampled_outcome(offered, accepted)` updates only outcome counters; decisions and
proposed widths are recorded by `decide_sampled` itself. Nothing is printed; the engine owner can
gate logging on `QWR_SPEC_STATS` when it wires the call site.

## Fallbacks / default-path protection

| condition | behaviour |
|---|---|
| `QWR_SPEC_SAMPLED` off | `decide_sampled` == `decide`; policy stats stay empty |
| `QWR_DRAFT_MIN_PROB` unset or invalid | same passthrough, reason `unset` |
| no model proposal (MTP width 0, lookup mode) | plain, `no_proposal` |
| proposals exist but no q stats | plain, `missing_stats` |
| verifier width `T=1` or context budget 0 | plain, `width_limited` |
| first `q(top1)` below threshold | plain, `prefix_below_threshold` |
| threshold passes but rate gate wins | shorter chain, `rate_limited` |
| threshold and caps pass | `k` drafts, expected tok/rd reported |

No fallback mutates sampler state or emits tokens; the verifier still licenses every token.

## Tests / build

`tests/test_draft_policy.cpp` is host-only (no HIP launch, no model assets) and covers:

- `from_probs`: one-hot, uniform, single support, empty/zero support, unnormalized input;
- env parsing and the both-flags-required contract;
- threshold edges (strictly-below abort, equality kept, threshold 1.0, first-position abort);
- max width `T-1`, context, available and `QWR_SPEC_MAX_DRAFTS` clamps, `T=1`;
- zero/one support, null q statistics, monotonic top1 confidence, entropy monotonicity;
- 64-iteration determinism of the pure policy and of `decide_sampled`;
- controller integration: drafted/plain telemetry, abort reasons, outcome/accepted telemetry,
  observed acceptance feeding the rate estimate, and byte-path passthrough when the policy is
  off or the threshold is unset.

Build: `swarm_build.ps1 -Worktree w5-spec-policy -Jobs 5 -TimeoutMin 90` — see final status
below. No CTest, GPU binary, benchmark, serve or live-service action was run.

## ISA metrics

N/A — host-only. No `.cu`/HIP source changed, so all device objects are identical to base
`d719342`. Static ISA inspection would only re-measure existing kernels.

## Expected gain / risks

Standalone gain is **0**: the flag is inert until the sampled verify/draft path from
`w4/spec-a..d` is wired into `engine.cpp`. With that path active, the policy attacks the stated
waste: at temperature 1.0 a flat `q` rejects immediately, so drafting a fixed `T=8` pays eight
verify rows for a chain that dies at the first draft. Replacing `T=8` with `T=1..3` on those
turns removes most of their verify work; confident turns (`top1 > 0.75`) keep long chains. On a
mixed temp-1.0 workload where roughly half the turns are high-entropy this is expected to recover
a few percent tok/s versus fixed-width sampled drafting, not versus plain decode. No GPU number
is claimed here.

Risks:

- **Calibration**: `q(top1)` is a proxy for exact accept probability; the threshold is a
  workload knob, not a correctness condition. `QWR_DRAFT_MIN_PROB` and `QWR_SPEC_MAX_DRAFTS=1`
  are the conservative overrides.
- **Entropy estimate**: `from_probs` trusts a normalized host copy of q. If the drafter's support
  is truncated differently from the target sampler, top1/entropy are still safe guards but the
  rate estimate is optimistic.
- **Rate gate**: it depends on the controller's learned latency model; a noisy `record_step`
  window can briefly pick a shorter/longer width. Disable with `QWR_DRAFT_RATE_GATE=0` for pure
  threshold behaviour.
- **Integration**: the branch adds a public host API and stats fields; `engine.cpp` still needs
  the call-site and q copy from the sampled-verify owner. MTP's current point-mass `q` must not
  be fed as a real distribution.
