// Model head kernels for the GGUF Qwen4 build: embedding gather, FP32-logit argmax, exact
// top-20 sampling, speculative verification/acceptance, the MTP round transition, and the
// lm_head projection.
//
// Logits are FP32 [T][kVocab] (row stride 248320). Only vocabulary ids in [0, token_domain)
// participate. T (the number of logit columns) is at most 16. All launchers are HIP-graph
// capturable: per-step values are read from device memory, and nothing allocates or synchronizes.
#pragma once

#include "core/model_dims.h"
#include "kernels/linear/linear.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwr::kernels {

// ---------------------------------------------------------------- embedding

// X[t][s][d] = float(table[tokens[t]][d]) for the 4 residual streams; emb[t][d] = the same row
// as BF16 when emb is non-null. `table` is row-major [vocab][dims] in `type` (IQ4_NL here:
// 18 B per 32 values, 1152 B per 2048-dim row) and may be a host-mapped pointer.
void embed_gather(const void* table, GgmlType type, std::int32_t dims, const std::int32_t* tokens,
                  std::int32_t T, float* X, Bf16* emb, hipStream_t stream);

// ---------------------------------------------------------------- argmax

// out[t] = min argmax_{v < token_domain} logits[t][v] (ties go to the lower id).
void argmax(const float* logits, std::int32_t T, std::int32_t token_domain, std::int32_t* out,
            hipStream_t stream);

// ---------------------------------------------------------------- sampling

// Counter-based RNG subkey. Distinct purposes keep draws at the same position separate.
enum SamplePurpose : std::int32_t {
    kSamplePurposePrefill               = 0,
    kSamplePurposeDecode                = 1,
    kSamplePurposeSpeculativeAccept     = 2,
    kSamplePurposeSpeculativeCorrection = 3,
    kSamplePurposeSpeculativeBonus      = 4,
    kSamplePurposeDraft                 = 5,
};

// Device-resident sampling parameters.
struct SamplingConfig {
    float temperature          = 0.0f;  // <= 0 => greedy argmax
    std::int32_t top_k         = 20;    // contract [1,20]; <=0 or >=20 keeps 20 candidates
    float top_p                = 1.0f;  // >= 1 => disabled
    float min_p                = 0.0f;  // <= 0 => disabled
    float presence_penalty     = 0.0f;
    float frequency_penalty    = 0.0f;
    unsigned long long seed    = 0;
    std::int32_t* token_counts = nullptr;
};

// Workspace for sample() over at most `max_columns` (<= 16) columns.
[[nodiscard]] std::size_t sampling_workspace_bytes(std::int32_t token_domain,
                                                   std::int32_t max_columns);

// One token per logit column t < T, all columns sharing `config`.
void sample(const float* logits, std::int32_t T, std::int32_t token_domain,
            const SamplingConfig* config, const std::int32_t* positions, std::int32_t purpose,
            std::int32_t* out, void* workspace, std::size_t workspace_bytes, hipStream_t stream);

// The truncated distribution a draft token was drawn from (ids, descending probability), and the
// maximum proposal support the verifier consumes. 20 was the old value; a caller may now retain up
// to 32 candidates from its selector (the caller owns proposal expansion). The list must be
// normalized over n entries and every proposed token must appear with probs[i] > 0.
inline constexpr std::int32_t kDraftSupport = 32;
struct alignas(16) DraftDistribution {
    std::int32_t n                 = 0;
    std::int32_t ids[kDraftSupport] = {};
    float probs[kDraftSupport]      = {};
};

// Exact sampled verification (temperature > 0). The target support is the semantic top-20 the plain
// T=1 sampler (step_kernels.cu sample_kernel) always ranks, independent of the requested top_k.
// `target_support` may only lower that width; a wider target would no longer be the marginal the
// deployed sampler emits. Proposal width is kDraftSupport (32).
inline constexpr std::int32_t kSpecTargetSupport = 20;

struct SpeculativeSamplingOptions {
    // 1 = matched exact sampled verifier (target support and RNG keys match the plain sampler);
    // 0 = legacy behaviour. A null options pointer falls back to QWR_SPEC_SAMPLED=1.
    std::int32_t sampled        = 1;
    std::int32_t target_support = kSpecTargetSupport;  // [1, kSpecTargetSupport]
};

// Plain-sampler RNG, byte-identical to step_kernels.cu's `uniform01(seed, pos, purpose)`:
// splitmix64(seed ^ (uint32(position) << 32) ^ uint32(purpose)), 24 bits mantissa-free [0,1).
// The exact verifier keys every draw this way, so (seed, position, kSamplePurposeDecode) is exactly
// the uniform the plain T=1 path uses for the token at that position.
#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#    define QWR_SPEC_HD __host__ __device__ inline
#else
#    define QWR_SPEC_HD inline
#endif

QWR_SPEC_HD unsigned long long spec_stream_key(unsigned long long seed, std::int32_t position,
                                               std::int32_t purpose) {
    return seed ^ (static_cast<unsigned long long>(static_cast<std::uint32_t>(position)) << 32) ^
           static_cast<unsigned long long>(static_cast<std::uint32_t>(purpose));
}

QWR_SPEC_HD unsigned long long spec_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

QWR_SPEC_HD float spec_uniform(unsigned long long seed, std::int32_t position,
                               std::int32_t purpose) {
    const unsigned long long v = spec_splitmix64(spec_stream_key(seed, position, purpose));
    return static_cast<float>((v >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

#undef QWR_SPEC_HD

void sample_drafts(const float* logits, std::int32_t rows, std::int32_t token_domain,
                   std::int32_t row_stride, const std::int32_t* id_map,
                   const SamplingConfig* config, const std::int32_t* positions,
                   std::int32_t position_offset, const std::uint32_t* draw,
                   const std::int32_t* overlay, std::int32_t overlay_len, std::int32_t* out,
                   DraftDistribution* dist, void* workspace, std::size_t workspace_bytes,
                   hipStream_t stream);

void increment_token_counts(const std::int32_t* token_ids, std::int32_t count,
                            std::int32_t* token_counts, hipStream_t stream);

// ---------------------------------------------------------------- speculative round

void speculative_prepare_verify_inputs(const std::int32_t* anchor, const std::int32_t* drafts,
                                       const std::int32_t* base_position,
                                       const std::int32_t* current_extent, std::int32_t k,
                                       std::int32_t* verify_ids, std::int32_t* positions,
                                       hipStream_t stream);

[[nodiscard]] std::size_t speculative_accept_workspace_bytes(std::int32_t token_domain,
                                                             std::int32_t max_drafts);

void speculative_accept(const std::int32_t* target_tokens, const float* logits,
                        const std::int32_t* drafts, const std::int32_t* current_extent,
                        std::int32_t k, std::int32_t token_domain, const SamplingConfig* config,
                        std::int32_t* length, std::int32_t* anchor,
                        std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                        std::int32_t* accepted, void* workspace, std::size_t workspace_bytes,
                        hipStream_t stream, const DraftDistribution* draft_dist = nullptr,
                        const std::int32_t* draft_kind = nullptr,
                        const SpeculativeSamplingOptions* options = nullptr);

void mtp_prepare_next_round(const std::int32_t* verify_ids, std::int32_t k,
                            const std::int32_t* next_anchor, const std::int32_t* accepted,
                            const std::int32_t* updated_frontier,
                            const std::int32_t* remaining_budget,
                            const std::int32_t* licensed_count, std::int32_t max_context,
                            std::int32_t* alignment_ids, std::int32_t* next_extent,
                            std::int32_t* ar_positions, std::int32_t* ar_valid,
                            hipStream_t stream);

// ---------------------------------------------------------------- lm_head

// logits[t][v] = hidden[t] . output.weight[v]  (Q5_K / Q4_K / Q8_0). StoreF32 epilogue, so the
// T >= 9 path writes the WMMA accumulator tile straight into `logits` and needs no workspace.
void lm_head(const Bf16* hidden, std::int32_t tokens, const QWeight& output_weight,
             float* logits, void* workspace, std::size_t workspace_bytes, hipStream_t stream);

}  // namespace qwr::kernels
