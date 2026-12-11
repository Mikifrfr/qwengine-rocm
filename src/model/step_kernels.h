#pragma once

// Device-side glue for decode/verify steps. All fused kernels are single-workgroup (grid = 1):
// gfx1101 does not guarantee cross-CTA co-residency once grid > CUs x waves, so the CUDA port's
// spin barriers are replaced by one 1024-thread workgroup (Q4 blueprint §3.5.11).
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "core/model_dims.h"
#include "kernels/exl3/exl3.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "qwr/types.h"

#include <cstddef>
#include <cstdint>

namespace qwr::model {

inline constexpr int32_t kStepMaxTokens = dims::kMaxStepTokens;
inline constexpr int32_t kMtpDrafts     = 3;

struct alignas(16) StepInDev {
    std::int32_t tokens[kStepMaxTokens];
    std::int32_t positions[kStepMaxTokens];
    std::int32_t drafts[kStepMaxTokens];
    std::int32_t k;
    std::int32_t length;
    std::uint32_t seq;
    std::int32_t draft_kind;
    std::int32_t ple_history[2];
    std::int32_t pad[2];
};

struct alignas(16) StepOutDev {
    std::int32_t licensed[kStepMaxTokens];
    std::int32_t licensed_count;
    std::int32_t accepted;
    std::int32_t anchor;
    std::int32_t length;
    std::int32_t mtp_drafts[kStepMaxTokens];
    std::int32_t target[kStepMaxTokens];
    float target_gap[kStepMaxTokens];
};

struct alignas(16) StepScratch {
    std::int32_t alignment_ids[kStepMaxTokens];
    std::int32_t mtp_token[kStepMaxTokens];
    std::int32_t ar_positions[4];
    std::int32_t ar_token[4];
    std::int32_t bridge_pos;
    std::int32_t accept_done;
    std::int32_t argmax_done[kStepMaxTokens];
    unsigned long long argmax_key[kStepMaxTokens];
};

struct alignas(16) StepDraftDists {
    kernels::DraftDistribution bridge[kStepMaxTokens];
    kernels::DraftDistribution next[kStepMaxTokens];
};

// The public ABI header (include/qwr/types.h) duplicates the step-width constants and the
// StepIn/StepOut layout; nothing else ties the two definitions together. A mismatch corrupts the
// mapped step I/O silently, so pin both the width and every array offset here.
static_assert(dims::kMaxStepTokens == qwr::kMaxStepTokens, "step I/O width mismatch");
static_assert(dims::kMaxGraphWidth == qwr::kMaxGraphWidth, "graph width mismatch");
static_assert(sizeof(StepInDev) == sizeof(qwr::StepIn), "StepIn ABI size mismatch");
static_assert(sizeof(StepOutDev) == sizeof(qwr::StepOut), "StepOut ABI size mismatch");
static_assert(alignof(StepInDev) == alignof(qwr::StepIn), "StepIn ABI alignment mismatch");
static_assert(alignof(StepOutDev) == alignof(qwr::StepOut), "StepOut ABI alignment mismatch");
static_assert(offsetof(StepInDev, tokens) == offsetof(qwr::StepIn, tokens), "StepIn.tokens");
static_assert(offsetof(StepInDev, drafts) == offsetof(qwr::StepIn, drafts), "StepIn.drafts");
static_assert(offsetof(StepOutDev, licensed) == offsetof(qwr::StepOut, licensed),
              "StepOut.licensed");
static_assert(offsetof(StepOutDev, mtp_drafts) == offsetof(qwr::StepOut, mtp_drafts),
              "StepOut.mtp_drafts");
static_assert(offsetof(StepOutDev, target_gap) == offsetof(qwr::StepOut, target_gap),
              "StepOut.target_gap");

void step_copy(void* dst, const void* src, std::size_t bytes, hipStream_t s);
void step_finish_single(const StepInDev* in, StepOutDev* out, hipStream_t s);
void step_logit_gaps(const float* logits, std::int32_t rows, StepOutDev* out, hipStream_t s);
void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, hipStream_t s);
void step_mtp_transition(const StepInDev* in, const StepOutDev* out, std::int32_t T,
                         StepScratch* scratch, hipStream_t s);
void step_select_hidden(const float* src, const StepOutDev* out, float* dst, hipStream_t s);
void step_select_mtp_qsa(hip_bfloat16* q, hip_bfloat16* qkv, hip_bfloat16* q_idx, float* inj,
                         const float* x_mtp, const StepOutDev* out, float* x_ar, hipStream_t s);
void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     std::int32_t slot, hipStream_t s);

// Fused raw-greedy T=1 argmax + finish (+ optional MTP transition), one workgroup.
void step_greedy_decode_1(const float* logits, std::int32_t vocab, const StepInDev* in,
                          StepOutDev* out, StepScratch* scratch,
                          const kernels::SamplingConfig* config, bool do_mtp_transition,
                          hipStream_t s);
// Fused raw-greedy verify argmax + accept + length + GDN commit (+ MTP transition), one workgroup.
void step_greedy_verify_accept(const float* logits, std::int32_t T, std::int32_t vocab,
                               const StepInDev* in, StepOutDev* out, StepScratch* scratch,
                               kernels::GdnStepControl* gdn_control,
                               const kernels::SamplingConfig* config, bool do_mtp_transition,
                               hipStream_t s);
// Same accept/length/GDN commit, but the argmax comes from the lm_head's per-(row, 128-column)
// top-2 keys instead of an FP32 logits matrix: the tail never materializes [T][vocab] logits.
void step_greedy_verify_accept_chunks(const kernels::Exl3HeadChunk* chunks, std::int32_t T,
                                      std::int32_t chunk_count, const StepInDev* in,
                                      StepOutDev* out, StepScratch* scratch,
                                      kernels::GdnStepControl* gdn_control,
                                      const kernels::SamplingConfig* config,
                                      bool do_mtp_transition, hipStream_t s);
// Fused raw-greedy draft argmax + optional hidden copy + ar_advance, one workgroup.
// Gate-off (default) is the legacy greedy walk, byte-identical. When `config != nullptr`,
// `config->temperature > 0` and QWR_SPEC_SAMPLED=1, the kernel instead draws the draft from the
// plain sampler's exact top-20 q (temperature, presence/frequency penalties, min_p/top_p) and
// exports that q (normalized, descending) to `dist`; `position` keys the deterministic draw with
// kSamplePurposeDraft. With the gate on but a greedy config, `dist` is an explicit point mass
// (n = 1) instead of n = 0; tokens are unchanged either way.
void step_greedy_draft_advance(const float* logits, std::int32_t vocab, const std::int32_t* id_map,
                               const float* src_hidden, float* dst_hidden, StepOutDev* out,
                               StepScratch* scratch, kernels::DraftDistribution* dist,
                               std::int32_t slot, hipStream_t s,
                               const kernels::SamplingConfig* config = nullptr,
                               const std::int32_t* position = nullptr);

// Sampled T=1 decode (temperature > 0): top-20 exact, min-p/top-p, counter RNG. One workgroup.
void step_sample(const float* logits, std::int32_t vocab, const kernels::SamplingConfig* config,
                 const std::int32_t* position, std::int32_t purpose, std::int32_t* out,
                 hipStream_t s);

void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           std::int32_t T, hipStream_t s, const float* dir2 = nullptr,
                           const float* weight2 = nullptr);
void step_log_softmax_topk(const float* logits, std::int32_t rows, std::int32_t vocab, std::int32_t K,
                           float* out_vals, std::int32_t* out_ids, hipStream_t s);
void step_log_softmax_gather(const float* logits, std::int32_t rows, std::int32_t vocab,
                             const std::int32_t* ref_ids, std::int32_t K, float* out_logprobs,
                             std::int32_t* out_argmax, hipStream_t s);

}  // namespace qwr::model
