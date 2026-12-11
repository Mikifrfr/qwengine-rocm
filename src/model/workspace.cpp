#include "model/workspace.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/linear/linear.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace qwr::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct Carver {
    unsigned char* base = nullptr;
    std::size_t off     = 0;
    template <class T>
    T* take(std::size_t count) {
        const std::size_t at = off;
        off = align_up(off + count * sizeof(T));
        return base ? reinterpret_cast<T*>(base + at) : nullptr;
    }
    void* bytes(std::size_t n) { return take<unsigned char>(n); }
};

Workspace carve(const WorkspaceOptions& o, unsigned char* base, std::size_t* total) {
    if (o.max_tokens < dims::kMaxStepTokens)
        throw std::invalid_argument("workspace max_tokens < kMaxStepTokens (" +
                                    std::to_string(dims::kMaxStepTokens) + ")");
    if (o.logit_rows < dims::kMaxStepTokens)
        throw std::invalid_argument("workspace logit_rows < kMaxStepTokens (" +
                                    std::to_string(dims::kMaxStepTokens) + ")");
    const std::size_t T = std::size_t(o.max_tokens);
    Carver c{base};
    Workspace w;
    w.options = o;
    w.tokens    = c.take<std::int32_t>(T + 1);
    w.positions = c.take<std::int32_t>(T);
    w.seq       = c.take<std::uint32_t>(4);

    w.X        = c.take<float>(T * dims::kStreamHidden);
    w.Xn       = c.take<float>(T * dims::kStreamHidden);
    w.Xn_bf16  = c.take<hip_bfloat16>(T * dims::kStreamHidden);
    w.lo_bf16  = c.take<hip_bfloat16>(T * dims::kGrLowRankPadded);
    w.inj      = c.take<float>(T * dims::kStreams);
    w.lo       = c.take<float>(T * 384);
    w.mix      = c.take<float>(T * dims::kHidden);
    w.mix_bf16 = c.take<hip_bfloat16>(T * dims::kHidden);
    w.emb      = c.take<hip_bfloat16>(T * dims::kHidden);
    w.gr_down  = c.take<float>(T * dims::kGrDownInjectRows);
    w.gr_up    = c.take<float>(T * dims::kStreamHidden);
    if (o.has_mtp) {
        w.emb_n = c.take<hip_bfloat16>(T * dims::kHidden);
        w.mtp_e = c.take<hip_bfloat16>(T * dims::kHidden);
        w.hid_n = c.take<hip_bfloat16>(T * dims::kStreamHidden);
        w.mtp_h = c.take<hip_bfloat16>(T * dims::kStreamHidden);
        w.X_mtp = c.take<float>(T * dims::kStreamHidden);
    }

    const std::size_t mixer_base = c.off;
    w.qkvz     = c.take<hip_bfloat16>(T * dims::kGdnQkvzRows);
    w.ab       = c.take<float>(T * dims::kGdnValueHeads * 2);
    w.conv_out = c.take<hip_bfloat16>(T * dims::kGdnConvChannels);
    w.g        = c.take<float>(T * dims::kGdnValueHeads);
    w.beta     = c.take<float>(T * dims::kGdnValueHeads);
    w.core     = c.take<hip_bfloat16>(T * dims::kGdnValueDim);
    w.normed   = c.take<hip_bfloat16>(T * dims::kGdnValueDim);
    const std::size_t gdn_end = c.off;
    c.off = mixer_base;
    w.qkv     = c.take<hip_bfloat16>(T * dims::kQsaQkvRows);
    w.q_stage = c.take<hip_bfloat16>(T * dims::kQsaQProjRows);
    w.q       = c.take<hip_bfloat16>(T * dims::kQsaAttnOut);
    w.k       = c.take<hip_bfloat16>(T * dims::kQsaKvHeads * dims::kQsaHeadDim);
    w.idx     = c.take<hip_bfloat16>(T * dims::kIndexerRows);
    w.q_idx   = c.take<hip_bfloat16>(T * dims::kIndexerHeads * dims::kIndexerHeadDim);
    w.selected = c.take<std::int32_t>(T * dims::kIndexerTopBlocks);
    w.counts  = c.take<std::int32_t>(T);
    w.attn    = c.take<hip_bfloat16>(T * dims::kQsaAttnOut);
    const std::size_t qsa_end = c.off;
    c.off = std::max({c.off, gdn_end, qsa_end});

    w.router     = c.take<float>(T * dims::kRouterRows);
    w.shexp_gate = c.take<float>(T);
    w.shared_h   = c.take<hip_bfloat16>(T * dims::kSharedInter);
    w.shared_up  = c.take<hip_bfloat16>(T * dims::kSharedInter);
    w.y_shared   = c.take<float>(T * dims::kHidden);
    {
        void* p = c.bytes(kernels::moe_decode_workspace_bytes());
        if (base) w.moe_decode = kernels::make_moe_decode_workspace(p);
    }
    {
        void* p = c.bytes(kernels::moe_prefill_workspace_bytes(o.max_tokens));
        if (base) w.moe_prefill = kernels::make_moe_prefill_workspace(p, o.max_tokens);
    }

    w.E        = c.take<hip_bfloat16>(T * dims::kHidden);
    w.K        = c.take<hip_bfloat16>(T * dims::kStreamHidden);
    w.V        = c.take<hip_bfloat16>(T * dims::kHidden);
    w.c_record = c.take<hip_bfloat16>(T * dims::kStreamHidden);
    w.logits   = c.take<float>(std::size_t(o.logit_rows) * dims::kVocab);

    if (o.has_exl3) {
        w.exl3_lo        = c.take<float>(T * dims::kGrLowRankPadded);
        w.exl3_lo_bf16   = c.take<hip_bfloat16>(T * dims::kGrLowRankPadded);
        w.exl3_inject    = c.take<float>(T * dims::kStreams);
        // Raw-greedy verify tail: one top-2 pair per 128-column lm_head chunk, never FP32 logits.
        w.head_chunks = c.take<kernels::Exl3HeadChunk>(
            std::size_t(dims::kMaxStepTokens) * std::size_t(dims::kVocab / 128));
        // QWR_SHEXP_BW scratch. The block is zero-filled with the rest of the workspace, which is
        // the required counter state (atomicInc wraps back to zero after each pass).
        void* shared_t1 = c.bytes(kernels::exl3_shared_t1_workspace_bytes());
        if (base) w.exl3_shared_t1 = kernels::make_exl3_shared_t1_workspace(shared_t1);
        const std::size_t moe_bytes = kernels::exl3_moe_workspace_bytes(o.max_tokens);
        void* moe_base              = c.bytes(moe_bytes);
        if (base) w.exl3_moe = kernels::make_exl3_moe_workspace(moe_base, o.max_tokens);
    }

    if (o.has_dflash) {
        const std::int32_t ctx = std::min(o.max_tokens, kernels::kDflashRingCapacity);
        w.dflash_max_ctx_rows = ctx;
        w.dflash_feat = c.take<hip_bfloat16>(std::size_t(ctx) * kernels::kDflashNumTaps *
                                             kernels::kDflashHidden);
        w.dflash_ctx    = c.take<hip_bfloat16>(std::size_t(ctx) * kernels::kDflashHidden);
        w.dflash_ctx_kv = c.take<hip_bfloat16>(std::size_t(ctx) * 2 * kernels::kDflashKvDim);
        constexpr std::size_t B = kernels::kDflashBlockSize;
        constexpr std::size_t S = kernels::kDflashDraftSlots;
        w.dflash_x         = c.take<hip_bfloat16>(B * kernels::kDflashHidden);
        w.dflash_n         = c.take<hip_bfloat16>(B * kernels::kDflashHidden);
        w.dflash_conv_proj = c.take<hip_bfloat16>(B * 512);
        w.dflash_conv_in   = c.take<hip_bfloat16>(B * kernels::kDflashHidden);
        w.dflash_qkv       = c.take<hip_bfloat16>(B * 2560);
        w.dflash_q         = c.take<hip_bfloat16>(B * kernels::kDflashHidden);
        w.dflash_k         = c.take<hip_bfloat16>(B * kernels::kDflashKvDim);
        w.dflash_v         = c.take<hip_bfloat16>(B * kernels::kDflashKvDim);
        w.dflash_attn_out  = c.take<hip_bfloat16>(B * kernels::kDflashHidden);
        w.dflash_sub_out   = c.take<hip_bfloat16>(B * kernels::kDflashHidden);
        w.dflash_mlp_gate  = c.take<hip_bfloat16>(B * 6144);
        w.dflash_mlp_up    = c.take<hip_bfloat16>(B * 6144);
        w.dflash_mlp_h     = c.take<hip_bfloat16>(B * 6144);
        w.dflash_qk_tmp    = c.take<hip_bfloat16>(B * kernels::kDflashKvDim);
        w.dflash_vk_tmp    = c.take<hip_bfloat16>(B * kernels::kDflashKvDim);
        w.dflash_attn_ws   = static_cast<float*>(c.bytes(kernels::dflash_attn_workspace_bytes()));
        w.dflash_topk_ws   = static_cast<unsigned long long*>(
            c.bytes(kernels::dflash_topk_workspace_bytes()));
        // Wide enough for the opt-in 32-candidate proposal (QWR_DFLASH_DRAFT_TOPK=1); the legacy
        // 16-wide extraction writes the same leading elements.
        w.dflash_topk_vals = c.take<float>(S * kernels::kDflashDraftSupportMax);
        w.dflash_topk_ids  = c.take<std::int32_t>(S * kernels::kDflashDraftSupportMax);
        // The wide selector's list is row-strided by kDflashDraftSupportMax; keep it disjoint from
        // the 16-wide legacy extractor output above.
        w.dflash_wide_vals = c.take<float>(S * kernels::kDflashDraftSupportMax);
        w.dflash_wide_ids  = c.take<std::int32_t>(S * kernels::kDflashDraftSupportMax);
        w.dflash_g         = c.take<float>(S * kernels::kDflashSelectorRank);
        w.dflash_frontier  = c.take<std::int32_t>(4);
        w.dflash_supp_ids  = c.take<std::int32_t>(kernels::kDflashMaxSupplement);
        w.dflash_supp_count = c.take<std::int32_t>(4);
        w.dflash_supp_logits = c.take<float>(S * kernels::kDflashMaxSupplement);
    }

    // linear_q workspace: largest prefill staging is T * n * 4 for the widest projection used
    // with T > 8 (the 12288-row GDN qkvz), plus activation Q8_1; 64 MiB covers every shape.
    w.linear_ws_bytes = std::max<std::size_t>(64ull << 20,
                                              std::size_t(o.max_tokens) * 12288 * sizeof(float));
    w.linear_ws       = c.bytes(w.linear_ws_bytes);
    w.gdn_ws_bytes    = kernels::gdn_prefill_workspace_bytes(o.max_tokens);
    w.gdn_ws          = w.gdn_ws_bytes ? c.bytes(w.gdn_ws_bytes) : nullptr;
    w.ple_ws_bytes    = kernels::ple_mix_workspace_bytes(o.max_tokens);
    w.ple_ws          = w.ple_ws_bytes ? c.bytes(w.ple_ws_bytes) : nullptr;
    w.score_ws_bytes  = kernels::indexer_score_workspace_bytes(o.max_tokens, o.max_blocks);
    w.score_ws        = w.score_ws_bytes ? c.bytes(w.score_ws_bytes) : nullptr;
    w.attn_ws_bytes   = kernels::qsa_attention_workspace_bytes(o.max_tokens);
    w.attn_ws         = w.attn_ws_bytes ? c.bytes(w.attn_ws_bytes) : nullptr;
    w.sample_ws_bytes = kernels::sampling_workspace_bytes(dims::kVocab, dims::kMaxStepTokens);
    w.sample_ws       = w.sample_ws_bytes ? c.bytes(w.sample_ws_bytes) : nullptr;
    w.accept_ws_bytes =
        kernels::speculative_accept_workspace_bytes(dims::kVocab, dims::kMaxDrafts);
    w.accept_ws       = w.accept_ws_bytes ? c.bytes(w.accept_ws_bytes) : nullptr;

    *total = c.off;
    return w;
}

}  // namespace

std::size_t WorkspaceBuffer::device_bytes(const WorkspaceOptions& options) {
    std::size_t total = 0;
    carve(options, nullptr, &total);
    return total;
}

Workspace WorkspaceBuffer::view(const WorkspaceOptions& options, void* memory, std::size_t bytes) {
    if (!memory || bytes < device_bytes(options)) throw std::invalid_argument("workspace too small");
    std::size_t total = 0;
    return carve(options, static_cast<unsigned char*>(memory), &total);
}

void WorkspaceBuffer::initialize(const Workspace& w, hipStream_t stream) {
    (void)w;
    (void)stream;
}

WorkspaceBuffer::WorkspaceBuffer(const WorkspaceOptions& options) {
    std::size_t total = 0;
    carve(options, nullptr, &total);
    buffer_ = DeviceBuffer(total);
    buffer_.fill(0);
    ws_ = carve(options, static_cast<unsigned char*>(buffer_.p), &total);
}

}  // namespace qwr::model
