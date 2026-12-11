#include "model/step_graph.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qwr::model {
namespace k = qwr::kernels;

namespace {
constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct DevLayout {
    std::size_t in, out, scratch, dists, config, counts, x_ar, total;
};

DevLayout dev_layout() {
    DevLayout l{};
    std::size_t off = 0;
    l.in      = off; off = align_up(off + sizeof(StepInDev));
    l.out     = off; off = align_up(off + sizeof(StepOutDev));
    l.scratch = off; off = align_up(off + sizeof(StepScratch));
    l.dists   = off; off = align_up(off + sizeof(StepDraftDists));
    l.config  = off; off = align_up(off + sizeof(k::SamplingConfig));
    l.counts  = off; off = align_up(off + sizeof(std::int32_t) * dims::kVocab);
    l.x_ar    = off; off = align_up(off + sizeof(float) * dims::kStreamHidden);
    l.total   = off;
    return l;
}
constexpr int32_t kDraftPositionOffset = 2;
}  // namespace

StepRunner::StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics,
                       bool dflash)
    : rt_(rt), use_graphs_(use_graphs), mtp_(mtp), dflash_(dflash),
      logit_diagnostics_(logit_diagnostics) {
    if (mtp_) throw std::invalid_argument("StepRunner: MTP drafting is not enabled in this build");
    if (dflash_ && !rt_.has_dflash()) {
        throw std::invalid_argument("StepRunner: DFlash2 requires runtime DFlash2");
    }
    const DevLayout l = dev_layout();
    dev_ = DeviceBuffer(l.total);
    dev_.fill(0);
    auto* b       = static_cast<unsigned char*>(dev_.p);
    in_dev_       = reinterpret_cast<StepInDev*>(b + l.in);
    out_dev_      = reinterpret_cast<StepOutDev*>(b + l.out);
    scratch_      = reinterpret_cast<StepScratch*>(b + l.scratch);
    dists_        = reinterpret_cast<StepDraftDists*>(b + l.dists);
    config_dev_   = reinterpret_cast<k::SamplingConfig*>(b + l.config);
    token_counts_ = reinterpret_cast<std::int32_t*>(b + l.counts);
    x_ar_         = reinterpret_cast<float*>(b + l.x_ar);
    host_         = MappedHostBuffer(align_up(sizeof(StepInDev)) + sizeof(StepOutDev));
    in_host_      = static_cast<StepInDev*>(host_.data());
    out_host_     = reinterpret_cast<StepOutDev*>(static_cast<unsigned char*>(host_.data()) +
                                              align_up(sizeof(StepInDev)));
    in_mapped_    = static_cast<const StepInDev*>(host_.device_ptr());
    out_mapped_   = reinterpret_cast<StepOutDev*>(static_cast<unsigned char*>(host_.device_ptr()) +
                                                align_up(sizeof(StepInDev)));
    // Two floats the sampled draft block writes straight into host-mapped memory (zero-copy).
    draft_stats_host_   = MappedHostBuffer(2 * sizeof(float));
    draft_conf_host_    = static_cast<float*>(draft_stats_host_.data());
    draft_entropy_host_ = draft_conf_host_ + 1;
    *draft_conf_host_    = 0.0f;
    *draft_entropy_host_ = 0.0f;
    sampled_spec_gate_  = dflash_ && step_spec_sampled_enabled();
    {
        // QWR_TAIL_FUSE=0 is the single kill switch for the whole fused greedy tail (argmax head +
        // chunk verify + fused draft head/top-k); the per-stage QWR_HEAD_FUSE=0 remains.
        static const bool tail_fuse = [] {
            const char* v = std::getenv("QWR_TAIL_FUSE");
            return v == nullptr || std::atoi(v) != 0;
        }();
        static const bool head_fuse = [] {
            const char* v = std::getenv("QWR_HEAD_FUSE");
            return v == nullptr || std::atoi(v) != 0;
        }();
        head_fuse_ = tail_fuse && head_fuse;
    }
    set_sampling(k::SamplingConfig{});
}

void StepRunner::set_sampling(const k::SamplingConfig& config) {
    raw_greedy_ = !(config.temperature > 0.0f) && config.presence_penalty == 0.0f &&
                  config.frequency_penalty == 0.0f;
    temperature_    = config.temperature;
    sampled_dflash_ = sampled_spec_gate_ && temperature_ > 0.0f;
    k::SamplingConfig c = config;
    c.token_counts      = token_counts_;
    hipStream_t s       = rt_.stream();
    QWR_HIP_CHECK(hipStreamSynchronize(s));
    QWR_HIP_CHECK(hipMemsetAsync(token_counts_, 0, sizeof(std::int32_t) * dims::kVocab, s));
    QWR_HIP_CHECK(hipMemcpyAsync(config_dev_, &c, sizeof(c), hipMemcpyHostToDevice, s));
    QWR_HIP_CHECK(hipStreamSynchronize(s));
}

void StepRunner::reset_graphs() {
    for (auto& bank : graphs_)
        for (auto& g : bank) g.reset();
}

void StepRunner::warmup_graphs() {
    if (!use_graphs_) return;
    hipStream_t s = rt_.stream();
    const bool saved_raw  = raw_greedy_;
    const bool saved_sd   = sampled_dflash_;
    const float saved_tmp = temperature_;
    const bool draft_en   = dflash_;
    std::vector<std::int32_t> widths = dflash_ ? std::vector<std::int32_t>{1, 8}
                                               : std::vector<std::int32_t>{1};
    try {
        // Mode 0 is the sampled no-draft graph (non-DFlash builds only: a DFlash sampled step that
        // keeps drafts is mode 2 and never reuses it). Mode 1 is raw-greedy; mode 2 is sampled with
        // the exact verifier and the draft block.
        for (int m = 0; m < 3; ++m) {
            if (m == 0 && dflash_) continue;
            if (m == 2 && !sampled_spec_gate_) continue;
            raw_greedy_     = (m == 1);
            temperature_    = (m == 1) ? 0.0f : 1.0f;
            sampled_dflash_ = (m == 2);
            auto& bank      = graphs_[std::size_t(m)];
            for (const std::int32_t T : widths) {
                if (T > dims::kMaxGraphWidth || bank[std::size_t(T)]) continue;
                DecodeGraphDefinition def;
                def.capture(s, [&] { enqueue_step(T, s, draft_en); });
                auto g = std::make_unique<DecodeGraphExecutable>();
                g->instantiate(def);
                g->upload(s);
                bank[std::size_t(T)] = std::move(g);
            }
        }
        QWR_HIP_CHECK(hipStreamSynchronize(s));
    } catch (...) {
        raw_greedy_     = saved_raw;
        sampled_dflash_ = saved_sd;
        temperature_    = saved_tmp;
        throw;
    }
    raw_greedy_     = saved_raw;
    sampled_dflash_ = saved_sd;
    temperature_    = saved_tmp;
}

void StepRunner::draft_and_advance(const std::int32_t* position, std::int32_t slot,
                                   k::DraftDistribution* dist, hipStream_t s) {
    Forward& fwd  = rt_.forward();
    Workspace& ws = rt_.ws();
    const ModelWeights& w = rt_.weights();
    if (raw_greedy_) {
        fwd.lm_head(ws.mix_bf16, 1, ws.logits, s);
        step_greedy_draft_advance(ws.logits, dims::kVocab, nullptr, nullptr, nullptr, out_dev_,
                                  scratch_, dist, slot, s);
        return;
    }
    fwd.lm_head(ws.mix_bf16, 1, ws.logits, s);
    step_sample(ws.logits, dims::kVocab, config_dev_, position, k::kSamplePurposeDraft,
                &scratch_->mtp_token[0], s);
    step_ar_advance(nullptr, nullptr, out_dev_, scratch_, slot, s);
    if (dist) dist->n = 0;
    (void)w;
}

void StepRunner::enqueue_sampled_accept(std::int32_t T, hipStream_t s) {
    // Exact stochastic verification against the [T][vocab] target logits. `length` is the input
    // position of the anchor column (the verifier keys the plain-sampler stream by absolute
    // position); `dists_->bridge` is the q snapshot for the incoming drafts, and `draft_kind`
    // (device) says the drafts are coupled to that q.
    ModelState& st = rt_.state();
    Workspace& ws  = rt_.ws();
    const k::SpeculativeSamplingOptions options{1, k::kSpecTargetSupport};
    const std::int32_t k = T - 1;
    k::speculative_accept(in_dev_->tokens, ws.logits, in_dev_->drafts, &in_dev_->k, k,
                          dims::kVocab, config_dev_, &out_dev_->length, &out_dev_->anchor,
                          out_dev_->licensed, &out_dev_->licensed_count, &out_dev_->accepted,
                          ws.accept_ws, ws.accept_ws_bytes, s, dists_->bridge,
                          &in_dev_->draft_kind, &options);
    // Same GDN commit the fused greedy verifier performs for its accepted prefix.
    step_set_gdn_commit(out_dev_, st.gdn_control(), s);
}

void StepRunner::enqueue_step(std::int32_t T, hipStream_t s, bool draft) {
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    ModelState& st = rt_.state();
    static const bool kProfile = std::getenv("QWR_PROFILE_LAYER") != nullptr;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms  = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t0 = now();
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);
    StepIo io;
    io.T               = T;
    io.tokens          = in_dev_->tokens;
    io.positions       = in_dev_->positions;
    io.pass            = T == 1 ? Pass::Decode : Pass::Verify;
    io.ple_history_dev = in_dev_->ple_history;
    fwd.embed(io, s);
    fwd.all_layers(io, s);
    const auto t1 = now();
    if (kProfile) QWR_HIP_CHECK(hipStreamSynchronize(s));
    // Raw-greedy DFlash verify at T = 2..8: the head writes one top-2 key per 128-column chunk and
    // the verifier merges them, so the [T][vocab] FP32 logits matrix is never materialized. Every
    // other mode (sampled, non-DFlash, T = 1, T > 8, logit diagnostics) keeps the logits path.
    const bool head_fused = head_fuse_ && dflash_ && raw_greedy_ && !logit_diagnostics_ && T >= 2 &&
                            T <= 8 && fwd.is_exl3() && ws.head_chunks != nullptr;
    fwd.final_mixer_auto(ws.X, T, ws.mix_bf16, s);
    if (head_fused) {
        fwd.lm_head_argmax(ws.mix_bf16, T, ws.head_chunks, s);
    } else {
        fwd.lm_head(ws.mix_bf16, T, ws.logits, s);
    }
    if (kProfile) QWR_HIP_CHECK(hipStreamSynchronize(s));
    const auto t2 = now();
    if (logit_diagnostics_) step_logit_gaps(ws.logits, T, out_dev_, s);
    if (T == 1) {
        if (raw_greedy_) {
            step_greedy_decode_1(ws.logits, dims::kVocab, in_dev_, out_dev_, scratch_, config_dev_,
                                 false, s);
        } else {
            step_sample(ws.logits, dims::kVocab, config_dev_, in_dev_->positions,
                        k::kSamplePurposeDecode, &out_dev_->licensed[0], s);
            step_finish_single(in_dev_, out_dev_, s);
        }
    } else {
        if (head_fused) {
            step_greedy_verify_accept_chunks(ws.head_chunks, T, dims::kVocab / 128, in_dev_,
                                             out_dev_, scratch_, st.gdn_control(), config_dev_,
                                             false, s);
        } else if (raw_greedy_) {
            step_greedy_verify_accept(ws.logits, T, dims::kVocab, in_dev_, out_dev_, scratch_,
                                      st.gdn_control(), config_dev_, false, s);
        } else if (sampled_dflash_) {
            // QWR_SPEC_SAMPLED=1: exact accept/correction/bonus over the target top-20, using the
            // drafter's q. This is the only non-greedy verify that licenses draft tokens.
            enqueue_sampled_accept(T, s);
        } else {
            // Master fallback for a sampled request with no exact verifier (the engine never
            // requests drafts here): keep the plain path's bookkeeping and the greedy accept.
            QWR_HIP_CHECK(hipMemcpyAsync(&out_dev_->length, &in_dev_->length, sizeof(std::int32_t),
                                         hipMemcpyDeviceToDevice, s));
            step_greedy_verify_accept(ws.logits, T, dims::kVocab, in_dev_, out_dev_, scratch_,
                                      st.gdn_control(), config_dev_, false, s);
        }
        const hipStream_t bg = draft ? fwd.fork_background(s) : nullptr;
        k::gdn_fold(st.gdn_pool(), st.gdn_records(), st.gdn_control(), T, bg ? bg : s,
                    bg ? bg_fold_ctas_ : 0);
        k::ple_fold(st.ple_conv_state(), ws.c_record, &out_dev_->licensed_count, T, bg ? bg : s);
    }
    if (kProfile) QWR_HIP_CHECK(hipStreamSynchronize(s));
    const auto t3 = now();
    if (dflash_) {
        fwd.dflash_context_materialize(T, &in_dev_->positions[0], &out_dev_->licensed_count, 0, s);
        if (draft) {
            fwd.dflash_draft_block(&out_dev_->anchor, &in_dev_->positions[0],
                                   &out_dev_->licensed_count, &in_dev_->seq, config_dev_,
                                   out_dev_->mtp_drafts, dists_->next, s, sampled_dflash_);
            if (sampled_dflash_) {
                // Draft-side policy signal (q of the first new slot) and the q snapshot the next
                // step's verify consumes. `next` is overwritten by every draft block, so `bridge`
                // is the only stable source for the incoming drafts' q at verify time.
                step_draft_confidence(dists_->next, k::kDflashDraftSlots, draft_conf_host_,
                                      draft_entropy_host_, s);
                QWR_HIP_CHECK(hipMemcpyAsync(dists_->bridge, dists_->next, sizeof(dists_->bridge),
                                             hipMemcpyDeviceToDevice, s));
            }
        }
    }
    if (kProfile) {
        QWR_HIP_CHECK(hipStreamSynchronize(s));
        const auto t4 = now();
        std::printf("[prof step%02d] layers=%.2f mixhead=%.2f accept=%.2f dflash=%.2f\n", T,
                    ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4));
    }
    fwd.join_background(s);
    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
}

StepResult StepRunner::finish(double seconds, bool draft) {
    StepResult r;
    r.count    = out_host_->licensed_count;
    r.accepted = out_host_->accepted;
    if (r.count < 1 || r.count > kStepMaxTokens) {
        throw std::runtime_error("step produced an invalid token count");
    }
    std::memcpy(r.licensed, out_host_->licensed, sizeof(std::int32_t) * std::size_t(r.count));
    const std::int32_t max_d = dflash_ ? k::kDflashDraftSlots : kMtpDrafts;
    r.mtp_count              = draft ? max_d : 0;
    if (draft) std::memcpy(r.mtp_drafts, out_host_->mtp_drafts, sizeof(std::int32_t) * std::size_t(max_d));
    if (logit_diagnostics_)
        std::memcpy(r.target_gap, out_host_->target_gap, sizeof(float) * std::size_t(r.count));
    if (sampled_dflash_ && draft) {
        r.draft_confidence = *draft_conf_host_;
        r.draft_entropy    = *draft_entropy_host_;
    }
    r.seconds       = seconds;
    last_mtp_count_ = r.mtp_count;
    last_mtp_.fill(0);
    if (r.mtp_count > 0) std::copy_n(r.mtp_drafts, r.mtp_count, last_mtp_.begin());
    return r;
}

StepResult StepRunner::first_token(std::int32_t length) {
    const std::int32_t rows = rt_.last_rows();
    if (rows <= 0) throw std::logic_error("first_token: no prefill rows");
    hipStream_t s  = rt_.stream();
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    const auto t0  = std::chrono::steady_clock::now();
    QWR_HIP_CHECK(hipStreamSynchronize(s));
    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->positions[0] = rt_.position() - 1;
    in_host_->length       = length;
    in_host_->seq          = rt_.next_seq();
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);
    const float* x_last = ws.X + std::size_t(rows - 1) * dims::kStreamHidden;
    fwd.final_mixer_auto(x_last, 1, ws.mix_bf16, s);
    fwd.lm_head(ws.mix_bf16, 1, ws.logits, s);
    if (logit_diagnostics_) step_logit_gaps(ws.logits, 1, out_dev_, s);
    step_sample(ws.logits, dims::kVocab, config_dev_, in_dev_->positions, k::kSamplePurposePrefill,
                &out_dev_->licensed[0], s);
    step_finish_single(in_dev_, out_dev_, s);
    const bool draft = dflash_ && rt_.options().max_context - rt_.position() >= 1;
    if (draft) {
        rt_.sync_dflash_supplement(s);
        fwd.dflash_draft_block(&out_dev_->anchor, &in_dev_->length, nullptr, &in_dev_->seq,
                               config_dev_, out_dev_->mtp_drafts, dists_->next, s, sampled_dflash_);
        if (sampled_dflash_) {
            step_draft_confidence(dists_->next, k::kDflashDraftSlots, draft_conf_host_,
                                  draft_entropy_host_, s);
            QWR_HIP_CHECK(hipMemcpyAsync(dists_->bridge, dists_->next, sizeof(dists_->bridge),
                                         hipMemcpyDeviceToDevice, s));
        }
    }
    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
    QWR_HIP_CHECK(hipStreamSynchronize(s));
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return finish(secs, draft);
}

StepResult StepRunner::step(std::int32_t anchor, std::span<const std::int32_t> drafts,
                            bool mtp_drafts) {
    const std::int32_t k = std::int32_t(drafts.size());
    const std::int32_t T = k + 1;
    if (T > dims::kMaxGraphWidth) throw std::invalid_argument("step: too many drafts");
    const std::int32_t p0 = rt_.position();
    if (T > rt_.options().max_context - p0) {
        throw std::length_error("step exceeds the context capacity");
    }
    const bool draft =
        dflash_ && rt_.options().max_context - p0 - T >= 1 && (raw_greedy_ || sampled_dflash_);
    const bool graph = use_graphs_ && (!dflash_ || draft);
    hipStream_t s    = rt_.stream();
    const std::uint32_t seq = rt_.next_seq();

    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->tokens[0] = anchor;
    for (std::int32_t j = 0; j < k; ++j) {
        in_host_->tokens[j + 1] = drafts[std::size_t(j)];
        in_host_->drafts[j]     = drafts[std::size_t(j)];
    }
    for (std::int32_t j = 0; j < T; ++j) in_host_->positions[j] = p0 + j;
    in_host_->k              = k;
    in_host_->length         = p0;
    in_host_->seq            = seq;
    in_host_->draft_kind     = mtp_drafts && k > 0 && k <= last_mtp_count_ &&
                           std::equal(drafts.begin(), drafts.end(), last_mtp_.begin());
    in_host_->ple_history[0] = rt_.ngram_history().prev1;
    in_host_->ple_history[1] = rt_.ngram_history().prev2;

    auto& graph_slot =
        graphs_[std::size_t(step_graph_mode(raw_greedy_, sampled_dflash_))][std::size_t(T)];
    if (graph && !graph_slot) {
        DecodeGraphDefinition def;
        def.capture(s, [&] { enqueue_step(T, s, draft); });
        graph_slot = std::make_unique<DecodeGraphExecutable>();
        graph_slot->instantiate(def);
        graph_slot->upload(s);
        QWR_HIP_CHECK(hipStreamSynchronize(s));
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (rt_.has_ple()) {
        rt_.ple_store().gather_tokens(in_host_->tokens, T, rt_.ngram_history(),
                                      rt_.ple_staging_host());
        rt_.sync_ple_rows(T, s);
    }
    if (dflash_) {
        rt_.note_dflash_tokens(std::span<const std::int32_t>(&anchor, 1));
        rt_.sync_dflash_supplement(s);
    }
    if (graph) graph_slot->launch(s);
    else enqueue_step(T, s, draft);
    QWR_HIP_CHECK(hipStreamSynchronize(s));
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    StepResult r      = finish(secs, draft);
    std::int32_t processed[kStepMaxTokens];
    processed[0] = anchor;
    for (std::int32_t j = 0; j < r.accepted; ++j) processed[j + 1] = r.licensed[j];
    rt_.commit(std::span<const std::int32_t>(processed, std::size_t(r.accepted + 1)));
    return r;
}

}  // namespace qwr::model
