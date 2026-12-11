#pragma once

// Decode/verify steps: one hipGraphExec per width T (1..16) and per mode {sampled, raw-greedy}
// runs input refresh, embedding, the 40 layers, final mixer + lm_head, sampling or speculative
// acceptance, the GDN/PLE folds, the DFlash2 draft block, then stores the step outputs into
// device-mapped host memory.
#include "core/arena.h"
#include "core/graph.h"
#include "core/host_memory.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_kernels.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>

namespace qwr::model {

struct StepResult {
    std::int32_t licensed[kStepMaxTokens] = {};
    std::int32_t count                    = 0;
    std::int32_t accepted                 = 0;
    std::int32_t mtp_drafts[kStepMaxTokens] = {};
    std::int32_t mtp_count                = 0;
    float target_gap[kStepMaxTokens]      = {};
    double seconds                        = 0.0;
    [[nodiscard]] std::span<const std::int32_t> tokens() const {
        return {licensed, std::size_t(count)};
    }
};

class StepRunner {
public:
    StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics = false,
               bool dflash = false);
    StepRunner(const StepRunner&)            = delete;
    StepRunner& operator=(const StepRunner&) = delete;

    [[nodiscard]] bool mtp() const noexcept { return mtp_; }
    [[nodiscard]] bool dflash() const noexcept { return dflash_; }
    // Number of MTP drafts produced per round (QWR_MTP_K, clamped to [1, kMtpDrafts]).
    [[nodiscard]] std::int32_t mtp_k() const noexcept { return mtp_k_; }

    void set_sampling(const kernels::SamplingConfig& config);
    StepResult first_token(std::int32_t length);
    StepResult step(std::int32_t anchor, std::span<const std::int32_t> drafts,
                    bool mtp_drafts = false);
    void reset_graphs();
    void warmup_graphs();

private:
    void enqueue_step(std::int32_t T, hipStream_t s, bool draft);
    void enqueue_mtp(std::int32_t T, const float* x_src, hipStream_t s, bool transition_done);
    void draft_and_advance(const std::int32_t* position, std::int32_t slot,
                           kernels::DraftDistribution* dist, hipStream_t s,
                           const float* src_hidden = nullptr, float* dst_hidden = nullptr);
    StepResult finish(double seconds, bool draft);

    ModelRuntime& rt_;
    bool use_graphs_;
    bool mtp_;
    bool dflash_;
    bool logit_diagnostics_;
    bool raw_greedy_ = true;
    bool head_fuse_  = true;  // QWR_HEAD_FUSE=0 disables the fused raw-greedy head/verify tail
    std::int32_t mtp_k_ = 1;  // QWR_MTP_K drafts per round (greedy path); sampled stays at 1
    int32_t bg_fold_ctas_ = 128;
    DeviceBuffer dev_;
    MappedHostBuffer host_;
    StepInDev* in_dev_           = nullptr;
    StepOutDev* out_dev_         = nullptr;
    StepScratch* scratch_        = nullptr;
    StepDraftDists* dists_       = nullptr;
    kernels::SamplingConfig* config_dev_ = nullptr;
    std::int32_t* token_counts_  = nullptr;
    float* x_ar_                 = nullptr;
    StepInDev* in_host_          = nullptr;
    StepOutDev* out_host_        = nullptr;
    const StepInDev* in_mapped_  = nullptr;
    StepOutDev* out_mapped_      = nullptr;
    std::array<std::int32_t, kStepMaxTokens> last_mtp_{};
    std::int32_t last_mtp_count_ = 0;
    std::array<std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxTokens + 1>, 2> graphs_{};
};

}  // namespace qwr::model
