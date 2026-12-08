#pragma once

// Cost-model speculation controller (pure host logic) over DFlash2 / MTP / prompt lookup.
#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace qwr::engine {

enum class SpeculationMode { Auto, Mtp, DFlash, Lookup, None };
enum class SpecSource { None, Mtp, Lookup };

std::optional<SpeculationMode> parse_speculation_mode(std::string_view s);
const char* to_string(SpeculationMode m);
const char* to_string(SpecSource s);

struct SpecDecision {
    SpecSource source = SpecSource::None;
    int k             = 0;
    double value      = 0.0;
    bool probe        = false;
    int width() const { return 1 + k; }
};

struct SpecSourceStats {
    std::uint64_t decisions = 0;
    std::uint64_t rounds    = 0;
    std::uint64_t drafts_offered = 0;
    std::uint64_t drafts_accepted = 0;
    double tokens_per_round() const {
        return rounds ? double(drafts_accepted + rounds) / double(rounds) : 0.0;
    }
    double acceptance() const {
        return drafts_offered ? double(drafts_accepted) / double(drafts_offered) : 0.0;
    }
};

class SpeculationController {
public:
    // Capacity is 16 columns (anchor + 15 drafts, i.e. two chained 8-row DFlash blocks). The
    // steady-state width stays 8 until the second draft block lands, so the first seven
    // acceptance entries (all the controller can currently observe) are unchanged.
    static constexpr int kMaxWidth         = 16;
    static constexpr int kMaxMtpDrafts     = 3;
    static constexpr int kMaxDflashDrafts  = 14;
    static constexpr int kMaxModelDrafts   = 14;
    static constexpr int kMaxLookupDrafts  = 7;
    static constexpr std::array<int, 3> kLookupWindows{8, 4, 2};
    static constexpr std::array<double, kMaxModelDrafts> kMtpAcceptance{
        0.7, 0.65, 0.65, 0.60, 0.55, 0.50, 0.45,
        0.40, 0.37, 0.34, 0.31, 0.28, 0.25, 0.22};
    static constexpr std::array<double, kMaxModelDrafts> kDflashAcceptance{
        0.85, 0.80, 0.78, 0.75, 0.72, 0.70, 0.68,
        0.65, 0.62, 0.59, 0.56, 0.53, 0.50, 0.47};
    static constexpr double kStartWeight   = 10.0;
    static constexpr double kMaxWeight     = 50.0, kMinWeight = 5.0;
    static constexpr double kWeightDecay   = 0.99;
    static constexpr double kLookupAlpha   = 0.05;
    static constexpr double kBaseSeconds   = 0.0045;
    static constexpr double kTokenShare    = 0.06;
    static constexpr double kCpuDelay      = 0.0;
    static constexpr double kCpuTokenSeconds = 0.0;
    static constexpr double kBaseAlpha     = 0.2;
    static constexpr double kCpuTokenAlpha = 0.05;
    static constexpr double kTokenShareRate = 0.08;
    static constexpr double kCpuDelayRate  = 0.03;
    static constexpr double kMinTokenShare = 0.01, kMaxTokenShare = 0.5;
    static constexpr double kMaxCpuDelay   = 1.5;
    static constexpr int kProbeInterval    = 32;
    static constexpr int kMaxProbeInterval = 128;
    static constexpr double kProbeBudget   = 0.004;

    explicit SpeculationController(SpeculationMode mode, int max_mtp = kMaxMtpDrafts,
                                   int max_lookup = kMaxLookupDrafts);

    SpecDecision decide(int mtp_drafts_available, int lookup_drafts_available,
                        float lookup_token_prob, int lookup_window = 0);
    void record_step(int T, double seconds, double cpu_seconds);
    void record_mtp_outcome(int offered, int accepted);
    void record_lookup_outcome(int window, int offered, int accepted);
    void record_plain_round();

    double step_latency(int T) const;
    double base_seconds() const { return base_; }
    double token_share() const { return token_share_; }
    double cpu_delay() const { return cpu_delay_; }
    double cpu_token_seconds() const { return cpu_token_; }
    std::uint64_t steps_measured(int T) const { return measured_[std::size_t(T - 1)]; }
    double mtp_acceptance(int position) const { return mtp_accept_[std::size_t(position - 1)]; }
    double lookup_acceptance(int window) const;
    double expected_value(SpecSource source, int k, double lookup_token_prob = 0.0) const;

    SpeculationMode mode() const { return mode_; }
    const SpecSourceStats& stats(SpecSource s) const { return stats_[std::size_t(s)]; }
    std::uint64_t probes() const { return probes_; }
    double tokens_per_round() const;

private:
    static int window_index(int window);
    double lookup_prob(float token_prob, int window) const;
    double expected_tokens(SpecSource source, int k, double p) const;
    void age_mtp(int offered);

    SpeculationMode mode_;
    int max_mtp_;
    int max_lookup_;
    double base_        = kBaseSeconds;
    double token_share_ = kTokenShare;
    double cpu_delay_   = kCpuDelay;
    double cpu_token_   = kCpuTokenSeconds;
    double recent_width_ = 1.0;
    double recent_cpu_   = 0.0;
    bool measured_any_   = false;
    std::array<std::uint64_t, kMaxWidth> measured_{};
    std::array<double, kMaxModelDrafts> mtp_accept_ = kMtpAcceptance;
    std::array<double, kMaxModelDrafts> mtp_weight_{
        kStartWeight, kStartWeight, kStartWeight, kStartWeight, kStartWeight, kStartWeight,
        kStartWeight, kStartWeight, kStartWeight, kStartWeight, kStartWeight, kStartWeight,
        kStartWeight, kStartWeight};
    std::array<double, kLookupWindows.size()> lookup_accept_{0.8, 0.8, 0.8};
    std::array<SpecSourceStats, 3> stats_{};
    int since_probe_  = 0;
    bool probe_wider_ = false;
    std::uint64_t probes_ = 0;
};

}  // namespace qwr::engine
