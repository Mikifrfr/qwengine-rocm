// qwengine-rocm-bench: prefill/decode benchmark over ModelRuntime + StepRunner.
//
// It never starts a server and never touches :8091. Raw token ids are used, so the tokenizer pack
// is not required.
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/exl3/exl3.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/moe/moe.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "model/forward.h"
#include "model/runtime.h"
#include "model/step_graph.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <hip/hip_runtime.h>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
std::string arg_value(int argc, char** argv, int& i, const char* name) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", name);
        std::exit(2);
    }
    return argv[++i];
}
bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}
int env_int_or(const char* name, int fallback) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    return std::atoi(v);
}
void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
    }
}

// QWR_BENCH_TSWEEP=1: synthetic verification-forward T-sweep in the real Forward/ModelState.
// One synthetic sequence is prefilled to (ctx - reserve), snapshotted, and each T restores that
// state and appends/commits KV+GDN+PLE state at sequential positions. Phase ticks reuse the
// existing StepIo.phase_ticks 6-marker/layer layout of exl3_layer (wall_clock64, no host sync).
// QWR_BENCH_TSWEEP_WARMUP (default 3) and QWR_BENCH_TSWEEP_ROUNDS (default 5) tune the rounds.
struct TsweepRow {
    int T = 0;
    double fwd = 0, embed = 0, layers = 0, mix = 0, lm = 0, head = 0, total = 0, fold = 0;
    double ple = 0, gr1 = 0, attn = 0, qsa = 0, gdn = 0, gr2 = 0, moe = 0, phase_sum = 0;
};

int run_tsweep(qwr::model::ModelRuntime& rt) {
    namespace k = qwr::kernels;
    using qwr::model::Pass;
    using qwr::model::StepIo;
    const std::int32_t ctx = rt.options().max_context;
    const int warmup  = std::max(1, env_int_or("QWR_BENCH_TSWEEP_WARMUP", 3));
    const int rounds  = std::max(1, env_int_or("QWR_BENCH_TSWEEP_ROUNDS", 5));
    const int32_t Ts[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16};
    const int32_t max_t = 16;
    const int32_t reserve = ((warmup + rounds) * max_t + 511) / 512 * 512;
    if (reserve >= ctx) throw std::runtime_error("tsweep: --ctx too small for warmup+measured rounds");
    const int32_t prefill_tokens = ctx - reserve;
    auto token_at = [](std::int32_t pos) { return 1000 + (pos * 37) % 4000; };
    hipStream_t s = rt.stream();
    int rate = 0;
    if (hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, 0) != hipSuccess || rate <= 0)
        rate = 100000;
    std::printf("[tsweep] ctx=%d prefill=%d exl3=%d warmup=%d measured=%d ticks_per_ms=%d\n",
                ctx, prefill_tokens, rt.has_exl3() ? 1 : 0, warmup, rounds, rate);
    std::fflush(stdout);
    if (prefill_tokens > 0) {
        std::vector<std::int32_t> prompt(static_cast<std::size_t>(prefill_tokens), 0);
        for (std::int32_t i = 0; i < prefill_tokens; ++i) prompt[std::size_t(i)] = token_at(i);
        const double t0 = now_s();
        rt.prefill(prompt);
        const double dt = now_s() - t0;
        std::printf("[tsweep] prefill %d tokens in %.2f s (%.1f tok/s), pos=%d\n",
                    prefill_tokens, dt, double(prefill_tokens) / std::max(1e-9, dt), rt.position());
        std::fflush(stdout);
    }
    const auto saved_hist = rt.ngram_history();
    const std::int32_t base_pos = rt.position();
    const std::size_t snap_bytes = rt.snapshot_bytes();
    std::vector<std::uint8_t> snap(snap_bytes);
    rt.snapshot_to(snap.data());
    const std::size_t kMarkers = std::size_t(qwr::dims::kLayers) * 6;
    qwr::DeviceBuffer ticks_dev(kMarkers * sizeof(std::uint64_t));
    ticks_dev.fill(0);
    qwr::DeviceBuffer commit_dev(sizeof(std::int32_t) + 16);
    qwr::PinnedHostBuffer stage_tok(sizeof(std::int32_t) * 16);
    qwr::PinnedHostBuffer stage_pos(sizeof(std::int32_t) * 16);
    qwr::PinnedHostBuffer meta_buf(64);
    hipEvent_t ev[6] = {};
    for (int i = 0; i < 6; ++i) hip_ok(hipEventCreate(&ev[i]), "tsweep event create");
    const double tick_ms = 1.0 / double(rate);
    std::vector<std::uint64_t> ticks_host(kMarkers);
    std::vector<TsweepRow> rows;
    rows.reserve(sizeof(Ts) / sizeof(Ts[0]));
    for (const std::int32_t T : Ts) {
        rt.restore_from(snap.data(), base_pos, saved_hist);
        TsweepRow row;
        row.T = T;
        const int total_rounds = warmup + rounds;
        for (int r = 0; r < total_rounds; ++r) {
            const std::int32_t p0 = rt.position();
            auto* tok_h = static_cast<std::int32_t*>(stage_tok.data());
            auto* pos_h = static_cast<std::int32_t*>(stage_pos.data());
            for (int t = 0; t < T; ++t) {
                tok_h[t] = token_at(p0 + t);
                pos_h[t] = p0 + t;
            }
            auto& ws = rt.ws();
            const bool has_ple = rt.has_ple();
            if (has_ple) {
                rt.ple_store().gather_tokens(tok_h, T, rt.ngram_history(), rt.ple_staging_host());
            }
            hip_ok(hipMemcpyAsync(ws.tokens, tok_h, sizeof(std::int32_t) * std::size_t(T),
                                  hipMemcpyHostToDevice, s), "tsweep token copy");
            hip_ok(hipMemcpyAsync(ws.positions, pos_h, sizeof(std::int32_t) * std::size_t(T),
                                  hipMemcpyHostToDevice, s), "tsweep pos copy");
            if (has_ple) rt.sync_ple_rows(T, s);
            StepIo io;
            io.T = T;
            io.tokens = ws.tokens;
            io.positions = ws.positions;
            io.pass = (T == 1) ? Pass::Decode : Pass::Verify;
            io.last_position = p0 + T - 1;
            io.ple_prev1 = rt.ngram_history().prev1;
            io.ple_prev2 = rt.ngram_history().prev2;
            if (rt.has_exl3()) io.phase_ticks = static_cast<std::uint64_t*>(ticks_dev.p);
            hip_ok(hipEventRecord(ev[0], s), "tsweep ev0");
            rt.forward().embed(io, s);
            hip_ok(hipEventRecord(ev[1], s), "tsweep ev1");
            rt.forward().all_layers(io, s);
            hip_ok(hipEventRecord(ev[2], s), "tsweep ev2");
            rt.forward().final_mixer_auto(ws.X, T, ws.mix_bf16, s);
            hip_ok(hipEventRecord(ev[3], s), "tsweep ev3");
            rt.forward().lm_head(ws.mix_bf16, T, ws.logits, s);
            hip_ok(hipEventRecord(ev[4], s), "tsweep ev4");
            if (T >= 2) {
                // Verify path stages GDN/PLE records; commit all T columns into the state.
                k::GdnStepControl ctrl{0, 0, T, 0};
                auto* meta = static_cast<unsigned char*>(meta_buf.data());
                std::memset(meta, 0, 64);
                std::memcpy(meta, &ctrl, sizeof(ctrl));
                std::int32_t nc = T;
                std::memcpy(meta + 32, &nc, sizeof(nc));
                hip_ok(hipMemcpyAsync(rt.state().gdn_control(), meta, sizeof(ctrl),
                                      hipMemcpyHostToDevice, s), "tsweep ctrl copy");
                hip_ok(hipMemcpyAsync(commit_dev.p, meta + 32, sizeof(nc), hipMemcpyHostToDevice, s),
                       "tsweep commit copy");
                k::gdn_fold(rt.state().gdn_pool(), rt.state().gdn_records(),
                            rt.state().gdn_control(), T, s);
                if (has_ple) {
                    k::ple_fold(rt.state().ple_conv_state(), ws.c_record,
                                static_cast<const std::int32_t*>(commit_dev.p), T, s);
                }
            }
            hip_ok(hipEventRecord(ev[5], s), "tsweep ev5");
            hip_ok(hipStreamSynchronize(s), "tsweep sync");
            if (r >= warmup) {
                float ms01 = 0, ms12 = 0, ms23 = 0, ms34 = 0, ms45 = 0;
                hip_ok(hipEventElapsedTime(&ms01, ev[0], ev[1]), "tsweep el01");
                hip_ok(hipEventElapsedTime(&ms12, ev[1], ev[2]), "tsweep el12");
                hip_ok(hipEventElapsedTime(&ms23, ev[2], ev[3]), "tsweep el23");
                hip_ok(hipEventElapsedTime(&ms34, ev[3], ev[4]), "tsweep el34");
                hip_ok(hipEventElapsedTime(&ms45, ev[4], ev[5]), "tsweep el45");
                row.embed += ms01;
                row.layers += ms12;
                row.fwd += double(ms01) + double(ms12);
                row.mix += ms23;
                row.lm += ms34;
                row.head += double(ms23) + double(ms34);
                row.total += double(ms01) + double(ms12) + double(ms23) + double(ms34);
                row.fold += ms45;
                if (rt.has_exl3()) {
                    hip_ok(hipMemcpy(ticks_host.data(), ticks_dev.p,
                                     kMarkers * sizeof(std::uint64_t), hipMemcpyDeviceToHost),
                           "tsweep ticks copy");
                    double ple = 0, gr1 = 0, attn = 0, qsa = 0, gdn = 0, gr2 = 0, moe = 0;
                    for (int l = 0; l < qwr::dims::kLayers; ++l) {
                        const std::uint64_t* q = ticks_host.data() + std::size_t(l) * 6;
                        auto dt = [&](int a, int b) { return double(q[b] - q[a]) * tick_ms; };
                        if (l == qwr::dims::kPleLayer) ple += dt(0, 1);
                        gr1 += dt(1, 2);
                        const double a = dt(2, 3);
                        attn += a;
                        if (rt.exl3_weights().layer(l).qsa) qsa += a; else gdn += a;
                        gr2 += dt(3, 4);
                        moe += dt(4, 5);
                    }
                    row.ple += ple;
                    row.gr1 += gr1;
                    row.attn += attn;
                    row.qsa += qsa;
                    row.gdn += gdn;
                    row.gr2 += gr2;
                    row.moe += moe;
                    row.phase_sum += ple + gr1 + attn + gr2 + moe;
                }
            }
            rt.commit(std::span<const std::int32_t>(tok_h, std::size_t(T)));
        }
        const double inv = 1.0 / double(rounds);
        row.fwd *= inv; row.embed *= inv; row.layers *= inv; row.mix *= inv; row.lm *= inv;
        row.head *= inv; row.total *= inv; row.fold *= inv;
        row.ple *= inv; row.gr1 *= inv; row.attn *= inv; row.qsa *= inv; row.gdn *= inv;
        row.gr2 *= inv; row.moe *= inv; row.phase_sum *= inv;
        rows.push_back(row);
    }
    for (int i = 0; i < 6; ++i) (void)hipEventDestroy(ev[i]);
    std::printf("[tsweep] per-T verify forward (avg over %d measured rounds; ms; "
                "fwd=embed+layers, head=final_mixer+lm_head, total=fwd+head)\n", rounds);
    std::printf("[tsweep] %3s %9s %7s %7s %7s %7s %7s %7s %7s %7s %9s %7s %7s %8s %9s %7s\n",
                "T", "fwd_ms", "embed", "PLE", "GR1", "ATTN", "QSA", "GDN", "GR2", "MOE",
                "phase_sum", "mix_ms", "lm_ms", "head_ms", "total_ms", "fold_ms");
    for (const auto& row : rows) {
        std::printf("[tsweep] %3d %9.3f %7.3f %7.3f %7.3f %7.3f %7.3f %7.3f %7.3f %7.3f "
                    "%9.3f %7.3f %7.3f %8.3f %9.3f %7.3f\n",
                    row.T, row.fwd, row.embed, row.ple, row.gr1, row.attn, row.qsa, row.gdn,
                    row.gr2, row.moe, row.phase_sum, row.mix, row.lm, row.head, row.total,
                    row.fold);
    }
    if (!rows.empty()) {
        const double total1 = rows.front().total;
        const double fwd1   = rows.front().fwd;
        std::printf("[tsweep] marginal per verified column vs T=1 (ms)\n");
        std::printf("[tsweep] %3s %10s %12s %10s %12s\n", "T", "total/T", "marg_total",
                    "fwd/T", "marg_fwd");
        for (const auto& row : rows) {
            const double denom = row.T > 1 ? double(row.T - 1) : 0.0;
            const double mt = row.T > 1 ? (row.total - total1) / denom : 0.0;
            const double mf = row.T > 1 ? (row.fwd - fwd1) / denom : 0.0;
            std::printf("[tsweep] %3d %10.3f %12.3f %10.3f %12.3f\n", row.T,
                        row.total / double(row.T), mt, row.fwd / double(row.T), mf);
        }
    }
    std::printf("[tsweep] note: phases are wall_clock64 markers in exl3_layer (6/layer); "
                "phase_sum excludes embed and tick-launch overhead; fold_ms is GDN/PLE commit.\n");
    std::fflush(stdout);
    return 0;
}

// QWR_BENCH_REPLAY=1: synthetic kernel replay at T=1..16 without a model forward.
// Replays the EXL3 decode MoE pair (exl3_moe_up_decode + exl3_moe_down_combine_decode) on layer-0
// weights with synthetic routing, and the QSA attention kernel over synthetic 64K-scale blocks.
int run_replay(qwr::model::ModelRuntime& rt) {
    namespace k = qwr::kernels;
    if (!rt.has_exl3()) {
        std::fprintf(stderr, "QWR_BENCH_REPLAY requires --exl3 weights\n");
        return 2;
    }
    auto cv = [](const qwr::model::Exl3Weight& w) {
        return k::Exl3Weight{w.trellis, w.suh, w.svh, w.k_bits, w.n, w.k};
    };
    const auto& l0 = rt.exl3_weights().layer(0);
    const k::Exl3Experts experts = k::exl3_experts_interleaved(
        cv(l0.moe.experts.gate), cv(l0.moe.experts.up), cv(l0.moe.experts.down),
        qwr::dims::kExperts);
    auto& ws = rt.ws();
    auto& mws = ws.exl3_moe;
    hipStream_t s = rt.stream();
    if (mws.idx == nullptr || mws.wts == nullptr || mws.max_tokens < 16) {
        std::fprintf(stderr, "[replay] exl3_moe workspace unavailable or max_tokens=%d < 16\n",
                     mws.max_tokens);
        return 2;
    }
    const int32_t Ts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    qwr::PinnedHostBuffer idx_buf(sizeof(std::int32_t) * 128);
    qwr::PinnedHostBuffer wts_buf(sizeof(float) * 128);
    qwr::PinnedHostBuffer pos_buf(sizeof(std::int32_t) * 16);
    qwr::PinnedHostBuffer sel_buf(sizeof(std::int32_t) * 16 * 512);
    qwr::PinnedHostBuffer cnt_buf(sizeof(std::int32_t) * 16);
    hipEvent_t e0 = nullptr, e1 = nullptr;
    hip_ok(hipEventCreate(&e0), "replay event0");
    hip_ok(hipEventCreate(&e1), "replay event1");
    // Synthetic inputs (workspace regions are sized for max_tokens >= 16).
    hip_ok(hipMemsetAsync(ws.mix_bf16, 0, sizeof(*ws.mix_bf16) * 16 * qwr::dims::kHidden, s),
           "replay mix zero");
    hip_ok(hipMemsetAsync(ws.y_shared, 0, sizeof(float) * 16 * qwr::dims::kHidden, s),
           "replay yshared zero");
    hip_ok(hipMemsetAsync(ws.inj, 0, sizeof(float) * 16 * qwr::dims::kStreams, s),
           "replay inj zero");
    hip_ok(hipMemsetAsync(ws.X, 0, sizeof(float) * 16 * qwr::dims::kStreamHidden, s),
           "replay X zero");
    std::printf("[replay] synthetic EXL3 MoE routed (up+down_combine, layer-0 weights) and QSA "
                "attention; us/call\n");
    std::printf("[replay] %3s %10s %14s %12s %14s\n", "T", "moe_us", "moe_unique", "qsa_us",
                "qsa_blocks");
    for (const std::int32_t T : Ts) {
        const int nslots = T * k::kMoeTopK;
        auto* idx_h = static_cast<std::int32_t*>(idx_buf.data());
        auto* wts_h = static_cast<float*>(wts_buf.data());
        for (int i = 0; i < nslots; ++i) {
            const int tok = i / k::kMoeTopK;
            const int kk  = i % k::kMoeTopK;
            idx_h[i]      = (tok * 8 + kk * 31) % k::kMoeExperts;
            wts_h[i]      = 1.0f / float(k::kMoeTopK);
        }
        int unique_est = 0;
        {
            bool seen[256] = {};
            for (int i = 0; i < nslots; ++i)
                if (!seen[idx_h[i]]) { seen[idx_h[i]] = true; ++unique_est; }
        }
        hip_ok(hipMemcpyAsync(mws.idx, idx_h, sizeof(std::int32_t) * std::size_t(nslots),
                              hipMemcpyHostToDevice, s), "replay idx copy");
        hip_ok(hipMemcpyAsync(mws.wts, wts_h, sizeof(float) * std::size_t(nslots),
                              hipMemcpyHostToDevice, s), "replay wts copy");
        const auto* xq = reinterpret_cast<const qwr::kernels::Bf16*>(ws.mix_bf16);
        auto launch_moe = [&] {
            k::exl3_moe_up_decode(xq, T, experts, mws, s);
            k::exl3_moe_down_combine_decode(T, experts, ws.y_shared, ws.inj, ws.X, mws, s);
        };
        for (int i = 0; i < 3; ++i) launch_moe();
        hip_ok(hipStreamSynchronize(s), "replay moe warmup");
        const int iters = T <= 8 ? 20 : 10;
        hip_ok(hipEventRecord(e0, s), "replay moe e0");
        for (int i = 0; i < iters; ++i) launch_moe();
        hip_ok(hipEventRecord(e1, s), "replay moe e1");
        hip_ok(hipStreamSynchronize(s), "replay moe sync");
        float moe_ms = 0;
        hip_ok(hipEventElapsedTime(&moe_ms, e0, e1), "replay moe elapsed");
        const double moe_us = 1000.0 * double(moe_ms) / iters;
        double qsa_us = 0.0;
        int qsa_blocks = 0;
        // QSA attention kernel replay over synthetic paged cache (zero q/gate rows already set).
        {
            hip_ok(hipMemsetAsync(ws.q, 0, sizeof(*ws.q) * 16 * qwr::dims::kQsaAttnOut, s),
                   "replay q zero");
            hip_ok(hipMemsetAsync(ws.q_stage, 0,
                                  sizeof(*ws.q_stage) * 16 * qwr::dims::kQsaQProjRows, s),
                   "replay qstage zero");
            hip_ok(hipMemsetAsync(ws.attn, 0, sizeof(*ws.attn) * 16 * qwr::dims::kQsaAttnOut, s),
                   "replay attn zero");
            const std::int32_t cap = rt.state().capacity();
            const std::int32_t p0 = cap >= 65536 ? 65024 : std::max<std::int32_t>(0, cap - 16);
            qsa_blocks = std::min<std::int32_t>(512, std::max<std::int32_t>(1, (p0 + 1) / 4));
            auto* pos_h = static_cast<std::int32_t*>(pos_buf.data());
            auto* sel_h = static_cast<std::int32_t*>(sel_buf.data());
            auto* cnt_h = static_cast<std::int32_t*>(cnt_buf.data());
            for (int32_t t = 0; t < 16; ++t) {
                pos_h[t] = p0 + t;
                cnt_h[t] = qsa_blocks;
                for (int32_t b = 0; b < 512; ++b) sel_h[std::size_t(t) * 512 + b] = b % qsa_blocks;
            }
            hip_ok(hipMemcpyAsync(ws.positions, pos_h, sizeof(std::int32_t) * 16,
                                  hipMemcpyHostToDevice, s), "replay pos copy");
            hip_ok(hipMemcpyAsync(ws.selected, sel_h, sizeof(std::int32_t) * 16 * 512,
                                  hipMemcpyHostToDevice, s), "replay sel copy");
            hip_ok(hipMemcpyAsync(ws.counts, cnt_h, sizeof(std::int32_t) * 16,
                                  hipMemcpyHostToDevice, s), "replay cnt copy");
            const auto& cache = rt.state().qsa(0).kv;
            auto launch_qsa = [&] {
                k::qsa_attention(cache, ws.q, ws.q_stage, ws.positions, ws.selected, ws.counts, T,
                                 ws.attn_ws, ws.attn_ws_bytes, ws.attn, s,
                                 qwr::dims::kQsaQProjRows);
            };
            for (int i = 0; i < 3; ++i) launch_qsa();
            hip_ok(hipStreamSynchronize(s), "replay qsa warmup");
            const int qiters = T <= 8 ? 20 : 10;
            hip_ok(hipEventRecord(e0, s), "replay qsa e0");
            for (int i = 0; i < qiters; ++i) launch_qsa();
            hip_ok(hipEventRecord(e1, s), "replay qsa e1");
            hip_ok(hipStreamSynchronize(s), "replay qsa sync");
            float qsa_ms = 0;
            hip_ok(hipEventElapsedTime(&qsa_ms, e0, e1), "replay qsa elapsed");
            qsa_us = 1000.0 * double(qsa_ms) / qiters;
        }
        std::printf("[replay] %3d %10.1f %14d %12.1f %14d\n", T, moe_us, unique_est, qsa_us,
                    qsa_blocks);
        std::fflush(stdout);
    }
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    std::printf("[replay] note: MoE = routed up+down combine per layer (no router/shared GEMV); "
                "QSA = qsa_attention kernel only on synthetic zero q/gate and paged cache.\n");
    std::fflush(stdout);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    qwr::model::RuntimeOptions ro;
    const bool mtp = [] {
        const char* v = std::getenv("QWR_MTP");
        return v != nullptr && std::atoi(v) != 0;
    }();
    ro.mtp                     = mtp;
    if (const char* kv_env = std::getenv("QWR_BENCH_KV")) {
        // QWR_BENCH_KV=bf16 tests the wider all-hot KV cache against the default q4_0.
        if (std::strcmp(kv_env, "bf16") == 0) ro.kv = qwr::KvFormat::BF16;
    }
    std::int32_t prompt_tokens = 512;
    std::int32_t gen_tokens    = 128;
    bool use_graphs            = true;
    bool dflash                = false;
    bool print_tokens          = false;
    bool trace                 = false;
    bool bench_head            = false;
    bool ctx_given             = false;
    bool micro                 = false;
    bool micro_moe             = false;
    bool micro_mem             = false;
    std::int32_t force_drafts  = 0;
    float temperature          = 0.0f;
    std::int32_t top_k         = 20;
    float top_p                = 1.0f;
    float min_p                = 0.0f;
    unsigned long long seed    = 0;
    std::string prompt_ids_str;
    std::string model_dir      = QWR_MODELS_DIR;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gguf" || a == "-m") {
            ro.gguf_path = arg_value(argc, argv, i, a.c_str());
        } else if (a == "--exl3") {
            ro.exl3_path = arg_value(argc, argv, i, a.c_str());
        } else if (a == "--ple") {
            ro.ple_path = arg_value(argc, argv, i, a.c_str());
        } else if (a == "--dflash") {
            ro.dflash_path = arg_value(argc, argv, i, a.c_str());
            dflash          = true;
        } else if (a == "--ctx" || a == "-c") {
            ro.max_context = std::atoi(arg_value(argc, argv, i, a.c_str()).c_str());
            ctx_given      = true;
        } else if (a == "--prefill-chunk") {
            ro.prefill_chunk = std::atoi(arg_value(argc, argv, i, a.c_str()).c_str());
        } else if (a == "-p") {
            prompt_tokens = std::atoi(arg_value(argc, argv, i, a.c_str()).c_str());
        } else if (a == "-n") {
            gen_tokens = std::atoi(arg_value(argc, argv, i, a.c_str()).c_str());
        } else if (a == "--no-graph") {
            use_graphs = false;
        } else if (a == "--ids") {
            prompt_ids_str = arg_value(argc, argv, i, a.c_str());
        } else if (a == "--print") {
            print_tokens = true;
        } else if (a == "--trace") {
            trace = true;
        } else if (a == "--bench-head") {
            bench_head = true;
        } else if (a == "--micro") {
            micro = true;
        } else if (a == "--micro-moe") {
            micro_moe = true;
        } else if (a == "--micro-mem") {
            micro_mem = true;
        } else if (a == "--force-drafts") {
            force_drafts = std::atoi(arg_value(argc, argv, i, a.c_str()).c_str());
        } else if (a == "--temp" || a == "--temperature") {
            temperature = std::strtof(arg_value(argc, argv, i, a.c_str()).c_str(), nullptr);
        } else if (a == "--top-k") {
            top_k = std::atoi(arg_value(argc, argv, i, a.c_str()).c_str());
        } else if (a == "--top-p") {
            top_p = std::strtof(arg_value(argc, argv, i, a.c_str()).c_str(), nullptr);
        } else if (a == "--min-p") {
            min_p = std::strtof(arg_value(argc, argv, i, a.c_str()).c_str(), nullptr);
        } else if (a == "--seed") {
            seed = std::strtoull(arg_value(argc, argv, i, a.c_str()).c_str(), nullptr, 10);
        } else if (a == "--models") {
            model_dir = arg_value(argc, argv, i, a.c_str());
        } else if (a == "-h" || a == "--help") {
            std::printf("usage: qwengine-rocm-bench -m MODEL.gguf [--ple E.gguf] [--dflash D.gguf]\n"
                        "       qwengine-rocm-bench --exl3 EXL3_DIR --ple E.gguf [--gguf SHARD1]\n"
                        "  -p prompt_tokens -n gen_tokens --ctx N --prefill-chunk N --no-graph\n"
                        "  --temp T --top-k K --top-p P --min-p M --seed S (sampled decode)\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (ro.gguf_path.empty() && ro.exl3_path.empty()) {
        const std::filesystem::path root = model_dir;
        if (std::filesystem::is_directory(root)) {
            for (const auto& e : std::filesystem::directory_iterator(root)) {
                const auto name = e.path().filename().string();
                if (name.find("00001-of-") != std::string::npos && name.size() > 5 &&
                    name.substr(name.size() - 5) == ".gguf") {
                    ro.gguf_path = e.path();
                    break;
                }
            }
        }
        const std::filesystem::path df = root / "dflash2" / "dflash2-Qwen4-35B-A3B-Q8_0.gguf";
        if (!dflash && std::filesystem::exists(df)) {
            ro.dflash_path = df;
            dflash          = true;
        }
    }
    if (ro.gguf_path.empty() && ro.exl3_path.empty()) {
        std::fprintf(stderr, "no GGUF/EXL3 given and none found under %s\n", model_dir.c_str());
        return 2;
    }
    const bool bench_tsweep = env_flag_on("QWR_BENCH_TSWEEP");
    const bool bench_replay = env_flag_on("QWR_BENCH_REPLAY");
    // Both synthetic modes default to the 64K target context when --ctx is not given (64K keeps
    // the KV cache all-hot; 128K spills leading pages to the pinned-host cold tier).
    if ((bench_tsweep || bench_replay) && !ctx_given) ro.max_context = 65536;
    try {
        qwr::model::ModelRuntime rt(ro);
        if (bench_tsweep) return run_tsweep(rt);
        if (bench_replay) return run_replay(rt);
        if (micro_mem) {
            const std::int32_t T = 512;
            auto& ws = rt.ws();
            const auto& hm = rt.exl3_weights().layer(0).attn_gr;
            auto tm = [&](const char* name, auto&& fn, double moved) {
                fn();
                (void)hipStreamSynchronize(rt.stream());
                const int it = 50;
                const double t0 = now_s();
                for (int i = 0; i < it; ++i) fn();
                (void)hipStreamSynchronize(rt.stream());
                const double ms = 1000.0 * (now_s() - t0) / it;
                std::printf("%-24s %8.3f ms  %7.1f GB/s\n", name, ms, moved / ms / 1e6);
            };
            namespace k = qwr::kernels;
            tm("gr_norm 512x4x2048", [&] { k::gr_norm(ws.X, T, hm.hc_norm.data, ws.Xn, rt.stream()); },
               16.0e6 * 2);
            tm("f32_to_bf16 512x8192",
               [&] { k::dflash_f32_to_bf16(ws.Xn, ws.Xn_bf16, T * 8192, rt.stream()); }, 16.0e6);
            tm("gr_inject 4x8192",
               [&] {
                   k::gr_inject_bf16(reinterpret_cast<const qwr::kernels::Bf16*>(hm.inject.data),
                                     ws.Xn_bf16, T, ws.exl3_inject, rt.stream());
               },
               32.0e6);
            tm("gr_mix 512x8192",
               [&] {
                   k::dflash_gr_mix(ws.gr_up, T, ws.Xn, ws.mix, 2048, rt.stream());
               },
               48.0e6);
            qwr::DeviceBuffer fresh_src(16u << 20);
            qwr::DeviceBuffer fresh_dst(8u << 20);
            fresh_src.fill(0);
            tm("f32_to_bf16 fresh",
               [&] {
                   k::dflash_f32_to_bf16(static_cast<const float*>(fresh_src.p),
                                         static_cast<qwr::kernels::Bf16*>(fresh_dst.p), T * 8192,
                                         rt.stream());
               },
               16.0e6);
            hipPointerAttribute_t attr{};
            (void)hipPointerGetAttributes(&attr, ws.Xn);
            std::printf("ws.Xn memoryType=%d isManaged=%d\n", int(attr.type), int(attr.isManaged));
            (void)hipPointerGetAttributes(&attr, fresh_src.p);
            std::printf("fresh memoryType=%d isManaged=%d\n", int(attr.type), int(attr.isManaged));
            return 0;
        }
        if (micro || micro_moe) {
            if (!rt.has_exl3()) {
                std::fprintf(stderr, "--micro/--micro-moe requires --exl3\n");
                return 2;
            }
            auto cv = [](const qwr::model::Exl3Weight& w) {
                return qwr::kernels::Exl3Weight{w.trellis, w.suh, w.svh, w.k_bits, w.n, w.k};
            };
            const auto& l0 = rt.exl3_weights().layer(0);
            const auto& l3 = rt.exl3_weights().layer(3);
            const auto& mx = rt.exl3_weights().mixer();
            auto experts = qwr::kernels::exl3_experts_interleaved(
                cv(l0.moe.experts.gate), cv(l0.moe.experts.up), cv(l0.moe.experts.down),
                qwr::dims::kExperts);
            struct Case {
                const char* name;
                qwr::kernels::Exl3Weight w;
                bool head;
            };
            Case cases[] = {
                {"gr.down 8192x256 8b", cv(l0.attn_gr.down), false},
                {"gr.up   256x8192 8b", cv(l0.attn_gr.up), false},
                {"gdn.qkv 2048x8192", cv(l0.gdn.qkv), false},
                {"gdn.z   2048x4096", cv(l0.gdn.z), false},
                {"gdn.out 4096x2048", cv(l0.gdn.out), false},
                {"qsa.q   2048x8192", cv(l3.attn.q), false},
                {"qsa.o   4096x2048", cv(l3.attn.o), false},
                {"qsa.idx 2048x640", cv(l3.attn.idx_qk), false},
                {"moe.gate 2048x512", cv(l0.moe.shared_gate_w), false},
                {"moe.down 512x2048", cv(l0.moe.shared_down_w), false},
                {"xpert.g  2048x512", experts.gate_of(0), false},
                {"xpert.d  512x2048", experts.down_of(0), false},
                {"lm_head 2048x248320", cv(rt.exl3_weights().lm_head()), true},
            };
            auto run = [&](const Case& c, std::int32_t T) {
                const std::size_t need = qwr::kernels::exl3_linear_workspace_bytes(c.w, T);
                if (need > rt.ws().linear_ws_bytes) return;
                qwr::DeviceBuffer out(std::size_t(T) * c.w.n * sizeof(float));
                out.fill(0);
                auto launch = [&] {
                    qwr::kernels::exl3_linear(rt.ws().mix_bf16, T, c.w,
                                              qwr::kernels::linear_store_f32(
                                                  static_cast<float*>(out.p)),
                                              rt.ws().linear_ws, rt.ws().linear_ws_bytes,
                                              rt.stream());
                };
                launch();
                (void)hipStreamSynchronize(rt.stream());
                const int iters = T <= 8 ? 8 : (T <= 64 ? 4 : 2);
                const double t0 = now_s();
                for (int i = 0; i < iters; ++i) launch();
                (void)hipStreamSynchronize(rt.stream());
                const double ms = 1000.0 * (now_s() - t0) / iters;
                const double bytes = double(c.w.k / 16) * (c.w.n / 16) * 16.0 * c.w.k_bits * 2.0 +
                                     double(c.w.k + c.w.n) * 2.0;
                std::printf("%-22s T=%3d  %8.3f ms  %7.1f GB/s  (k_bits %d)\n", c.name, T, ms,
                            bytes / ms / 1e6, c.w.k_bits);
            };
            if (!micro_moe) {
                for (const auto& c : cases) {
                    if (c.head) {
                        for (std::int32_t T : {1, 2, 8, 16}) run(c, T);
                    } else {
                        for (std::int32_t T : {1, 2, 8, 16, 64, 128, 512}) run(c, T);
                    }
                }
            }
            // MoE prefill micro: the layer-0 expert weights, 512 tokens of synthetic routing with a
            // production-like skew (16 hot experts hold ~70% of the 4096 slots, 50 experts idle).
            {
                constexpr std::int32_t T = 512;
                auto& mws                = rt.ws().exl3_moe;
                const std::size_t slots =
                    static_cast<std::size_t>(T) * qwr::kernels::kMoeTopK;
                if (mws.idx != nullptr && mws.max_tokens >= T) {
                    static const std::int32_t kHot[16] = {420, 350, 300, 260, 230, 200, 180, 160,
                                                          140, 125, 110, 100, 90,  80,  70,  60};
                    std::vector<std::int32_t> counts(qwr::kernels::kMoeExperts, 0);
                    std::int32_t used = 0;
                    for (int i = 0; i < 16; ++i) {
                        counts[i] = kHot[i];
                        used += kHot[i];
                    }
                    std::int32_t left = static_cast<std::int32_t>(slots) - used;
                    for (int i = 0; i < 90; ++i) {
                        counts[16 + i] = 1 + (i % 8);
                        left -= counts[16 + i];
                    }
                    for (int i = 0; i < 100; ++i) {
                        counts[156 + i] = left / 100 + (i < left % 100 ? 1 : 0);
                    }
                    std::vector<std::int32_t> idx(slots);
                    std::size_t at = 0;
                    for (int e = 0; e < qwr::kernels::kMoeExperts; ++e) {
                        for (std::int32_t c = 0; c < counts[e]; ++c) idx[at++] = e;
                    }
                    std::vector<float> wts(slots, 1.0f / qwr::kernels::kMoeTopK);
                    std::vector<float> injh(static_cast<std::size_t>(T) * qwr::dims::kStreams,
                                            0.5f);
                    qwr::DeviceBuffer yshared(static_cast<std::size_t>(T) *
                                              qwr::dims::kHidden * sizeof(float));
                    qwr::DeviceBuffer inj(static_cast<std::size_t>(T) * qwr::dims::kStreams *
                                          sizeof(float));
                    yshared.fill(0);
                    inj.copy_from_host(injh.data(), injh.size() * sizeof(float));
                    (void)hipMemcpy(mws.idx, idx.data(), idx.size() * sizeof(std::int32_t),
                                    hipMemcpyHostToDevice);
                    (void)hipMemcpy(mws.wts, wts.data(), wts.size() * sizeof(float),
                                    hipMemcpyHostToDevice);
                    (void)hipMemset(mws.sh_gate, 0, static_cast<std::size_t>(T) * sizeof(float));
                    auto launch = [&] {
                        qwr::kernels::exl3_moe_prefill(
                            rt.ws().mix_bf16, T, experts, static_cast<float*>(yshared.p),
                            static_cast<float*>(inj.p), rt.ws().X, mws, rt.stream());
                    };
                    // The real layer-0 experts are 2-bit gate/up and 3-bit down. Confirm the hot
                    // path is bit-identical to the cold path on them (same slots, new grouping).
                    {
                        auto fetch = [&](std::int32_t hot_min, std::vector<std::uint16_t>& act,
                                         std::vector<float>& yrot, std::vector<float>& X) {
                            mws.hot_min = hot_min;
                            (void)hipMemsetAsync(
                                rt.ws().X, 0,
                                sizeof(float) * static_cast<std::size_t>(T) *
                                    qwr::dims::kStreamHidden,
                                rt.stream());
                            launch();
                            if (hipStreamSynchronize(rt.stream()) != hipSuccess) {
                                std::printf("moe.prefill check: launch failed\n");
                                return;
                            }
                            act.resize(slots * qwr::kernels::kMoeInter);
                            yrot.resize(slots * qwr::dims::kHidden);
                            X.resize(static_cast<std::size_t>(T) * qwr::dims::kStreamHidden);
                            (void)hipMemcpy(act.data(), mws.act, act.size() * 2,
                                            hipMemcpyDeviceToHost);
                            (void)hipMemcpy(yrot.data(), mws.yrot, yrot.size() * 4,
                                            hipMemcpyDeviceToHost);
                            (void)hipMemcpy(X.data(), rt.ws().X, X.size() * 4,
                                            hipMemcpyDeviceToHost);
                        };
                        std::vector<std::uint16_t> act_c, act_h;
                        std::vector<float> y_c, y_h, X_c, X_h;
                        fetch(0, act_c, y_c, X_c);
                        fetch(64, act_h, y_h, X_h);
                        const bool same_act =
                            std::memcmp(act_c.data(), act_h.data(), act_c.size() * 2) == 0;
                        const bool same_y =
                            std::memcmp(y_c.data(), y_h.data(), y_c.size() * 4) == 0;
                        const bool same_x =
                            std::memcmp(X_c.data(), X_h.data(), X_c.size() * 4) == 0;
                        std::printf("moe.prefill hot-vs-cold (layer-0 weights): act %s yrot %s "
                                    "X %s\n", same_act ? "same" : "DIFF",
                                    same_y ? "same" : "DIFF", same_x ? "same" : "DIFF");
                    }
                    for (int i = 0; i < 32; ++i) launch();
                    (void)hipStreamSynchronize(rt.stream());
                    for (int phase = 0; phase < 8; ++phase) {
                        const bool hot_on = (phase & 1) != 0;
                        mws.hot_min = hot_on ? 64 : 0;
                        launch();
                        (void)hipStreamSynchronize(rt.stream());
                        const int iters = 4;
                        const double t0 = now_s();
                        for (int i = 0; i < iters; ++i) launch();
                        (void)hipStreamSynchronize(rt.stream());
                        const double ms = 1000.0 * (now_s() - t0) / iters;
                        std::printf("moe.prefill T=512 %-4s[%d] %8.3f ms  (16 hot experts = %.0f%% "
                                    "slots)\n",
                                    hot_on ? "hot" : "cold", phase, ms,
                                    100.0 * used / static_cast<double>(slots));
                    }
                    mws.hot_min = 64;
                }
            }
            return 0;
        }
        qwr::model::StepRunner runner(rt, use_graphs, mtp, /*diag=*/false, dflash);
        runner.warmup_graphs();
        qwr::kernels::SamplingConfig sampling{};
        sampling.temperature = temperature;
        sampling.top_k       = top_k;
        sampling.top_p       = top_p;
        sampling.min_p       = min_p;
        sampling.seed        = seed;
        runner.set_sampling(sampling);

        std::vector<std::int32_t> prompt;
        if (!prompt_ids_str.empty()) {
            std::size_t pos = 0;
            while (pos < prompt_ids_str.size()) {
                const std::size_t comma = prompt_ids_str.find(',', pos);
                const std::string tok = prompt_ids_str.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!tok.empty()) prompt.push_back(std::atoi(tok.c_str()));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            prompt_tokens = static_cast<std::int32_t>(prompt.size());
        } else {
            prompt.resize(static_cast<std::size_t>(prompt_tokens), 0);
            for (std::int32_t i = 0; i < prompt_tokens; ++i) {
                prompt[std::size_t(i)] = 1000 + (i * 37) % 4000;
            }
        }
        const double t0 = now_s();
        if (trace) {
            qwr::model::PrefillHooks hooks;
            hooks.after_layer = [&](std::int32_t l, std::int32_t, std::int32_t) {
                if (true) {
                    (void)hipStreamSynchronize(rt.stream());
                    if (l == -1) {
                        std::int32_t dt[5] = {-1,-1,-1,-1,-1};
                        const hipError_t e1 = hipMemcpy(dt, rt.ws().tokens, sizeof(dt), hipMemcpyDeviceToHost);
                        const hipError_t e2 = hipGetLastError();
                        const auto& emb = rt.embedding();
                        std::uint8_t eb[18] = {};
                        (void)hipMemcpy(eb, static_cast<const std::uint8_t*>(emb.data) + std::size_t(369) * emb.row_bytes, sizeof(eb), hipMemcpyDeviceToHost);
                        std::printf("[trace emb] e1=%d e2=%d p=%d,%d,%d,%d,%d dt=%d,%d,%d,%d,%d eb[0..5]=%02x %02x %02x %02x %02x %02x\n",
                                    int(e1), int(e2), prompt[0], prompt[1], prompt[2], prompt[3], prompt[4],
                                    dt[0], dt[1], dt[2], dt[3], dt[4],
                                    eb[0], eb[1], eb[2], eb[3], eb[4], eb[5]);
                    }
                    std::vector<float> hx(qwr::dims::kStreamHidden);
                    (void)hipMemcpy(hx.data(), rt.ws().X + std::size_t(prompt_tokens - 1) * qwr::dims::kStreamHidden,
                                    hx.size() * sizeof(float), hipMemcpyDeviceToHost);
                    double sq = 0; int nans = 0;
                    for (float v : hx) { if (!std::isfinite(v)) ++nans; else sq += double(v)*v; }
                    std::printf("[trace L%02d] rms=%.4f nans=%d x[0..3]=%.3f %.3f %.3f %.3f\n",
                                l, std::sqrt(sq / hx.size()), nans, hx[0], hx[1], hx[2], hx[3]);
                }
            };
            rt.prefill(prompt, &hooks);
        } else {
            rt.prefill(prompt);
        }
        const double t_prefill = now_s() - t0;
        qwr::model::StepResult step = runner.first_token(prompt_tokens);
        if (bench_head) {
            for (std::int32_t r = 1; r <= 8; ++r) {
                const double a0 = now_s();
                rt.forward().lm_head(rt.ws().mix_bf16, r, rt.ws().logits, rt.stream());
                (void)hipStreamSynchronize(rt.stream());
                std::printf("lm_head rows=%d %.3f ms\n", r, 1000.0 * (now_s() - a0));
            }
            return 0;
        }
        if (trace) {
            std::vector<float> lg(qwr::dims::kVocab);
            (void)hipMemcpy(lg.data(), rt.ws().logits, lg.size() * sizeof(float), hipMemcpyDeviceToHost);
            int nans = 0, best_i = 0; float best_v = -1e30f;
            for (int i = 0; i < qwr::dims::kVocab; ++i) {
                if (!std::isfinite(lg[i])) ++nans;
                else if (lg[i] > best_v) { best_v = lg[i]; best_i = i; }
            }
            std::printf("[trace logits] nans=%d cpu_argmax=%d (%.4f) lg[2488]=%.4f lg[0..3]=%.3f %.3f %.3f %.3f\n",
                        nans, best_i, best_v, lg[2488], lg[0], lg[1], lg[2], lg[3]);
        }
        std::vector<std::int32_t> generated;
        std::vector<std::int32_t> forced(force_drafts > 0 ? std::size_t(force_drafts) : 0, 0);
        generated.push_back(step.licensed[0]);
        std::int32_t anchor         = step.licensed[0];
        std::int32_t done           = 1;
        std::int32_t rounds         = 0;
        std::int32_t accepted_total = 0;
        std::int32_t drafted_total  = 0;
        std::array<std::int32_t, qwr::model::kMtpDrafts> slot_offered{};
        std::array<std::int32_t, qwr::model::kMtpDrafts> slot_accepted{};
        const double t1             = now_s();
        while (done < gen_tokens) {
            std::span<const std::int32_t> drafts;
            if (force_drafts > 0) {
                const int k = std::min<int>(force_drafts, gen_tokens - done);
                std::fill(forced.begin(), forced.begin() + k, anchor);
                drafts = std::span<const std::int32_t>(forced.data(), std::size_t(k));
            } else if ((dflash || mtp) && step.mtp_count > 0) {
                const int k = std::min<int>(step.mtp_count, gen_tokens - done);
                if (k > 0) drafts = std::span<const std::int32_t>(step.mtp_drafts, std::size_t(k));
            }
            if (!drafts.empty() && force_drafts == 0) {
                drafted_total += int(drafts.size());
            }
            const int round_offered = force_drafts == 0 ? int(drafts.size()) : 0;
            step = runner.step(anchor, drafts, !drafts.empty() && force_drafts == 0);
            for (int j = 0; j < round_offered && j < int(slot_offered.size()); ++j) {
                ++slot_offered[std::size_t(j)];
                if (step.accepted > j) ++slot_accepted[std::size_t(j)];
            }
            for (int j = 0; j < step.count; ++j) generated.push_back(step.licensed[j]);
            anchor = step.licensed[step.count - 1];
            done += step.count;
            accepted_total += step.accepted;
            ++rounds;
        }
        const double t_decode = now_s() - t1;
        std::printf("prompt %d, generated %d, rounds %d (%.2f tok/rd, %.2f ms/rd)\n",
                    prompt_tokens, done, rounds,
                    rounds > 0 ? double(done - 1) / double(rounds) : 0.0,
                    rounds > 0 ? 1000.0 * t_decode / double(rounds) : 0.0);
        std::printf("prefill %.3f s (%.1f tok/s), decode %.3f s (%.1f tok/s), accepted %d\n",
                    t_prefill, double(prompt_tokens) / t_prefill, t_decode,
                    double(done) / std::max(1e-9, t_decode), accepted_total);
        if (mtp && drafted_total > 0) {
            std::printf("mtp drafted %d, accepted %d (%.1f%%),", drafted_total, accepted_total,
                        100.0 * double(accepted_total) / double(drafted_total));
            for (std::size_t j = 0; j < slot_offered.size(); ++j) {
                if (slot_offered[j] == 0) continue;
                std::printf(" slot%zu %d/%d", j + 1, slot_accepted[j], slot_offered[j]);
            }
            std::printf("\n");
        }
        if (print_tokens) {
            std::printf("tokens:");
            for (std::int32_t id : generated) std::printf(" %d", id);
            std::printf("\n");
        }
    } catch (const qwr::StartupError& e) {
        std::fprintf(stderr, "startup failed: %s\n", e.what());
        return e.exit_code();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bench failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
