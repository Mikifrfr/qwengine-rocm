// qwengine-rocm-bench: prefill/decode benchmark over ModelRuntime + StepRunner.
//
// It never starts a server and never touches :8091. Raw token ids are used, so the tokenizer pack
// is not required.
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gr/gr.h"
#include "model/runtime.h"
#include "model/step_graph.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <hip/hip_runtime.h>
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
}  // namespace

int main(int argc, char** argv) {
    qwr::model::RuntimeOptions ro;
    std::int32_t prompt_tokens = 512;
    std::int32_t gen_tokens    = 128;
    bool use_graphs            = true;
    bool dflash                = false;
    bool print_tokens          = false;
    bool trace                 = false;
    bool bench_head            = false;
    bool micro                 = false;
    bool micro_mem             = false;
    std::int32_t force_drafts  = 0;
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
        } else if (a == "--micro-mem") {
            micro_mem = true;
        } else if (a == "--force-drafts") {
            force_drafts = std::atoi(arg_value(argc, argv, i, a.c_str()).c_str());
        } else if (a == "--models") {
            model_dir = arg_value(argc, argv, i, a.c_str());
        } else if (a == "-h" || a == "--help") {
            std::printf("usage: qwengine-rocm-bench -m MODEL.gguf [--ple E.gguf] [--dflash D.gguf]\n"
                        "       qwengine-rocm-bench --exl3 EXL3_DIR --ple E.gguf [--gguf SHARD1]\n"
                        "  -p prompt_tokens -n gen_tokens --ctx N --prefill-chunk N --no-graph\n");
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
    try {
        qwr::model::ModelRuntime rt(ro);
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
        if (micro) {
            if (!rt.has_exl3()) {
                std::fprintf(stderr, "--micro requires --exl3\n");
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
            for (const auto& c : cases) {
                if (c.head) {
                    for (std::int32_t T : {1, 2, 8, 16}) run(c, T);
                } else {
                    for (std::int32_t T : {1, 2, 8, 16, 64, 128, 512}) run(c, T);
                }
            }
            return 0;
        }
        qwr::model::StepRunner runner(rt, use_graphs, /*mtp=*/false, /*diag=*/false, dflash);
        runner.warmup_graphs();
        qwr::kernels::SamplingConfig sampling{};
        sampling.temperature = 0.0f;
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
        const double t1             = now_s();
        while (done < gen_tokens) {
            std::span<const std::int32_t> drafts;
            if (force_drafts > 0) {
                const int k = std::min<int>(force_drafts, gen_tokens - done);
                std::fill(forced.begin(), forced.begin() + k, anchor);
                drafts = std::span<const std::int32_t>(forced.data(), std::size_t(k));
            } else if (dflash && step.mtp_count > 0) {
                const int k = std::min<int>(step.mtp_count, gen_tokens - done);
                if (k > 0) drafts = std::span<const std::int32_t>(step.mtp_drafts, std::size_t(k));
            }
            step = runner.step(anchor, drafts, !drafts.empty() && force_drafts == 0);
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
