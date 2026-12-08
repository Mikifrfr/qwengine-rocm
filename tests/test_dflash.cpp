// QR6 DFlash2 kernel test: exact 2-stage top-16, fused selector walk, dynamic conv, and the
// self-contained Q8_0/Q4_K mat-vec path used by the drafter. Skips GPU-heavy checks when no
// device is present.
#include "kernels/dflash/dflash.h"
#include "kernels/dflash/dflash_weights.h"
#include "kernels/common/gpu_types.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>

namespace {
int g_fail = 0;
#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

hip_bfloat16 bf(float v) { return qwr::kernels::float_to_bf16(v); }
float bff(hip_bfloat16 v) { return qwr::kernels::bf16_to_float(v); }

std::vector<std::uint8_t> make_q8_0(const std::vector<float>& rows, int n, int k) {
    std::vector<std::uint8_t> out(std::size_t(n) * (k / 32) * 34);
    std::size_t at = 0;
    for (int r = 0; r < n; ++r) {
        for (int b = 0; b < k / 32; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(rows[std::size_t(r) * k + b * 32 + j]));
            const float d = amax / 127.0f;
            const __half hd = __float2half(d == 0.0f ? 1.0f : d);
            std::memcpy(&out[at], &hd, 2);
            for (int j = 0; j < 32; ++j) {
                const int q = int(std::lround(rows[std::size_t(r) * k + b * 32 + j] / (d == 0.0f ? 1.0f : d)));
                out[at + 2 + j] = std::uint8_t(std::int8_t(std::clamp(q, -127, 127)));
            }
            at += 34;
        }
    }
    return out;
}

float cpu_q8_dot(const std::vector<std::uint8_t>& w, int row, int k, const std::vector<float>& x) {
    float acc = 0.0f;
    for (int b = 0; b < k / 32; ++b) {
        const std::uint8_t* p = w.data() + (std::size_t(row) * (k / 32) + b) * 34;
        __half hd;
        std::memcpy(&hd, p, 2);
        const float d = __half2float(hd);
        for (int j = 0; j < 32; ++j) {
            acc += d * float(std::int8_t(p[2 + j])) * x[b * 32 + j];
        }
    }
    return acc;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count == 0) {
        std::printf("[dflash] no HIP device; kernel checks skipped\n");
        return 0;
    }

    CHECK(qwr::kernels::dflash_row_bytes(qwr::kernels::DFType::Q8_0, 64) == 2 * 34);
    CHECK(qwr::kernels::dflash_row_bytes(qwr::kernels::DFType::Q4_K, 256) == 144);
    CHECK(qwr::kernels::dflash_row_bytes(qwr::kernels::DFType::Q5_K, 256) == 176);
    CHECK(qwr::kernels::dflash_row_bytes(qwr::kernels::DFType::BF16, 32) == 64);

    // ---- Q8_0 GEMV ----------------------------------------------------------------
    {
        constexpr int n = 4, k = 64;
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> wf(std::size_t(n) * k), xf(k);
        for (auto& v : wf) v = dist(rng);
        for (auto& v : xf) v = dist(rng);
        auto q = make_q8_0(wf, n, k);
        std::uint8_t* dw = nullptr;
        hip_bfloat16* dx = nullptr;
        float* dout = nullptr;
        CHECK(hipMalloc(&dw, q.size()) == hipSuccess);
        CHECK(hipMalloc(&dx, k * sizeof(hip_bfloat16)) == hipSuccess);
        CHECK(hipMalloc(&dout, n * sizeof(float)) == hipSuccess);
        CHECK(hipMemcpy(dw, q.data(), q.size(), hipMemcpyHostToDevice) == hipSuccess);
        std::vector<hip_bfloat16> xb(k);
        std::vector<float> xref(k);
        for (int i = 0; i < k; ++i) {
            xb[std::size_t(i)]  = bf(xf[std::size_t(i)]);
            xref[std::size_t(i)] = bff(xb[std::size_t(i)]);
        }
        CHECK(hipMemcpy(dx, xb.data(), k * sizeof(hip_bfloat16), hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::DFMat m{dw, qwr::kernels::DFType::Q8_0, n, k, 2 * 34, nullptr, nullptr};
        qwr::kernels::dflash_gemv(m, dx, 1, dout, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<float> got(n);
        CHECK(hipMemcpy(got.data(), dout, n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        for (int r = 0; r < n; ++r) {
            const float ref = cpu_q8_dot(q, r, k, xref);
            if (std::fabs(got[std::size_t(r)] - ref) > 1e-3f * std::max(1.0f, std::fabs(ref))) {
                std::printf("FAIL q8 gemv row %d got %.6f ref %.6f\n", r, got[std::size_t(r)], ref);
                ++g_fail;
            }
        }
        hipFree(dw); hipFree(dx); hipFree(dout);
    }

    // ---- exact top-16 -------------------------------------------------------------
    {
        constexpr int rows = 2, vocab = 1000;
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        std::vector<float> logits(std::size_t(rows) * vocab);
        for (auto& v : logits) v = dist(rng);
        float* dl = nullptr;
        float* dvals = nullptr;
        std::int32_t* dids = nullptr;
        unsigned long long* dws = nullptr;
        CHECK(hipMalloc(&dl, logits.size() * sizeof(float)) == hipSuccess);
        CHECK(hipMalloc(&dvals, rows * 16 * sizeof(float)) == hipSuccess);
        CHECK(hipMalloc(&dids, rows * 16 * sizeof(std::int32_t)) == hipSuccess);
        CHECK(hipMalloc(&dws, qwr::kernels::dflash_topk_workspace_bytes()) == hipSuccess);
        CHECK(hipMemcpy(dl, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::dflash_topk16(dl, rows, vocab, nullptr, dws, dvals, dids, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<std::int32_t> ids(std::size_t(rows) * 16);
        std::vector<float> vals(std::size_t(rows) * 16);
        CHECK(hipMemcpy(ids.data(), dids, ids.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(vals.data(), dvals, vals.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (int r = 0; r < rows; ++r) {
            std::vector<std::int32_t> order(vocab);
            for (int i = 0; i < vocab; ++i) order[std::size_t(i)] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const float va = logits[std::size_t(r) * vocab + a];
                const float vb = logits[std::size_t(r) * vocab + b];
                return va != vb ? va > vb : a < b;
            });
            for (int j = 0; j < 16; ++j) {
                if (ids[std::size_t(r) * 16 + j] != order[std::size_t(j)]) {
                    std::printf("FAIL topk row %d pos %d got %d ref %d\n", r, j,
                                ids[std::size_t(r) * 16 + j], order[std::size_t(j)]);
                    ++g_fail;
                    break;
                }
            }
        }
        hipFree(dl); hipFree(dvals); hipFree(dids); hipFree(dws);
    }

    // ---- dynamic grouped conv -----------------------------------------------------
    {
        constexpr int B = 2;
        std::vector<hip_bfloat16> x(B * 2048), proj(B * 512), base(4 * 2048), y(B * 2048);
        for (int i = 0; i < B * 2048; ++i) x[std::size_t(i)] = bf(0.01f * float((i * 7) % 31));
        for (int i = 0; i < B * 512; ++i) proj[std::size_t(i)] = bf(0.001f * float((i * 3) % 17));
        for (int i = 0; i < 4 * 2048; ++i) base[std::size_t(i)] = bf(0.002f * float((i * 5) % 13));
        hip_bfloat16 *dx = nullptr, *dp = nullptr, *db = nullptr, *dy = nullptr;
        CHECK(hipMalloc(&dx, x.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&dp, proj.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&db, base.size() * 2) == hipSuccess);
        CHECK(hipMalloc(&dy, y.size() * 2) == hipSuccess);
        CHECK(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dp, proj.data(), proj.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(db, base.data(), base.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::dflash_conv_prepare(dx, dp, db, B, dy, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        CHECK(hipMemcpy(y.data(), dy, y.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
        for (int t = 0; t < B; ++t) {
            for (int c = 0; c < 2048; ++c) {
                const int g = c / 16;
                const float d0 = bff(proj[std::size_t(t) * 512 + g]);
                const float d1 = bff(proj[std::size_t(t) * 512 + 128 + g]);
                float ref = (bff(base[std::size_t(c)]) + d0) * bff(x[std::size_t(t) * 2048 + c]);
                if (t >= 1) {
                    ref += (bff(base[2048 + c]) + d1) * bff(x[std::size_t(t - 1) * 2048 + c]);
                }
                const float got = bff(y[std::size_t(t) * 2048 + c]);
                if (std::fabs(got - ref) > 1e-3f) {
                    std::printf("FAIL conv t=%d c=%d got %.6f ref %.6f\n", t, c, got, ref);
                    ++g_fail;
                    break;
                }
            }
        }
        hipFree(dx); hipFree(dp); hipFree(db); hipFree(dy);
    }

    // ---- selector walk ------------------------------------------------------------
    {
        constexpr int vocab = 64, rank = 256, slots = 3;
        std::mt19937 rng(19);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> predf(std::size_t(vocab) * rank), succf(std::size_t(vocab) * rank);
        for (auto& v : predf) v = dist(rng);
        for (auto& v : succf) v = dist(rng);
        auto predq = make_q8_0(predf, vocab, rank);
        auto succq = make_q8_0(succf, vocab, rank);
        std::vector<float> g(std::size_t(slots) * rank);
        for (auto& v : g) v = dist(rng);
        std::vector<float> topv(std::size_t(slots) * 16);
        std::vector<std::int32_t> topi(std::size_t(slots) * 16);
        for (int s = 0; s < slots; ++s) {
            for (int j = 0; j < 16; ++j) {
                topi[std::size_t(s) * 16 + j] = int((s * 16 + j) % vocab);
                topv[std::size_t(s) * 16 + j] = dist(rng);
            }
        }
        std::uint8_t *dpred = nullptr, *dsucc = nullptr;
        float *dg = nullptr, *dtv = nullptr;
        std::int32_t *danchor = nullptr, *dfrontier = nullptr;
        std::int32_t *dti = nullptr, *ddrafts = nullptr;
        std::uint32_t* dseq32 = nullptr;
        qwr::kernels::SamplingConfig* dcfg = nullptr;
        qwr::kernels::DraftDistribution* ddists = nullptr;
        CHECK(hipMalloc(&dpred, predq.size()) == hipSuccess);
        CHECK(hipMalloc(&dsucc, succq.size()) == hipSuccess);
        CHECK(hipMalloc(&dg, g.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dtv, topv.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dti, topi.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&ddrafts, slots * 4) == hipSuccess);
        CHECK(hipMalloc(&danchor, 4) == hipSuccess);
        CHECK(hipMalloc(&dfrontier, 4) == hipSuccess);
        CHECK(hipMalloc(&dseq32, 4) == hipSuccess);
        CHECK(hipMalloc(&dcfg, sizeof(qwr::kernels::SamplingConfig)) == hipSuccess);
        CHECK(hipMalloc(&ddists, slots * sizeof(qwr::kernels::DraftDistribution)) == hipSuccess);
        CHECK(hipMemcpy(dpred, predq.data(), predq.size(), hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dsucc, succq.data(), succq.size(), hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dg, g.data(), g.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dtv, topv.data(), topv.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dti, topi.data(), topi.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        const std::int32_t anchor = 3;
        const std::int32_t frontier = 100;
        const std::uint32_t seq = 1;
        CHECK(hipMemcpy(danchor, &anchor, 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dfrontier, &frontier, 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dseq32, &seq, 4, hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::SamplingConfig cfg{};
        cfg.temperature = 0.0f;
        cfg.seed = 42;
        CHECK(hipMemcpy(dcfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::DFMat pm{dpred, qwr::kernels::DFType::Q8_0, vocab, rank, 34 * (rank / 32), nullptr, nullptr};
        qwr::kernels::DFMat sm{dsucc, qwr::kernels::DFType::Q8_0, vocab, rank, 34 * (rank / 32), nullptr, nullptr};
        qwr::kernels::dflash_select_candidates(dtv, dti, dg, pm, sm, danchor, dfrontier, dseq32, dcfg,
                                              slots, ddrafts, ddists, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<std::int32_t> drafts(slots);
        CHECK(hipMemcpy(drafts.data(), ddrafts, slots * 4, hipMemcpyDeviceToHost) == hipSuccess);
        // CPU reference: same greedy walk over dequantized codebooks.
        auto deq = [](const std::vector<std::uint8_t>& w, int row, int r) {
            const int b = r / 32, j = r % 32;
            const std::uint8_t* p = w.data() + (std::size_t(row) * (256 / 32) + b) * 34;
            __half hd; std::memcpy(&hd, p, 2);
            return __half2float(hd) * float(std::int8_t(p[2 + j]));
        };
        int pred = anchor;
        bool ok = true;
        for (int s = 0; s < slots; ++s) {
            int best = 0;
            float best_score = -INFINITY;
            for (int c = 0; c < 16; ++c) {
                const int cid = topi[std::size_t(s) * 16 + c];
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r)
                    dot += (deq(predq, pred, r) * g[std::size_t(s) * rank + r]) * deq(succq, cid, r);
                const float sc = topv[std::size_t(s) * 16 + c] + dot;
                if (sc > best_score) { best_score = sc; best = c; }
            }
            pred = topi[std::size_t(s) * 16 + best];
            if (drafts[std::size_t(s)] != pred) {
                std::printf("FAIL selector slot %d got %d ref %d\n", s, drafts[std::size_t(s)], pred);
                ok = false;
            }
        }
        if (!ok) ++g_fail;
        hipFree(dpred); hipFree(dsucc); hipFree(dg); hipFree(dtv); hipFree(dti);
        hipFree(ddrafts); hipFree(danchor); hipFree(dfrontier); hipFree(dseq32); hipFree(dcfg); hipFree(ddists);
    }

    // ---- optional GGUF bind -------------------------------------------------------
    {
        const std::filesystem::path path =
            std::filesystem::path(QWR_MODELS_DIR) / "dflash2" / "dflash2-Qwen4-35B-A3B-Q8_0.gguf";
        if (std::filesystem::exists(path)) {
            auto file = qwr::io::GgufFile::open(path);
            auto w    = qwr::kernels::DFlashWeights::load(file, nullptr);
            CHECK(w.loaded());
            CHECK(w.config().num_layers == 5);
            CHECK(w.tap_slot_for_layer(20) == 0);
            CHECK(w.tap_slot_for_layer(36) == 4);
            CHECK(w.layer(0).q_proj.k == 2048 && w.layer(0).q_proj.n == 2048);
            CHECK(w.layer(0).gate_proj.n == 6144);
            CHECK(w.selector().predecessor_codebook.n == 248320);
            std::printf("[dflash] bound dflash2 GGUF: %.1f MiB\n",
                        double(w.vram_bytes()) / (1024.0 * 1024.0));
        } else {
            std::printf("[dflash] %s not present; GGUF bind skipped\n", path.string().c_str());
        }
    }

    if (g_fail == 0) std::printf("[dflash] PASS\n");
    return g_fail == 0 ? 0 : 1;
}
