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
#include <cstdlib>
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

    // ---- wide top-32 extraction ---------------------------------------------------
    {
        constexpr int rows = 2, vocab = 1024;  // 64 tiles x 16 values: per-tile top-16 is exact
        std::mt19937 rng(29);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        std::vector<float> logits(std::size_t(rows) * vocab);
        for (auto& v : logits) v = dist(rng);
        float* dl               = nullptr;
        unsigned long long* dws = nullptr;
        float* dv32             = nullptr;
        float* dv16             = nullptr;
        float* dv32b            = nullptr;
        std::int32_t* di32      = nullptr;
        std::int32_t* di16      = nullptr;
        std::int32_t* di32b     = nullptr;
        CHECK(hipMalloc(&dl, logits.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dws, qwr::kernels::dflash_topk_workspace_bytes()) == hipSuccess);
        CHECK(hipMalloc(&dv32, rows * 32 * 4) == hipSuccess);
        CHECK(hipMalloc(&di32, rows * 32 * 4) == hipSuccess);
        CHECK(hipMalloc(&dv16, rows * 16 * 4) == hipSuccess);
        CHECK(hipMalloc(&di16, rows * 16 * 4) == hipSuccess);
        CHECK(hipMalloc(&dv32b, rows * 32 * 4) == hipSuccess);
        CHECK(hipMalloc(&di32b, rows * 32 * 4) == hipSuccess);
        CHECK(hipMemcpy(dl, logits.data(), logits.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::dflash_topk32(dl, rows, vocab, nullptr, dws, dv32, di32, 32, nullptr);
        qwr::kernels::dflash_topk32(dl, rows, vocab, nullptr, dws, dv16, di16, 16, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<std::int32_t> ids32(std::size_t(rows) * 32), ids16(std::size_t(rows) * 16);
        CHECK(hipMemcpy(ids32.data(), di32, ids32.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(ids16.data(), di16, ids16.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (int r = 0; r < rows; ++r) {
            std::vector<int> order(vocab);
            for (int i = 0; i < vocab; ++i) order[std::size_t(i)] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const float va = logits[std::size_t(r) * vocab + a];
                const float vb = logits[std::size_t(r) * vocab + b];
                return va != vb ? va > vb : a < b;
            });
            for (int j = 0; j < 32; ++j) {
                if (ids32[std::size_t(r) * 32 + j] != order[std::size_t(j)]) {
                    std::printf("FAIL topk32 row %d pos %d got %d ref %d\n", r, j,
                                ids32[std::size_t(r) * 32 + j], order[std::size_t(j)]);
                    ++g_fail;
                    break;
                }
                if (j < 16 && ids16[std::size_t(r) * 16 + j] != ids32[std::size_t(r) * 32 + j]) {
                    std::printf("FAIL topk32 first-16 row %d pos %d differs from top-16\n", r, j);
                    ++g_fail;
                    break;
                }
            }
        }
        // The fused-head path enters at stage 2 with the same per-tile workspace; it must produce
        // the identical top-32 list.
        qwr::kernels::dflash_topk32_merge(dws, rows, qwr::kernels::kDflashTopkTiles, dv32b, di32b,
                                          nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<std::int32_t> ids32b(std::size_t(rows) * 32);
        CHECK(hipMemcpy(ids32b.data(), di32b, ids32b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (std::size_t i = 0; i < ids32b.size(); ++i) {
            if (ids32b[i] != ids32[i]) {
                std::printf("FAIL topk32_merge entry %zu got %d ref %d\n", i, ids32b[i], ids32[i]);
                ++g_fail;
                break;
            }
        }
        hipFree(dl); hipFree(dws); hipFree(dv32); hipFree(di32); hipFree(dv16); hipFree(di16);
        hipFree(dv32b); hipFree(di32b);
    }

    // ---- wide draft q: normalization, gate, point mass, support coverage ----------
    {
        constexpr int vocab = 64, rank = 256, slots = 2, sup = 32;
        std::mt19937 rng(31);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> predf(std::size_t(vocab) * rank), succf(std::size_t(vocab) * rank);
        for (auto& v : predf) v = dist(rng);
        for (auto& v : succf) v = dist(rng);
        auto predq = make_q8_0(predf, vocab, rank);
        auto succq = make_q8_0(succf, vocab, rank);
        // g = 0 makes the selector score exactly the candidate logit, so the CPU q reference is
        // softmax(topv / T) and the support-coverage check is independent of the codebooks.
        std::vector<float> g(std::size_t(slots) * rank, 0.0f);
        std::vector<float> topv(std::size_t(slots) * sup), topv16(std::size_t(slots) * 16);
        std::vector<std::int32_t> topi(std::size_t(slots) * sup), topi16(std::size_t(slots) * 16);
        for (int s = 0; s < slots; ++s) {
            for (int j = 0; j < sup; ++j) {
                topi[std::size_t(s) * sup + j] = (s * 32 + j) % vocab;
                topv[std::size_t(s) * sup + j] = 4.0f - 0.02f * float(j);  // sorted, shallow decay
                if (j < 16) {
                    topi16[std::size_t(s) * 16 + j] = topi[std::size_t(s) * sup + j];
                    topv16[std::size_t(s) * 16 + j] = topv[std::size_t(s) * sup + j];
                }
            }
        }
        std::uint8_t *dpred = nullptr, *dsucc = nullptr;
        float *dg = nullptr, *dtv = nullptr, *dtv16 = nullptr;
        std::int32_t *dti = nullptr, *dti16 = nullptr, *danchor = nullptr, *dfrontier = nullptr;
        std::int32_t *ddrafts = nullptr, *ddrafts16 = nullptr;
        std::uint32_t* dseq32 = nullptr;
        qwr::kernels::SamplingConfig* dcfg = nullptr;
        qwr::kernels::DFlashDraftProposal* dprops = nullptr;
        CHECK(hipMalloc(&dpred, predq.size()) == hipSuccess);
        CHECK(hipMalloc(&dsucc, succq.size()) == hipSuccess);
        CHECK(hipMalloc(&dg, g.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dtv, topv.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dtv16, topv16.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dti, topi.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&dti16, topi16.size() * 4) == hipSuccess);
        CHECK(hipMalloc(&danchor, 4) == hipSuccess);
        CHECK(hipMalloc(&dfrontier, 4) == hipSuccess);
        CHECK(hipMalloc(&dseq32, 4) == hipSuccess);
        CHECK(hipMalloc(&dcfg, sizeof(qwr::kernels::SamplingConfig)) == hipSuccess);
        CHECK(hipMalloc(&ddrafts, slots * 4) == hipSuccess);
        CHECK(hipMalloc(&ddrafts16, slots * 4) == hipSuccess);
        CHECK(hipMalloc(&dprops, slots * sizeof(qwr::kernels::DFlashDraftProposal)) == hipSuccess);
        CHECK(hipMemcpy(dpred, predq.data(), predq.size(), hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dsucc, succq.data(), succq.size(), hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dg, g.data(), g.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dtv, topv.data(), topv.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dtv16, topv16.data(), topv16.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dti, topi.data(), topi.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dti16, topi16.data(), topi16.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        const std::int32_t anchor = 3, frontier = 100;
        const std::uint32_t seq = 1;
        CHECK(hipMemcpy(danchor, &anchor, 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dfrontier, &frontier, 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(dseq32, &seq, 4, hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::DFMat pm{dpred, qwr::kernels::DFType::Q8_0, vocab, rank,
                               34 * (rank / 32), nullptr, nullptr};
        qwr::kernels::DFMat sm{dsucc, qwr::kernels::DFType::Q8_0, vocab, rank,
                               34 * (rank / 32), nullptr, nullptr};
        qwr::kernels::SamplingConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.seed        = 42;
        CHECK(hipMemcpy(dcfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice) == hipSuccess);
#ifdef _WIN32
        _putenv_s("QWR_DFLASH_DRAFT_TOPK", "1");
#else
        setenv("QWR_DFLASH_DRAFT_TOPK", "1", 1);
#endif
        CHECK(qwr::kernels::dflash_draft_topk_support() == 32);
        qwr::kernels::dflash_select_candidates_topk(dtv, dti, sup, dg, pm, sm, danchor, dfrontier,
                                                    dseq32, dcfg, slots, ddrafts, dprops, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        std::vector<qwr::kernels::DFlashDraftProposal> prop(slots);
        std::vector<std::int32_t> drafts32(slots);
        CHECK(hipMemcpy(prop.data(), dprops, slots * sizeof(prop[0]), hipMemcpyDeviceToHost) ==
              hipSuccess);
        CHECK(hipMemcpy(drafts32.data(), ddrafts, slots * 4, hipMemcpyDeviceToHost) == hipSuccess);
        for (int s = 0; s < slots; ++s) {
            CHECK(prop[std::size_t(s)].n == 32);
            double sum = 0.0;
            for (int c = 0; c < prop[std::size_t(s)].n; ++c) {
                const float pr = prop[std::size_t(s)].probs[c];
                if (!(pr >= 0.0f)) { std::printf("FAIL wide q negative prob\n"); ++g_fail; }
                sum += double(pr);
                if (c > 0 && prop[std::size_t(s)].probs[c] > prop[std::size_t(s)].probs[c - 1] + 1e-7f) {
                    std::printf("FAIL wide q not descending at slot %d pos %d\n", s, c);
                    ++g_fail;
                }
                for (int k = 0; k < c; ++k) {
                    if (prop[std::size_t(s)].ids[k] == prop[std::size_t(s)].ids[c]) {
                        std::printf("FAIL wide q duplicate id at slot %d\n", s);
                        ++g_fail;
                    }
                }
            }
            if (std::fabs(sum - 1.0) > 2e-5) {
                std::printf("FAIL wide q normalization slot %d: sum %.8f\n", s, sum);
                ++g_fail;
            }
            // CPU reference q = softmax(candidate score / T) with the codebook term equal to zero.
            double mx = -1e30, z = 0.0;
            for (int j = 0; j < sup; ++j) mx = std::max(mx, double(topv[std::size_t(s) * sup + j]));
            for (int j = 0; j < sup; ++j) z += std::exp((double(topv[std::size_t(s) * sup + j]) - mx) /
                                                        double(cfg.temperature));
            for (int c = 0; c < prop[std::size_t(s)].n; ++c) {
                int j = -1;
                for (int k = 0; k < sup; ++k) {
                    if (topi[std::size_t(s) * sup + k] == prop[std::size_t(s)].ids[c]) { j = k; break; }
                }
                if (j < 0) { std::printf("FAIL wide q id outside support\n"); ++g_fail; continue; }
                const double ref = std::exp((double(topv[std::size_t(s) * sup + j]) - mx) /
                                            double(cfg.temperature)) / z;
                if (std::fabs(double(prop[std::size_t(s)].probs[c]) - ref) > 2e-5) {
                    std::printf("FAIL wide q prob slot %d pos %d got %.7f ref %.7f\n", s, c,
                                double(prop[std::size_t(s)].probs[c]), ref);
                    ++g_fail;
                }
            }
            // The drawn draft must be one of the exported support entries.
            bool found = false;
            for (int c = 0; c < prop[std::size_t(s)].n; ++c) {
                if (prop[std::size_t(s)].ids[c] == drafts32[std::size_t(s)] &&
                    prop[std::size_t(s)].probs[c] > 0.0f) {
                    found = true;
                }
            }
            CHECK(found);

            // Support coverage against a synthetic target that puts all of its mass on draft
            // ranks 16..31. The legacy 16-candidate q cannot propose those tokens at all; the
            // 32-candidate q covers the full target mass (coverage) and accepts its share of it.
            std::vector<double> tl(vocab, -10.0), p(vocab, 0.0);
            for (int j = 0; j < sup; ++j) {
                tl[std::size_t(topi[std::size_t(s) * sup + j])] = (j < 16) ? -3.0 : 3.0;
            }
            double pmx = -1e30, pz = 0.0;
            for (double v : tl) pmx = std::max(pmx, v);
            for (int v = 0; v < vocab; ++v) p[std::size_t(v)] = std::exp(tl[std::size_t(v)] - pmx);
            for (double v : p) pz += v;
            for (double& v : p) v /= pz;
            double cov32 = 0.0, cov16 = 0.0, alpha32 = 0.0, alpha16 = 0.0;
            for (int c = 0; c < prop[std::size_t(s)].n; ++c) {
                cov32 += p[std::size_t(prop[std::size_t(s)].ids[c])];
                alpha32 += std::min(p[std::size_t(prop[std::size_t(s)].ids[c])],
                                    double(prop[std::size_t(s)].probs[c]));
            }
            double mx16 = -1e30, z16 = 0.0;
            for (int j = 0; j < 16; ++j) mx16 = std::max(mx16, double(topv16[std::size_t(s) * 16 + j]));
            for (int j = 0; j < 16; ++j) {
                z16 += std::exp((double(topv16[std::size_t(s) * 16 + j]) - mx16) /
                                double(cfg.temperature));
            }
            for (int j = 0; j < 16; ++j) {
                const double qj = std::exp((double(topv16[std::size_t(s) * 16 + j]) - mx16) /
                                           double(cfg.temperature)) / z16;
                const std::int32_t id = topi16[std::size_t(s) * 16 + j];
                cov16 += p[std::size_t(id)];
                alpha16 += std::min(p[std::size_t(id)], qj);
            }
            if (!(cov32 > 0.99 && cov16 < 0.6 && alpha32 > 0.35 && alpha16 < 0.01)) {
                std::printf("FAIL support coverage slot %d cov32 %.4f cov16 %.4f a32 %.4f a16 %.4f\n",
                            s, cov32, cov16, alpha32, alpha16);
                ++g_fail;
            }
        }

        // Gate off: a 32-wide candidate list still scores only the first 16 and must reproduce the
        // legacy sampled draft stream exactly.
#ifdef _WIN32
        _putenv_s("QWR_DFLASH_DRAFT_TOPK", "0");
#else
        setenv("QWR_DFLASH_DRAFT_TOPK", "0", 1);
#endif
        CHECK(qwr::kernels::dflash_draft_topk_support() == 16);
        qwr::kernels::dflash_select_candidates_topk(dtv, dti, sup, dg, pm, sm, danchor, dfrontier,
                                                    dseq32, dcfg, slots, ddrafts, dprops, nullptr);
        qwr::kernels::dflash_select_candidates(dtv16, dti16, dg, pm, sm, danchor, dfrontier, dseq32,
                                               dcfg, slots, ddrafts16, nullptr, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        CHECK(hipMemcpy(prop.data(), dprops, slots * sizeof(prop[0]), hipMemcpyDeviceToHost) ==
              hipSuccess);
        std::vector<std::int32_t> drafts_off(slots), drafts_legacy(slots);
        CHECK(hipMemcpy(drafts_off.data(), ddrafts, slots * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(drafts_legacy.data(), ddrafts16, slots * 4, hipMemcpyDeviceToHost) ==
              hipSuccess);
        for (int s = 0; s < slots; ++s) {
            CHECK(prop[std::size_t(s)].n == 16);
            CHECK(drafts_off[std::size_t(s)] == drafts_legacy[std::size_t(s)]);
        }

        // Greedy: the 32-wide walk scores the native top-16 prefix, emits an explicit point mass,
        // and must reproduce the legacy greedy drafts exactly.
#ifdef _WIN32
        _putenv_s("QWR_DFLASH_DRAFT_TOPK", "1");
#else
        setenv("QWR_DFLASH_DRAFT_TOPK", "1", 1);
#endif
        cfg.temperature = 0.0f;
        CHECK(hipMemcpy(dcfg, &cfg, sizeof(cfg), hipMemcpyHostToDevice) == hipSuccess);
        qwr::kernels::dflash_select_candidates_topk(dtv, dti, sup, dg, pm, sm, danchor, dfrontier,
                                                    dseq32, dcfg, slots, ddrafts, dprops, nullptr);
        qwr::kernels::dflash_select_candidates(dtv16, dti16, dg, pm, sm, danchor, dfrontier, dseq32,
                                               dcfg, slots, ddrafts16, nullptr, nullptr);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        CHECK(hipMemcpy(prop.data(), dprops, slots * sizeof(prop[0]), hipMemcpyDeviceToHost) ==
              hipSuccess);
        CHECK(hipMemcpy(drafts_off.data(), ddrafts, slots * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(drafts_legacy.data(), ddrafts16, slots * 4, hipMemcpyDeviceToHost) ==
              hipSuccess);
        for (int s = 0; s < slots; ++s) {
            CHECK(drafts_off[std::size_t(s)] == drafts_legacy[std::size_t(s)]);
            CHECK(prop[std::size_t(s)].n == 1);
            CHECK(prop[std::size_t(s)].probs[0] == 1.0f);
            CHECK(prop[std::size_t(s)].ids[0] == drafts_off[std::size_t(s)]);
        }
#ifdef _WIN32
        _putenv_s("QWR_DFLASH_DRAFT_TOPK", "");
#else
        unsetenv("QWR_DFLASH_DRAFT_TOPK");
#endif
        hipFree(dpred); hipFree(dsucc); hipFree(dg); hipFree(dtv); hipFree(dtv16); hipFree(dti);
        hipFree(dti16); hipFree(danchor); hipFree(dfrontier); hipFree(dseq32); hipFree(dcfg);
        hipFree(ddrafts); hipFree(ddrafts16); hipFree(dprops);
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
