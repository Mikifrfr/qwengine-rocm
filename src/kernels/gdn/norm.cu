// GDN gating launcher and the gated output norm (qwen4exp `ssm_norm` + `ssm_z` gate).

#include "kernels/gdn/gating.cuh"
#include "kernels/gdn/gdn.h"

#include "core/device.h"
#include "kernels/gdn/common.cuh"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

using namespace gdn;  // geometry, bf16 / math helpers of this area

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

constexpr int kNormWarps = 8;  // one wave per (token, value head)

// One wave per (token, value head); each lane owns 4 consecutive dims.
static __global__ void __launch_bounds__(kNormWarps* gdn::kWaveSize)
    gdn_out_norm_kernel(const hip_bfloat16* __restrict__ core, const hip_bfloat16* __restrict__ z,
                        std::int64_t z_ld, const float* __restrict__ w,
                        hip_bfloat16* __restrict__ out, std::int64_t rows) {
    pdl_trigger();
    const int lane         = static_cast<int>(threadIdx.x) & (gdn::kWaveSize - 1);
    const std::int64_t row =
        static_cast<std::int64_t>(blockIdx.x) * kNormWarps + threadIdx.x / gdn::kWaveSize;
    if (row >= rows) return;
    const std::int64_t t = row / gdn_dims::kValueHeads;
    const std::int64_t h = row - t * gdn_dims::kValueHeads;
    const int d          = lane * 4;

    const std::int64_t core_offset = t * gdn_dims::kValueDim + h * gdn_dims::kHeadDim + d;
    const float4 weight            = load_vec<float4>(w + d);
    pdl_wait();
    const float c0 = bf16_to_f32(pdl_coherent(core)[core_offset + 0]);
    const float c1 = bf16_to_f32(pdl_coherent(core)[core_offset + 1]);
    const float c2 = bf16_to_f32(pdl_coherent(core)[core_offset + 2]);
    const float c3 = bf16_to_f32(pdl_coherent(core)[core_offset + 3]);
    const float z0 = bf16_to_f32(pdl_coherent(z)[t * z_ld + h * gdn_dims::kHeadDim + d + 0]);
    const float z1 = bf16_to_f32(pdl_coherent(z)[t * z_ld + h * gdn_dims::kHeadDim + d + 1]);
    const float z2 = bf16_to_f32(pdl_coherent(z)[t * z_ld + h * gdn_dims::kHeadDim + d + 2]);
    const float z3 = bf16_to_f32(pdl_coherent(z)[t * z_ld + h * gdn_dims::kHeadDim + d + 3]);

    float sum = c0 * c0;
    sum       = fmaf(c1, c1, sum);
    sum       = fmaf(c2, c2, sum);
    sum       = fmaf(c3, c3, sum);
    sum       = gdn::warp_sum(sum);
    const float inv = rsqrtf(sum * (1.0f / gdn_dims::kHeadDim) + dims::kRmsEps);

    const auto gated = [&](float c, float wd, float zv) {
        const float n = round_bf16(c * inv);
        return n * wd * sigmoid(zv);
    };
    out[core_offset + 0] = to_bf16(gated(c0, weight.x, z0));
    out[core_offset + 1] = to_bf16(gated(c1, weight.y, z1));
    out[core_offset + 2] = to_bf16(gated(c2, weight.z, z2));
    out[core_offset + 3] = to_bf16(gated(c3, weight.w, z3));
}

}  // namespace

void gdn_gating(const float* ab, const float* ssm_a, const float* dt_bias, float* g, float* beta,
                std::int32_t tokens, hipStream_t stream) {
    constexpr const char* kOp = "gdn_gating";
    require(aligned(ab, 4) && aligned(ssm_a, 4) && aligned(dt_bias, 4) && aligned(g, 4) &&
                aligned(beta, 4),
            kOp, "invalid tensor pointer");
    require(tokens >= 1, kOp, "tokens must be positive");
    constexpr int kThreads = 256;
    const std::int64_t n   = static_cast<std::int64_t>(tokens) * gdn_dims::kValueHeads;
    gdn::gating_kernel<<<dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads)), dim3(kThreads),
                         0, stream>>>(ab, ssm_a, dt_bias, g, beta, n);
    QWR_HIP_CHECK(hipGetLastError());
}

void gdn_out_norm(const hip_bfloat16* core, const hip_bfloat16* z, std::int32_t z_ld,
                  const float* w, hip_bfloat16* out, std::int32_t tokens, hipStream_t stream) {
    constexpr const char* kOp = "gdn_out_norm";
    require(aligned(core, 16) && aligned(z, 16) && aligned(w, 16) && aligned(out, 16), kOp,
            "invalid tensor pointer");
    require(z_ld >= gdn_dims::kValueDim && z_ld % 4 == 0, kOp, "invalid z row stride");
    require(tokens >= 1, kOp, "tokens must be positive");
    const std::int64_t rows = static_cast<std::int64_t>(tokens) * gdn_dims::kValueHeads;
    gdn_out_norm_kernel<<<dim3(static_cast<unsigned>((rows + kNormWarps - 1) / kNormWarps)),
                               dim3(kNormWarps * gdn::kWaveSize), 0, stream>>>(
        core, z, std::int64_t(z_ld), w, out, rows);
    QWR_HIP_CHECK(hipGetLastError());
}

}  // namespace qwr::kernels
