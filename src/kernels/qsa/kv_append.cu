// Paged KV append for the QSA layers: Q4_0 packing (GGML block_q4_0 layout, optional fixed
// normalized Hadamard) or a plain BF16 copy for validation. Port of
// ext/qwengine/src/kernels/qsa/kv_append.cu to HIP/gfx1101.
//
// One wave owns one (token, KV head) row of both planes. Lane l holds dims l + 32 r, which is
// exactly the nibble assignment of the GGML Q4_0 block: block b covers dims [32 b, 32 b + 32) and
// the nibble for dim 32 b + j comes from lane j (low) and lane j + 16 (high), so the 16 packed
// bytes of a block are written by 16 lanes with one shuffle.
#include "kernels/qsa/qsa.h"

#include "kernels/qsa/qsa_common.cuh"

#include <cstdint>
#include <stdexcept>

namespace qwr::kernels {
namespace {

using namespace qsa_detail;

constexpr int kWarps        = 8;
constexpr int kElemsPerLane = kQsaHeadDim / kWarpSize;  // 8

// Quantizes one 256-wide row held as dims (lane + 32 r) into the 144-byte (8 block) Q4_0 row.
template <bool Hadamard>
__device__ __forceinline__ void quantize_q4_0_row(const float (&source)[kElemsPerLane], int lane,
                                                  unsigned char* row) {
    float values[kElemsPerLane];
#pragma unroll
    for (int r = 0; r < kElemsPerLane; ++r) values[r] = source[r];
    if constexpr (Hadamard) normalized_hadamard_d256_inplace(values, lane);

#pragma unroll
    for (int block = 0; block < kQ4_0HeadBlocks; ++block) {
        // GGML uses the signed value with the largest magnitude: d = max / -8. The butterfly is a
        // total order on (|x|, x) so every lane agrees on d (and on the codes) even when the block
        // contains an exact +x / -x pair, which a plain magnitude compare would resolve per lane.
        float amax = fabsf(values[block]);
        float vmax = values[block];
#pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            const float peer_amax = __shfl_xor_sync(kFullWarpMask, amax, offset);
            const float peer_vmax = __shfl_xor_sync(kFullWarpMask, vmax, offset);
            if (peer_amax > amax || (peer_amax == amax && peer_vmax > vmax)) {
                amax = peer_amax;
                vmax = peer_vmax;
            }
        }
        const float d  = vmax / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        if (lane == block) {
            __half scale = __float2half_rn(d);
            unsigned short bits;
            __builtin_memcpy(&bits, &scale, sizeof(bits));
            __builtin_memcpy(row + block * kQ4_0BlockBytes, &bits, sizeof(bits));
        }
        int code = static_cast<int>(__fmaf_rn(values[block], id, 8.5f));
        code     = min(code, 15);
        const int high = __shfl_sync(kFullWarpMask, code, lane ^ 16);
        if (lane < 16) {
            row[block * kQ4_0BlockBytes + 2 + lane] = static_cast<unsigned char>(code | (high << 4));
        }
    }
}

template <bool Hadamard>
__device__ __forceinline__ void append_q4_0(const hip_bfloat16* __restrict__ k,
                                            const hip_bfloat16* __restrict__ v, std::int64_t v_ld,
                                            const std::int32_t* __restrict__ positions,
                                            const QsaKvCache& cache, std::int32_t tokens,
                                            unsigned char* scratch, int warp, int lane) {
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * kQsaKvHeads) return;
    const int kv_head  = unit % kQsaKvHeads;
    const int token    = unit / kQsaKvHeads;
    const int position = positions[token];

    const hip_bfloat16* k_row =
        k + (static_cast<std::int64_t>(token) * kQsaKvHeads + kv_head) * kQsaHeadDim;
    const hip_bfloat16* v_row = v + static_cast<std::int64_t>(token) * v_ld + kv_head * kQsaHeadDim;

    float values[kElemsPerLane];
#pragma unroll
    for (int r = 0; r < kElemsPerLane; ++r) values[r] = bf16_to_float(k_row[lane + kWarpSize * r]);
    unsigned char* row = scratch + warp * kQ4_0HeadBytes;
    quantize_q4_0_row<Hadamard>(values, lane, row);
    __syncwarp();
    unsigned char* dst = const_cast<unsigned char*>(kv_row(cache, kv_head, position, false));
    if (lane < kQ4_0HeadBytes / 16) {
        int4 packed;
        __builtin_memcpy(&packed, row + lane * 16, sizeof(packed));
        __builtin_memcpy(dst + lane * 16, &packed, sizeof(packed));
    }
    __syncwarp();

#pragma unroll
    for (int r = 0; r < kElemsPerLane; ++r) values[r] = bf16_to_float(v_row[lane + kWarpSize * r]);
    quantize_q4_0_row<Hadamard>(values, lane, row);
    __syncwarp();
    dst = const_cast<unsigned char*>(kv_row(cache, kv_head, position, true));
    if (lane < kQ4_0HeadBytes / 16) {
        int4 packed;
        __builtin_memcpy(&packed, row + lane * 16, sizeof(packed));
        __builtin_memcpy(dst + lane * 16, &packed, sizeof(packed));
    }
}

__device__ __forceinline__ void append_bf16(const hip_bfloat16* __restrict__ k,
                                            const hip_bfloat16* __restrict__ v, std::int64_t v_ld,
                                            const std::int32_t* __restrict__ positions,
                                            const QsaKvCache& cache, std::int32_t tokens, int warp,
                                            int lane) {
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * kQsaKvHeads) return;
    const int kv_head  = unit % kQsaKvHeads;
    const int token    = unit / kQsaKvHeads;
    const int position = positions[token];
    const hip_bfloat16* k_row =
        k + (static_cast<std::int64_t>(token) * kQsaKvHeads + kv_head) * kQsaHeadDim;
    const hip_bfloat16* v_row = v + static_cast<std::int64_t>(token) * v_ld + kv_head * kQsaHeadDim;
    int4 packed;
    __builtin_memcpy(&packed, k_row + lane * 8, sizeof(packed));
    __builtin_memcpy(const_cast<unsigned char*>(kv_row(cache, kv_head, position, false)) + lane * 16,
                     &packed, sizeof(packed));
    __builtin_memcpy(&packed, v_row + lane * 8, sizeof(packed));
    __builtin_memcpy(const_cast<unsigned char*>(kv_row(cache, kv_head, position, true)) + lane * 16,
                     &packed, sizeof(packed));
}

template <bool Hadamard>
__global__ __launch_bounds__(kWarps * 32) void qsa_kv_append_q4_0_kernel(
    const hip_bfloat16* __restrict__ k, const hip_bfloat16* __restrict__ v, std::int64_t v_ld,
    const std::int32_t* __restrict__ positions, QsaKvCache cache, std::int32_t tokens) {
    __shared__ __align__(16) unsigned char scratch[kWarps * kQ4_0HeadBytes];
    append_q4_0<Hadamard>(k, v, v_ld, positions, cache, tokens, scratch,
                          static_cast<int>(threadIdx.x) >> 5, static_cast<int>(threadIdx.x) & 31);
}

__global__ __launch_bounds__(kWarps * 32) void qsa_kv_append_bf16_kernel(
    const hip_bfloat16* __restrict__ k, const hip_bfloat16* __restrict__ v, std::int64_t v_ld,
    const std::int32_t* __restrict__ positions, QsaKvCache cache, std::int32_t tokens) {
    append_bf16(k, v, v_ld, positions, cache, tokens, static_cast<int>(threadIdx.x) >> 5,
                static_cast<int>(threadIdx.x) & 31);
}

}  // namespace

void qsa_kv_append(const QsaKvCache& cache, const hip_bfloat16* k, const hip_bfloat16* v,
                   std::int64_t v_ld, const std::int32_t* positions, std::int32_t tokens,
                   hipStream_t stream) {
    if (tokens <= 0) return;
    const int units = tokens * kQsaKvHeads;
    const int grid  = (units + kWarps - 1) / kWarps;
    switch (cache.format) {
    case KvFormat::Q4_0:
        if (cache.hadamard) {
            qsa_kv_append_q4_0_kernel<true><<<dim3(grid), dim3(kWarps * 32), 0, stream>>>(
                k, v, v_ld, positions, cache, tokens);
        } else {
            qsa_kv_append_q4_0_kernel<false><<<dim3(grid), dim3(kWarps * 32), 0, stream>>>(
                k, v, v_ld, positions, cache, tokens);
        }
        break;
    case KvFormat::BF16:
        qsa_kv_append_bf16_kernel<<<dim3(grid), dim3(kWarps * 32), 0, stream>>>(
            k, v, v_ld, positions, cache, tokens);
        break;
    default:
        throw std::invalid_argument("qsa_kv_append: the ROCm QSA path supports Q4_0 and BF16 only");
    }
}

void qsa_qk_norm_rope_kv_append(const QsaKvCache& cache, const hip_bfloat16* qkv,
                                const float* q_norm, const float* k_norm,
                                const std::int32_t* positions, std::int32_t tokens,
                                hip_bfloat16* q_out, hip_bfloat16* k_scratch, hipStream_t stream) {
    if (tokens <= 0) return;
    // Two launches: the norm/RoPE kernel already reads qkv in place and the append consumes its
    // output, so a fused variant would only save one dispatch for the Q4_0 path (the source port
    // fused it for K8V8, where K never materialized).
    qsa_qk_norm_rope(qkv, q_norm, k_norm, positions, tokens, q_out, k_scratch, stream);
    qsa_kv_append(cache, k_scratch, qkv + kQsaValueCol, kQsaQkvLd, positions, tokens, stream);
}

}  // namespace qwr::kernels
