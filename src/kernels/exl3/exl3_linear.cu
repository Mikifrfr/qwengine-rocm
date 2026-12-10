// EXL3 dense projections: wave32 GEMV for T = 1..8 and WMMA prefill for T > 8.
//
// Every weight tile is decoded exactly once and dotted against all rotated tokens of the step
// (T = 1..8), which is the whole point of the format at decode: 2.67 bpw means the weights are
// three times smaller than bf16, so the kernel is a pure bandwidth stream and the ALU work
// (multiply + lop3 + two half adds per weight) stays hidden behind it.
//
// Launch order per call:
//   T <= 8   rot_rows (H128(x*suh)) -> gemv (K slices, FP32 partials) -> out_had (sum + H128*svh
//            + epilogue)
//   T > 8    rot_rows -> gemm_prefill (16-token x 128-column tiles, WMMA, in-block output
//            transform, direct epilogue)
//
// The output transform must happen after a whole 128-wide row chunk is known, which is why the GEMV
// writes FP32 partials and a small second kernel finishes the row: H128 is 128 wide and a wave32
// GEMV tile is 16 wide.
#include "kernels/exl3/exl3.h"

#include "core/model_dims.h"
#include "kernels/common/math.cuh"
#include "kernels/common/mma_w32.cuh"
#include "kernels/common/top2.cuh"
#include "kernels/exl3/exl3_hadamard.cuh"
#include "kernels/exl3/exl3_mcg.cuh"
#include "kernels/linear/linear_output.cuh"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

using exl3::h_bits;
using exl3::kHad128Scale;
using exl3::lane_frags;
using exl3::u32;

constexpr int kGemvWarps        = 4;
constexpr int kGemvColsPerBlock = kGemvWarps * 16;  // 64 output columns per block
constexpr int kPrefillWarps     = 8;                // one 16-column tile each -> 128 columns
constexpr int kPrefillThreads   = kPrefillWarps * 32;

// GEMV geometry. Each CTA owns one 16-column output tile per warp and one k slice, so the two
// independent knobs are the column blocks (n / 64) and the number of k slices.
//
// The slice count has to satisfy three things at once: at least kGemvKneeCtas CTAs (the measured
// DRAM saturation knee: 15 CTAs = 147 GB/s, 32 = 338, 60 = 565, >= 120 = 580), no more than 8 slices
// unless the CTA count needs them, and at least kGemvMinKtPerSlice k tiles per warp. One kt is a
// 16 x 16 tile (256 B at 8 bits); a slice shorter than 16 of them cannot amortise the prologue or the
// fp32 partial plane it writes.
//
// The old rule ("clamp the slice count at 8") satisfied none of the last two for the two GR
// projections: n = 256 / k = 8192 got 32 CTAs at 338 GB/s, and n = 8192 / k = 256 got five slices of
// four 16-k-step quarters - the fifth wrote nothing, so out_had still summed its unwritten partial
// plane.
constexpr int kGemvTargetCtas    = 640;
constexpr int kGemvKneeCtas      = 128;
constexpr int kGemvMinKtPerSlice = 16;

// ------------------------------------------------------------------------------- epilogue plumbing
__device__ __forceinline__ void epi_store(const LinearEpilogueParams& ep, std::int32_t n,
                                          std::int32_t col, std::int32_t token, float v) {
    switch (ep.kind) {
    case LinearEpilogue::StoreBf16: {
        detail::OutBf16 o{static_cast<hip_bfloat16*>(ep.out), ep.out_ld > 0 ? ep.out_ld : n};
        o.store(col, token, v);
        break;
    }
    case LinearEpilogue::StoreF32: {
        detail::OutF32 o{static_cast<float*>(ep.out), ep.out_ld > 0 ? ep.out_ld : n};
        o.store(col, token, v);
        break;
    }
    case LinearEpilogue::GrWrite: {
        detail::OutGrWrite o{static_cast<float*>(ep.out), ep.inj, n};
        o.store(col, token, v);
        break;
    }
    default: break;
    }
}

// Four consecutive columns of one row, written as one 8-byte (bf16) or 16-byte (f32) store so a
// full wave covers 256/512 contiguous bytes of the output row.
__device__ __forceinline__ void epi_store4(const LinearEpilogueParams& ep, std::int32_t n,
                                           std::int32_t col, std::int32_t token,
                                           const float (&v)[4]) {
    switch (ep.kind) {
    case LinearEpilogue::StoreBf16: {
        const std::int32_t ld = ep.out_ld > 0 ? ep.out_ld : n;
        auto* dst = static_cast<hip_bfloat16*>(ep.out) + std::int64_t(token) * ld + col;
        const uint2 packed = make_uint2(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]));
        *reinterpret_cast<uint2*>(dst) = packed;
        break;
    }
    case LinearEpilogue::StoreF32: {
        const std::int32_t ld = ep.out_ld > 0 ? ep.out_ld : n;
        float* dst = static_cast<float*>(ep.out) + std::int64_t(token) * ld + col;
        store_vec(dst, make_float4(v[0], v[1], v[2], v[3]));
        break;
    }
    case LinearEpilogue::GrWrite: {
        float* base = static_cast<float*>(ep.out) + std::int64_t(token) * 4 * n + col;
        const float4 inj = load_vec<float4>(ep.inj + std::int64_t(token) * 4);
        const float is[4] = {inj.x, inj.y, inj.z, inj.w};
        for (int s = 0; s < 4; ++s) {
            float* d = base + std::int64_t(s) * n;
            const float4 x = load_vec<float4>(d);
            store_vec(d, make_float4(fmaf(is[s], v[0], x.x), fmaf(is[s], v[1], x.y),
                                     fmaf(is[s], v[2], x.z), fmaf(is[s], v[3], x.w)));
        }
        break;
    }
    default: break;
    }
}

// ------------------------------------------------------------------------- head-only epilogues
// Both head tails consume one (row, 128-column chunk) of transformed output, which a single wave
// holds (4 consecutive columns per lane), and both order candidates with the shared greedy key
// (score descending, lower id wins a tie; see common/top2.cuh). Neither materialises an FP32 row:
//   * head_chunks != nullptr -- top-2 of the chunk, merged by step_greedy_verify_accept_chunks for
//     the target verify/accept tail (max is associative, so the merge is the exact argmax).
//   * ep.kind == TopKTiles   -- the exact sorted top-16 of the chunk, merged by
//     dflash_topk16_merge() for the DFlash draft head.
__device__ __forceinline__ void head_chunk_epilogue(const float (&y)[4], std::int32_t chunk_col,
                                                   std::int32_t row, Exl3HeadChunk* chunks,
                                                   std::int32_t n) {
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    unsigned long long best = 0ull, second = 0ull;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        top2_push(best, second, top2_order_key(y[i], chunk_col + lane * 4 + i));
    }
    top2_wave(best, second);
    if (lane == 0) {
        chunks[static_cast<std::size_t>(row) * static_cast<std::size_t>(n >> 7) +
               static_cast<std::size_t>(chunk_col >> 7)] = {best, second};
    }
}

__device__ __forceinline__ void topk16_store(const LinearEpilogueParams& ep, std::int32_t row,
                                             std::int32_t tile, std::int32_t n_tiles,
                                             std::int32_t chunk_col, const float (&y)[4]) {
    constexpr int kTopK = dims::kDflashSelectorTopK;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t col = chunk_col + lane * 4;
    unsigned long long kk[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) kk[i] = top2_order_key(y[i], col + i);
    auto* dst = static_cast<unsigned long long*>(ep.out) +
                (static_cast<std::int64_t>(row) * (ep.out_ld > 0 ? ep.out_ld : n_tiles) + tile) *
                    kTopK;
#pragma unroll
    for (int r = 0; r < kTopK; ++r) {
        unsigned long long m = kk[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) m = m > kk[i] ? m : kk[i];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned long long o = __shfl_xor(m, off);
            m                          = m > o ? m : o;
        }
        bool hit = false;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!hit && kk[i] == m) {
                kk[i] = 0ull;
                hit   = true;
            }
        }
        if (lane == 0) dst[r] = m;
    }
}

// One head epilogue dispatch: true when the row was consumed (stored as keys, no dense store).
__device__ __forceinline__ bool head_epilogue(const LinearEpilogueParams& ep,
                                              Exl3HeadChunk* head_chunks, std::int32_t row,
                                              std::int32_t tile, std::int32_t n_tiles,
                                              std::int32_t chunk_col, const float (&y)[4],
                                              std::int32_t n) {
    if (head_chunks != nullptr) {
        head_chunk_epilogue(y, chunk_col, row, head_chunks, n);
        return true;
    }
    if (ep.kind == LinearEpilogue::TopKTiles) {
        topk16_store(ep, row, tile, n_tiles, chunk_col, y);
        return true;
    }
    return false;
}

// ------------------------------------------------------------------------------------ input rotate
// out[t][k] = f16(H128(x[t] * suh)) per 128-wide chunk of k. Rows [rows, rows_pad) are zeroed so
// the prefill gemm can read whole 16-row tiles.
__global__ void __launch_bounds__(32) rot_rows_kernel(const Bf16* __restrict__ x,
                                                      const __half* __restrict__ suh,
                                                      std::uint16_t* __restrict__ out,
                                                      std::int32_t k, std::int32_t rows) {
    const int lane     = static_cast<int>(threadIdx.x);
    const int row      = static_cast<int>(blockIdx.y);
    const int chunk    = static_cast<int>(blockIdx.x) * 128;
    std::uint16_t* dst = out + static_cast<std::size_t>(row) * k + chunk;
    if (row >= rows) {
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = 0;
        return;
    }
    const Bf16* src  = x + static_cast<std::size_t>(row) * k + chunk;
    const __half* su = suh + chunk;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = lane * 4 + i;
        v[i]          = bf16_to_float_d(src[idx]) * __half2float(su[idx]);
    }
    exl3::had128_wave_scaled(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = h_bits(__float2half_rn(v[i]));
}

// ------------------------------------------------------------------------------------- GEMV (T<=8)
// One wave per 16-column tile; the lane's eight decoded weights cover (k = 2a, 2a+1, 2a+8, 2a+9) x
// (n = g, g + 8), so four lanes (a = 0..3) hold a whole column pair and a two-shuffle xor reduce
// finishes it.
template <int bits, int Tokens, bool Prefetch = true>
__global__ __launch_bounds__(kGemvWarps * 32) void gemv_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    float* __restrict__ part, std::int32_t k, std::int32_t n, std::int32_t tokens,
    std::int32_t kt_per_slice) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int ntile = static_cast<int>(blockIdx.x) * kGemvWarps + warp;
    if (ntile * 16 >= n) return;

    const int g        = lane >> 2;  // output column inside the tile (and g + 8)
    const int a        = lane & 3;   // reduction quarter
    const int ntiles   = n >> 4;
    const int slice    = static_cast<int>(blockIdx.y);
    float* part_slice  = part + static_cast<std::size_t>(slice) * tokens * n;

    const int kt_total = k >> 4;
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    if (kt_begin >= kt_end) return;

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    auto tile_at = [&](int kt) {
        return tbase + (static_cast<std::size_t>(kt) * ntiles + ntile) * (8 * bits);
    };

    if constexpr (Prefetch && Tokens == 1) {
        // Single-row decode is latency bound: a k slice is only 8..16 tiles, so the per-tile
        // trellis fetch (~4 words per lane) is the whole critical path. Fetch two tiles' words
        // alternately so one tile's loads are in flight while the previous tile decodes and dots.
        // The accumulation order (kt ascending, four fdot2 per tile) is unchanged, so the result
        // is bit-identical to the straight loop.
        u32 wcur[4], wnext[4];
        auto accum = [&](int kt, const u32 (&w)[4]) {
            __half2 f[4];
            exl3::lane_frags_from_words<bits>(w, lane, f);
            const int kbase = kt * 16 + 2 * a;
            const __half* xrow = reinterpret_cast<const __half*>(xr) + kbase;
            const __half2 xa = *reinterpret_cast<const __half2*>(xrow);
            const __half2 xb = *reinterpret_cast<const __half2*>(xrow + 8);
            acc[0][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[0][0], false);
            acc[0][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[0][0], false);
            acc[0][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[0][1], false);
            acc[0][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[0][1], false);
        };
        int kt = kt_begin;
        exl3::lane_words<bits>(tile_at(kt), lane, wcur);
        for (; kt + 1 < kt_end; kt += 2) {
            exl3::lane_words<bits>(tile_at(kt + 1), lane, wnext);
            accum(kt, wcur);
            if (kt + 2 < kt_end) exl3::lane_words<bits>(tile_at(kt + 2), lane, wcur);
            accum(kt + 1, wnext);
        }
        if (kt < kt_end) accum(kt, wcur);
    } else {
        for (int kt = kt_begin; kt < kt_end; ++kt) {
            const u32* tile = tile_at(kt);
            __half2 f[4];
            lane_frags<bits>(tile, lane, f);

            const int kbase = kt * 16 + 2 * a;
            for (int t = 0; t < Tokens; ++t) {
                if (t >= tokens) break;
                const __half* xrow = reinterpret_cast<const __half*>(xr) +
                                     static_cast<std::size_t>(t) * k + kbase;
                const __half2 xa = *reinterpret_cast<const __half2*>(xrow);
                const __half2 xb = *reinterpret_cast<const __half2*>(xrow + 8);
                // f[0], f[1] belong to column g; f[2], f[3] to column g + 8. dot2 is one
                // v_dot2_f32_f16: both f16 products accumulate into FP32 at once.
                acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
                acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
                acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
                acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
            }
        }
    }

    // The four lanes of one column pair own k quarters: fixed-order xor reduce.
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += __shfl_xor(acc[t][0], 1);
        acc[t][0] += __shfl_xor(acc[t][0], 2);
        acc[t][1] += __shfl_xor(acc[t][1], 1);
        acc[t][1] += __shfl_xor(acc[t][1], 2);
    }
    if (a != 0) return;

    const int col = ntile * 16 + g;
    for (int t = 0; t < Tokens; ++t) {
        if (t >= tokens) break;
        float* dst = part_slice + static_cast<std::size_t>(t) * n + col;
        dst[0]     = acc[t][0];
        dst[8]     = acc[t][1];
    }
}

// ----------------------------------------------------------------------------- output transform
// y = epilogue( H128(sum_slice part) * svh ), one wave per (token, 128-column chunk).
__global__ void __launch_bounds__(32) out_had_kernel(const float* __restrict__ part,
                                                     const __half* __restrict__ svh,
                                                     std::int32_t n, std::int32_t tokens,
                                                     std::int32_t slices,
                                                     LinearEpilogueParams ep,
                                                     Exl3HeadChunk* __restrict__ head_chunks) {
    const int lane  = static_cast<int>(threadIdx.x);
    const int row   = static_cast<int>(blockIdx.y);
    const int chunk = static_cast<int>(blockIdx.x) * 128;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // Same slice order as before (the partials are summed s = 0 .. slices-1 in order, which is what
    // makes the k split reproducible); the unroll only lets four slice loads be in flight at once so
    // a 32-slice reduce (GR down) does not become a chain of dependent 200-cycle L2 round trips.
#pragma unroll 4
    for (int s = 0; s < slices; ++s) {
        const float* p =
            part + (static_cast<std::size_t>(s) * tokens + row) * n + chunk + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += p[i];
    }
    exl3::had128_wave_scaled(v, lane);
    const __half* sv = svh + chunk;
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = v[i] * __half2float(sv[lane * 4 + i]);
    if (head_epilogue(ep, head_chunks, row, static_cast<std::int32_t>(blockIdx.x),
                      static_cast<std::int32_t>(gridDim.x), chunk, y, n)) {
        return;
    }
    for (int i = 0; i < 4; ++i) epi_store(ep, n, chunk + lane * 4 + i, row, y[i]);
}

// ------------------------------------------------------------------------------------ WMMA prefill
// One block: 16 tokens x 128 output columns. Each wave owns one 16x16 tile, decodes it into a
// private LDS tile (the tensor-core B fragment wants [k][n] rows), and accumulates over all k.
// The 128 columns are a whole H128 chunk, so the output transform and the epilogue run in-block.
template <int bits>
__global__ __launch_bounds__(kPrefillThreads) void gemm_prefill_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, std::int32_t rows,
    LinearEpilogueParams ep, Exl3HeadChunk* __restrict__ head_chunks) {
    __shared__ __align__(16) __half sB[kPrefillWarps][16][16];
    __shared__ float sY[16][128];

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = static_cast<int>(blockIdx.x) * 128;
    const int row0   = static_cast<int>(blockIdx.y) * 16;
    const int ntiles = n >> 4;

    wmma::FragmentC acc{};
    const int kt_end = k >> 4;
    for (int kt = 0; kt < kt_end; ++kt) {
        const u32* tile =
            reinterpret_cast<const u32*>(trellis) +
            (static_cast<std::size_t>(kt) * ntiles + (col0 >> 4) + warp) * (8 * bits);
        __half2 f[4];
        lane_frags<bits>(tile, lane, f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            // The wave32 WMMA A operand is [n][k] row-major: lane%16 is the n row and the lane
            // holds 16 contiguous k values. D[c_row = B row][c_col = A row].
            const __half2 hv = f[j >> 1];
            sB[warp][exl3::tile_col(lane, j)][exl3::tile_row(lane, j)] =
                (j & 1) ? __high2half(hv) : __low2half(hv);
        }
        __syncwarp();

        wmma::FragmentAB<_Float16> fa;
        wmma::FragmentAB<_Float16> fb;
        wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sB[warp][0][0]), 16);
        wmma::load_ldmatrix(
            fb, reinterpret_cast<const _Float16*>(xr) + static_cast<std::size_t>(row0) * k + kt * 16,
            k);
        wmma::mma_f32(acc, fa, fb);
        __syncwarp();
    }

    wmma::store_c(&sY[0][warp * 16], 128, acc, lane);
    __syncthreads();

    const __half* sv = svh + col0;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 2 + rr;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        if (row0 + r >= rows) continue;
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = v[i] * __half2float(sv[lane * 4 + i]);
        if (head_epilogue(ep, head_chunks, row0 + r, static_cast<std::int32_t>(blockIdx.x),
                          static_cast<std::int32_t>(gridDim.x), col0, y, n)) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) epi_store(ep, n, col0 + lane * 4 + i, row0 + r, y[i]);
    }
}

// ------------------------------------------------------- weight-stationary prefill (128 x 128)
// One block: up to 128 tokens x 128 output columns, eight waves, each wave owns 16 token rows.
// The eight 16x16 weight tiles of a k step are decoded ONCE cooperatively (one wave per tile),
// staged in LDS, and reused by every wave, so the trellis is decoded once per 128-token tile
// instead of once per 16-token tile. Accumulators stay in registers (8 C fragments per wave).
//
// The 4-k-step stage is double buffered: stage s+1 is decoded into the other sB bank while the
// tensor cores chew through stage s, so the trellis load + mcg decode overlaps the WMMA work
// instead of serialising with it, and one __syncthreads per stage replaces the old two. The FP32
// output staging shares the same 32 KiB (sY overlaps the weight banks, which are dead once the last
// stage's MMAs have retired).
template <int bits>
__global__ __launch_bounds__(kPrefillThreads) void gemm_prefill_ws_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, std::int32_t rows,
    LinearEpilogueParams ep, std::int32_t mode) {
    // k is a multiple of 128, so kt_end is a multiple of 8 and kStage divides it exactly.
    constexpr int kStage = 4;
    union SharedWs {
        __half b[2][kStage][kPrefillWarps][16][16];  // decoded weight tiles (one per wave)
        float y[16][132];                            // output staging
    };
    __shared__ __align__(16) SharedWs sm;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = static_cast<int>(blockIdx.x) * 128;
    const int row0   = static_cast<int>(blockIdx.y) * 128 + warp * 16;
    const int ntiles = n >> 4;
    const int kt_end = k >> 4;
    const bool has_rows = row0 < rows;
    const bool do_mma   = (mode & 2) != 0 && has_rows;

    wmma::FragmentC acc[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt] = wmma::FragmentC{};

    // lane l of wave w decodes the states of tile (col0/16 + w) and scatters them straight into the
    // tensor-core [k][n] layout: four 4-byte stores, bank-conflict free (8*g + a covers 0..31).
    const u32* tile_row_base =
        reinterpret_cast<const u32*>(trellis) +
        (static_cast<std::size_t>(col0 >> 4) + warp) * (8 * bits);
    const __half* xrow = reinterpret_cast<const __half*>(xr) + static_cast<std::size_t>(row0) * k;
    const int g = lane >> 2;
    const int a = lane & 3;

    auto decode_tile = [&](int ks, int i, int buf) {
        if (!(mode & 1)) return;
        const u32* tile =
            tile_row_base + static_cast<std::size_t>(ks + i) * ntiles * (8 * bits);
        __half2 f[4];
        exl3::lane_frags<bits>(tile, lane, f);
        __half* dst = &sm.b[buf][i][warp][0][0];
        *reinterpret_cast<__half2*>(dst + g * 16 + 2 * a)           = f[0];
        *reinterpret_cast<__half2*>(dst + g * 16 + 2 * a + 8)       = f[1];
        *reinterpret_cast<__half2*>(dst + (g + 8) * 16 + 2 * a)     = f[2];
        *reinterpret_cast<__half2*>(dst + (g + 8) * 16 + 2 * a + 8) = f[3];
    };
    // One 16-wide K step against the eight staged column tiles; the 32 B activation fragment is
    // loaded once and reused by all eight MMAs.
    auto mma_tile = [&](int ks, int i, int buf) {
        if (!do_mma) return;
        wmma::FragmentAB<_Float16> fb;
        wmma::load_ldmatrix(fb, reinterpret_cast<const _Float16*>(xrow) + (ks + i) * 16, k);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            wmma::FragmentAB<_Float16> fa;
            wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sm.b[buf][i][nt][0][0]), 16);
            wmma::mma_f32(acc[nt], fa, fb);
        }
    };
    const auto barrier = [&] {
        if (mode & 16) {
            __syncwarp();
        } else {
            __syncthreads();
        }
    };

    const int nstages = kt_end / kStage;
    if (nstages > 0) {
        for (int i = 0; i < kStage; ++i) decode_tile(0, i, 0);
        // Stage s + 1 is decoded into the other bank in the same unrolled body that runs stage s; the
        // prologue decodes, the steady state decodes + MMAs, the tail only runs the last MMAs.
        for (int st = 0; st + 1 < nstages; ++st) {
            barrier();
            // Kept as a rolled 1-K-step body: 32 chained MMAs in one basic block schedule worse on
            // this target than eight, and the barrier already amortises over kStage steps.
#pragma unroll 1
            for (int i = 0; i < kStage; ++i) {
                decode_tile((st + 1) * kStage, i, (st + 1) & 1);
                mma_tile(st * kStage, i, st & 1);
            }
        }
        barrier();
        const int last = nstages - 1;
#pragma unroll
        for (int i = 0; i < kStage; ++i) mma_tile(last * kStage, i, last & 1);
    }

    if ((mode & 8) && lane == 0 && warp == 0) {
        static_cast<float*>(ep.out)[0] = acc[0].x[0];
    }

    // Output transform. The fragment scatter uses a 132-float row pitch (132 % 32 = 4) so the 16
    // rows writing the same column hit 8 banks instead of one; the readback then covers each row
    // in natural order and writes 4 contiguous columns per lane (one 8/16-byte store per lane).
    // The staging overlays the weight banks (dead after the last stage's MMAs), which is why the
    // phase loop opens with a barrier.
    if (!(mode & 4)) {
        float* sY = &sm.y[0][0];
        for (int phase = 0; phase < 8; ++phase) {
            const int base_row = static_cast<int>(blockIdx.y) * 128 + phase * 16;
            if (base_row >= rows) break;
            __syncthreads();
            if (warp == phase) {
                const int r = lane & 15;
                const int p = lane >> 4;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    float* dst = sY + r * 132 + nt * 16;
#pragma unroll
                    for (int l = 0; l < 8; ++l) dst[2 * l + p] = acc[nt].x[l];
                }
            }
            __syncthreads();
            const __half* sv = svh + col0;
            float checksum = 0.0f;
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = warp * 2 + rr;
                float v[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = sY[r * 132 + lane * 4 + i];
                if (!(mode & 32)) exl3::had128_wave_scaled(v, lane);
                const int gr = base_row + r;
                if (gr >= rows) continue;
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= __half2float(sv[lane * 4 + i]);
                if (mode & 64) {
                    checksum += v[0] + v[1] + v[2] + v[3];
                } else if (ep.kind == LinearEpilogue::TopKTiles) {
                    topk16_store(ep, gr, static_cast<std::int32_t>(blockIdx.x),
                                 static_cast<std::int32_t>(gridDim.x), col0, v);
                } else {
                    epi_store4(ep, n, col0 + lane * 4, gr, v);
                }
            }
            if ((mode & 64) && (mode & 8) && lane == 0) {
                static_cast<float*>(ep.out)[1] += checksum;
            }
        }
    }
}

// ---------------------------------------------------------------------------------- reconstruct
// Original-basis weights for one 128x128 block: decode into LDS, transform over n (row-wise) with
// svh, then over k (column-wise) with suh. Output is fp16 [k][n_count] row-major.
template <int bits>
__global__ __launch_bounds__(256) void reconstruct_block_kernel(
    const std::uint16_t* __restrict__ trellis, const __half* __restrict__ suh,
    const __half* __restrict__ svh, std::uint16_t* __restrict__ out, std::int32_t n,
    std::int32_t n_offset, std::int32_t n_count) {
    __shared__ float sW[128][128];

    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int kb    = static_cast<int>(blockIdx.y);
    const int nb    = static_cast<int>(blockIdx.x);
    const int ntiles = n >> 4;

    // 64 tiles of the block: wave w decodes tile row w, all eight column tiles.
    for (int q = 0; q < 8; ++q) {
        const u32* tile = reinterpret_cast<const u32*>(trellis) +
                          (static_cast<std::size_t>(kb * 8 + warp) * ntiles + (n_offset >> 4) +
                           nb * 8 + q) *
                              (8 * bits);
        __half2 f[4];
        lane_frags<bits>(tile, lane, f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half2 hv = f[j >> 1];
            sW[warp * 16 + exl3::tile_row(lane, j)][q * 16 + exl3::tile_col(lane, j)] =
                __half2float((j & 1) ? __high2half(hv) : __low2half(hv));
        }
    }
    __syncthreads();

    // Row transform over n, fused with svh.
    const __half* sv = svh + n_offset + nb * 128;
    for (int q = 0; q < 16; ++q) {
        const int r = warp * 16 + q;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sW[r][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = lane * 4 + i;
            sW[r][c]    = v[i] * __half2float(sv[c]);
        }
    }
    __syncthreads();

    // Column transform over k, fused with suh and the store.
    const __half* su = suh + kb * 128;
    for (int q = 0; q < 16; ++q) {
        const int c = warp * 16 + q;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sW[lane * 4 + i][c];
        exl3::had128_wave_scaled(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = lane * 4 + i;
            out[static_cast<std::size_t>(kb * 128 + r) * n_count + nb * 128 + c] =
                h_bits(__float2half_rn(v[i] * __half2float(su[r])));
        }
    }
}

// ---------------------------------------------------------------------------------- host helpers
// k tiles per CTA slice: the intersection of "enough CTAs to clear the DRAM knee" and "at least
// kGemvMinKtPerSlice tiles per warp". gemv_slices() derives the slice count from this rather than
// the other way round, so ceil(kt / per) slices always cover kt and no slice is ever empty (an empty
// slice would leave its fp32 plane unwritten and out_had would add stale workspace memory to the
// output).
int gemv_kt_per_slice(std::int32_t n, std::int32_t k) {
    const int blocks = std::max(1, n / kGemvColsPerBlock);
    const int kt     = k >> 4;
    const int knee   = (kGemvKneeCtas + blocks - 1) / blocks;
    const int want =
        std::max(knee, std::min(8, (kGemvTargetCtas + blocks - 1) / blocks));
    return std::max(1, std::min(kt, std::max(kGemvMinKtPerSlice, (kt + want - 1) / want)));
}

int gemv_slices(std::int32_t n, std::int32_t k) {
    const int per = gemv_kt_per_slice(n, k);
    const int kt  = k >> 4;
    return std::max(1, (kt + per - 1) / per);
}

void check_weight(const Exl3Weight& w, const char* what) {
    if (w.trellis == nullptr || w.suh == nullptr || w.svh == nullptr) {
        throw std::invalid_argument(std::string(what) + ": null weight pointers");
    }
    if (w.k <= 0 || w.n <= 0) throw std::invalid_argument(std::string(what) + ": empty weight");
    if ((w.k % 128) != 0 || (w.n % 128) != 0) {
        throw std::invalid_argument(std::string(what) + ": k and n must be multiples of 128");
    }
    if (w.k_bits < 1 || w.k_bits > 8) {
        throw std::invalid_argument(std::string(what) + ": trellis bitrate must be 1..8");
    }
}

void check_epilogue(LinearEpilogue kind, const char* what) {
    if (kind != LinearEpilogue::StoreBf16 && kind != LinearEpilogue::StoreF32 &&
        kind != LinearEpilogue::GrWrite && kind != LinearEpilogue::TopKTiles) {
        throw std::invalid_argument(std::string(what) + ": epilogue not supported");
    }
}

// --------------------------------------------------------------- staged GEMV / output transform
// The two launches the T <= 8 dense path keeps after the caller owns the rotate and the epilogue.
// Shared by launch_dense() and the public staged API so both use the same per-shape geometry.

template <int bits>
void launch_gemv(const std::uint16_t* xr, std::int32_t tokens, const Exl3Weight& w, float* part,
                 hipStream_t stream) {
    const int per    = gemv_kt_per_slice(w.n, w.k);
    const int slices = gemv_slices(w.n, w.k);
    const dim3 grid(static_cast<unsigned>((w.n + kGemvColsPerBlock - 1) / kGemvColsPerBlock),
                    static_cast<unsigned>(slices));
#define QWR_EXL3_GEMV(Tok)                                                                    \
    gemv_kernel<bits, Tok><<<grid, kGemvWarps * 32, 0, stream>>>(xr, w.trellis, part, w.k, w.n, \
                                                                 tokens, per)
    static const bool t1_prefetch = [] {
        const char* v = std::getenv("QWR_EXL3_T1_PREFETCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    switch (tokens) {
    case 1:
        if (t1_prefetch) {
            gemv_kernel<bits, 1, true><<<grid, kGemvWarps * 32, 0, stream>>>(
                xr, w.trellis, part, w.k, w.n, tokens, per);
        } else {
            gemv_kernel<bits, 1, false><<<grid, kGemvWarps * 32, 0, stream>>>(
                xr, w.trellis, part, w.k, w.n, tokens, per);
        }
        break;
    case 2: QWR_EXL3_GEMV(2); break;
    case 3: QWR_EXL3_GEMV(3); break;
    case 4: QWR_EXL3_GEMV(4); break;
    case 5: QWR_EXL3_GEMV(5); break;
    case 6: QWR_EXL3_GEMV(6); break;
    // 7 rows uses the 8-row instantiation: the 7-row template spills (47 ms vs 7 ms at T=8 on
    // lm_head) and the kernel already breaks at `t >= tokens`.
    case 7: QWR_EXL3_GEMV(8); break;
    default: QWR_EXL3_GEMV(8); break;
    }
#undef QWR_EXL3_GEMV
}

void launch_out_had(const float* part, std::int32_t tokens, const Exl3Weight& w,
                    std::int32_t slices, const LinearEpilogueParams& ep, hipStream_t stream,
                    Exl3HeadChunk* head_chunks = nullptr) {
    const dim3 ogrid(static_cast<unsigned>(w.n / 128), static_cast<unsigned>(tokens));
    out_had_kernel<<<ogrid, 32, 0, stream>>>(part, w.svh, w.n, tokens, slices, ep, head_chunks);
}

template <int bits>
void launch_dense(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                  const LinearEpilogueParams& ep, void* workspace, hipStream_t stream,
                  Exl3HeadChunk* head_chunks = nullptr) {
    static const int ws_min = [] {
        const char* v = std::getenv("QWR_EXL3_PREFILL_WS");
        return v != nullptr ? std::atoi(v) : 64;
    }();
    // The weight-stationary kernel is only a win when there are enough output columns to amortise
    // its 128-row activation tile: n = 256/512/640 regress (measured 2026-12-08), n >= 2048 wins.
    static const int ws_n_min = [] {
        const char* v = std::getenv("QWR_EXL3_WS_NMIN");
        return v != nullptr ? std::atoi(v) : 2048;
    }();
    static const int wmma_min = [] {
        const char* v = std::getenv("QWR_EXL3_WMMA_MIN");
        return v != nullptr ? std::atoi(v) : 9;
    }();
    static const bool head_wmma = [] {
        const char* v = std::getenv("QWR_EXL3_HEAD_WMMA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // The draft head is the only TopKTiles caller. It keeps the plain WMMA prefill geometry by
    // default (1940 one-tile CTAs, the same shape the dense head uses): the stage-1 A/B on
    // 61f4a0e measured the weight-stationary variant of this head *slower* at S <= 8, because its
    // 128-row activation tile does 8x the MMA work while the 382 MB trellis sweep is already at
    // DRAM peak. QWR_DFLASH_HEAD_WS=1 re-enables the weight-stationary variant.
    static const bool head_ws = [] {
        const char* v = std::getenv("QWR_DFLASH_HEAD_WS");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const bool ws = head_chunks == nullptr &&
                    ((tokens >= ws_min && w.n >= ws_n_min) ||
                     (head_ws && ep.kind == LinearEpilogue::TopKTiles));
    const bool wmma =
        !ws && (tokens >= wmma_min || (head_wmma && w.n >= 100000 && tokens >= 2));
    // Row padding is a prefill requirement only. The GEMV path (T <= 8) reads rows [0, tokens) and
    // nothing else, so it pads to `tokens`: the T <= 8 rot_rows used to launch 16 rows of which 15
    // only wrote zeros - 1024 single-warp CTAs and 240 KB of dead stores per GR down call at
    // k = 8192.
    const std::int32_t rows_pad =
        ws ? static_cast<std::int32_t>(round_up(tokens, 128))
           : (wmma ? static_cast<std::int32_t>(round_up(tokens, 16)) : tokens);
    auto* xr   = static_cast<std::uint16_t*>(workspace);
    auto* part = reinterpret_cast<float*>(xr + static_cast<std::size_t>(rows_pad) * w.k);

    const dim3 rot_grid(static_cast<unsigned>(w.k / 128), static_cast<unsigned>(rows_pad));
    static const bool split = std::getenv("QWR_EXL3_SPLIT") != nullptr;
    static hipEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
    if (split && ev0 == nullptr) {
        (void)hipEventCreate(&ev0);
        (void)hipEventCreate(&ev1);
        (void)hipEventCreate(&ev2);
    }
    if (split) (void)hipEventRecord(ev0, stream);
    rot_rows_kernel<<<rot_grid, 32, 0, stream>>>(x, w.suh, xr, w.k, tokens);
    if (split) (void)hipEventRecord(ev1, stream);

    if (ws) {
        static const std::int32_t ws_mode = [] {
            const char* v = std::getenv("QWR_EXL3_WS_MODE");
            return v != nullptr ? std::atoi(v) : 3;
        }();
        const dim3 grid(static_cast<unsigned>(w.n / 128),
                        static_cast<unsigned>((rows_pad + 127) / 128));
        gemm_prefill_ws_kernel<bits><<<grid, kPrefillThreads, 0, stream>>>(
            xr, w.trellis, w.svh, w.k, w.n, tokens, ep, ws_mode);
        if (split) {
            (void)hipEventRecord(ev2, stream);
            (void)hipStreamSynchronize(stream);
            float r = 0, g = 0;
            (void)hipEventElapsedTime(&r, ev0, ev1);
            (void)hipEventElapsedTime(&g, ev1, ev2);
            std::printf("[split] k=%d n=%d T=%d rot=%.3f gemm=%.3f ms\n", w.k, w.n, tokens, r, g);
        }
        return;
    }
    if (wmma) {
        const dim3 grid(static_cast<unsigned>(w.n / 128),
                        static_cast<unsigned>(rows_pad / 16));
        gemm_prefill_kernel<bits><<<grid, kPrefillThreads, 0, stream>>>(xr, w.trellis, w.svh, w.k,
                                                                       w.n, tokens, ep, head_chunks);
        return;
    }

    const int slices = gemv_slices(w.n, w.k);
    launch_gemv<bits>(xr, tokens, w, part, stream);
    launch_out_had(part, tokens, w, slices, ep, stream, head_chunks);
}

template <int bits>
void launch_reconstruct(const Exl3Weight& w, std::uint16_t* out, std::int32_t n_offset,
                        std::int32_t n_count, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(n_count / 128), static_cast<unsigned>(w.k / 128));
    reconstruct_block_kernel<bits><<<grid, 256, 0, stream>>>(w.trellis, w.suh, w.svh, out, w.n,
                                                             n_offset, n_count);
}

}  // namespace

Exl3Weight Exl3Experts::gate_of(std::int32_t e) const {
    return Exl3Weight{gate.trellis + static_cast<std::size_t>(e) * gate_trellis_stride,
                      gate.suh + static_cast<std::size_t>(e) * gate_suh_stride,
                      gate.svh + static_cast<std::size_t>(e) * gate_svh_stride, gate.k_bits,
                      gate.n, gate.k};
}

Exl3Weight Exl3Experts::up_of(std::int32_t e) const {
    return Exl3Weight{up.trellis + static_cast<std::size_t>(e) * up_trellis_stride,
                      up.suh + static_cast<std::size_t>(e) * up_suh_stride,
                      up.svh + static_cast<std::size_t>(e) * up_svh_stride, up.k_bits, up.n,
                      up.k};
}

Exl3Weight Exl3Experts::down_of(std::int32_t e) const {
    return Exl3Weight{down.trellis + static_cast<std::size_t>(e) * down_trellis_stride,
                      down.suh + static_cast<std::size_t>(e) * down_suh_stride,
                      down.svh + static_cast<std::size_t>(e) * down_svh_stride, down.k_bits,
                      down.n, down.k};
}

namespace {

void fill_strides(Exl3Experts& ex, std::size_t g_t, std::size_t u_t, std::size_t d_t, std::size_t g_su,
                  std::size_t u_su, std::size_t d_su, std::size_t g_sv, std::size_t u_sv,
                  std::size_t d_sv) {
    ex.gate_trellis_stride = g_t;
    ex.up_trellis_stride   = u_t;
    ex.down_trellis_stride = d_t;
    ex.gate_suh_stride     = g_su;
    ex.up_suh_stride       = u_su;
    ex.down_suh_stride     = d_su;
    ex.gate_svh_stride     = g_sv;
    ex.up_svh_stride       = u_sv;
    ex.down_svh_stride     = d_sv;
}

}  // namespace

Exl3Experts exl3_experts_interleaved(const Exl3Weight& gate0, const Exl3Weight& up0,
                                     const Exl3Weight& down0, std::int32_t experts) {
    Exl3Experts ex{};
    ex.gate    = gate0;
    ex.up      = up0;
    ex.down    = down0;
    ex.experts = experts;
    const std::size_t gt = exl3_trellis_elems(gate0), ut = exl3_trellis_elems(up0),
                      dt = exl3_trellis_elems(down0);
    const std::size_t total = gt + ut + dt;
    fill_strides(ex, total, total, total, static_cast<std::size_t>(gate0.k + up0.k + down0.k),
                 static_cast<std::size_t>(gate0.k + up0.k + down0.k),
                 static_cast<std::size_t>(gate0.k + up0.k + down0.k),
                 static_cast<std::size_t>(gate0.n + up0.n + down0.n),
                 static_cast<std::size_t>(gate0.n + up0.n + down0.n),
                 static_cast<std::size_t>(gate0.n + up0.n + down0.n));
    // The up / down views live inside the same expert slot.
    ex.up.trellis   = gate0.trellis + gt;
    ex.down.trellis = gate0.trellis + gt + ut;
    ex.up.suh       = gate0.suh + gate0.k;
    ex.down.suh     = gate0.suh + gate0.k + up0.k;
    ex.up.svh       = gate0.svh + gate0.n;
    ex.down.svh     = gate0.svh + gate0.n + up0.n;
    return ex;
}

Exl3Experts exl3_experts_separate(const Exl3Weight& gate0, const Exl3Weight& up0,
                                  const Exl3Weight& down0, std::int32_t experts) {
    Exl3Experts ex{};
    ex.gate    = gate0;
    ex.up      = up0;
    ex.down    = down0;
    ex.experts = experts;
    fill_strides(ex, exl3_trellis_elems(gate0), exl3_trellis_elems(up0), exl3_trellis_elems(down0),
                 static_cast<std::size_t>(gate0.k), static_cast<std::size_t>(up0.k),
                 static_cast<std::size_t>(down0.k), static_cast<std::size_t>(gate0.n),
                 static_cast<std::size_t>(up0.n), static_cast<std::size_t>(down0.n));
    return ex;
}

void exl3_had128(const Bf16* x, std::int32_t rows, std::int32_t k, const __half* suh,
                 std::uint16_t* out, hipStream_t stream) {
    if (rows <= 0) return;
    if ((k % 128) != 0) throw std::invalid_argument("exl3_had128: k must be a multiple of 128");
    const std::int32_t rows_pad = static_cast<std::int32_t>(round_up(rows, 16));
    const dim3 grid(static_cast<unsigned>(k / 128), static_cast<unsigned>(rows_pad));
    rot_rows_kernel<<<grid, 32, 0, stream>>>(x, suh, out, k, rows);
}

std::size_t exl3_linear_workspace_bytes(const Exl3Weight& w, std::int32_t max_tokens) {
    if (max_tokens <= 0 || w.k <= 0 || w.n <= 0) return 0;
    // The weight-stationary prefill path rounds tokens to 128; always reserve that much.
    const std::int32_t rows_pad = static_cast<std::int32_t>(round_up(max_tokens, 128));
    std::size_t bytes = static_cast<std::size_t>(rows_pad) * w.k * sizeof(std::uint16_t);
    bytes             = (bytes + 255) & ~static_cast<std::size_t>(255);
    if (max_tokens <= 8) {
        bytes += static_cast<std::size_t>(gemv_slices(w.n, w.k)) * max_tokens * w.n * sizeof(float);
    }
    return bytes;
}

void exl3_reconstruct_f16(const Exl3Weight& w, std::uint16_t* out, std::int32_t n_offset,
                          std::int32_t n_count, hipStream_t stream) {
    check_weight(w, "exl3_reconstruct_f16");
    if (out == nullptr) throw std::invalid_argument("exl3_reconstruct_f16: null output");
    if (n_offset < 0 || (n_offset % 128) != 0 || n_count <= 0 || (n_count % 128) != 0 ||
        n_offset + n_count > w.n) {
        throw std::invalid_argument("exl3_reconstruct_f16: bad column slice");
    }
    switch (w.k_bits) {
    case 1: launch_reconstruct<1>(w, out, n_offset, n_count, stream); break;
    case 2: launch_reconstruct<2>(w, out, n_offset, n_count, stream); break;
    case 3: launch_reconstruct<3>(w, out, n_offset, n_count, stream); break;
    case 4: launch_reconstruct<4>(w, out, n_offset, n_count, stream); break;
    case 5: launch_reconstruct<5>(w, out, n_offset, n_count, stream); break;
    case 6: launch_reconstruct<6>(w, out, n_offset, n_count, stream); break;
    case 7: launch_reconstruct<7>(w, out, n_offset, n_count, stream); break;
    default: launch_reconstruct<8>(w, out, n_offset, n_count, stream); break;
    }
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("exl3_reconstruct_f16: launch failed");
}

void exl3_linear(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                 const LinearEpilogueParams& ep, void* workspace, std::size_t workspace_bytes,
                 hipStream_t stream) {
    if (tokens <= 0) return;
    check_weight(w, "exl3_linear");
    check_epilogue(ep.kind, "exl3_linear");
    if (x == nullptr || ep.out == nullptr) throw std::invalid_argument("exl3_linear: null buffer");
    if (ep.kind == LinearEpilogue::GrWrite && ep.inj == nullptr) {
        throw std::invalid_argument("exl3_linear: GrWrite needs inj");
    }
    const std::size_t need = exl3_linear_workspace_bytes(w, tokens);
    if (workspace == nullptr || workspace_bytes < need) {
        throw std::invalid_argument("exl3_linear: workspace too small");
    }

    switch (w.k_bits) {
    case 1: launch_dense<1>(x, tokens, w, ep, workspace, stream); break;
    case 2: launch_dense<2>(x, tokens, w, ep, workspace, stream); break;
    case 3: launch_dense<3>(x, tokens, w, ep, workspace, stream); break;
    case 4: launch_dense<4>(x, tokens, w, ep, workspace, stream); break;
    case 5: launch_dense<5>(x, tokens, w, ep, workspace, stream); break;
    case 6: launch_dense<6>(x, tokens, w, ep, workspace, stream); break;
    case 7: launch_dense<7>(x, tokens, w, ep, workspace, stream); break;
    default: launch_dense<8>(x, tokens, w, ep, workspace, stream); break;
    }
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("exl3_linear: launch failed");
}

std::size_t exl3_head_chunk_count(const Exl3Weight& w) {
    check_weight(w, "exl3_head_chunk_count");
    return static_cast<std::size_t>(w.n >> 7);
}

std::size_t exl3_dense_argmax_workspace_bytes(const Exl3Weight& w, std::int32_t tokens) {
    if (tokens <= 0 || w.k <= 0 || w.n <= 0) return 0;
    return exl3_linear_workspace_bytes(w, tokens);
}

void exl3_dense_argmax(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                       Exl3HeadChunk* chunks, void* workspace, std::size_t workspace_bytes,
                       hipStream_t stream) {
    if (tokens <= 0) return;
    check_weight(w, "exl3_dense_argmax");
    if (tokens > 8) throw std::invalid_argument("exl3_dense_argmax: tokens must be in [1, 8]");
    if (x == nullptr || chunks == nullptr) {
        throw std::invalid_argument("exl3_dense_argmax: null buffer");
    }
    const std::size_t need = exl3_dense_argmax_workspace_bytes(w, tokens);
    if (workspace == nullptr || workspace_bytes < need) {
        throw std::invalid_argument("exl3_dense_argmax: workspace too small");
    }
    // The epilogue kind is unused (the chunk epilogue owns the store), but launch_dense still
    // branches on the geometry the same way exl3_linear(StoreF32) does, so the values are identical.
    const LinearEpilogueParams ep = linear_store_f32(nullptr);
    switch (w.k_bits) {
    case 1: launch_dense<1>(x, tokens, w, ep, workspace, stream, chunks); break;
    case 2: launch_dense<2>(x, tokens, w, ep, workspace, stream, chunks); break;
    case 3: launch_dense<3>(x, tokens, w, ep, workspace, stream, chunks); break;
    case 4: launch_dense<4>(x, tokens, w, ep, workspace, stream, chunks); break;
    case 5: launch_dense<5>(x, tokens, w, ep, workspace, stream, chunks); break;
    case 6: launch_dense<6>(x, tokens, w, ep, workspace, stream, chunks); break;
    case 7: launch_dense<7>(x, tokens, w, ep, workspace, stream, chunks); break;
    default: launch_dense<8>(x, tokens, w, ep, workspace, stream, chunks); break;
    }
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_dense_argmax: launch failed");
    }
}

namespace {

void check_staged(const Exl3Weight& w, std::int32_t tokens, const char* what) {
    if (tokens <= 0 || tokens > 8) {
        throw std::invalid_argument(std::string(what) + ": tokens must be in [1, 8]");
    }
    check_weight(w, what);
}

}  // namespace

std::size_t exl3_dense_xr_bytes(const Exl3Weight& w, std::int32_t tokens) {
    check_staged(w, tokens, "exl3_dense_xr_bytes");
    // GEMV path: rows_pad == tokens (only rows [0, tokens) are read; the prefill paths keep their
    // own 16/128-row padding inside launch_dense).
    return static_cast<std::size_t>(tokens) * w.k * sizeof(std::uint16_t);
}

std::size_t exl3_dense_part_bytes(const Exl3Weight& w, std::int32_t tokens) {
    check_staged(w, tokens, "exl3_dense_part_bytes");
    return static_cast<std::size_t>(gemv_slices(w.n, w.k)) * tokens * w.n * sizeof(float);
}

std::int32_t exl3_dense_slices(const Exl3Weight& w) {
    check_weight(w, "exl3_dense_slices");
    return gemv_slices(w.n, w.k);
}

void exl3_dense_gemv(const std::uint16_t* xr, std::int32_t tokens, const Exl3Weight& w,
                     float* part, hipStream_t stream) {
    check_staged(w, tokens, "exl3_dense_gemv");
    if (xr == nullptr || part == nullptr) {
        throw std::invalid_argument("exl3_dense_gemv: null buffer");
    }
    switch (w.k_bits) {
    case 1: launch_gemv<1>(xr, tokens, w, part, stream); break;
    case 2: launch_gemv<2>(xr, tokens, w, part, stream); break;
    case 3: launch_gemv<3>(xr, tokens, w, part, stream); break;
    case 4: launch_gemv<4>(xr, tokens, w, part, stream); break;
    case 5: launch_gemv<5>(xr, tokens, w, part, stream); break;
    case 6: launch_gemv<6>(xr, tokens, w, part, stream); break;
    case 7: launch_gemv<7>(xr, tokens, w, part, stream); break;
    default: launch_gemv<8>(xr, tokens, w, part, stream); break;
    }
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("exl3_dense_gemv: launch failed");
}

void exl3_dense_out_had(const float* part, std::int32_t tokens, const Exl3Weight& w,
                        const LinearEpilogueParams& ep, hipStream_t stream) {
    check_staged(w, tokens, "exl3_dense_out_had");
    check_epilogue(ep.kind, "exl3_dense_out_had");
    if (part == nullptr || ep.out == nullptr) {
        throw std::invalid_argument("exl3_dense_out_had: null buffer");
    }
    launch_out_had(part, tokens, w, gemv_slices(w.n, w.k), ep, stream);
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_dense_out_had: launch failed");
    }
}

}  // namespace qwr::kernels
