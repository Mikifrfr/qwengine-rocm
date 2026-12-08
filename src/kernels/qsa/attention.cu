// QSA sparse attention: the selected 4-token blocks plus the causal tail (or the whole causal prefix
// when the indexer is dense), FP32 online softmax, gated BF16 output, reading the Q4_0 paged KV
// cache directly (hot VRAM or cold pinned host memory).
//
// Structure lifted from the verified gfx1101 fork (hydrogen_qsa_mega.cuh:384-444,
// hydrogen_launch_qsa_sparse_fattn_q4_0): one workgroup per (token, KV head, split), the query's
// selected Q4_0 cells consumed in place, keys/values gathered into LDS, online softmax, sigmoid
// gate. The Blackwell m16n8k16 fragment path is replaced by Wave32 SIMT: the workgroup's 8 waves
// own the 8 query heads of the KV head, lane = key for Q.K and lane = output dim for P.V, so no
// cross-lane reduction is needed anywhere except the 32-lane softmax.
#include "kernels/qsa/qsa.h"

#include "kernels/qsa/qsa_common.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>

namespace qwr::kernels {
namespace {

using namespace qsa_detail;

constexpr int kAttnThreads = 256;
constexpr int kAttnWarps   = kAttnThreads / kWarpSize;  // 8 == kQsaGroup
constexpr int kRows        = kQsaGroup;                 // 8 query heads per KV head
static_assert(kAttnWarps == kRows, "one wave per query head of the KV head");
constexpr int kD           = kQsaHeadDim;               // 256
constexpr int kChunkKeys   = 24;                        // keys gathered per LDS round
constexpr int kVStride     = kD + 4;                    // floats per dequantized V row
constexpr int kSplitTokenLimit = 16;  // decode/verify widths use split-K + merge
constexpr int kMaxSplits       = 33;  // warp 0 of the merge reads two split states per lane
constexpr float kScaleLog2     = 0.0625f * 1.4426950408889634f;  // 1/16 * log2(e)

template <KvFormat Format>
struct AttnLayout {
    static constexpr int row_bytes = Format == KvFormat::BF16 ? kBf16HeadBytes : kQ4_0HeadBytes;
    static constexpr int q         = 0;                                 // float [8][256]
    static constexpr int kraw      = q + kRows * kD * 4;                // u8 [24][row_bytes]
    static constexpr int vraw      = kraw + kChunkKeys * row_bytes;     // u8 [24][row_bytes]
    static constexpr int v         = vraw + kChunkKeys * row_bytes;     // float [24][260]
    static constexpr int pos       = v + kChunkKeys * kVStride * 4;     // int [24]
    static constexpr int bytes     = pos + kChunkKeys * 4;
};
static_assert(AttnLayout<KvFormat::Q4_0>::bytes < 64 * 1024, "QSA attention LDS must fit 64 KB");
static_assert(AttnLayout<KvFormat::BF16>::bytes < 64 * 1024, "QSA attention LDS must fit 64 KB");

// Attended key list of one query: dense (all of 0..p) or the selected blocks then the tail.
struct KeyList {
    int keys;
    int selected_keys;  // 4 * selected blocks (0 when dense)
    int tail_start;
    bool dense;
    __device__ int position(const std::int32_t* __restrict__ sel, int i) const {
        if (dense) return i;
        if (i < selected_keys) return sel[i >> 2] * kIdxBlock + (i & (kIdxBlock - 1));
        return tail_start + (i - selected_keys);
    }
};

__device__ __forceinline__ KeyList make_key_list(std::int32_t position, std::int32_t count) {
    const int nb = (position + 1) / kIdxBlock;
    KeyList list{};
    list.dense = nb <= kIdxTopBlocks;
    if (list.dense) {
        list.keys          = position + 1;
        list.selected_keys = 0;
        list.tail_start    = 0;
    } else {
        list.selected_keys = count * kIdxBlock;
        list.tail_start    = nb * kIdxBlock;
        list.keys          = list.selected_keys + (position + 1 - list.tail_start);
    }
    return list;
}

// Q.K for one key row: the row is dequantized on the fly from its 8 Q4_0 blocks, so the score keeps
// the full FP32 precision of the stored values (a bf16/fp16 staging would cost 1e-3 relative).
__device__ __forceinline__ float dot_q4_0_row(const unsigned char* __restrict__ row,
                                              const float* __restrict__ qh) {
    float dot = 0.0f;
#pragma unroll
    for (int block = 0; block < kQ4_0HeadBlocks; ++block) {
        const float d           = q4_0_scale(row, block);
        const unsigned char* qs = row + block * kQ4_0BlockBytes + 2;
        const float* qb         = qh + block * kQ4_0BlockValues;
        float acc               = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            unsigned word;
            __builtin_memcpy(&word, qs + 4 * w, sizeof(word));
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int j  = 4 * w + m;
                const int lo = static_cast<int>((word >> (8 * m)) & 0x0fu) - 8;
                const int hi = static_cast<int>((word >> (8 * m + 4)) & 0x0fu) - 8;
                acc          = __fmaf_rn(static_cast<float>(lo), qb[j], acc);
                acc          = __fmaf_rn(static_cast<float>(hi), qb[j + 16], acc);
            }
        }
        dot = __fmaf_rn(d, acc, dot);
    }
    return dot;
}

__device__ __forceinline__ float dot_bf16_row(const unsigned char* __restrict__ row,
                                              const float* __restrict__ qh) {
    float dot = 0.0f;
#pragma unroll
    for (int chunk = 0; chunk < kD / 8; ++chunk) {
        unsigned words[4];
        __builtin_memcpy(words, row + chunk * 16, sizeof(words));
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int dim = chunk * 8 + 2 * w;
            dot = __fmaf_rn(__uint_as_float((words[w] & 0xffffu) << 16), qh[dim], dot);
            dot = __fmaf_rn(__uint_as_float(words[w] & 0xffff0000u), qh[dim + 1], dot);
        }
    }
    return dot;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Writes one query head's 256 output dims after the merge/normalization: optional inverse Hadamard,
// sigmoid gate from the fused qkv projection (or the q projection buffer directly, see `gate_ld`),
// BF16 or FP32 store.
template <bool StoreF32>
__device__ __forceinline__ void store_output_row(float (&values)[8], int token, int head,
                                                 const hip_bfloat16* __restrict__ gate_src,
                                                 std::int32_t gate_ld, void* __restrict__ out,
                                                 int lane) {
    const hip_bfloat16* gate =
        gate_src + static_cast<std::int64_t>(token) * gate_ld + head * 2 * kD + kD;
    const std::int64_t base =
        static_cast<std::int64_t>(token) * kQsaOutLd + static_cast<std::int64_t>(head) * kD;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + kWarpSize * r;
        const float g = sigmoid(bf16_to_float(gate[d]));
        const float value = values[r] * g;
        if constexpr (StoreF32) {
            static_cast<float*>(out)[base + d] = value;
        } else {
            static_cast<hip_bfloat16*>(out)[base + d] = float_to_bf16(value);
        }
    }
}

template <KvFormat Format, bool Split, bool StoreF32>
__global__ __launch_bounds__(kAttnThreads) void qsa_attention_kernel(
    QsaKvCache cache, const hip_bfloat16* __restrict__ q, const hip_bfloat16* __restrict__ qkv,
    std::int32_t gate_ld, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ selected, const std::int32_t* __restrict__ counts,
    std::int32_t splits, float* __restrict__ part_o, float* __restrict__ part_ml,
    void* __restrict__ out) {
    using Layout = AttnLayout<Format>;
    constexpr int kRowBytes = Layout::row_bytes;
    __shared__ __align__(16) unsigned char smem[Layout::bytes];
    float* sq          = reinterpret_cast<float*>(smem + Layout::q);
    unsigned char* sk  = smem + Layout::kraw;
    unsigned char* svr = smem + Layout::vraw;
    float* sv          = reinterpret_cast<float*>(smem + Layout::v);
    int* spos          = reinterpret_cast<int*>(smem + Layout::pos);

    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;   // == query head row
    const int lane    = thread & 31;
    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int token   = static_cast<int>(blockIdx.z);

    const KeyList list      = make_key_list(positions[token], counts[token]);
    const std::int32_t* sel = selected + static_cast<std::int64_t>(token) * kIdxTopBlocks;
    const int chunks        = (list.keys + kChunkKeys - 1) / kChunkKeys;
    const int per_split     = (chunks + splits - 1) / splits;
    const int chunk_begin   = split * per_split;
    const int chunk_end     = min(chunks, chunk_begin + per_split);
    const std::int64_t unit =
        (static_cast<std::int64_t>(token) * kQsaKvHeads + kv_head) * splits + split;

    if constexpr (Split) {
        if (chunk_begin >= chunk_end) {  // no keys: publish empty ml; the merge skips part_o
            if (thread < kRows) {
                part_ml[(unit * kRows + thread) * 2]     = -INFINITY;
                part_ml[(unit * kRows + thread) * 2 + 1] = 0.0f;
            }
            return;
        }
    }

    // Query row of this wave's head, as FP32 (optionally rotated).
    {
        const hip_bfloat16* src =
            q + (static_cast<std::int64_t>(token) * kQsaHeads + kv_head * kQsaGroup + warp) * kD;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = bf16_to_float(src[lane + kWarpSize * r]);
        if (cache.hadamard) normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int r = 0; r < 8; ++r) sq[warp * kD + lane + kWarpSize * r] = values[r];
    }
    __syncthreads();
    const float* qh = sq + warp * kD;

    float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
        const int key_base = chunk * kChunkKeys;
        const int valid    = min(kChunkKeys, list.keys - key_base);
        __syncthreads();  // previous chunk's P.V reads of sv/sk are done
        if (thread < kChunkKeys) {
            spos[thread] = thread < valid ? list.position(sel, key_base + thread) : -1;
        }
        __syncthreads();

        // Stage this chunk's K/V rows (16 bytes per access; every row is 16-byte aligned).
        constexpr int kChunksPerRow = kRowBytes / 16;
        for (int u = thread; u < kChunkKeys * kChunksPerRow; u += kAttnThreads) {
            const int key = u / kChunksPerRow;
            const int part = u - key * kChunksPerRow;
            const int p    = spos[key];
            int4 packed    = make_int4(0, 0, 0, 0);
            if (p >= 0) {
                __builtin_memcpy(&packed, kv_row(cache, kv_head, p, false) + part * 16, sizeof(packed));
            }
            __builtin_memcpy(sk + key * kRowBytes + part * 16, &packed, sizeof(packed));
            packed = make_int4(0, 0, 0, 0);
            if (p >= 0) {
                __builtin_memcpy(&packed, kv_row(cache, kv_head, p, true) + part * 16, sizeof(packed));
            }
            __builtin_memcpy(svr + key * kRowBytes + part * 16, &packed, sizeof(packed));
        }
        __syncthreads();

        // V rows into FP32 LDS with a stride that keeps every lane's reads conflict-free.
        for (int i = thread; i < kChunkKeys * kD; i += kAttnThreads) {
            const int key = i / kD;
            const int dim = i - key * kD;
            if constexpr (Format == KvFormat::Q4_0) {
                const unsigned char* row = svr + key * kRowBytes;
                const int block          = dim >> 5;
                const int j              = dim & 31;
                const unsigned char* qs  = row + block * kQ4_0BlockBytes + 2;
                const int packed         = static_cast<int>(qs[j & 15]);
                const int nibble         = (j & 16) ? ((packed >> 4) & 0x0f) : (packed & 0x0f);
                sv[key * kVStride + dim] =
                    static_cast<float>(nibble - 8) * q4_0_scale(row, block);
            } else {
                unsigned short bits;
                __builtin_memcpy(&bits, svr + key * kRowBytes + dim * 2, sizeof(bits));
                sv[key * kVStride + dim] = __uint_as_float(static_cast<unsigned>(bits) << 16);
            }
        }
        __syncthreads();

        // S = Q K^T: lane = key (only the first `kChunkKeys` of the 32 lanes carry a key).
        float score = -INFINITY;
        if (lane < kChunkKeys) {
            const unsigned char* row = sk + lane * kRowBytes;
            const float dot          = (Format == KvFormat::Q4_0) ? dot_q4_0_row(row, qh)
                                                                  : dot_bf16_row(row, qh);
            score = lane < valid ? dot * kScaleLog2 : -INFINITY;
        }

        // FP32 online softmax over the chunk (one wave per query head).
        const float chunk_max = warp_max(score);
        const float m_new     = fmaxf(m_run, chunk_max);
        const float alpha     = (m_run == -INFINITY) ? 0.0f : exp2f(m_run - m_new);
        const float p         = (lane < valid) ? exp2f(score - m_new) : 0.0f;
        l_run                 = l_run * alpha + warp_sum(p);
        m_run                 = m_new;

        // O = alpha * O + P V. Lane l owns dims l + 32 r of this wave's head.
#pragma unroll
        for (int r = 0; r < 8; ++r) o[r] *= alpha;
        for (int key = 0; key < valid; ++key) {
            const float pk = __shfl_sync(kFullWarpMask, p, key);
            if (pk == 0.0f) continue;
            const float* vrow = sv + key * kVStride + lane;
#pragma unroll
            for (int r = 0; r < 8; ++r) o[r] = __fmaf_rn(pk, vrow[kWarpSize * r], o[r]);
        }
        __syncthreads();
    }

    const int head = kv_head * kQsaGroup + warp;
    if constexpr (Split) {
        (void)head;
        if (lane == 0) {
            part_ml[(unit * kRows + warp) * 2]     = m_run;
            part_ml[(unit * kRows + warp) * 2 + 1] = l_run;
        }
        float* dst = part_o + unit * kRows * kD + warp * kD;
#pragma unroll
        for (int r = 0; r < 8; ++r) dst[lane + kWarpSize * r] = o[r];
    } else {
        const float inv = l_run > 0.0f ? 1.0f / l_run : 0.0f;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = o[r] * inv;
        if (cache.hadamard) normalized_hadamard_d256_inplace(values, lane);
        store_output_row<StoreF32>(values, token, head, qkv, gate_ld, out, lane);
    }
}

// ---------------------------------------------------------------------------------------------
// Prefill attention (T > qsa_attention_splits limit): one workgroup per (token, KV head), 32 keys
// per chunk, 8 waves, FP32 everywhere.
//   Q.K: wave w dequantizes Q4_0 block w of every key (lane = key) and accumulates that 32-dim
//   slice of all 8 head scores, so each K value is dequantized exactly once and the q row of a
//   dim is one 16-byte LDS broadcast for all heads. The softmax wave sums the 8 block slices.
//   P.V: wave w owns output dims [32 w, 32 w + 32) (exactly one Q4_0 block), lane = dim, and
//   carries one FP32 accumulator per query head; P arrives as two float4 per key and V is
//   dequantized on the fly. No cross-lane reduction is needed anywhere.
// The online softmax stays per (token, head) with the same alpha/m/l bookkeeping as the split
// kernel; only the dot-product reduction tree and the 32-key chunk length change the rounding
// order (measured drift vs the FP64 oracle: ~8e-7 relative rms).
constexpr int kPrefillChunk = 32;

template <KvFormat Format>
struct PrefillLayout {
    static constexpr int row_bytes = Format == KvFormat::BF16 ? kBf16HeadBytes : kQ4_0HeadBytes;
    static constexpr int q         = 0;                                  // float [256][8]
    static constexpr int part      = q + kD * kRows * 4;                 // float [8][8][32]
    static constexpr int pt        = part + kRows * kRows * kPrefillChunk * 4;  // float [32][8]
    static constexpr int ml        = pt + kPrefillChunk * kRows * 4;     // float m[8], l[8], a[8]
    static constexpr int kraw      = ml + kRows * 3 * 4;
    static constexpr int vraw      = kraw + kPrefillChunk * row_bytes;   // u8 [32][row_bytes]
    static constexpr int outt      = q;                                  // float [8][256], q dead
    static constexpr int bytes     = vraw + kPrefillChunk * row_bytes;
};
static_assert(PrefillLayout<KvFormat::Q4_0>::bytes < 64 * 1024);
static_assert(PrefillLayout<KvFormat::BF16>::bytes < 64 * 1024);

template <KvFormat Format, bool StoreF32>
__global__ __launch_bounds__(kAttnThreads) void qsa_attention_prefill_kernel(
    QsaKvCache cache, const hip_bfloat16* __restrict__ q, const hip_bfloat16* __restrict__ gate,
    std::int32_t gate_ld, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ selected, const std::int32_t* __restrict__ counts,
    void* __restrict__ out) {
    using Layout            = PrefillLayout<Format>;
    constexpr int kRowBytes = Layout::row_bytes;
    __shared__ __align__(16) unsigned char smem[Layout::bytes];
    float* sq            = reinterpret_cast<float*>(smem + Layout::q);
    float* spart         = reinterpret_cast<float*>(smem + Layout::part);
    float* spt           = reinterpret_cast<float*>(smem + Layout::pt);
    float* sm            = reinterpret_cast<float*>(smem + Layout::ml);
    float* sl            = sm + kRows;
    float* sinv          = sl + kRows;
    unsigned char* skraw = smem + Layout::kraw;
    unsigned char* svraw = smem + Layout::vraw;
    float* sout          = reinterpret_cast<float*>(smem + Layout::outt);

    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;
    const int lane    = thread & 31;
    const int kv_head = static_cast<int>(blockIdx.x);
    const int token   = static_cast<int>(blockIdx.y);

    const KeyList list      = make_key_list(positions[token], counts[token]);
    const std::int32_t* sel = selected + static_cast<std::int64_t>(token) * kIdxTopBlocks;
    const int chunks        = (list.keys + kPrefillChunk - 1) / kPrefillChunk;

    if (thread < kRows) {
        sm[thread] = -INFINITY;
        sl[thread] = 0.0f;
    }

    // Query row of this wave's head as FP32 (optionally rotated), stored transposed so a QK lane
    // fetches all 8 heads of one dim with two 16-byte broadcast loads.
    {
        const hip_bfloat16* src =
            q + (static_cast<std::int64_t>(token) * kQsaHeads + kv_head * kQsaGroup + warp) * kD;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = bf16_to_float(src[lane + kWarpSize * r]);
        if (cache.hadamard) normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int r = 0; r < 8; ++r) sq[(lane + kWarpSize * r) * kRows + warp] = values[r];
    }
    __syncthreads();

    float o[kRows] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int key_base = chunk * kPrefillChunk;
        const int valid    = min(kPrefillChunk, list.keys - key_base);
        __syncthreads();  // the previous chunk's P.V reads of svraw are done
        {
            constexpr int kParts = kRowBytes / 16;
            for (int u = thread; u < kPrefillChunk * kParts; u += kAttnThreads) {
                const int key  = u / kParts;
                const int part = u - key * kParts;
                if (key >= valid) continue;
                const int p = list.position(sel, key_base + key);
                if (p < 0) continue;
                const int4 krow = __ldg(reinterpret_cast<const int4*>(
                    kv_row(cache, kv_head, p, false) + part * 16));
                __builtin_memcpy(skraw + key * kRowBytes + part * 16, &krow, sizeof(krow));
                const int4 vrow = __ldg(reinterpret_cast<const int4*>(
                    kv_row(cache, kv_head, p, true) + part * 16));
                __builtin_memcpy(svraw + key * kRowBytes + part * 16, &vrow, sizeof(vrow));
            }
        }
        __syncthreads();

        // ---- S = Q K^T for the chunk: 8 heads x 32 keys, FP32. Wave w dequantizes block w of
        // every key (lane = key) and accumulates the 32-dim slice of all 8 head scores; the
        // softmax wave adds the 8 slices. No cross-lane reduction is needed anywhere.
        {
            const int my_key    = lane;
            float acc[kRows]    = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (my_key < valid) {
                const unsigned char* row = skraw + my_key * kRowBytes;
                float kv[32];
                if constexpr (Format == KvFormat::Q4_0) {
                    const unsigned char* block = row + warp * kQ4_0BlockBytes;
                    unsigned short sbits;
                    __builtin_memcpy(&sbits, block, sizeof(sbits));
                    const float d = half_bits_to_float(sbits);
#pragma unroll
                    for (int w4 = 0; w4 < 4; ++w4) {
                        unsigned word;
                        __builtin_memcpy(&word, block + 2 + 4 * w4, sizeof(word));
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            const int byte     = static_cast<int>((word >> (8 * m)) & 0xffu);
                            kv[4 * w4 + m]      = static_cast<float>((byte & 0x0f) - 8) * d;
                            kv[4 * w4 + m + 16] =
                                static_cast<float>(((byte >> 4) & 0x0f) - 8) * d;
                        }
                    }
                } else {
                    const unsigned char* block = row + warp * 32 * 2;
#pragma unroll
                    for (int u = 0; u < 16; ++u) {
                        unsigned word;
                        __builtin_memcpy(&word, block + 4 * u, sizeof(word));
                        kv[2 * u]     = __uint_as_float((word & 0xffffu) << 16);
                        kv[2 * u + 1] = __uint_as_float(word & 0xffff0000u);
                    }
                }
                // q is read once per (dim, head) and broadcast to all 32 keys of the wave.
#pragma unroll 8
                for (int d = 0; d < 32; ++d) {
                    const int dim   = warp * 32 + d;
                    const float4 lo = *reinterpret_cast<const float4*>(sq + dim * kRows);
                    const float4 hi = *reinterpret_cast<const float4*>(sq + dim * kRows + 4);
                    const float v   = kv[d];
                    acc[0]          = __fmaf_rn(lo.x, v, acc[0]);
                    acc[1]          = __fmaf_rn(lo.y, v, acc[1]);
                    acc[2]          = __fmaf_rn(lo.z, v, acc[2]);
                    acc[3]          = __fmaf_rn(lo.w, v, acc[3]);
                    acc[4]          = __fmaf_rn(hi.x, v, acc[4]);
                    acc[5]          = __fmaf_rn(hi.y, v, acc[5]);
                    acc[6]          = __fmaf_rn(hi.z, v, acc[6]);
                    acc[7]          = __fmaf_rn(hi.w, v, acc[7]);
                }
            }
#pragma unroll
            for (int h = 0; h < kRows; ++h) {
                spart[(warp * kRows + h) * kPrefillChunk + my_key] = acc[h];
            }
        }
        __syncthreads();

        // ---- FP32 online softmax, one wave per query head, lane = key.
        {
            float score = -INFINITY;
            if (lane < valid) {
                score = 0.0f;
#pragma unroll
                for (int w = 0; w < kRows; ++w)
                    score += spart[(w * kRows + warp) * kPrefillChunk + lane];
                score *= kScaleLog2;
            }
            const float chunk_max = warp_max(score);
            const float m_old     = sm[warp];
            const float m_new     = fmaxf(m_old, chunk_max);
            const float alpha     = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
            const float p         = (lane < valid) ? exp2f(score - m_new) : 0.0f;
            const float lsum      = warp_sum(p);
            if (lane == 0) {
                sm[warp]   = m_new;
                sl[warp]   = sl[warp] * alpha + lsum;
                sinv[warp] = alpha;
            }
            spt[lane * kRows + warp] = p;
        }
        __syncthreads();

        // ---- O = alpha * O + P V, wave w owns output dims [32 w, 32 w + 32) for all heads.
        {
            const int dim     = warp * kWarpSize + lane;
            const float4 a_lo = *reinterpret_cast<const float4*>(sinv);
            const float4 a_hi = *reinterpret_cast<const float4*>(sinv + 4);
            o[0] *= a_lo.x;
            o[1] *= a_lo.y;
            o[2] *= a_lo.z;
            o[3] *= a_lo.w;
            o[4] *= a_hi.x;
            o[5] *= a_hi.y;
            o[6] *= a_hi.z;
            o[7] *= a_hi.w;
#pragma unroll 4
            for (int key = 0; key < valid; ++key) {
                float v;
                if constexpr (Format == KvFormat::Q4_0) {
                    const unsigned char* block =
                        svraw + key * kRowBytes + warp * kQ4_0BlockBytes;
                    unsigned short sbits;
                    __builtin_memcpy(&sbits, block, sizeof(sbits));
                    const float d    = half_bits_to_float(sbits);
                    const int packed = static_cast<int>(block[2 + (lane & 15)]);
                    const int nib    = (lane & 16) != 0 ? ((packed >> 4) & 0x0f) : (packed & 0x0f);
                    v                = static_cast<float>(nib - 8) * d;
                } else {
                    unsigned short bits;
                    __builtin_memcpy(&bits, svraw + key * kRowBytes + dim * 2, sizeof(bits));
                    v = __uint_as_float(static_cast<unsigned>(bits) << 16);
                }
                const float4 plo = *reinterpret_cast<const float4*>(spt + key * kRows);
                const float4 phi = *reinterpret_cast<const float4*>(spt + key * kRows + 4);
                o[0]             = __fmaf_rn(plo.x, v, o[0]);
                o[1]             = __fmaf_rn(plo.y, v, o[1]);
                o[2]             = __fmaf_rn(plo.z, v, o[2]);
                o[3]             = __fmaf_rn(plo.w, v, o[3]);
                o[4]             = __fmaf_rn(phi.x, v, o[4]);
                o[5]             = __fmaf_rn(phi.y, v, o[5]);
                o[6]             = __fmaf_rn(phi.z, v, o[6]);
                o[7]             = __fmaf_rn(phi.w, v, o[7]);
            }
        }
    }

    __syncthreads();
    if (thread < kRows) sinv[thread] = sl[thread] > 0.0f ? 1.0f / sl[thread] : 0.0f;
    __syncthreads();
    {
        const int dim = warp * kWarpSize + lane;
#pragma unroll
        for (int h = 0; h < kRows; ++h) sout[h * kD + dim] = o[h] * sinv[h];
    }
    __syncthreads();

    const int head = kv_head * kQsaGroup + warp;
    float values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) values[r] = sout[warp * kD + lane + kWarpSize * r];
    if (cache.hadamard) normalized_hadamard_d256_inplace(values, lane);
    store_output_row<StoreF32>(values, token, head, gate, gate_ld, out, lane);
}

// Split-K merge: one workgroup per (token, query head); thread d owns output dim d. Every split's
// partial is loaded up front, independently of the split weights warp 0 forms meanwhile.
constexpr int kMergeThreads = kD;

template <bool StoreF32>
__global__ __launch_bounds__(kMergeThreads) void qsa_attention_merge_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, std::int32_t splits,
    const hip_bfloat16* __restrict__ qkv, std::int32_t gate_ld, bool hadamard,
    void* __restrict__ out) {
    static_assert(kMaxSplits <= 64, "warp 0 reads two split states per lane");
    __shared__ float weight[kMaxSplits];
    __shared__ float row_values[kD];
    __shared__ float inv_total;
    __shared__ int active_end;
    const int thread  = static_cast<int>(threadIdx.x);
    const int lane    = thread & 31;
    const int token   = static_cast<int>(blockIdx.x) / kQsaHeads;
    const int head    = static_cast<int>(blockIdx.x) % kQsaHeads;
    const int kv_head = head / kQsaGroup;
    const int row     = head - kv_head * kQsaGroup;
    const std::int64_t base =
        (static_cast<std::int64_t>(token) * kQsaKvHeads + kv_head) * splits;
    const float* src = part_o + (base * kQsaGroup + row) * kD + thread;

    if (thread < 32) {
        float2 ml[2];
        int last_active = -1;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s = lane + 32 * k;
            if (s < splits) {
                __builtin_memcpy(&ml[k], part_ml + ((base + s) * kQsaGroup + row) * 2, sizeof(float2));
            } else {
                ml[k] = make_float2(-INFINITY, 0.0f);
            }
            if (ml[k].y > 0.0f) last_active = s;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            last_active = max(last_active, __shfl_xor_sync(kFullWarpMask, last_active, offset));
        }
        float m_max = -INFINITY;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (ml[k].y > 0.0f) m_max = fmaxf(m_max, ml[k].x);
        }
        m_max       = warp_max(m_max);
        float total = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s   = lane + 32 * k;
            const float w = ml[k].y > 0.0f ? exp2f(ml[k].x - m_max) : 0.0f;
            if (s < kMaxSplits) weight[s] = w;
            total += w * ml[k].y;
        }
        total = warp_sum(total);
        if (lane == 0) {
            inv_total  = total > 0.0f ? 1.0f / total : 0.0f;
            active_end = last_active + 1;
        }
    }
    __syncthreads();
    const int n_active = active_end;
    constexpr std::int64_t kSplitStride = static_cast<std::int64_t>(kQsaGroup) * kD;
    float acc                           = 0.0f;
    int s                               = 0;
    for (; s + 4 <= n_active; s += 4) {
        acc += weight[s] * src[s * kSplitStride];
        acc += weight[s + 1] * src[(s + 1) * kSplitStride];
        acc += weight[s + 2] * src[(s + 2) * kSplitStride];
        acc += weight[s + 3] * src[(s + 3) * kSplitStride];
    }
    for (; s < n_active; ++s) acc += weight[s] * src[s * kSplitStride];
    row_values[thread] = acc * inv_total;
    __syncthreads();
    if (thread < 32) {
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = row_values[lane + kWarpSize * r];
        if (hadamard) normalized_hadamard_d256_inplace(values, lane);
        store_output_row<StoreF32>(values, token, head, qkv, gate_ld, out, lane);
    }
}

// ---------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------
int32_t cached_compute_units() {
    static std::atomic<int32_t> cached{0};
    const int32_t value = cached.load(std::memory_order_relaxed);
    if (value > 0) return value;
    int device = 0;
    int units  = 60;  // gfx1101 (RX 7800 XT)
    if (hipGetDevice(&device) == hipSuccess) {
        int queried = 0;
        if (hipDeviceGetAttribute(&queried, hipDeviceAttributeMultiprocessorCount, device) ==
                hipSuccess &&
            queried > 0) {
            units = queried;
        }
    }
    cached.store(units, std::memory_order_relaxed);
    return units;
}

std::size_t split_workspace_bytes(int32_t tokens, int32_t splits) {
    if (splits <= 1) return 0;
    const std::size_t units =
        static_cast<std::size_t>(tokens) * kQsaKvHeads * static_cast<std::size_t>(splits) * kRows;
    return units * (static_cast<std::size_t>(kD) + 2) * sizeof(float);
}

template <KvFormat Format, bool StoreF32>
void launch(const QsaKvCache& cache, const hip_bfloat16* q, const hip_bfloat16* qkv,
            std::int32_t gate_ld, const std::int32_t* positions,
            const std::int32_t* selected, const std::int32_t* counts, int32_t tokens,
            int32_t splits, float* part_o, float* part_ml, void* out, hipStream_t stream) {
    if (splits > 1) {
        const dim3 grid(static_cast<unsigned>(splits), kQsaKvHeads, static_cast<unsigned>(tokens));
        qsa_attention_kernel<Format, true, StoreF32><<<grid, dim3(kAttnThreads), 0, stream>>>(
            cache, q, qkv, gate_ld, positions, selected, counts, splits, part_o, part_ml, out);
        qsa_attention_merge_kernel<StoreF32>
            <<<dim3(static_cast<unsigned>(tokens * kQsaHeads)), dim3(kMergeThreads), 0, stream>>>(
                part_o, part_ml, splits, qkv, gate_ld, cache.hadamard, out);
    } else {
        // Profiling A/B hook: QWR_QSA_LEGACY=1 runs the previous SIMT chunk-24 kernel so both
        // variants can be timed in the same process under the same GPU load. Unset in production.
        const bool legacy = std::getenv("QWR_QSA_LEGACY") != nullptr;
        if (legacy) {
            const dim3 grid(static_cast<unsigned>(splits), kQsaKvHeads,
                            static_cast<unsigned>(tokens));
            qsa_attention_kernel<Format, false, StoreF32><<<grid, dim3(kAttnThreads), 0, stream>>>(
                cache, q, qkv, gate_ld, positions, selected, counts, 1, nullptr, nullptr, out);
        } else {
            const dim3 grid(kQsaKvHeads, static_cast<unsigned>(tokens));
            qsa_attention_prefill_kernel<Format, StoreF32>
                <<<grid, dim3(kAttnThreads), 0, stream>>>(cache, q, qkv, gate_ld, positions,
                                                         selected, counts, out);
        }
    }
}

template <bool StoreF32>
void dispatch_format(const QsaKvCache& cache, const hip_bfloat16* q, const hip_bfloat16* qkv,
                     std::int32_t gate_ld, const std::int32_t* positions,
                     const std::int32_t* selected, const std::int32_t* counts, int32_t tokens,
                     int32_t splits, float* part_o, float* part_ml, void* out,
                     hipStream_t stream) {
    if (cache.format == KvFormat::Q4_0) {
        launch<KvFormat::Q4_0, StoreF32>(cache, q, qkv, gate_ld, positions, selected, counts,
                                         tokens, splits, part_o, part_ml, out, stream);
    } else if (cache.format == KvFormat::BF16) {
        launch<KvFormat::BF16, StoreF32>(cache, q, qkv, gate_ld, positions, selected, counts,
                                         tokens, splits, part_o, part_ml, out, stream);
    } else {
        throw std::invalid_argument("qsa_attention: the ROCm QSA path supports Q4_0 and BF16 only");
    }
}

template <bool StoreF32>
void attention_impl(const QsaKvCache& cache, const hip_bfloat16* q, const hip_bfloat16* qkv,
                    std::int32_t gate_ld, const std::int32_t* positions,
                    const std::int32_t* selected, const std::int32_t* counts, int32_t tokens,
                    void* workspace, std::size_t workspace_bytes, void* out,
                    hipStream_t stream) {
    if (tokens <= 0) return;
    const int32_t splits = qsa_attention_splits(tokens);
    float* part_o        = nullptr;
    float* part_ml       = nullptr;
    if (splits > 1) {
        if (workspace_bytes < split_workspace_bytes(tokens, splits)) {
            throw std::invalid_argument("qsa_attention: workspace too small");
        }
        const std::size_t units =
            static_cast<std::size_t>(tokens) * kQsaKvHeads * splits * kRows;
        part_o  = static_cast<float*>(workspace);
        part_ml = part_o + units * kD;
    }
    dispatch_format<StoreF32>(cache, q, qkv, gate_ld, positions, selected, counts, tokens, splits,
                              part_o, part_ml, out, stream);
}

}  // namespace

std::int32_t qsa_attention_splits(std::int32_t tokens) {
    if (tokens <= 0) return 1;
    if (tokens > kSplitTokenLimit) return 1;
    // One workgroup per (token, KV head, split); spread the two KV heads of a decode step over the
    // compute units, capped so every split still gets at least one 24-key chunk.
    const int32_t units = tokens * kQsaKvHeads;
    const int32_t want  = (cached_compute_units() + units - 1) / units;
    return std::clamp(want, 1, kMaxSplits);
}

std::size_t qsa_attention_workspace_bytes(std::int32_t max_tokens) {
    std::size_t bytes = 0;
    for (int32_t t = 1; t <= std::min(max_tokens, kSplitTokenLimit); ++t) {
        bytes = std::max(bytes, split_workspace_bytes(t, qsa_attention_splits(t)));
    }
    return bytes;
}

void qsa_attention(const QsaKvCache& cache, const hip_bfloat16* q, const hip_bfloat16* qkv,
                   const std::int32_t* positions, const std::int32_t* selected,
                   const std::int32_t* counts, std::int32_t tokens, void* workspace,
                   std::size_t workspace_bytes, hip_bfloat16* out, hipStream_t stream,
                   std::int32_t gate_ld) {
    attention_impl<false>(cache, q, qkv, gate_ld, positions, selected, counts, tokens, workspace,
                          workspace_bytes, out, stream);
}

void qsa_attention_f32(const QsaKvCache& cache, const hip_bfloat16* q, const hip_bfloat16* qkv,
                       const std::int32_t* positions, const std::int32_t* selected,
                       const std::int32_t* counts, std::int32_t tokens, void* workspace,
                       std::size_t workspace_bytes, float* out, hipStream_t stream,
                       std::int32_t gate_ld) {
    attention_impl<true>(cache, q, qkv, gate_ld, positions, selected, counts, tokens, workspace,
                         workspace_bytes, out, stream);
}

}  // namespace qwr::kernels
