// QWR_W12_MB_ATTN_GDN_T8=1 (default OFF): fused GDN verify prologue for T = 2..8.
//
// The master verify pass runs three launches per GDN layer before the recurrence can start:
//   gdn_conv_record       qkvz -> conv_out (bf16 [T][8192]) + conv record (raw inputs)
//   gdn_gating            ab   -> g, beta (fp32 [T][32] each)
//   gdn_recurrent_record  conv_out + g + beta -> core + key/value/gate records
// The first two exist only to materialise conv_out, g and beta in VRAM for the third. At T <= 8
// those intermediates are 8192*T bf16 and 32*T fp32 per layer, and the three launches are latency
// bubbles sitting between two large GEMVs (qkv/z before, out_norm/out after).
//
// This kernel folds all three into one launch. Every CTA owns one (value head, 16-row state tile):
//   * it computes the conv columns it needs -- q and k of its q/k head (all 128 lanes), v of its
//     value head (the 16 channels of its tile),
//   * it computes the gate of its value head (one lane per column),
//   * then it keeps its [16 v][128 k] FP32 state tile in registers and steps every column of the
//     step sequentially, exactly like gdn_recurrent_record.
// The state is loaded once per layer and never re-read; conv_out, g and beta are not written at
// all. Every record plane the acceptance fold consumes (conv raw columns, key, value, gate) is
// still written with the same values, so gdn_fold is untouched.
//
// Arithmetic is copied expression-for-expression from causal_conv1d.cuh (conv_record_kernel),
// gating.cuh (gating_kernel) and recurrent.cuh (staged_record_fast): same bf16 rounding of the
// conv/SiLU output, same FP32 fmaf chain of the delta rule, same record layouts. Outputs are
// bit-identical to the three-launch path.

#include "kernels/gdn/gdn.h"
#include "kernels/gdn/recurrent.cuh"

#include "core/device.h"

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace gdn {
namespace {

using gdn_dims::kConvChannels;
using gdn_dims::kQkvzLd;

// Same expression as causal_conv1d.cuh conv4_silu(): tap 0 (oldest) first, then three fmaf, then
// FP32 SiLU. Kept local so this file does not instantiate the static conv kernels again.
__device__ __forceinline__ float conv4_silu_fused(float4 w, hip_bfloat16 x0, hip_bfloat16 x1,
                                                  hip_bfloat16 x2, hip_bfloat16 x3) {
    float acc = w.x * bf16_to_f32(x0);
    acc       = fmaf(w.y, bf16_to_f32(x1), acc);
    acc       = fmaf(w.z, bf16_to_f32(x2), acc);
    acc       = fmaf(w.w, bf16_to_f32(x3), acc);
    return silu(acc);
}

// One thread = one channel: load the width-4 weight and the three history taps once, then stream
// the T raw columns through registers exactly like conv_record_kernel<ExactT>. `destination` is the
// bf16 conv plane this CTA keeps in LDS (row stride `ld`, column `column`); `conv_record` (already
// offset to this channel's first column) receives the raw input when non-null.
// `Tree4`: column 3 is the branch-b sibling of column 1, so its four taps are the ones column 1
// used (history || x0 || x3) -- the rolling window is snapshotted at the top of column 1 and
// restored before column 3, so the branch never sees the raw inputs of columns 1 / 2.
template <bool Tree4>
__device__ __forceinline__ void fused_conv_scan(const hip_bfloat16* xs, const float* weight,
                                                std::int64_t channel,
                                                const hip_bfloat16* history,
                                                hip_bfloat16* destination, std::int32_t ld,
                                                std::int32_t column, hip_bfloat16* conv_record,
                                                std::int32_t tokens) {
    const float4 w = load_vec<float4>(weight + channel * 4);
    hip_bfloat16 s0 = history[channel];
    hip_bfloat16 s1 = history[kConvChannels + channel];
    hip_bfloat16 s2 = history[2 * kConvChannels + channel];
    [[maybe_unused]] hip_bfloat16 fork0 = s0;
    [[maybe_unused]] hip_bfloat16 fork1 = s1;
    [[maybe_unused]] hip_bfloat16 fork2 = s2;
    const std::int32_t branch_base = (tokens == 6) ? 4 : 3;
    for (std::int32_t t = 0; t < tokens; ++t) {
        if constexpr (Tree4) {
            if (t == 1) {  // the window branch slots (slot 3 for T=4, slots 4/5 for T=6) start from
                fork0 = s0;
                fork1 = s1;
                fork2 = s2;
            } else if (t >= branch_base) {
                s0 = fork0;
                s1 = fork1;
                s2 = fork2;
            }
        }
        const hip_bfloat16 x3 = xs[static_cast<std::int64_t>(t) * kQkvzLd + channel];
        destination[static_cast<std::int64_t>(t) * ld + column] =
            to_bf16(conv4_silu_fused(w, s0, s1, s2, x3));
        if (conv_record != nullptr) {
            conv_record[static_cast<std::int64_t>(t) * kConvChannels] = x3;
        }
        s0 = s1;
        s1 = s2;
        s2 = x3;
    }
}

}  // namespace

// Grid (kValueHeadCount, 1, kStateTiles), block (kWaveSize, kNumWarps) -- identical to
// gdn_recurrent_record, so the state tile split is the one the fold and the decode path use.
// `Fast` (QWR_W12_OV2_QSA_GDN=1) only changes scheduling, never arithmetic: the 16 value conv
// channels of this tile are spread one per 8 lanes over all four waves (instead of filling warp 0)
// so every wave scans the same number of columns, and the recurrence runs a two-step register
// pipeline (value scalar plus scaled key/query row of the next column) so the serial chain between
// two columns only consumes registers.
// `Tree4` (ORDER II FUTURA, T == 4 tree) only changes which state a column starts from: column 0
// advances, columns 1 and 2 chain from it, column 3 is restarted from the register copy taken right
// after column 0. Record planes are inputs, so they are written identically either way.
template <bool Fast, bool Tree4>
static __global__ void __launch_bounds__(kThreads, 4)
    gdn_verify_fused_kernel(const hip_bfloat16* __restrict__ qkvz, const float* __restrict__ conv_w,
                            const float* __restrict__ ab, const float* __restrict__ ssm_a,
                            const float* __restrict__ dt_bias, float* __restrict__ recurrent,
                            hip_bfloat16* __restrict__ conv_states,
                            const GdnStepControl* __restrict__ control,
                            hip_bfloat16* __restrict__ conv_record,
                            hip_bfloat16* __restrict__ key_record,
                            hip_bfloat16* __restrict__ value_record,
                            uint2* __restrict__ gate_record, hip_bfloat16* __restrict__ out,
                            std::int32_t layer, std::int32_t tokens) {
    constexpr int kPacksPerColumn = kStateDim / 8;

    __shared__ __align__(16) hip_bfloat16 key_raw[gdn_dims::kMaxRecordWidth][kStateDim];
    __shared__ __align__(16) hip_bfloat16 query_raw[gdn_dims::kMaxRecordWidth][kStateDim];
    __shared__ __align__(16) hip_bfloat16 value_raw[gdn_dims::kMaxRecordWidth][kBlockDv];
    __shared__ float key_scale[gdn_dims::kMaxRecordWidth];
    __shared__ float query_scale[gdn_dims::kMaxRecordWidth];
    __shared__ float decay[gdn_dims::kMaxRecordWidth];
    __shared__ uint2 gate_raw[gdn_dims::kMaxRecordWidth];

    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const int thread               = warp * kWaveSize + lane;
    const std::uint32_t value_head = static_cast<std::uint32_t>(blockIdx.x);
    const std::int32_t state_tile  = static_cast<std::int32_t>(blockIdx.z);
    const std::uint32_t qk_head    = value_head % static_cast<std::uint32_t>(kQkHeadCount);
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;
    const std::int32_t valid       = tokens;

    pdl_trigger();
    const std::int32_t src_slot   = pdl_load_settled(&control->source_slot);
    const float* const state_read = recurrent + state_layer_offset(src_slot, layer) + head_offset;
    float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, state_read, dv_base, dqk_base);
    pdl_wait();

    // Gate of this value head: gating_kernel's beta/g expressions, kept in registers per column.
    if (thread < valid) {
        const float* const ab_row = ab + static_cast<std::int64_t>(thread) * gdn_dims::kAbLd;
        const float gv =
            ssm_a[value_head] *
            softplus(ab_row[gdn_dims::kAlphaOffset + value_head] + dt_bias[value_head]);
        const float bv = sigmoid(ab_row[gdn_dims::kBetaOffset + value_head]);
        gate_raw[thread] = make_uint2(__float_as_uint(gv), __float_as_uint(bv));
    }

    // Conv columns: q/k of this CTA's q/k head (every lane owns one channel of each block) plus the
    // 16 value channels of this tile (one per lane, lanes 0..15). Conv record columns are disjoint:
    // q/k are written by tiles 0 of the value heads that name the q/k head (value_head < 16), v by
    // the tile that owns the channel, so every one of the 8192 raw columns is written exactly once.
    const hip_bfloat16* const xs      = pdl_coherent(qkvz);
    const hip_bfloat16* const history = conv_states + conv_layer_offset(src_slot, layer);
    const std::int64_t record_base    = record_column(layer, 0) * kConvChannels;
    {
        const std::int64_t channel_q = static_cast<std::int64_t>(qk_head) * kStateDim + thread;
        const bool record_qk         = state_tile == 0 && value_head < static_cast<std::uint32_t>(kQkHeadCount);
        fused_conv_scan<Tree4>(xs, conv_w, channel_q, history, &query_raw[0][0], kStateDim, thread,
                               record_qk ? conv_record + record_base + channel_q : nullptr, valid);
        // k block starts at qkvz column kKeyDim, v block at 2 * kKeyDim.
        const std::int64_t channel_k =
            static_cast<std::int64_t>(gdn_dims::kKeyDim) + channel_q;
        fused_conv_scan<Tree4>(xs, conv_w, channel_k, history, &key_raw[0][0], kStateDim, thread,
                               record_qk ? conv_record + record_base + channel_k : nullptr, valid);
    }
    if constexpr (Fast) {
        // One value channel per 8 lanes: threads 0,8,...,120 own columns 0..15, so the value scan is
        // spread evenly over the four waves instead of loading warp 0 with a third conv column.
        if ((thread & 7) == 0) {
            const int vcol = thread >> 3;
            const std::int64_t channel_v = 2 * static_cast<std::int64_t>(gdn_dims::kKeyDim) +
                                           static_cast<std::int64_t>(value_head) * kStateDim +
                                           static_cast<std::int64_t>(tile_dv) + vcol;
            fused_conv_scan<Tree4>(xs, conv_w, channel_v, history, &value_raw[0][0], kBlockDv, vcol,
                                   conv_record + record_base + channel_v, valid);
        }
    } else if (thread < kBlockDv) {
        const std::int64_t channel_v = 2 * static_cast<std::int64_t>(gdn_dims::kKeyDim) +
                                       static_cast<std::int64_t>(value_head) * kStateDim +
                                       static_cast<std::int64_t>(tile_dv) + thread;
        fused_conv_scan<Tree4>(xs, conv_w, channel_v, history, &value_raw[0][0], kBlockDv, thread,
                               conv_record + record_base + channel_v, valid);
    }
    __syncthreads();

    // Everything below mirrors staged_record_fast column for column.
    for (int token = warp; token < valid; token += kNumWarps) {
        const RawQkLane key = load_raw_qk_lane(key_raw[token], dqk_base);
        const float ks      = head_l2_scale(lane_sumsq(key.value), lane);
        const RawQkLane query = load_raw_qk_lane(query_raw[token], dqk_base);
        const float qs        = head_l2_scale(lane_sumsq(query.value), lane);
        if (lane == 0) {
            key_scale[token]   = ks;
            query_scale[token] = qs;
            decay[token]       = expf(__uint_as_float(gate_raw[token].x));
        }
    }

    if (state_tile == 0 && value_head < static_cast<std::uint32_t>(kQkHeadCount)) {
        for (int task = thread; task < valid * kPacksPerColumn; task += kThreads) {
            const int token = task / kPacksPerColumn;
            const int pack  = task - token * kPacksPerColumn;
            hip_bfloat16* destination = key_record +
                                        record_column(layer, token) * gdn_dims::kKeyDim +
                                        static_cast<std::int64_t>(qk_head) * kStateDim;
            store_vec(destination + pack * 8, load_vec<uint4>(&key_raw[token][pack * 8]));
        }
    }
    for (int task = thread; task < valid * (kBlockDv / 8); task += kThreads) {
        const int token = task / (kBlockDv / 8);
        const int pack  = task - token * (kBlockDv / 8);
        hip_bfloat16* destination = value_record +
                                    record_column(layer, token) * gdn_dims::kValueDim +
                                    static_cast<std::int64_t>(value_head) * kStateDim;
        store_vec(destination + tile_dv + pack * 8,
                  load_vec<uint4>(&value_raw[token][pack * 8]));
    }
    if (state_tile == 0) {
        for (int token = thread; token < valid; token += kThreads) {
            gate_record[record_column(layer, token) * kValueHeadCount + value_head] =
                gate_raw[token];
        }
    }
    __syncthreads();

    const int local_dv  = warp * kDvPerWarp;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);
    // Tree4: the state tile right after column 0, the fork point of the two branches. Kept in
    // registers only in the tree instantiation, so the chain path is unchanged.
    [[maybe_unused]] float state_fork[kDvPerWarp][kQkPerLane];
    // The recurrence is serial in `token` (every step reads the state the previous one wrote), so the
    // only latency that can be hidden is the row/gate fetch of the *next* column. Hoist it: every
    // token's key row, query row, L2 scales, gate and (Fast) value scalar plus its scaled key/query
    // vectors are read one step ahead, off the critical path.
    RawQkLane key_lane   = load_raw_qk_lane(key_raw[0], dqk_base);
    RawQkLane query_lane = load_raw_qk_lane(query_raw[0], dqk_base);
    float key_factor     = key_scale[0];
    float query_factor   = query_scale[0];
    float alpha          = decay[0];
    float beta           = __uint_as_float(gate_raw[0].y);
    [[maybe_unused]] float key_pipe[kQkPerLane];
    [[maybe_unused]] float query_pipe[kQkPerLane];
    [[maybe_unused]] float value_pipe = 0.0f;
    if constexpr (Fast) {
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) key_pipe[c] = key_lane.value[c] * key_factor;
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) query_pipe[c] = query_lane.value[c] * query_factor;
        value_pipe = bf16_to_f32(value_raw[0][local_dv + owned_row]);
    }
#pragma unroll 1
    for (std::int32_t token = 0; token < valid; ++token) {
        [[maybe_unused]] const RawQkLane key_now   = key_lane;
        [[maybe_unused]] const RawQkLane query_now = query_lane;
        [[maybe_unused]] const float key_now_factor   = key_factor;
        [[maybe_unused]] const float query_now_factor = query_factor;
        const float alpha_now         = alpha;
        const float beta_now          = beta;

        // Scaled rows of this column: precomputed by the previous iteration's prefetch (Fast) or
        // formed here from the registers the prefetch parked.
        float key[kQkPerLane];
        float query[kQkPerLane];
        float v_r;
        if constexpr (Fast) {
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) key[c] = key_pipe[c];
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) query[c] = query_pipe[c];
            v_r = value_pipe;
        } else {
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) key[c] = key_now.value[c] * key_now_factor;
            v_r = bf16_to_f32(value_raw[token][local_dv + owned_row]);
        }

        if (token + 1 < valid) {
            const std::int32_t next = token + 1;
            key_lane                = load_raw_qk_lane(key_raw[next], dqk_base);
            query_lane              = load_raw_qk_lane(query_raw[next], dqk_base);
            key_factor              = key_scale[next];
            query_factor            = query_scale[next];
            alpha                   = decay[next];
            beta                    = __uint_as_float(gate_raw[next].y);
            if constexpr (Fast) {
#pragma unroll
                for (int c = 0; c < kQkPerLane; ++c) key_pipe[c] = key_lane.value[c] * key_factor;
#pragma unroll
                for (int c = 0; c < kQkPerLane; ++c) {
                    query_pipe[c] = query_lane.value[c] * query_factor;
                }
                value_pipe = bf16_to_f32(value_raw[next][local_dv + owned_row]);
            }
        }

        float partial[kDvPerWarp];
        if constexpr (Tree4) {
            const std::int32_t branch_base = (valid == 6) ? 4 : 3;
            if (token >= branch_base) {  // sibling branches fork back to the post-column-0 state
#pragma unroll
                for (int r = 0; r < kDvPerWarp; ++r) {
#pragma unroll
                    for (int c = 0; c < kQkPerLane; ++c) state[r][c] = state_fork[r][c];
                }
            }
        }
        row_partials(state, key, partial);
        const float projection  = gdn_row_sums(partial, lane);
        const float owned_delta = gdn_delta(beta_now, v_r, alpha_now, projection);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kWaveMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha_now, state[r][c], delta, key[c]);
            }
        }
        if constexpr (Tree4) {
            if (token == 0) {  // remember the fork point for columns 1, 2 and 3
#pragma unroll
                for (int r = 0; r < kDvPerWarp; ++r) {
#pragma unroll
                    for (int c = 0; c < kQkPerLane; ++c) state_fork[r][c] = state[r][c];
                }
            }
        }

        if constexpr (!Fast) {
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) query[c] = query_now.value[c] * query_now_factor;
        }
        row_partials(state, query, partial);
        const float attn_val = gdn_row_sums(partial, lane);
        if ((lane & 7) == 0) {
            out[static_cast<std::int64_t>(token) * gdn_dims::kValueDim +
                static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                to_bf16(attn_val * kOutputScale);
        }
    }
}

}  // namespace gdn

namespace {

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

}  // namespace

void gdn_verify_fused(const hip_bfloat16* qkvz, const float* conv_w, const float* ab,
                      const float* ssm_a, const float* dt_bias, const GdnStatePool& pool,
                      std::int32_t layer, const GdnStepControl* control, const GdnRecords& records,
                      std::int32_t tokens, hip_bfloat16* core, hipStream_t stream, bool tree4) {
    constexpr const char* kOp = "gdn_verify_fused";
    require(aligned(qkvz, 16) && aligned(conv_w, 16) && aligned(ab, 16) && aligned(ssm_a, 4) &&
                aligned(dt_bias, 4) && aligned(core, 16),
            kOp, "invalid tensor pointer");
    require(aligned(pool.recurrent, 16) && aligned(pool.conv, 16) && pool.slots > 0, kOp,
            "invalid state pool");
    require(layer >= 0 && layer < gdn_dims::kLayers, kOp, "layer out of range");
    require(tokens >= 1 && tokens <= gdn_dims::kMaxRecordWidth, kOp, "tokens must be 1..16");
    require(!tree4 || tokens == 4 || tokens == 6, kOp, "tree4/tree6 needs tokens == 4 or 6");
    require(aligned(control, 16), kOp, "control must be a 16-byte aligned device pointer");
    require(aligned(records.conv, 16) && aligned(records.key, 16) && aligned(records.value, 16) &&
                aligned(records.gate, 16),
            kOp, "invalid record storage");
    const dim3 grid(gdn::kValueHeadCount, 1, gdn::kStateTiles);
    const dim3 block(gdn::kWaveSize, gdn::kNumWarps, 1);
    // QWR_W12_OV2_QSA_GDN=1 (default OFF): same records, same FP32 order; the kernel only reschedules
    // the conv columns over the waves and keeps one column of the recurrence pipeline in registers.
    static const bool fast = [] {
        const char* value = std::getenv("QWR_W12_OV2_QSA_GDN");
        return value != nullptr && std::atoi(value) != 0;
    }();
    const bool tree = tree4 && (tokens == 4 || tokens == 6);
    if (fast) {
        if (tree) {
            gdn::gdn_verify_fused_kernel<true, true><<<grid, block, 0, stream>>>(
                qkvz, conv_w, ab, ssm_a, dt_bias, pool.recurrent, pool.conv, control, records.conv,
                records.key, records.value, reinterpret_cast<uint2*>(records.gate), core, layer,
                tokens);
        } else {
            gdn::gdn_verify_fused_kernel<true, false><<<grid, block, 0, stream>>>(
                qkvz, conv_w, ab, ssm_a, dt_bias, pool.recurrent, pool.conv, control, records.conv,
                records.key, records.value, reinterpret_cast<uint2*>(records.gate), core, layer,
                tokens);
        }
    } else {
        if (tree) {
            gdn::gdn_verify_fused_kernel<false, true><<<grid, block, 0, stream>>>(
                qkvz, conv_w, ab, ssm_a, dt_bias, pool.recurrent, pool.conv, control, records.conv,
                records.key, records.value, reinterpret_cast<uint2*>(records.gate), core, layer,
                tokens);
        } else {
            gdn::gdn_verify_fused_kernel<false, false><<<grid, block, 0, stream>>>(
                qkvz, conv_w, ab, ssm_a, dt_bias, pool.recurrent, pool.conv, control, records.conv,
                records.key, records.value, reinterpret_cast<uint2*>(records.gate), core, layer,
                tokens);
        }
    }
    QWR_HIP_CHECK(hipGetLastError());
}

}  // namespace qwr::kernels
