#pragma once

// DFlash2 block-diffusion speculative-decoding kernels for Qwen4-35B-A3B, ported to HIP/gfx1101.
//
// This is the ROCm port of `ext/qwengine/src/kernels/dflash/dflash.h` + `dflash.cu`:
//   - target hidden-state tap capture (layers 20/24/28/32/36 + 1)
//   - plain BF16 RMSNorm (context `enc.output_norm`, per-layer attn/ffn norms)
//   - context KV ring materialization (per-head RMSNorm + NeoX 1D RoPE, theta=1e7)
//   - fused block embedding + layer-0 RMSNorm
//   - dynamic grouped 2-tap convolution (prepare + fused finish-add-RMSNorm)
//   - Q/K head RMSNorm + NeoX 1D RoPE for the draft block
//   - split-K causal sliding-window GQA attention over context KV ring + block KV
//   - exact 2-stage top-16 extraction + lazy sequential candidate-selector walk
//   - a small self-contained quantized mat-vec/gather library used by the drafter, because the
//     dflash checkpoint carries its own Q8_0 / Q4_K / Q4_0 weights and must not depend on the
//     target model's linear area.
//
// Every launcher is HIP-graph capturable (no allocations, no host synchronizations). No CUDA
// symbol is referenced. All shared-memory budgets are asserted below 64 KiB.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "core/model_dims.h"
#include "kernels/head/head.h"

#include <cstddef>
#include <cstdint>

namespace qwr::kernels {

// ---------------------------------------------------------------------------------------------
// Geometry (dflash2-Qwen4-35B-A3B-*.gguf metadata).
inline constexpr std::int32_t kDflashHidden        = dims::kHidden;          // 2048
inline constexpr std::int32_t kDflashLayers        = dims::kDflashLayers;    // 5
inline constexpr std::int32_t kDflashNumTaps       = 5;
inline constexpr std::int32_t kDflashQHeads        = 16;
inline constexpr std::int32_t kDflashKvHeads       = 2;
inline constexpr std::int32_t kDflashHeadDim       = 128;
inline constexpr std::int32_t kDflashKvDim         = kDflashKvHeads * kDflashHeadDim;  // 256
inline constexpr std::int32_t kDflashBlockSize     = dims::kDflashBlockSize;  // 8
inline constexpr std::int32_t kDflashDraftSlots    = kDflashBlockSize - 1;    // 7
inline constexpr std::int32_t kDflashConvGroups    = 128;                     // 2048 / 16
inline constexpr std::int32_t kDflashConvGroupSize = 16;
inline constexpr std::int32_t kDflashConvTaps      = 2;
inline constexpr std::int32_t kDflashSelectorRank  = dims::kDflashSelectorRank;  // 256
inline constexpr std::int32_t kDflashSelectorTopK  = dims::kDflashSelectorTopK;  // 16
inline constexpr std::int32_t kDflashSlidingWindow = dims::kDflashWindow;        // 2048
inline constexpr std::int32_t kDflashRingCapacity  = 2048;
inline constexpr std::int32_t kDflashAttnSplits    = 32;
inline constexpr std::int32_t kDflashAttnSplitStride = kDflashHeadDim + 4;
inline constexpr std::int32_t kDflashTopkTiles     = 64;
// The fused draft head emits one exact top-16 per 128-column output chunk (the head is EXL3 and its
// n is always a multiple of 128), so its tile count is n/128, not the 64 logit-stream tiles.
inline constexpr std::int32_t kDflashHeadTiles = (dims::kVocab + 127) / 128;
inline constexpr std::int32_t kDflashTopkTileCapacity =
    kDflashHeadTiles > kDflashTopkTiles ? kDflashHeadTiles : kDflashTopkTiles;
inline constexpr std::int32_t kDflashMaxSupplement = 512;

// ---------------------------------------------------------------------------------------------
// Draft-side proposal support for the exact sampled verifier (Wave 2 / w4-spec-d).
//
// The selector walk re-scores the draft head's native top-16 candidates. At temperature 1.0 the
// exact acceptance of a draft token d is min(1, p(d)/q(d)) and the round acceptance is
// sum_c min(p(c), q(c)), so it is bounded by the target mass that q puts on its support. B1
// measured p_max ~ 0.15 with a point-mass q: the binding constraint is *which* tokens q can
// propose, not how q is shaped inside the native 16. The cheap way to widen the support reuses the
// per-tile top-16 lists the draft head already wrote (kDflashTopkTiles blocks) and merges a global
// top-32 -- no extra head pass, no full-vocabulary softmax.
//
// kDflashDraftSupportMax is the widest selector support; kDflashSelectorTopK (16) is the legacy
// support that every existing caller still gets. The QWR_DFLASH_DRAFT_TOPK=1 gate selects the wide
// path; with the gate off the walk scores only the native top-16 prefix, which is bit-identical to
// the legacy candidate set and therefore keeps greedy DFlash tokens unchanged.
inline constexpr std::int32_t kDflashDraftSupportMax = 32;
inline constexpr std::int32_t kDflashDraftSupportLegacy = kDflashSelectorTopK;  // 16

// Temperature-scaled draft proposal q exported to the verifier. Layout follows DraftDistribution
// (n, ids[], probs[]) so a future 32-slot DraftDistribution is layout-compatible:
//   n == 0                 point mass (legacy contract; q = delta_d)
//   n == 1, probs[0] == 1  same point mass with the token named explicitly
//   n > 1                  truncated draft q at the drafter's temperature: sum(probs) == 1,
//                          ids[] sorted by descending probability, and the entries are exactly
//                          the weights the draft token was drawn from (q(d) in the verifier).
struct alignas(16) DFlashDraftProposal {
    std::int32_t n = 0;
    std::int32_t ids[kDflashDraftSupportMax] = {};
    float probs[kDflashDraftSupportMax] = {};
};

// QWR_DFLASH_DRAFT_TOPK: 1 => 32-candidate draft support for the sampled selector; unset/0/off
// => legacy top-16 (default, all existing tokens unchanged). Host-only; reads the environment on
// each call so a test can toggle it without a static-cache reset.
[[nodiscard]] std::int32_t dflash_draft_topk_support();

// ---------------------------------------------------------------------------------------------
// Weight storage. `DFMat` mirrors one GGUF tensor: `n` output rows, `k` reduction values,
// row-major `n x k`, row_bytes bytes per row, `type` selects the decode path. `data` is a
// device pointer (or a host-mapped pointer for zero-copy tensors). F32/BF16 tensors also expose
// typed aliases so consumers can skip the branch.
enum class DFType : std::uint8_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    Q4_0 = 3,
    Q8_0 = 4,
    Q4_K = 5,
    Q5_K = 6,
    IQ4_NL = 7,
};

struct DFMat {
    const std::uint8_t* data = nullptr;   // block bytes, 32-byte aligned
    DFType type              = DFType::F32;
    std::int32_t n           = 0;         // output rows
    std::int32_t k           = 0;         // reduction
    std::uint32_t row_bytes  = 0;         // bytes per output row
    const float* f32         = nullptr;   // alias when type == F32
    const hip_bfloat16* bf16 = nullptr; // alias when type == BF16
};

[[nodiscard]] inline bool dfmat_valid(const DFMat& m) noexcept {
    return m.data != nullptr && m.n > 0 && m.k > 0;
}

// Bytes per row for one ggml type. Throws on an unknown type (host only).
[[nodiscard]] std::uint32_t dflash_row_bytes(DFType type, std::int32_t k);

struct DFlashConvBase {
    const hip_bfloat16* base_kernel = nullptr;   // [2][2][2048] BF16
    DFMat kernel_projection;                       // [512, 2048]
};

struct DFlashLayerWeights {
    const hip_bfloat16* input_layernorm        = nullptr;  // [2048]
    const hip_bfloat16* post_attention_layernorm = nullptr;
    const hip_bfloat16* q_norm                 = nullptr;  // [128]
    const hip_bfloat16* k_norm                 = nullptr;  // [128]
    DFlashConvBase attention_conv;
    DFlashConvBase mlp_conv;
    DFMat qkv_proj;      // unused for GGUF (q/k/v are separate); kept for source compatibility
    DFMat q_proj;        // [2048, 2048] Q8_0/Q4_K
    DFMat k_proj;        // [256, 2048]
    DFMat v_proj;        // [256, 2048]
    DFMat o_proj;        // [2048, 2048]
    DFMat gate_proj;     // [6144, 2048]
    DFMat up_proj;       // [6144, 2048]
    DFMat down_proj;     // [2048, 6144]
};

struct DFlashSelectorWeights {
    DFMat hidden_projection;                     // [256, 2048] Q8_0
    DFMat predecessor_codebook;                  // [248320, 256] Q8_0 (row per token)
    DFMat successor_codebook;                    // [248320, 256] Q8_0
};

struct DFlashConfig {
    float rms_norm_eps        = 1e-6f;
    std::int32_t mask_token_id = 248077;
    std::int32_t sliding_window = kDflashSlidingWindow;
    bool is_causal             = true;
    std::int32_t block_size    = kDflashBlockSize;
    std::int32_t num_layers    = kDflashLayers;
};

// Workspace queries (all device memory, 256-byte aligned).
[[nodiscard]] constexpr std::size_t dflash_attn_workspace_bytes() noexcept {
    return std::size_t(kDflashBlockSize) * kDflashQHeads * kDflashAttnSplits *
           kDflashAttnSplitStride * sizeof(float);
}
[[nodiscard]] constexpr std::size_t dflash_topk_workspace_bytes() noexcept {
    return std::size_t(kDflashDraftSlots) * kDflashTopkTileCapacity * kDflashSelectorTopK *
           sizeof(unsigned long long);
}

// ---------------------------------------------------------------------------------------------
// Generic quantized mat-vec (self-contained; used by the drafter and by the engine's dense path
// as the GGUF compute format). All outputs are FP32 token-major [rows][w.n].
void dflash_gemv(const DFMat& w, const hip_bfloat16* x, std::int32_t rows, float* out,
                 hipStream_t stream);
void dflash_gemv_bf16(const DFMat& w, const hip_bfloat16* x, std::int32_t rows,
                      hip_bfloat16* out, hipStream_t stream);
// Same, writing row r at `out + r*out_stride` (used to assemble fused q/k/v and indexer splits).
void dflash_gemv_bf16_strided(const DFMat& w, const hip_bfloat16* x, std::int32_t rows,
                              hip_bfloat16* out, std::int32_t out_stride, hipStream_t stream);
// Token embedding gather: X[t][s][d] = float(table[tokens[t]][d]) for s<4; emb optional.
void dflash_embed_gather(const DFMat& table, const std::int32_t* tokens, std::int32_t rows,
                         float* X, hip_bfloat16* emb, hipStream_t stream);
// Same block-embedding step against a quantized token table (draft block row 0 = anchor, rows
// 1..B-1 = mask token) + layer-0 plain RMSNorm.
void dflash_embed_block_table(const DFMat& table, const std::int32_t* anchor_dev,
                              std::int32_t mask_token_id, const hip_bfloat16* ln0_w,
                              std::int32_t B, float eps, hip_bfloat16* x_out,
                              hip_bfloat16* norm0_out, const std::int32_t* pos0_dev,
                              const std::int32_t* add_count_dev, std::int32_t* frontier_out,
                              hipStream_t stream);
// Gather a quantized embedding row (row id from `tokens`) into BF16 `out` [rows][w.k].
void dflash_gather_rows(const DFMat& table, const std::int32_t* tokens, std::int32_t rows,
                        hip_bfloat16* out, hipStream_t stream);
// S[r][c] = silu(gate[r][c]) * up[r][c].
void dflash_swiglu(const hip_bfloat16* gate, const hip_bfloat16* up, std::int32_t rows,
                   std::int32_t cols, hip_bfloat16* out, hipStream_t stream);
// Elementwise F32 -> BF16 (F32 GR mix -> BF16 linear input).
void dflash_f32_to_bf16(const float* src, hip_bfloat16* dst, std::int32_t count, hipStream_t stream);
// Elementwise F16 -> F32 (GGUF ple_conv1d for QR4's ple_mix).
void dflash_f16_to_f32(const void* src, float* dst, std::int32_t count, hipStream_t stream);
// Pack [T][8192] q and [T][512] k/v into the frozen qkv [T][9216].
void dflash_pack_qkv(const hip_bfloat16* q, const hip_bfloat16* k, const hip_bfloat16* v,
                     hip_bfloat16* qkv, std::int32_t T, hipStream_t stream);
// Pack indexer q [T][512] and k [T][128] into idx [T][640].
void dflash_pack_indexer(const hip_bfloat16* q, const hip_bfloat16* k, hip_bfloat16* idx,
                         std::int32_t T, hipStream_t stream);
// FP32 logits -> gated epilogues used by the engine's dense path.
enum class DFLinearEpilogue : std::int32_t {    StoreBf16    = 0,
    StoreF32     = 1,
    GrWrite      = 2,
    GrDownInject = 3,   // rows < 256 -> r=silu(y/4); rows 256..259 -> inj=2*sigmoid(y/4)
    SharedScale  = 4,   // out float y[t][n] = sigmoid(gate[t]) * total, gate = `inj`
};
// Per-stream RMSNorm of X FP32 [T][4][2048] with hc_norm [8192] -> Xn BF16 [T][8192].
void dflash_gr_norm(const float* X, std::int32_t rows, const float* hc_norm,
                    hip_bfloat16* Xn, hipStream_t stream);
// mix[t][d] = 0.25*sum_s sigmoid(y[t][4d+s]) * Xn[t][s*2048+d]; y is the FP32 [rows][8192]
// staged up-projection output.
void dflash_gr_mix(const float* y, std::int32_t rows, const float* xn, float* mix,
                   std::int32_t width, hipStream_t stream);
// Split epilogue of the fused 260-row hc_*_down_inject GEMV: y [T][down_rows] F32 ->
// lo [T][256] = silu(y/4), and for down_rows=260 inj [T][4] = 2*sigmoid(y/4).
void dflash_gr_split(const float* y, std::int32_t rows, std::int32_t down_rows, float* lo,
                     float* inj, hipStream_t stream);
void dflash_gemv_epilogue(const DFMat& w, const hip_bfloat16* x, std::int32_t rows,
                          DFLinearEpilogue ep, void* out, float* inj,
                          const hip_bfloat16* xn, std::int32_t out_stride, hipStream_t stream);

// Qwen4 hyper-connection front half: Xn = norm(X), inj = 2*sigmoid(fused[256..259]), r =
// silu(fused[0..255]/4). `w` is the GGUF fused `hc_*_down_inject` [260, 8192].
void dflash_gr_norm_down(const float* X, std::int32_t rows, const float* hc_norm,
                         const DFMat& down_inject, hip_bfloat16* Xn, float* inj,
                         hip_bfloat16* r, hipStream_t stream);

// IQ4_NL PLE rows [T][16][72] -> E [T][2048] BF16 (the engram stays host-mapped).
void dflash_ple_dequant(const std::uint8_t* rows, std::int32_t T, hip_bfloat16* E,
                        hipStream_t stream);

// ---------------------------------------------------------------------------------------------
// Original DFlash2 launchers.
void dflash_capture_tap(const float* X_streams, std::int32_t T, std::int32_t row_offset,
                        std::int32_t slot, hip_bfloat16* feat_out, hipStream_t stream);
void dflash_rmsnorm_bf16(const hip_bfloat16* x, const hip_bfloat16* w, std::int32_t T, float eps,
                         hip_bfloat16* out, hipStream_t stream);
void dflash_context_kv_write(const hip_bfloat16* kv_raw, const hip_bfloat16* k_norm_w,
                             const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                             std::int32_t T, std::int32_t pos0_host, std::int32_t ring_cap,
                             float eps, hip_bfloat16* k_ring, hip_bfloat16* v_ring,
                             hipStream_t stream);
void dflash_embed_block(const hip_bfloat16* embed_table, const std::int32_t* anchor_dev,
                        std::int32_t mask_token_id, const hip_bfloat16* ln0_w, std::int32_t B,
                        float eps, hip_bfloat16* x_out, hip_bfloat16* norm0_out,
                        const std::int32_t* pos0_dev, const std::int32_t* add_count_dev,
                        std::int32_t* frontier_out, hipStream_t stream);
void dflash_conv_prepare(const hip_bfloat16* x, const hip_bfloat16* proj_out,
                         const hip_bfloat16* base_kernel, std::int32_t B,
                         hip_bfloat16* y_out, hipStream_t stream);
void dflash_conv_finish_add_rmsnorm(const hip_bfloat16* sub_out,
                                    const hip_bfloat16* proj_out,
                                    const hip_bfloat16* base_kernel,
                                    hip_bfloat16* residual_inout,
                                    const hip_bfloat16* norm_w, std::int32_t B,
                                    std::int32_t norm_start_row, float eps,
                                    hip_bfloat16* norm_out, hipStream_t stream);
// q_in/k_in/v_in are the raw projections produced by q_proj/k_proj/v_proj.
void dflash_qk_norm_rope(const hip_bfloat16* q_in, const hip_bfloat16* k_in,
                         const hip_bfloat16* v_in, const hip_bfloat16* q_norm_w,
                         const hip_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                         std::int32_t B, float eps, hip_bfloat16* q_out,
                         hip_bfloat16* k_out, hip_bfloat16* v_out, hipStream_t stream);
void dflash_swa_attention(const hip_bfloat16* q, const hip_bfloat16* k_block,
                          const hip_bfloat16* v_block, const hip_bfloat16* k_ring,
                          const hip_bfloat16* v_ring, const std::int32_t* frontier_dev,
                          std::int32_t B, std::int32_t sliding_window, std::int32_t ring_cap,
                          bool is_causal, hip_bfloat16* attn_out, float* split_ws,
                          hipStream_t stream);
// Exact 2-stage top-16 over FP32 `logits` [rows][vocab].
void dflash_topk16(const float* logits, std::int32_t rows, std::int32_t vocab,
                   const std::int32_t* id_map, unsigned long long* tile_ws, float* out_vals,
                   std::int32_t* out_ids, hipStream_t stream,
                   const float* supp_logits = nullptr, const std::int32_t* supp_ids = nullptr,
                   const std::int32_t* supp_count_dev = nullptr);
// Stage 2 only: merge `num_tiles` pre-sorted per-tile top-16 lists (the fused draft-head layout)
// into the row top-16. `tile_ws` is [rows][num_tiles][kDflashSelectorTopK].
void dflash_topk16_merge(const unsigned long long* tile_ws, std::int32_t rows,
                         std::int32_t num_tiles, float* out_vals, std::int32_t* out_ids,
                         hipStream_t stream);
// Stage 2 only, widened: merge the same per-tile top-16 lists into the row top-32. The first 16
// entries are exactly the dflash_topk16_merge() output (a global top-16 element is always within
// its tile's top-16), so a greedy walk over the first 16 is bit-identical to legacy. The full 32 is
// exact unless one tile contributes 17 of the global top-32, which cannot happen for the fused
// head's 128-column tiles in practice; out_vals/out_ids have stride kDflashDraftSupportMax.
// Requires num_tiles >= 2.
void dflash_topk32_merge(const unsigned long long* tile_ws, std::int32_t rows,
                         std::int32_t num_tiles, float* out_vals, std::int32_t* out_ids,
                         hipStream_t stream);
// Dense FP32 logits ([rows][vocab]) equivalent of the two-stage extractor, writing `support`
// candidates per row (support is 16 or kDflashDraftSupportMax; the 16-wide form reproduces
// dflash_topk16 exactly). `tile_ws` is the same workspace dflash_topk16() uses.
void dflash_topk32(const float* logits, std::int32_t rows, std::int32_t vocab,
                   const std::int32_t* id_map, unsigned long long* tile_ws, float* out_vals,
                   std::int32_t* out_ids, std::int32_t support, hipStream_t stream);
// Scores up to 512 supplement rows of the target lm_head (Q5_K/Q8_0/BF16) against BF16 x.
void dflash_score_supplement(const hip_bfloat16* x, std::int32_t rows, const DFMat& lm_head,
                             const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                             float* supp_logits, hipStream_t stream);
// Lazy sequential selector walk (1 workgroup, 256 threads, rank 256, top-16). The codebooks are
// Q8_0 [vocab][256] and are decoded in registers.
void dflash_select_candidates(const float* topk_vals, const std::int32_t* topk_ids,
                              const float* g_proj, const DFMat& pred_cb, const DFMat& succ_cb,
                              const std::int32_t* anchor_dev, const std::int32_t* frontier_dev,
                              const std::uint32_t* seq_dev, const SamplingConfig* config,
                              std::int32_t slots, std::int32_t* drafts_out,
                              DraftDistribution* dists_out, hipStream_t stream);

// Wide draft-side selector walk used by the exact sampled verifier. `topk_vals/topk_ids` have
// stride `support` (16 or kDflashDraftSupportMax) and must be the sorted candidate list from
// dflash_topk32_merge()/dflash_topk32(). Temperature comes from `config`; the drawn draft is always
// sampled from the same `probs` array that is exported, so the verifier's q(d) is exact.
//
// Greedy (config->temperature <= 0): only the native top-16 prefix is scored -- the draft stream is
// bit-identical to dflash_select_candidates() and a point mass (n = 1, probs[0] = 1) is exported.
// Sampled: if QWR_DFLASH_DRAFT_TOPK=1 the softmax runs over all `support` candidates and n = support;
// with the gate off only the first 16 are scored and n = 16 (legacy q).
void dflash_select_candidates_topk(
    const float* topk_vals, const std::int32_t* topk_ids, std::int32_t support,
    const float* g_proj, const DFMat& pred_cb, const DFMat& succ_cb,
    const std::int32_t* anchor_dev, const std::int32_t* frontier_dev,
    const std::uint32_t* seq_dev, const SamplingConfig* config, std::int32_t slots,
    std::int32_t* drafts_out, DFlashDraftProposal* proposals_out, hipStream_t stream);

}  // namespace qwr::kernels
