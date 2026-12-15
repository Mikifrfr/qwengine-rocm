#pragma once

// RAM-mapped Per-Layer N-gram Embedding (PLE) row store for Qwen4-35B-A3B, backed by the GGUF
// engram shard (Q4 blueprint §2.3.3).
//
// The table is `per_layer_token_embd.weight`, IQ4_NL, [128, 160003584]: 72 B per 128-dim head row,
// 11.5 GB total -- it never goes to VRAM on a 16 GB card. Rows are gathered from a zero-copy
// Win32 file mapping (the Windows file cache plays the role of the Linux page cache).
//
// Hashing (Qwen4MoeTextNGramEmbedding), unchanged from the source project: for token x_t with
// history h1 = x_{t-1}, h2 = (x_{t-1} == eos) ? eos : x_{t-2} (positions before sequence start
// read as eos):
//   mixed2 = x_t*m0 ^ h1*m1,  mixed3 = mixed2 ^ h2*m2
//   row[h] = mixed2 % size[h] + offset[h]   for heads 0..7   (bigrams)
//   row[h] = mixed3 % size[h] + offset[h]   for heads 8..15  (trigrams)

#include "core/model_dims.h"
#include "io/gguf.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

namespace qwr::io {

inline constexpr int kNgramHeads         = dims::kPleHeads;      // 16
inline constexpr int kNgramHeadsPerOrder = 8;
inline constexpr int kNgramRowBytes      = dims::kPleRowBytes;   // 72 B (IQ4_NL, 128 fp values)

struct PleParams {
    std::int64_t multipliers[3]            = {};
    std::int64_t head_sizes[kNgramHeads]   = {};
    std::int64_t head_offsets[kNgramHeads] = {};
    std::int32_t eos                       = dims::kEosToken;
    float weight_scale                     = 1.0f;
    std::int32_t row_bytes                 = kNgramRowBytes;
    GgmlType type                          = GgmlType::IQ4_NL;
    std::uint64_t total_rows               = 0;

    // Fills every field from GGUF metadata on `metadata` and the engram tensor shape. No
    // hard-coded tables. The engram shard itself (split shard 2) carries only split.* keys, so
    // the metadata normally comes from shard 1.
    static PleParams from_gguf(const GgufFile& metadata, const TensorInfo& engram,
                               std::int32_t eos = -1);
    // Convenience when metadata and the engram tensor live in the same file.
    static PleParams from_gguf(const GgufFile& file, std::int32_t eos = -1);
};

struct NgramHistory {
    std::int32_t prev1 = dims::kEosToken;  // x_{t-1}
    std::int32_t prev2 = dims::kEosToken;  // x_{t-2}

    static NgramHistory start(std::int32_t eos = dims::kEosToken) { return NgramHistory{eos, eos}; }
    [[nodiscard]] NgramHistory advanced(const std::int32_t* tokens, int n,
                                        std::int32_t eos = dims::kEosToken) const;
};

// Computes global row ids out[T][16] for tokens[0..T) following `history`.
void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out);

class PleStore {
public:
    // `engram` is the GgufFile that contains per_layer_token_embd.weight (the 1-tensor shard 2).
    // `metadata` provides qwen4exp.ple.* (shard 1, or the same file when unspecified).
    // LIFETIME: both GgufFile objects must outlive the PleStore (the mapping is owned by them).
    explicit PleStore(const GgufFile& engram, const GgufFile* metadata = nullptr,
                      std::int32_t eos = -1);
    // Walks `model` for the PLE metadata and binds `engram` for the rows.
    explicit PleStore(const GgufSet& model, const GgufFile& engram, std::int32_t eos = -1);
    ~PleStore();

    PleStore(const PleStore&)            = delete;
    PleStore& operator=(const PleStore&) = delete;

    [[nodiscard]] const PleParams& params() const noexcept { return params_; }
    [[nodiscard]] float weight_scale() const noexcept { return params_.weight_scale; }
    [[nodiscard]] std::uint64_t row_bytes() const noexcept {
        return static_cast<std::uint64_t>(params_.row_bytes);
    }
    [[nodiscard]] std::uint64_t table_bytes() const noexcept {
        return params_.total_rows * row_bytes();
    }
    [[nodiscard]] std::uint64_t lookups() const noexcept { return lookups_; }
    void note_lookups(std::uint64_t n) noexcept { lookups_ += n; }

    // True when the engram file is mapped (the only supported mode on a 16 GB card).
    [[nodiscard]] bool mapped() const noexcept { return base_ != nullptr; }

    // Reads the whole table sequentially from disk into `dst` (used by a future VRAM upload).
    void read_table(void* dst) const;

    // Releases the host mapping (after an upload).
    void release_host_mappings();

    // Non-blocking sequential read of the file to warm the Windows file cache. Honours
    // QWR_PLE_PREWARM (1 force on, 0 off); otherwise only when RAM headroom is ample.
    void start_background_prewarm();

    // Gathers raw IQ4_NL rows [T][16][72 B] into `staging` (T * 1152 bytes, 16-byte aligned).
    void gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                       std::uint8_t* staging);

    // QWR_W20_FUSE: tree-indexed gather with one independent n-gram history per token. Produces
    // exactly the same staging bytes as issuing one gather_tokens call per row, but batches the
    // prefetch/memcpy passes across the whole tree (TREE4: 2 calls -> 1, TREE6: 3 -> 1).
    void gather_tokens_hist(const std::int32_t* tokens, const NgramHistory* histories, int T,
                            std::uint8_t* staging);

private:
    void ensure_gather_pool();
    void stop_gather_pool();
    void stop_prewarm();
    void gather_slice(const std::uint64_t* ids, std::uint8_t* staging, std::size_t begin,
                      std::size_t end) const noexcept;
    void bind(const GgufFile& engram, const GgufFile& metadata, std::int32_t eos_override);

    PleParams params_{};
    const GgufFile* shard_ = nullptr;
    const std::uint8_t* base_ = nullptr;   // mapped + data_offset + tensor.offset
    std::filesystem::path path_;
    std::uint64_t lookups_ = 0;

    // Lightweight persistent worker pool for parallel prefill gathers (T >= 64).
    std::mutex pool_mu_;
    std::condition_variable pool_cv_;
    std::condition_variable pool_done_cv_;
    std::vector<std::thread> workers_;
    bool pool_stop_               = false;
    std::uint64_t job_gen_        = 0;
    std::size_t workers_pending_  = 0;
    const std::uint64_t* job_ids_ = nullptr;
    std::uint8_t* job_staging_    = nullptr;
    std::size_t job_total_        = 0;

    // Non-blocking sequential page-cache pre-warmer.
    std::atomic<bool> prewarm_stop_{false};
    std::thread prewarm_thread_;
};

} // namespace qwr::io
