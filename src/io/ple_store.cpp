#include "io/ple_store.h"

#include "core/host_memory.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace qwr::io {
namespace {

void require_range(const PleParams& p, int head, std::int64_t offset, std::int64_t size) {
    if (size <= 0 || offset < 0 ||
        static_cast<std::uint64_t>(offset + size) > p.total_rows) {
        throw std::runtime_error("PleStore: head " + std::to_string(head) +
                                 " range exceeds the engram row count " +
                                 std::to_string(p.total_rows));
    }
}

} // namespace

NgramHistory NgramHistory::advanced(const std::int32_t* tokens, int n, std::int32_t eos) const {
    if (n <= 0) return *this;
    if (n == 1) return NgramHistory{tokens[0], prev1 == eos ? eos : prev1};
    const std::int32_t p1 = tokens[n - 1];
    const std::int32_t p2 = tokens[n - 2];
    return NgramHistory{p1, p2};
}

void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out) {
    std::int32_t prev1    = history.prev1;
    std::int32_t prev2    = history.prev2;
    const std::int64_t m0 = p.multipliers[0];
    const std::int64_t m1 = p.multipliers[1];
    const std::int64_t m2 = p.multipliers[2];
    for (int t = 0; t < T; ++t) {
        const std::int32_t x0     = tokens[t];
        const std::int32_t h1     = prev1;
        const std::int32_t h2     = (prev1 == p.eos) ? p.eos : prev2;
        const std::int64_t mixed2 =
            (static_cast<std::int64_t>(x0) * m0) ^ (static_cast<std::int64_t>(h1) * m1);
        const std::int64_t mixed3 = mixed2 ^ (static_cast<std::int64_t>(h2) * m2);
        std::uint64_t* row        = out + static_cast<std::size_t>(t) * kNgramHeads;
        for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed2 % p.head_sizes[h] + p.head_offsets[h]);
        }
        for (int h = kNgramHeadsPerOrder; h < kNgramHeads; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed3 % p.head_sizes[h] + p.head_offsets[h]);
        }
        prev2 = prev1;
        prev1 = x0;
    }
}

PleParams PleParams::from_gguf(const GgufFile& metadata, const TensorInfo& engram,
                               std::int32_t eos_override) {
    PleParams p;
    p.eos = eos_override >= 0
                ? eos_override
                : static_cast<std::int32_t>(metadata.get_i("qwen4exp.ple.eos_token_id",
                                                           dims::kEosToken));

    const std::vector<std::int64_t> multipliers =
        metadata.get_iarr("qwen4exp.ple.layer_multipliers");
    if (multipliers.size() != 3) {
        throw std::runtime_error("PleStore: qwen4exp.ple.layer_multipliers must have 3 entries");
    }
    std::copy(multipliers.begin(), multipliers.end(), p.multipliers);

    const std::vector<std::int64_t> sizes = metadata.get_iarr("qwen4exp.ple.head_vocab_sizes");
    const std::vector<std::int64_t> offsets = metadata.get_iarr("qwen4exp.ple.head_offsets");
    if (sizes.size() != kNgramHeads || offsets.size() != kNgramHeads) {
        throw std::runtime_error("PleStore: qwen4exp.ple.head_* arrays must have 16 entries");
    }
    std::copy(sizes.begin(), sizes.end(), p.head_sizes);
    std::copy(offsets.begin(), offsets.end(), p.head_offsets);

    // IQ4_NL carries its scales, so the scale is 1.0 unless a checkpoint explicitly stores one.
    p.weight_scale = static_cast<float>(metadata.get_f("qwen4exp.ple.weight_scale", 1.0));

    if (engram.ndim != 2) {
        throw std::runtime_error("PleStore: per_layer_token_embd.weight must be 2-D");
    }
    if (engram.ne[0] != static_cast<std::uint64_t>(dims::kPleHeadDim)) {
        throw std::runtime_error("PleStore: engram head dim is " + std::to_string(engram.ne[0]) +
                                 ", expected 128");
    }
    p.type       = engram.type;
    p.total_rows = engram.ne[1];
    const TypeTraits& traits = type_traits(engram.type);
    p.row_bytes = static_cast<std::int32_t>(engram.ne[0] / traits.block * traits.bytes);
    if (p.row_bytes != kNgramRowBytes) {
        throw std::runtime_error("PleStore: engram row bytes " + std::to_string(p.row_bytes) +
                                 ", expected 72 (IQ4_NL)");
    }
    // Every head must address a valid row.
    for (int h = 0; h < kNgramHeads; ++h) { require_range(p, h, p.head_offsets[h], p.head_sizes[h]); }
    return p;
}

PleParams PleParams::from_gguf(const GgufFile& file, std::int32_t eos_override) {
    const TensorInfo* tensor = file.find("per_layer_token_embd.weight");
    if (tensor == nullptr) {
        throw std::runtime_error("PleStore: per_layer_token_embd.weight is missing from " +
                                 file.path().string());
    }
    return from_gguf(file, *tensor, eos_override);
}

PleStore::PleStore(const GgufFile& engram, const GgufFile* metadata, std::int32_t eos) {
    bind(engram, metadata != nullptr ? *metadata : engram, eos);
}

PleStore::PleStore(const GgufSet& model, const GgufFile& engram, std::int32_t eos) {
    const GgufFile* metadata = &engram;
    for (const GgufFile& shard : model.shards()) {
        if (shard.has("qwen4exp.ple.head_offsets")) {
            metadata = &shard;
            break;
        }
    }
    bind(engram, *metadata, eos);
}

void PleStore::bind(const GgufFile& engram, const GgufFile& metadata, std::int32_t eos_override) {
    shard_ = &engram;
    path_  = engram.path();

    const TensorInfo* tensor = engram.find("per_layer_token_embd.weight");
    if (tensor == nullptr) {
        throw std::runtime_error("PleStore: per_layer_token_embd.weight is missing from " +
                                 path_.string());
    }
    params_ = PleParams::from_gguf(metadata, *tensor, eos_override);

    const std::uint8_t* base = engram.mapped();
    if (base == nullptr) {
        throw std::runtime_error("PleStore: MapViewOfFile failed for " + path_.string() +
                                 " (the 11.5 GB engram must be mapped, never uploaded)");
    }
    base_ = base + engram.data_offset() + tensor->offset;
    spdlog::info("PLE engram mapped: {} rows x {} B ({:.2f} GiB) from {}", params_.total_rows,
                 params_.row_bytes, double(table_bytes()) / double(1ull << 30), path_.string());
}

PleStore::~PleStore() {
    stop_prewarm();
    stop_gather_pool();
    release_host_mappings();
}

void PleStore::read_table(void* dst) const {
    if (shard_ == nullptr) { throw std::logic_error("PleStore is not bound"); }
    const TensorInfo* tensor = shard_->find("per_layer_token_embd.weight");
    shard_->read_tensor(*tensor, dst);
}

void PleStore::release_host_mappings() {
    stop_prewarm();
    base_ = nullptr;
}

void PleStore::start_background_prewarm() {
    if (prewarm_thread_.joinable()) return;
    int force = -1;
    const char* env = std::getenv("QWR_PLE_PREWARM");
    if (env == nullptr) { env = std::getenv("QWENGINE_PLE_PREWARM"); }
    if (env != nullptr) {
        if (std::strcmp(env, "0") == 0) force = 0;
        else if (std::strcmp(env, "1") == 0) force = 1;
    }
    if (force == 0) return;

    const std::uint64_t need_bytes = table_bytes() + (8ull << 30);
    const std::uint64_t avail      = mem_available_bytes();
    if (force != 1 && avail != 0 && avail < need_bytes) {
        spdlog::info("PLE page-cache prewarm skipped (available {:.1f} GiB < {:.1f} GiB)",
                     double(avail) / double(1ull << 30), double(need_bytes) / double(1ull << 30));
        return;
    }

    const std::filesystem::path path   = path_;
    const std::uint64_t begin_offset   = shard_->data_offset();
    const std::uint64_t total_bytes    = table_bytes();
    prewarm_stop_.store(false, std::memory_order_relaxed);
    // The table is ~10.7 GiB; one sequential reader takes longer than the model load and the first
    // prefill chunk then faults 8192 random pages (measured 10.6 ms). Eight parallel readers get
    // the whole table into the page cache before the first chunk.
    prewarm_thread_ = std::thread([this, path, begin_offset, total_bytes] {
        try {
            RandomAccessFile file(path);
            constexpr std::size_t kChunk = 4ull << 20;
            const std::uint64_t chunks   = (total_bytes + kChunk - 1) / kChunk;
            std::atomic<std::uint64_t> next{0};
            const unsigned hw = std::min(2u, std::max(1u, std::thread::hardware_concurrency()));
            auto worker = [&] {
                std::vector<std::uint8_t> buffer(kChunk);
                for (;;) {
                    const std::uint64_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= chunks || prewarm_stop_.load(std::memory_order_relaxed)) return;
                    const std::size_t want = static_cast<std::size_t>(
                        std::min<std::uint64_t>(kChunk, total_bytes - i * kChunk));
                    file.read_at(buffer.data(), want, begin_offset + i * kChunk);
                }
            };
            std::vector<std::thread> workers;
            workers.reserve(hw);
            for (unsigned t = 0; t < hw; ++t) workers.emplace_back(worker);
            for (auto& t : workers) t.join();
        } catch (const std::exception& error) {
            spdlog::warn("PLE page-cache prewarm stopped: {}", error.what());
        }
    });
}

void PleStore::stop_prewarm() {
    prewarm_stop_.store(true, std::memory_order_relaxed);
    if (prewarm_thread_.joinable()) prewarm_thread_.join();
}

void PleStore::ensure_gather_pool() {
    if (!workers_.empty()) return;
    const unsigned hw       = std::thread::hardware_concurrency();
    const std::size_t count = std::clamp<std::size_t>(hw ? hw : 8U, 4U, 16U);
    pool_stop_              = false;
    workers_.reserve(count);
    for (std::size_t w = 0; w < count; ++w) {
        workers_.emplace_back([this, w, count] {
            std::uint64_t seen = 0;
            for (;;) {
                const std::uint64_t* ids = nullptr;
                std::uint8_t* staging    = nullptr;
                std::size_t total        = 0;
                {
                    std::unique_lock lock(pool_mu_);
                    pool_cv_.wait(lock, [&] { return pool_stop_ || job_gen_ != seen; });
                    if (pool_stop_) return;
                    seen    = job_gen_;
                    ids     = job_ids_;
                    staging = job_staging_;
                    total   = job_total_;
                }
                const std::size_t begin = (total * w) / count;
                const std::size_t end   = (total * (w + 1)) / count;
                gather_slice(ids, staging, begin, end);
                {
                    std::lock_guard lock(pool_mu_);
                    if (--workers_pending_ == 0) pool_done_cv_.notify_one();
                }
            }
        });
    }
}

void PleStore::stop_gather_pool() {
    if (workers_.empty()) return;
    {
        std::lock_guard lock(pool_mu_);
        pool_stop_ = true;
    }
    pool_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
}

void PleStore::gather_slice(const std::uint64_t* ids, std::uint8_t* staging, std::size_t begin,
                            std::size_t end) const noexcept {
    constexpr std::size_t kPrefetchAhead = 8;
    const std::size_t row_bytes = static_cast<std::size_t>(params_.row_bytes);
    const auto row_ptr = [&](std::size_t i) -> const std::uint8_t* {
        return base_ + ids[i] * row_bytes;
    };
    const std::size_t pre_end = std::min(end, begin + kPrefetchAhead);
    for (std::size_t i = begin; i < pre_end; ++i) {
        const std::uint8_t* p = row_ptr(i);
        __builtin_prefetch(p, 0, 0);
        __builtin_prefetch(p + 64, 0, 0);
    }
    for (std::size_t i = begin; i < end; ++i) {
        if (i + kPrefetchAhead < end) {
            const std::uint8_t* p = row_ptr(i + kPrefetchAhead);
            __builtin_prefetch(p, 0, 0);
            __builtin_prefetch(p + 64, 0, 0);
        }
        std::memcpy(staging + i * row_bytes, row_ptr(i), row_bytes);
    }
}

void PleStore::gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                             std::uint8_t* staging) {
    if (T <= 0) return;
    if (base_ == nullptr) { throw std::logic_error("PLE engram is not mapped"); }
    constexpr int kStackMaxT    = 16;
    constexpr int kParallelMinT = 64;
    std::uint64_t stack_ids[kStackMaxT * kNgramHeads];
    const std::uint8_t* stack_ptrs[kStackMaxT * kNgramHeads];
    std::vector<std::uint64_t> heap_ids;
    std::uint64_t* ids  = stack_ids;
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    if (T > kStackMaxT) {
        heap_ids.resize(n);
        ids = heap_ids.data();
    }
    ngram_row_ids(params_, tokens, T, history, ids);
    const std::size_t row_bytes = static_cast<std::size_t>(params_.row_bytes);
#if defined(_WIN32)
    // Batch the random page-ins before the worker pool copies: faulting 8k rows one at a time was
    // the single largest non-GPU cost of a 512-token prefill chunk (10.6 ms). The syscall itself
    // costs ~1-3 ms, so it is only worth it for bulk (prefill) gathers; a 1-token decode step
    // reads 16 rows and must stay on the plain memcpy path.
    if (n >= 256) {
        static thread_local std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
        ranges.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            ranges[i].VirtualAddress =
                const_cast<std::uint8_t*>(base_ + ids[i] * row_bytes);
            ranges[i].NumberOfBytes = row_bytes;
        }
        (void)PrefetchVirtualMemory(GetCurrentProcess(), static_cast<SIZE_T>(n), ranges.data(), 0);
    }
#endif
    if (T <= kStackMaxT) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint8_t* src = base_ + ids[i] * row_bytes;
            stack_ptrs[i]           = src;
            __builtin_prefetch(src, 0, 0);
            __builtin_prefetch(src + 64, 0, 0);
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(staging + i * row_bytes, stack_ptrs[i], row_bytes);
        }
    } else if (T >= kParallelMinT) {
        ensure_gather_pool();
        {
            std::lock_guard lock(pool_mu_);
            job_ids_         = ids;
            job_staging_     = staging;
            job_total_       = n;
            workers_pending_ = workers_.size();
            ++job_gen_;
        }
        pool_cv_.notify_all();
        std::unique_lock lock(pool_mu_);
        pool_done_cv_.wait(lock, [&] { return workers_pending_ == 0; });
    } else {
        gather_slice(ids, staging, 0, n);
    }
    lookups_ += n;
}

void PleStore::gather_tokens_hist(const std::int32_t* tokens, const NgramHistory* histories,
                                  int T, std::uint8_t* staging) {
    if (T <= 0) return;
    if (base_ == nullptr) { throw std::logic_error("PLE engram is not mapped"); }
    constexpr int kStackMaxT = 16;
    std::uint64_t stack_ids[kStackMaxT * kNgramHeads];
    const std::uint8_t* stack_ptrs[kStackMaxT * kNgramHeads];
    std::vector<std::uint64_t> heap_ids;
    std::uint64_t* ids = stack_ids;
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    if (T > kStackMaxT) {
        heap_ids.resize(n);
        ids = heap_ids.data();
    }
    for (int t = 0; t < T; ++t) {
        ngram_row_ids(params_, tokens + t, 1, histories[t], ids + std::size_t(t) * kNgramHeads);
    }
    const std::size_t row_bytes = static_cast<std::size_t>(params_.row_bytes);
    if (T <= kStackMaxT) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint8_t* src = base_ + ids[i] * row_bytes;
            stack_ptrs[i] = src;
            __builtin_prefetch(src, 0, 0);
            __builtin_prefetch(src + 64, 0, 0);
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(staging + i * row_bytes, stack_ptrs[i], row_bytes);
        }
    } else {
        gather_slice(ids, staging, 0, n);
    }
    lookups_ += n;
}

} // namespace qwr::io
