#include "core/host_memory.h"

#include <hip/hip_runtime.h>
#include <spdlog/spdlog.h>

#include <windows.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace qwr {
namespace {

std::size_t align_huge(std::size_t bytes) {
    return (bytes + kHugePageBytes - 1) / kHugePageBytes * kHugePageBytes;
}

bool large_pages_enabled_by_env() {
    const char* env = std::getenv("QWR_LARGE_PAGES");
    return env != nullptr && env[0] == '1';
}

std::string win32_error(DWORD code) {
    char buffer[256] = {};
    const DWORD n = ::FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                     nullptr, code, 0, buffer, sizeof(buffer), nullptr);
    if (n == 0) { return "error " + std::to_string(code); }
    std::string text(buffer, n);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) { text.pop_back(); }
    return text;
}

} // namespace

HostRegion::HostRegion(std::size_t bytes) {
    if (bytes == 0) { throw std::invalid_argument("HostRegion size must be nonzero"); }
    const std::size_t size = align_huge(bytes);
    // Over-reserve by one huge page so the region can start on a 2 MiB boundary.
    const std::size_t span = size + kHugePageBytes;

    const bool want_large = large_pages_enabled_by_env();
    void* raw = nullptr;
    if (want_large) {
        raw = ::VirtualAlloc(nullptr, span, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                             PAGE_READWRITE);
        large_pages_ = raw != nullptr;
        if (raw == nullptr) {
            spdlog::warn("HostRegion: MEM_LARGE_PAGES unavailable ({}); falling back",
                         win32_error(::GetLastError()));
        }
    }
    if (raw == nullptr) {
        raw = ::VirtualAlloc(nullptr, span, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    }
    if (raw == nullptr) {
        throw std::runtime_error("HostRegion: VirtualAlloc of " + std::to_string(span) +
                                 " bytes failed: " + win32_error(::GetLastError()));
    }

    const auto base    = reinterpret_cast<std::uintptr_t>(raw);
    const auto aligned = (base + kHugePageBytes - 1) & ~(std::uintptr_t(kHugePageBytes) - 1);

    raw_  = raw;
    span_ = span;
    data_ = reinterpret_cast<std::byte*>(aligned);
    size_ = size;
}

HostRegion::~HostRegion() { release(); }

HostRegion::HostRegion(HostRegion&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), raw_(std::exchange(other.raw_, nullptr)),
      span_(std::exchange(other.span_, 0)), size_(std::exchange(other.size_, 0)),
      registered_(std::exchange(other.registered_, false)),
      large_pages_(std::exchange(other.large_pages_, false)),
      device_(std::exchange(other.device_, nullptr)), register_seconds_(other.register_seconds_) {}

HostRegion& HostRegion::operator=(HostRegion&& other) noexcept {
    if (this != &other) {
        release();
        data_             = std::exchange(other.data_, nullptr);
        raw_              = std::exchange(other.raw_, nullptr);
        span_             = std::exchange(other.span_, 0);
        size_             = std::exchange(other.size_, 0);
        registered_       = std::exchange(other.registered_, false);
        large_pages_      = std::exchange(other.large_pages_, false);
        device_           = std::exchange(other.device_, nullptr);
        register_seconds_ = other.register_seconds_;
    }
    return *this;
}

bool HostRegion::register_with_hip() {
    if (registered_ || !data_) { return registered_; }
    const auto start = std::chrono::steady_clock::now();
    hipError_t err =
        hipHostRegister(data_, size_, hipHostRegisterPortable | hipHostRegisterMapped);
    register_seconds_ =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (err != hipSuccess) {
        (void)hipGetLastError();
        spdlog::warn("HostRegion: hipHostRegister of {:.2f} GiB failed ({}: {}); the region stays "
                     "pageable; asynchronous transfers require pinned staging",
                     double(size_) / double(1ull << 30), hipGetErrorName(err),
                     hipGetErrorString(err));
        return false;
    }
    void* dev = nullptr;
    err       = hipHostGetDevicePointer(&dev, data_, 0);
    if (err != hipSuccess) {
        (void)hipGetLastError();
        (void)hipHostUnregister(data_);
        spdlog::warn("HostRegion: hipHostGetDevicePointer failed ({}); region stays CPU-only",
                     hipGetErrorString(err));
        return false;
    }
    registered_ = true;
    device_     = dev;
    return true;
}

void HostRegion::unregister() noexcept {
    if (registered_) {
        const hipError_t err = hipHostUnregister(data_);
        if (err != hipSuccess) {
            spdlog::error("HostRegion: hipHostUnregister failed: {}", hipGetErrorString(err));
        }
        registered_ = false;
        device_     = nullptr;
    }
}

void HostRegion::release() noexcept {
    unregister();
    if (raw_ != nullptr) { ::VirtualFree(raw_, 0, MEM_RELEASE); }
    raw_  = nullptr;
    data_ = nullptr;
    size_ = 0;
    span_ = 0;
}

MappedHostBuffer::MappedHostBuffer(std::size_t bytes) {
    if (bytes == 0) { throw std::invalid_argument("MappedHostBuffer size must be nonzero"); }
    void* ptr       = nullptr;
    hipError_t err  = hipHostMalloc(&ptr, bytes, hipHostMallocPortable | hipHostMallocMapped);
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("hipHostMalloc(mapped) of ") + std::to_string(bytes) +
                                 " bytes failed: " + hipGetErrorString(err));
    }
    void* dev = nullptr;
    err       = hipHostGetDevicePointer(&dev, ptr, 0);
    if (err != hipSuccess) {
        (void)hipFreeHost(ptr);
        throw std::runtime_error(std::string("hipHostGetDevicePointer failed: ") +
                                 hipGetErrorString(err));
    }
    std::memset(ptr, 0, bytes);
    data_   = ptr;
    device_ = dev;
    size_   = bytes;
}

MappedHostBuffer::~MappedHostBuffer() { release(); }

MappedHostBuffer::MappedHostBuffer(MappedHostBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), device_(std::exchange(other.device_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

MappedHostBuffer& MappedHostBuffer::operator=(MappedHostBuffer&& other) noexcept {
    if (this != &other) {
        release();
        data_   = std::exchange(other.data_, nullptr);
        device_ = std::exchange(other.device_, nullptr);
        size_   = std::exchange(other.size_, 0);
    }
    return *this;
}

void MappedHostBuffer::release() noexcept {
    if (data_) {
        const hipError_t err = hipFreeHost(data_);
        if (err != hipSuccess) {
            spdlog::error("MappedHostBuffer: hipFreeHost failed: {}", hipGetErrorString(err));
        }
    }
    data_   = nullptr;
    device_ = nullptr;
    size_   = 0;
}

std::uint64_t mem_available_bytes() {
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!::GlobalMemoryStatusEx(&status)) { return 0; }
    return static_cast<std::uint64_t>(status.ullAvailPhys);
}

std::uint64_t mem_total_bytes() {
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!::GlobalMemoryStatusEx(&status)) { return 0; }
    return static_cast<std::uint64_t>(status.ullTotalPhys);
}

} // namespace qwr
