// EXL3 trellis unpack + `mcg` (cb = 1) codebook decode, bit-exact with exllamav3's
// exl3_dq.cuh / codebook.cuh.
//
// A tile is 16*bits uint16 = 8*bits uint32 words holding the 256 codebook states of a bit stream
// read MSB-first: state p is the 16-bit window that ends at bit (p+1)*bits (so consecutive states
// overlap by 16-bits). Lane `l` of a wave owns states 8*l .. 8*l+7, which map to the 16x16 tile as
//
//   j = 0,1  -> (r = 2a + 0,1,     c = g)          j = 2,3 -> (r = 2a + 8,9, c = g)
//   j = 4,5  -> (r = 2a + 0,1,     c = g + 8)      j = 6,7 -> (r = 2a + 8,9, c = g + 8)
//
// with a = lane & 3 and g = lane >> 2, which is exactly the tensor-core fragment the original
// decoder scatters from (reconstruct_tile in ref_reconstruct.cu).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwr::kernels::exl3 {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

// ------------------------------------------------------------------------------ fp16 bit plumbing
__device__ __forceinline__ __half h_from_bits(std::uint16_t b) {
    __half h;
    __builtin_memcpy(&h, &b, sizeof(h));
    return h;
}

__device__ __forceinline__ std::uint16_t h_bits(__half h) {
    std::uint16_t b;
    __builtin_memcpy(&b, &h, sizeof(b));
    return b;
}

__device__ __forceinline__ __half2 h2_from_bits(u32 u) {
    __half2 v;
    __builtin_memcpy(&v, &u, sizeof(v));
    return v;
}

__device__ __forceinline__ u32 h2_bits(__half2 v) {
    u32 u;
    __builtin_memcpy(&u, &v, sizeof(u));
    return u;
}

// {a.lo, b.lo} and {a.hi, b.hi} packed into half2 (the lows/highs half2 pair).
__device__ __forceinline__ __half2 lows2half2(__half2 a, __half2 b) {
    return h2_from_bits((h2_bits(a) & 0xffffu) | (h2_bits(b) << 16));
}

__device__ __forceinline__ __half2 highs2half2(__half2 a, __half2 b) {
    return h2_from_bits((h2_bits(a) >> 16) | (h2_bits(b) & 0xffff0000u));
}

// ------------------------------------------------------------------------------------- mcg decode
// The cb = 1 codebook: u = state * 0xCBAC1FED; u = (u & 0x8fff8fff) ^ 0x3b603b60; then the fp16
// value is u.lo + u.hi (one lop3 + one fp16 add on the GPU).
__device__ __forceinline__ u32 mcg_bits(u32 state) {
    const u32 u = state * 0xCBAC1FEDu;
    return (u & 0x8fff8fffu) ^ 0x3b603b60u;
}

__device__ __forceinline__ float mcg_f(u32 state) {
    const __half2 h = h2_from_bits(mcg_bits(state));
    return __half2float(__hadd(__low2half(h), __high2half(h)));
}

// Two states at once, exactly decode_mcg_product_2 of ref_codebook.cuh (products pre-multiplied).
__device__ __forceinline__ __half2 mcg_product_2(u32 p0, u32 p1) {
    const u32 x0 = (p0 & 0x8fff8fffu) ^ 0x3b603b60u;
    const u32 x1 = (p1 & 0x8fff8fffu) ^ 0x3b603b60u;
    const __half2 a = h2_from_bits(x0);
    const __half2 b = h2_from_bits(x1);
    return __hadd2(lows2half2(a, b), highs2half2(a, b));
}

// Decode the pair (state0, state1) to half2 (lo = state0, hi = state1): the fragment a lane dots
// as (weight at k, weight at k + 1).
__device__ __forceinline__ __half2 mcg_2(u32 s0, u32 s1) {
    return mcg_product_2(s0 * 0xCBAC1FEDu, s1 * 0xCBAC1FEDu);
}

// One 16-bit state, generic bit-window form: the window that ends at bit `e` of the tile, read
// MSB-first (the first bit is the state's bit 15). `words` is the tile width in uint32 (8*bits).
__device__ __forceinline__ u32 tile_state_at(const u32* __restrict__ tile, std::int32_t e,
                                             std::int32_t words) {
    const std::int32_t at = e - 16;              // first bit of the window
    const std::int32_t i0 = at >> 5;             // (may be -1: the window wraps the tile)
    const std::int32_t o  = at & 31;
    const u32 w0 = tile[i0 < 0 ? i0 + words : (i0 >= words ? i0 - words : i0)];
    const std::int32_t i1 = i0 + 1;
    const u32 w1 = tile[i1 >= words ? i1 - words : i1];
    const u64 z  = ((u64)w0 << 32) | (u64)w1;    // word i0 above word i0 + 1
    return u32(z >> (48 - o)) & 0xffffu;
}

// The four uint32 words a lane's eight states read out of a tile. Split out of lane_states so a
// caller can issue the next tile's loads early (the words are the only global traffic of a decode
// step; the state extraction itself is register ALU).
template <int bits>
__device__ __forceinline__ void lane_words(const u32* __restrict__ tile, std::int32_t lane,
                                           u32 (&w)[4]) {
    constexpr std::int32_t kWords = 8 * bits;
    const std::int32_t at  = lane * 8 * bits + bits - 16;  // first bit of state j = 7
    const std::int32_t i0  = at >> 5;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        std::int32_t i = i0 + j;
        if (i < 0) i += kWords;
        else if (i >= kWords) i -= kWords;
        w[j] = tile[i];
    }
}

// The 8 states of one lane from words already fetched by lane_words.
template <int bits>
__device__ __forceinline__ void lane_states_words(const u32 (&w)[4], std::int32_t lane,
                                                  u32 (&s)[8]) {
    const std::int32_t at = lane * 8 * bits + bits - 16;
    const std::int32_t o0 = at & 31;
    const u64 p01 = ((u64)w[0] << 32) | (u64)w[1];
    const u64 p12 = ((u64)w[1] << 32) | (u64)w[2];
    const u64 p23 = ((u64)w[2] << 32) | (u64)w[3];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const std::int32_t q    = o0 + j * bits;  // element j of the lane is step 8*lane + j
        const std::int32_t base = q >> 5;
        const std::int32_t o    = q & 31;
        const u64 z             = base == 0 ? p01 : (base == 1 ? p12 : p23);
        s[j]                    = u32(z >> (48 - o)) & 0xffffu;
    }
}

template <int bits>
__device__ __forceinline__ void lane_frags_from_words(const u32 (&w)[4], std::int32_t lane,
                                                      __half2 (&f)[4]) {
    u32 s[8];
    lane_states_words<bits>(w, lane, s);
    f[0] = mcg_2(s[0], s[1]);
    f[1] = mcg_2(s[2], s[3]);
    f[2] = mcg_2(s[4], s[5]);
    f[3] = mcg_2(s[6], s[7]);
}

// The 8 states of one lane: they span at most 7*bits + 16 bits, so four consecutive words cover
// every window.
template <int bits>
__device__ __forceinline__ void lane_states(const u32* __restrict__ tile, std::int32_t lane,
                                            u32 (&s)[8]) {
    constexpr std::int32_t kWords = 8 * bits;
    const std::int32_t at  = lane * 8 * bits + bits - 16;  // first bit of state j = 7
    const std::int32_t i0  = at >> 5;
    const std::int32_t o0  = at & 31;
    const u32 w0 = tile[i0 < 0 ? i0 + kWords : i0];
    const u32 w1 = tile[i0 + 1 >= kWords ? i0 + 1 - kWords : i0 + 1];
    const u32 w2 = tile[i0 + 2 >= kWords ? i0 + 2 - kWords : i0 + 2];
    const u32 w3 = tile[i0 + 3 >= kWords ? i0 + 3 - kWords : i0 + 3];
    const u64 p01 = ((u64)w0 << 32) | (u64)w1;
    const u64 p12 = ((u64)w1 << 32) | (u64)w2;
    const u64 p23 = ((u64)w2 << 32) | (u64)w3;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const std::int32_t q    = o0 + j * bits;  // element j of the lane is step 8*lane + j
        const std::int32_t base = q >> 5;
        const std::int32_t o    = q & 31;
        const u64 z             = base == 0 ? p01 : (base == 1 ? p12 : p23);
        s[j]                    = u32(z >> (48 - o)) & 0xffffu;
    }
}

// The lane's eight decoded weights as four half2 fragments: f[0] = {k 2a, 2a+1} at column g,
// f[1] = {2a+8, 2a+9} at g, f[2] = {2a, 2a+1} at g+8, f[3] = {2a+8, 2a+9} at g+8.
template <int bits>
__device__ __forceinline__ void lane_frags(const u32* __restrict__ tile, std::int32_t lane,
                                           __half2 (&f)[4]) {
    u32 s[8];
    lane_states<bits>(tile, lane, s);
    f[0] = mcg_2(s[0], s[1]);
    f[1] = mcg_2(s[2], s[3]);
    f[2] = mcg_2(s[4], s[5]);
    f[3] = mcg_2(s[6], s[7]);
}

// ------------------------------------------------------------------- split load / decode (WMMA)
// lane_states is load-then-decode. A kernel that pipelines the trellis two tiles deep needs the
// four words of tile kt+1 in flight while tile kt is decoded, so the window geometry is exposed
// separately: `lane_window` is the per-lane, per-<bits> constant part (4 wrapped word indices and
// the bit offset), computed once per kernel, and `lane_frags_from4` decodes a tile the caller has
// already loaded. Both reproduce lane_states / lane_frags bit for bit.
template <int bits>
__device__ __forceinline__ void lane_window(std::int32_t lane, std::int32_t (&wi)[4],
                                            std::int32_t& o0) {
    constexpr std::int32_t kWords = 8 * bits;
    const std::int32_t at = lane * 8 * bits + bits - 16;  // same expression as lane_states
    const std::int32_t i0 = at >> 5;
    o0                    = at & 31;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::int32_t x = i0 + i;
        wi[i]                = x < 0 ? x + kWords : (x >= kWords ? x - kWords : x);
    }
}

// The four words of one tile at this lane's window (indices wrapped into the tile).
__device__ __forceinline__ uint4 lane_words(const u32* __restrict__ tile,
                                            const std::int32_t (&wi)[4]) {
    uint4 v;
    v.x = tile[wi[0]];
    v.y = tile[wi[1]];
    v.z = tile[wi[2]];
    v.w = tile[wi[3]];
    return v;
}

template <int bits>
__device__ __forceinline__ void lane_frags_from4(uint4 w, std::int32_t o0, __half2 (&f)[4]) {
    const u64 p01 = ((u64)w.x << 32) | (u64)w.y;
    const u64 p12 = ((u64)w.y << 32) | (u64)w.z;
    const u64 p23 = ((u64)w.z << 32) | (u64)w.w;
    u32 s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const std::int32_t q    = o0 + j * bits;
        const std::int32_t base = q >> 5;
        const std::int32_t o    = q & 31;
        const u64 z             = base == 0 ? p01 : (base == 1 ? p12 : p23);
        s[j]                    = u32(z >> (48 - o)) & 0xffffu;
    }
    f[0] = mcg_2(s[0], s[1]);
    f[1] = mcg_2(s[2], s[3]);
    f[2] = mcg_2(s[4], s[5]);
    f[3] = mcg_2(s[6], s[7]);
}

// Same eight states from a single 64-bit window (bits <= 3 only). The lane's states span
// 7*bits + 16 <= 37 bits starting at o0, and o0 + 7*bits + 16 <= 64 for bits <= 3 (bits 3:
// o0 lands in {3, 11, 19, 27}), so state 7's window always fits in the word pair that holds
// state 0's. One variable shift puts state 7 in the low bits, then every other state is a
// constant shift of that value: two tile words and one variable shift instead of four words
// and eight 64-bit shifts. Values (and so outputs) are unchanged.
template <int bits>
__device__ __forceinline__ void lane_states_window(const u32* __restrict__ tile, std::int32_t lane,
                                                   u32 (&s)[8]) {
    static_assert(bits >= 1 && bits <= 3, "lane_states_window: needs 7*bits + 16 <= 64");
    constexpr std::int32_t kWords = 8 * bits;
    const std::int32_t at = lane * 8 * bits + bits - 16;
    const std::int32_t i0 = at >> 5;      // may be -1: the window wraps into the last word
    const std::int32_t o0 = at & 31;
    const u32 w0 = tile[i0 < 0 ? i0 + kWords : i0];
    const u32 w1 = tile[i0 + 1 >= kWords ? i0 + 1 - kWords : i0 + 1];
    const u64 z  = ((u64)w0 << 32) | (u64)w1;
    const u64 u  = z >> (48 - o0 - 7 * bits);  // state 7 in the low 16 bits
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = u32(u >> ((7 - j) * bits)) & 0xffffu;
}

// Two states decoded to one half2, with the low/high halves of the two decoded words interleaved
// by one byte permute each instead of a mask + shift pair (same value, same add order).
//
// v_perm_b32 selector: one byte per output byte, low 3 bits select one of the 8 input bytes; the
// second operand supplies table bytes 0-3 and the first operand bytes 4-7. So perm(x1, x0, ...)
// interleaves the lows/highs of x0 and x1: 0x05040100 -> {x0.lo, x1.lo}, 0x07060302 -> {x0.hi,
// x1.hi}. (A 16-bit nibble form, as first tried on dec09-moe-tile, selects the wrong bytes.)
__device__ __forceinline__ __half2 mcg_2_perm(u32 state0, u32 state1) {
    const u32 x0 = (state0 * 0xCBAC1FEDu & 0x8fff8fffu) ^ 0x3b603b60u;
    const u32 x1 = (state1 * 0xCBAC1FEDu & 0x8fff8fffu) ^ 0x3b603b60u;
    const u32 lo = __builtin_amdgcn_perm(x1, x0, 0x05040100u);  // {x0.lo, x1.lo}
    const u32 hi = __builtin_amdgcn_perm(x1, x0, 0x07060302u);  // {x0.hi, x1.hi}
    return __hadd2(h2_from_bits(lo), h2_from_bits(hi));
}

// lane_frags over the single-window state form (bits <= 3), for the verify decode path.
template <int bits>
__device__ __forceinline__ void lane_frags_window(const u32* __restrict__ tile, std::int32_t lane,
                                                  __half2 (&f)[4]) {
    u32 s[8];
    lane_states_window<bits>(tile, lane, s);
    f[0] = mcg_2_perm(s[0], s[1]);
    f[1] = mcg_2_perm(s[2], s[3]);
    f[2] = mcg_2_perm(s[4], s[5]);
    f[3] = mcg_2_perm(s[6], s[7]);
}

// The (r, c) of state j for lane `lane` inside a 16x16 tile (for scatter paths).
__device__ __forceinline__ int tile_row(int lane, int j) {
    return 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1);
}

__device__ __forceinline__ int tile_col(int lane, int j) { return (lane >> 2) + 8 * (j >> 2); }

// ---------------------------------------------------------------------------------- runtime dispatch
// bits is a runtime field of Exl3Weight, so the host dispatches into these (1..8).
template <int bits>
inline constexpr bool exl3_bits_supported = (bits >= 1 && bits <= 8);

}  // namespace qwr::kernels::exl3
