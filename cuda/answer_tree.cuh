#pragma once

// Solo verification uses one 32-bit ancestor mask per row. The masks
// follow the tagged length in the otherwise unused batch lengths buffer.
// Each mask includes the row itself. Parents always precede their children.
namespace answer_tree {
constexpr int rows = 32;
constexpr int tagged_length = -rows;
// Solo prep stores the depth limit immediately after the 32 masks.
constexpr int depth_index = 1 + rows;
__device__ __forceinline__ bool visible(unsigned mask, int offset) {
    return offset < 0 || ((mask >> (offset & 31)) & 1u);
}

// Negative entries pack 21-bit logical position (up to 2,097,151 > 1M ctx)
// and 5-bit non-negative delta = cell - logical (0..31).
__host__ __device__ constexpr int encode(int cell, int logical) {
    return ~(((cell - logical) << 21) | logical);
}
__device__ __forceinline__ int logical(int x) { return x < 0 ? (~x & 0x1FFFFF) : x; }
__device__ __forceinline__ int cell(int x) {
    return x < 0 ? ((~x & 0x1FFFFF) + ((~x >> 21) & 31)) : x;
}
}
