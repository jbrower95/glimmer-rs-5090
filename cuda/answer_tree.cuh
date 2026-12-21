#pragma once

// Solo verification uses one 16-bit ancestor mask per row. The masks
// follow the tagged length in the otherwise unused batch lengths buffer.
// Each mask includes the row itself. Parents always precede their children.
namespace answer_tree {
constexpr int rows = 16;
constexpr int tagged_length = -rows;
__device__ __forceinline__ bool visible(unsigned mask, int offset) {
    return offset < 0 || ((mask >> (offset & 15)) & 1u);
}

// Negative entries carry both the physical cell and the logical token
// position. Tree verification only runs before the sliding window wraps.
__host__ __device__ constexpr int encode(int cell, int logical) {
    return ~((logical << 16) | cell);
}
__device__ __forceinline__ int cell(int x) { return x < 0 ? (~x & 65535) : x; }
__device__ __forceinline__ int logical(int x) { return x < 0 ? (~x >> 16) : x; }
}
