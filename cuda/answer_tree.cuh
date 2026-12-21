#pragma once

// One anchor and 15 guesses. Keep a six-token greedy spine. Use the
// remaining rows for alternative children near the root and follow-ups.
// Each bit set in a path is a row visible to that query, including itself.
namespace answer_tree {
constexpr int rows = 16;
constexpr int spine = 6;
// The decode graph passes the tree flag in the sign of q_lens and uses
// complemented physical positions in Q/K prep. No extra device arguments.
constexpr int tagged_length = -rows;
__device__ __forceinline__ bool visible(unsigned mask, int offset) {
    // The causal attention check already excludes future rows.
    return offset < 0 || ((mask >> (offset & 15)) & 1u);
}
__host__ __device__ constexpr int parent(int r) {
    constexpr int parents[] = {-1,0,1,2,3,4,5, 0,7,1,9,2,11,3,0,0};
    return parents[r];
}
__host__ __device__ constexpr int rank(int r) {
    constexpr int ranks[] = {0,0,0,0,0,0,0, 1,0,1,0,1,0,1,2,3};
    return ranks[r];
}
__host__ __device__ constexpr int depth(int r) {
    constexpr int depths[] = {0,1,2,3,4,5,6, 1,2,2,3,3,4,4,1,1};
    return depths[r];
}
__host__ __device__ constexpr unsigned path(int r) {
    constexpr unsigned paths[] = {
        1,3,7,15,31,63,127, 129,385,515,1539,2055,6151,8207,16385,32769
    };
    return paths[r];
}
constexpr bool valid() {
    for (int r = 1; r < rows; ++r) {
        if (depth(r) > spine || (r <= spine && depth(r) != r)) return false;
        if (parent(r) < 0 || parent(r) >= r ||
            depth(r) != depth(parent(r)) + 1 ||
            path(r) != (path(parent(r)) | (1u << r))) return false;
    }
    return true;
}
static_assert(valid());
}
