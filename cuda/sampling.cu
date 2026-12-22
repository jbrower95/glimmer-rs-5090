// Target sampling after the LM head and before DFlash accepts any guesses.
// Sort BF16 logits (the model's scale and tanh are monotone), exclude padding,
// then apply temperature, top-k, optional min-p and nucleus truncation.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_radix_sort.cuh>
#include "answer_tree.cuh"

namespace {
struct Sampling {
    uint64_t seed;
    float temperature, top_p;
    int top_k;
    float min_p;
    int prompt_len, prefill_offset;
};
static_assert(sizeof(Sampling) == 32);

// A counter draw for each generated position, independent of batch ordering,
// window width, rejected guesses, or the physical location of a tree node.
__device__ double uniform(uint64_t seed, int position) {
    uint64_t x = seed + 0x9e3779b97f4a7c15ULL * (uint64_t(position) + 1);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return double(x >> 11) * 0x1.0p-53;
}

__device__ float score(__nv_bfloat16 x, float mult, float cap) {
    float z = __bfloat162float(x) * mult;
    return cap > 0 ? cap * tanhf(z / cap) : z;
}

constexpr int threads = 256;
constexpr int chunk = 32;
__global__ void indices(int *ids, int *offsets, int stride, int vocab, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * stride) ids[i] = i % stride;
    if (i < chunk) {
        offsets[i] = i * stride;
        offsets[chunk+i] = i * stride + vocab;
    }
}

// Inclusive CDF, retaining the first token crossing top_p, then renormalize.
// All rows are sorted with token-index tie breaking. Greedy lanes in a mixed
// batch retain the original argmax kernel's result.
__global__ void draw(const __nv_bfloat16 *keys, const int *ids, int stride,
                     const Sampling *params, const int *positions, int per_seq,
                     int row0, float mult, float cap, int *out) {
    int r = row0 + blockIdx.x;
    Sampling p = params[r / per_seq];
    if (p.temperature == 0 || p.top_k == 1 || p.top_p == 0) return;
    int position = positions ? answer_tree::logical(positions[r]) + 1 - p.prompt_len : p.prefill_offset;
    const double u = uniform(p.seed, position);
    keys += blockIdx.x * stride;
    ids += blockIdx.x * stride;
    float best = score(keys[0], mult, cap);
    using Scan = cub::BlockScan<double, threads>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ double kept;
    __shared__ unsigned selected;
    int lane = threadIdx.x;
    if (!lane) { kept = 0; selected = -1; }
    __syncthreads();
    // Pass 0 totals the filtered distribution. Pass 1 finds the nucleus
    // boundary. Pass 2 locates the draw within that nucleus.
    double total = 0;
    for (int pass = 0; pass < 3; ++pass) {
        double base = 0;
        for (int i = 0; i < p.top_k; i += threads) {
            int j = i + lane;
            double w = j < p.top_k ? exp(double(score(keys[j], mult, cap) - best) / double(p.temperature)) : 0;
            if (w < p.min_p) w = 0;
            double cdf, mass;
            Scan(tmp).InclusiveSum(w, cdf, mass);
            __syncthreads();
            if (pass == 1 && base + mass >= p.top_p * total) {
                // First inclusive prefix at or above the threshold.
                if (base + cdf >= p.top_p * total) atomicMin(&selected, (unsigned)j);
                __syncthreads();
                if (selected == (unsigned)j) kept = base + cdf;
                __syncthreads();
                if (!lane) selected = -1;
                __syncthreads();
                break;
            }
            if (pass == 2 && base + mass > u * kept) {
                if (base + cdf > u * kept) atomicMin(&selected, (unsigned)j);
                __syncthreads();
                if (!lane) out[r] = ids[min(selected, (unsigned)(p.top_k-1))];
                return;
            }
            base += mass;
        }
        if (pass == 0) {
            total = base;
            if (!lane) kept = total;
            __syncthreads();
            if (p.top_p == 1.0f) ++pass;
        }
    }
}

// The first 64 entries per tile contain the global top 64. A discarded
// entry already has 64 predecessors in its own tile. Both passes use
// stable sorts with tiles and tokens laid out in ascending input order.
constexpr int tile_threads = 256;
constexpr int items = 16;
constexpr int tile_size = tile_threads * items;
constexpr int shortlist = 64; // Sampler::Tile64 in src/sampling.rs

template<bool merge>
__global__ void select64(const __nv_bfloat16 *input, const int *indices_in,
                         int stride, int len, __nv_bfloat16 *out, int *ids) {
    using Radix = cub::BlockRadixSort<__nv_bfloat16, tile_threads, items, int>;
    __shared__ typename Radix::TempStorage tmp;
    int dst = (blockIdx.y * gridDim.x + blockIdx.x) * shortlist;
    int offset = blockIdx.y * stride;
    __nv_bfloat16 keys[items];
    int values[items];
    #pragma unroll
    for (int j = 0; j < items; ++j) {
        int rank = (blockIdx.x * tile_threads + threadIdx.x) * items + j;
        keys[j] = rank < len ? input[offset + rank] : __float2bfloat16(-INFINITY);
        values[j] = merge && rank < len ? indices_in[offset + rank] : rank;
    }
    Radix(tmp).SortDescendingBlockedToStriped(keys, values);
    if (threadIdx.x < shortlist) {
        out[dst + threadIdx.x] = keys[0];
        ids[dst + threadIdx.x] = values[0];
    }
}

// Sort in bounded groups to avoid a workspace proportional to the context
// pool or maximum batch size. No allocation or host readback during capture.
using Sort = cub::DeviceSegmentedRadixSort;
size_t scratch_bytes(int stride) {
    size_t bytes = 0;
    Sort::SortPairsDescending(nullptr, bytes, (const __nv_bfloat16*)nullptr,
        (__nv_bfloat16*)nullptr, (const int*)nullptr, (int*)nullptr,
        chunk*stride, chunk, (int*)nullptr, (int*)nullptr);
    return bytes;
}
} // namespace

extern "C" size_t glimmer_sampling_bytes(int stride) {
    return chunk * stride * (sizeof(__nv_bfloat16) + 2*sizeof(int)) + 2*chunk*sizeof(int) + scratch_bytes(stride);
}

extern "C" int glimmer_sample(const __nv_bfloat16 *logits, int *out, int rows,
    int vocab, int stride, float mult, float cap, const Sampling *params,
    const int *positions, int per_seq, int use_tile64, void *scratch, size_t bytes, cudaStream_t stream) {
    // Reuse the full sort's scratch buffer. Fall back if the merge cannot
    // fit in a single tile or a future batch size exceeds our workspace.
    const int tiles = (vocab + tile_size - 1) / tile_size;
    const int partial = tiles * shortlist;
    const size_t count = size_t(rows) * (partial + shortlist);
    if (use_tile64 && vocab >= shortlist && partial <= tile_size && rows <= 65535 &&
        count * (sizeof(__nv_bfloat16) + sizeof(int)) <= bytes) {
        auto *scores = static_cast<__nv_bfloat16*>(scratch);
        auto *top = scores + rows * partial;
        auto *indices_tmp = reinterpret_cast<int*>(scores + count);
        auto *ids = indices_tmp + rows * partial;
        select64<false><<<dim3(tiles, rows), tile_threads, 0, stream>>>(
            logits, nullptr, stride, vocab, scores, indices_tmp);
        select64<true><<<dim3(1, rows), tile_threads, 0, stream>>>(
            scores, indices_tmp, partial, partial, top, ids);
        draw<<<rows, threads, 0, stream>>>(top, ids, shortlist, params, positions,
                                            per_seq, 0, mult, cap, out);
        return cudaGetLastError();
    }
    const int n = chunk * stride;
    auto *keys = static_cast<__nv_bfloat16*>(scratch);
    auto *ids = reinterpret_cast<int*>(keys + n);
    auto *sorted = ids + n;
    auto *offsets = sorted + n;
    void *tmp = offsets + 2*chunk;
    size_t available = bytes - (static_cast<char*>(tmp) - static_cast<char*>(scratch));
    int active = min(rows, chunk);
    indices<<<(active*stride+255)/256,256,0,stream>>>(ids, offsets, stride, vocab, active);
    for (int row = 0; row < rows; row += chunk) {
        int count = min(chunk, rows - row);
        size_t size = available;
        auto rc = Sort::SortPairsDescending(tmp, size, logits + row*stride, keys, ids, sorted,
                            count*stride, count, offsets, offsets+chunk, 0, 16, stream);
        if (rc != cudaSuccess) return rc;
        draw<<<count,threads,0,stream>>>(keys, sorted, stride, params, positions,
                                          per_seq, row, mult, cap, out);
    }
    return cudaGetLastError();
}
