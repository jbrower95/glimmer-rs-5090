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

// Two stable sorts over one key per thread. The Kth largest thread maximum
// is a lower bound on the tile's Kth largest key. Compact all candidates
// meeting that bound in original order. On a dense tile use the full sort.
template<int K>
__global__ void tile_candidates(const __nv_bfloat16* input, int stride, int len,
                                __nv_bfloat16* out, int* ids) {
    constexpr int T=256, N=16;
    int t=threadIdx.x;
    int row=blockIdx.y;
    if constexpr (K == 16) { if ((row & 15)==0) return; }
    int start=(blockIdx.x*T+t)*N;
    int dst=(row*gridDim.x+blockIdx.x)*K;
    using MaxSort = cub::BlockRadixSort<__nv_bfloat16,T,1>;
    using Scan = cub::BlockScan<int,T>;
    using Small = cub::BlockRadixSort<__nv_bfloat16,T,1,int>;
    using Large = cub::BlockRadixSort<__nv_bfloat16,T,N,int>;
    __shared__ union {
        typename MaxSort::TempStorage max;
        typename Scan::TempStorage scan;
        typename Small::TempStorage small;
        typename Large::TempStorage large;
        int candidates[T];
    } tmp;
    __shared__ float threshold;
    __nv_bfloat16 keys[N];
    float vmax=-INFINITY;
    #pragma unroll
    for(int j=0;j<N;++j) {
        keys[j]=start+j<len?input[row*stride+start+j]:__float2bfloat16(-INFINITY);
        vmax=fmaxf(vmax,__bfloat162float(keys[j]));
    }
    __nv_bfloat16 maxima[1]={__float2bfloat16(vmax)};
    MaxSort(tmp.max).SortDescending(maxima);
    if (t==K-1) threshold=__bfloat162float(maxima[0]);
    __syncthreads();
    int count=0;
    #pragma unroll
    for(int j=0;j<N;++j) count+=(start+j<len && __bfloat162float(keys[j])>=threshold);
    int offset,total;
    Scan(tmp.scan).ExclusiveSum(count,offset,total);
    __syncthreads();
    int id;
    __nv_bfloat16 v;
    if (total<=T) {
        #pragma unroll
        for(int j=0;j<N;++j)
            if (start+j<len && __bfloat162float(keys[j])>=threshold) tmp.candidates[offset++]=start+j;
        __syncthreads();
        int val[1]={t<total?tmp.candidates[t]:len};
        __nv_bfloat16 x[1]={t<total?input[row*stride+val[0]]:__float2bfloat16(-INFINITY)};
        __syncthreads();
        Small(tmp.small).SortDescending(x,val);
        id=val[0]; v=x[0];
    } else {
        int val[N];
        #pragma unroll
        for(int j=0;j<N;++j) val[j]=start+j;
        Large(tmp.large).SortDescendingBlockedToStriped(keys,val);
        id=val[0];v=keys[0];
    }
    if(t<K) {out[dst+t]=v;ids[dst+t]=id;}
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
        tile_candidates<64><<<dim3(tiles, rows), tile_threads, 0, stream>>>(
            logits, stride, vocab, scores, indices_tmp);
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

namespace {
// Merge the 16 best tokens of each tile. Stable token ordering resolves ties.
__global__ void merge_draft(const __nv_bfloat16* scores,const int* ids,int partial,
                            float* out_scores,int* out_ids) {
    int r=blockIdx.x;
    if ((r&15)==0) return;
    using Radix=cub::BlockRadixSort<__nv_bfloat16,256,4,int>;
    __shared__ typename Radix::TempStorage tmp;
    __nv_bfloat16 keys[4];
    int indices[4];
    #pragma unroll
    for (int j=0;j<4;j++) {
        int i=threadIdx.x*4+j;
        keys[j]=i<partial?scores[r*partial+i]:__float2bfloat16(-INFINITY);
        indices[j]=i<partial?ids[r*partial+i]:0;
    }
    Radix(tmp).SortDescendingBlockedToStriped(keys,indices);
    if (threadIdx.x<16) {
        out_scores[r*16+threadIdx.x]=__bfloat162float(keys[0]);
        out_ids[r*16+threadIdx.x]=indices[0];
    }
}
}
extern "C" int glimmer_draft_select(const __nv_bfloat16* input,int* ids,float* scores,
    int rows,int vocab,int stride,void* scratch,size_t bytes,cudaStream_t stream) {
    const int tiles=(vocab+tile_size-1)/tile_size;
    const int partial=tiles*16;
    const size_t count=size_t(rows)*partial;
    if (vocab<16 || partial>1024 || rows>65535 || count*6>bytes)
        return cudaErrorInvalidValue;
    auto* values=static_cast<__nv_bfloat16*>(scratch);
    auto* indices=reinterpret_cast<int*>(values+count);
    tile_candidates<16><<<dim3(tiles,rows),tile_threads,0,stream>>>(input,stride,vocab,values,indices);
    merge_draft<<<rows,tile_threads,0,stream>>>(values,indices,partial,scores,ids);
    return cudaGetLastError();
}
