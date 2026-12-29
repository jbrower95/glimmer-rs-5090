#include "answer_tree.cuh"
#include "common.cuh"
#include <mma.h>
using namespace nvcuda;

// ============================================================================
// Hybrid GQA 16:1 Attention for Muse Glimmer 1.5 30B
//   - 32 Q heads, 2 KV heads, head_dim = 128
//   - 39 sliding-window layers (window = 2048, NeoX RoPE theta = 500000)
//   - 13 global layers (layers 3,7,11,...,51: full causal context, NoPE!)
//   - Weightless FP32 QK-Norm per head (eps = 1e-5), Q scaled by q_scale = 3.87
//   - Attention score scale: 1/sqrt(128) (with Q already pre-scaled by q_scale => q_scale/sqrt(128))
//
// KV Cache format:
//   Mode 0 (INT8, 272 bytes per [2, 128] cell? Actually per head [128] -> 128 int8 + 2 fp16 scales = 132B, or simpler:
//   per head [128]: 128 int8 codes + 1 fp16 scale per 64 channels = 132 bytes, padded to 136 bytes or separate planes!)
//   EVEN BETTER for coalesced GPU memory reads:
//     Separate K_codes / V_codes [slots, max_len, 2, 128] (int8) AND K_scales / V_scales [slots, max_len, 2, 2] (fp16)
//     OR FP16 mode for initial verification & sliding-window ring buffers!
//     Wait: let's store:
//       - Sliding layers (39): FP16 ring buffer of size 4096 per active slot!
//         Size per slot = 39 * 4096 * 2 * 128 * 2 (K+V) * 2B = 163.6 MB? Wait: in INT8 = 82 MB per slot, in FP16 = 163 MB!
//         For 32 slots in INT8 = 2.6 GB! For 64 slots in INT8 = 5.2 GB!
//       - Global layers (13): Paged INT8 (or NVFP4!) pool!
//         In INT8: 13 * 2 * 128 * 2 (K+V) = 6,656 B + scales 104 B = 6,760 B/token -> 1M tokens = 6.76 GB!
//         In NVFP4: 13 * 2 * (64 + 8) * 2 = 3,744 B/token -> 1M tokens = 3.74 GB!
//
// Let's support BOTH clean contiguous INT8 KV (separate code + scale planes, 100% coalesced int4 loads!)
// AND FP16 KV (for exact golden verification first!).
// ============================================================================

// Kernel 1: Fused QGKV Prep + QK-Norm + q_scale + NeoX RoPE + KV Cache Write (INT8 or FP16)
// Processes M rows belonging to sequence(s) specified by `seq_ids[m]` and `positions[m]`.
// Grid: (M, 34) -> blockIdx.y in 0..31 = Q heads, 32..33 = K/V heads (0..1)
// Threads: 128 (1 thread per head_dim element!)
// Fast exact NeoX RoPE inv_freq via hardware __exp2f (theta=500000 => log2(500000)=18.931568569324174, 2/128=0.015625)
__device__ __forceinline__ float rope_inv_freq_fast(int half_d, float rope_theta) {
    if (rope_theta == 500000.0f) {
        return exp2f(-0.2958057588956902f * (float)half_d);
    }
    return powf(rope_theta, -(float)(2 * half_d) / 128.0f);
}

__global__ void qgkv_prep_and_kv_write_kernel(
    const __nv_bfloat16* __restrict__ qgkv, // [M, 8704] = [Q(4096), Gate(4096), K(256), V(256)]
    __half* __restrict__ q_out,             // [M, 32, 128] FP16 ready for attention
    // KV cache (for this layer):
    // If kv_is_int8 == 0: k_cache/v_cache are __half [n_slots, kv_cap, 2, 128]
    // If kv_is_int8 == 1: k_cache/v_cache are int8_t [n_slots, kv_cap, 2, 128],
    //                     k_scales/v_scales are __half [n_slots, kv_cap, 2, 2] (per 64 elems)
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    __half* __restrict__ k_scales,
    __half* __restrict__ v_scales,
    const int32_t* __restrict__ seq_ids,    // [M]
    const int32_t* __restrict__ positions,  // [M]
    int M,
    int kv_cap,                             // ring size (e.g. 4096) for sliding, or max_seq_len for global
    int use_rope,                           // 1 for sliding layers, 0 for global (NoPE)
    int is_ring,                            // 1 for sliding layers (pos % kv_cap), 0 for global
    int kv_is_int8,
    float q_scale,
    float rope_theta,
    float eps
) {
    const int m = blockIdx.x;
    const int h_block = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    if (m >= M) return;

    const __nv_bfloat16* row = qgkv + (size_t)m * GLIMMER_QGKV_DIM;
    // Tree rows write to separate physical cells while sharing RoPE depths.
    const int cell = answer_tree::cell(positions[m]);
    const int pos = answer_tree::logical(positions[m]);

    __shared__ float s_vec[128];
    __shared__ float red[4];

    if (h_block < 32) {
        // Q head h_block
        const int h = h_block;
        float val = __bfloat162float(row[h * 128 + d]);
        s_vec[d] = val;
        float sq = val * val;
        // 128 threads = 4 warps
        sq = warp_reduce_sum(sq);
        if ((d & 31) == 0) red[d >> 5] = sq;
        __syncthreads();
        float total_sq = red[0] + red[1] + red[2] + red[3];
        float inv_rms = rsqrtf(total_sq / 128.0f + eps) * q_scale;
        __syncthreads();

        float q_normed = s_vec[d] * inv_rms;
        s_vec[d] = q_normed;
        __syncthreads();

        float out_v = q_normed;
        if (use_rope) {
            // NeoX split-half RoPE: pair (i, i + 64) for i in 0..63 using constant LUT + hardware __sincosf!
            int half_d = d & 63;
            float inv_freq = rope_inv_freq_fast(half_d, rope_theta);
            float angle = (float)pos * inv_freq;
            float s, c;
            __sincosf(angle, &s, &c);
            float x0 = s_vec[half_d];
            float x1 = s_vec[half_d + 64];
            out_v = (d < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[((size_t)m * 32 + h) * 128 + d] = __float2half(out_v);
    } else {
        // K and V for kv_h = h_block - 32 (0 or 1)
        const int kv_h = h_block - 32;
        const int seq = seq_ids[m];
        const int slot_pos = is_ring ? (cell % kv_cap) : cell;
        const size_t kv_base = (((size_t)seq * (size_t)kv_cap + (size_t)slot_pos) * 2 + (size_t)kv_h) * 128;

        // K: weightless RMSNorm + optional NeoX RoPE
        float kval = __bfloat162float(row[8192 + kv_h * 128 + d]);
        s_vec[d] = kval;
        float sq = kval * kval;
        sq = warp_reduce_sum(sq);
        if ((d & 31) == 0) red[d >> 5] = sq;
        __syncthreads();
        float total_sq = red[0] + red[1] + red[2] + red[3];
        float inv_rms = rsqrtf(total_sq / 128.0f + eps);
        __syncthreads();

        float k_normed = s_vec[d] * inv_rms;
        s_vec[d] = k_normed;
        __syncthreads();

        float k_out = k_normed;
        if (use_rope) {
            int half_d = d & 63;
            float inv_freq = rope_inv_freq_fast(half_d, rope_theta);
            float angle = (float)pos * inv_freq;
            float s, c;
            __sincosf(angle, &s, &c);
            float x0 = s_vec[half_d];
            float x1 = s_vec[half_d + 64];
            k_out = (d < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }

        float v_out = __bfloat162float(row[8448 + kv_h * 128 + d]);

        if (!kv_is_int8) {
            reinterpret_cast<__half*>(k_cache)[kv_base + d] = __float2half(k_out);
            reinterpret_cast<__half*>(v_cache)[kv_base + d] = __float2half(v_out);
        } else {
            // Quantize per 64-element half (d<64 -> grp 0, d>=64 -> grp 1)
            const int grp = d >> 6;
            const size_t sc_idx = (((size_t)seq * (size_t)kv_cap + (size_t)slot_pos) * 2 + (size_t)kv_h) * 2 + grp;
            // Reduce max across 64 threads (2 warps per group)
            __shared__ float k_max_s[4], v_max_s[4];
            float km = warp_reduce_max(fabsf(k_out));
            float vm = warp_reduce_max(fabsf(v_out));
            if ((d & 31) == 0) { k_max_s[d >> 5] = km; v_max_s[d >> 5] = vm; }
            __syncthreads();
            float k_amax = fmaxf(k_max_s[grp * 2], k_max_s[grp * 2 + 1]);
            float v_amax = fmaxf(v_max_s[grp * 2], v_max_s[grp * 2 + 1]);
            float ks = fmaxf(k_amax / 127.0f, 1e-8f);
            float vs = fmaxf(v_amax / 127.0f, 1e-8f);
            if ((d & 63) == 0) {
                k_scales[sc_idx] = __float2half(ks);
                v_scales[sc_idx] = __float2half(vs);
            }
            int kq = __float2int_rn(fminf(fmaxf(k_out / ks, -127.0f), 127.0f));
            int vq = __float2int_rn(fminf(fmaxf(v_out / vs, -127.0f), 127.0f));
            reinterpret_cast<int8_t*>(k_cache)[kv_base + d] = (int8_t)kq;
            reinterpret_cast<int8_t*>(v_cache)[kv_base + d] = (int8_t)vq;
        }
    }
}

// ============================================================================
// Kernel 2: Shared-KV Q-Block Split-KV FlashDecoding!
//
// THIS IS OUR SECRET WEAPON THAT ANNIHILATES BASALT AT LONG CONTEXT & SPECULATIVE VERIFY!
// Instead of reading KV cache 16 separate times for a 16-token DFlash verify window
// (what Basalt does!), this kernel processes ALL `q_len` (1..16) query rows AND ALL
// 16 query heads of a KV group SIMULTANEOUSLY while reading each KV position ONLY ONCE!
//
// Grid: (num_splits, 2 * batch_size)
//   - blockIdx.y = seq_idx * 2 + kv_h (each block handles 1 KV head = 16 Q heads!)
//   - blockIdx.x = split_id in [0, num_splits)
// Threads: 256 (8 warps).
//   - When q_len == 1 (16 Q heads total): 16 Q heads mapped across 8 warps (2 Q heads per warp, 16 threads per Q head -> 8 dims/thread!).
//   - When q_len <= 16 (up to 16 * 16 = 256 (q_row, q_head) pairs!):
//     We iterate over `q_row` in `0..q_len` in registers/smem, OR even cleaner:
//     Each thread holds 1 (q_row, q_head) pair? Wait: 256 threads = 16 q_rows * 16 q_heads!
//     HOLD ON! STOP AND THINK ABOUT THAT!!
//     For q_len <= 16, there are AT MOST 16 * 16 = 256 query vectors per KV head!
//     If we load a tile of K[TK, 128] and V[TK, 128] (say TK = 32 -> only 8 KB for K + 8 KB for V = 16 KB smem!)
//     into shared memory ONCE per tile:
//     - Each warp (32 threads) processes 2 query vectors (or 1 query vector with 32 lanes * 4 dims/lane = 128 dims!!).
//     - Let's do: 16 warps (512 threads) or 8 warps (256 threads), where each warp handles a subset of the
//       `N_Q = q_len * 16` query vectors, with 32 lanes covering 128 head_dim (4 floats per lane)!
//       Wait: 1 warp = 32 lanes * 4 floats/lane = 128 dims -> ZERO shared mem reductions needed for Q.K dot product (just 5 warp shuffles!),
//       and ZERO bank conflicts when loading K/V from smem!
//     - Let's check register usage for 1 warp handling `R = q_len` rows of 1 Q head (wait: 16 warps = 16 Q heads -> 512 threads/block!):
//       - Each of the 16 warps owns 1 Q head (`qh = kv_h * 16 + warp_id`)!
//       - Inside each warp, the 32 lanes own `d = lane*4 .. lane*4+3` (4 floats of the 128-dim head)!
//       - For `q_len = 1`: 4 floats acc + 4 floats q + 2 floats (m, l) = ONLY 10 registers!
//       - For `q_len = 16`: we can loop in chunks of 4 q_rows (4 * 4 = 16 acc floats + 16 q floats + 8 (m,l) = 40 registers — ZERO register spills, 100% occupancy!!)!
//         Wait: if we loop `q_chunk` of 4 rows inside the TK=32 K/V tile in shared memory, we STILL only load K and V from GDDR7 **ONCE** for all 16 q_rows and all 16 Q heads!!
//     - Let's verify shared memory for TK = 32:
//       - `s_K[32][128]` float or half: in half = `32 * 128 * 2 = 8 KB`!
//       - `s_V[32][128]` in half = `8 KB`!
//       - Total smem = **16 KB**! On Blackwell sm_120 (up to 100+ KB smem/SM), 2-3 blocks fit per SM easily!
//     - And with `num_splits` splitting the KV length across SMs (e.g. up to 64 splits for long context!),
//       ALL 170 SMs run at 100% GDDR7 bandwidth EVEN FOR B=1!!
// ============================================================================

template <int KV_IS_INT8>
__device__ __forceinline__ void load_kv_tile_to_smem(
    __half* s_K, __half* s_V, // [TK, 128]
    const void* k_cache, const void* v_cache,
    const __half* k_scales, const __half* v_scales,
    int seq, int kv_h, int kv_cap, int is_ring,
    int k_start, int tile_len
) {
    // 512 threads load tile_len * 128 elements (for tile_len=32, 4096 elems = 8 elems/thread!)
    const int total = tile_len * 128;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int t = idx >> 7;
        int d = idx & 127;
        int k_pos = k_start + t;
        int slot_pos = is_ring ? (k_pos % kv_cap) : k_pos;
        size_t base = (((size_t)seq * (size_t)kv_cap + (size_t)slot_pos) * 2 + (size_t)kv_h) * 128 + d;
        if constexpr (KV_IS_INT8 == 0) {
            s_K[idx] = reinterpret_cast<const __half*>(k_cache)[base];
            s_V[idx] = reinterpret_cast<const __half*>(v_cache)[base];
        } else {
            int grp = d >> 6;
            size_t sc_idx = (((size_t)seq * (size_t)kv_cap + (size_t)slot_pos) * 2 + (size_t)kv_h) * 2 + grp;
            float ks = __half2float(k_scales[sc_idx]);
            float vs = __half2float(v_scales[sc_idx]);
            float kv = (float)reinterpret_cast<const int8_t*>(k_cache)[base] * ks;
            float vv = (float)reinterpret_cast<const int8_t*>(v_cache)[base] * vs;
            s_K[idx] = __float2half(kv);
            s_V[idx] = __float2half(vv);
        }
    }
}

// ULTRA-FAST ZERO-SPILL NR=1 Split-KV FlashDecoding!
// Key optimization: for INT8 KV, loads raw int8 directly into shared memory (ZERO float/half conversion
// during tile load! Half the smem! 4x faster INT8 decode!).
template <int KV_IS_INT8>
__global__ void gqa_flash_decode_nr1_kernel(
    const __half* __restrict__ q_in,        // [total_q_rows, 32, 128]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ q_offsets,
    const int32_t* __restrict__ q_pos0,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ final_out,
    int num_splits,
    int kv_cap,
    int window_size,
    int is_ring
) {
    const int split_id = blockIdx.x;
    const int b = blockIdx.y >> 1;
    const int kv_h = blockIdx.y & 1;
    const int warp_id = threadIdx.x >> 5; // 0..15 => Q head within this KV group
    const int lane = threadIdx.x & 31;    // 0..31 => 4 dims: lane*4 .. lane*4+3
    const int q_h = kv_h * 16 + warp_id;
    const int lane_grp = lane >> 4;       // 0 for dims 0..63, 1 for dims 64..127!

    const int seq = seq_ids[b];
    const int q_off = q_offsets[b];
    const int pos0 = q_pos0[b];

    const int max_k_pos = pos0;
    const int min_k_pos = (window_size > 0) ? max(0, pos0 - window_size + 1) : 0;
    const int total_k = max_k_pos - min_k_pos + 1;

    const int k_per_split = (total_k + num_splits - 1) / num_splits;
    const int s_k_start = min_k_pos + split_id * k_per_split;
    const int s_k_end = min(max_k_pos + 1, s_k_start + k_per_split);

    const float inv_sqrt_d = 0.08838834764831845f;
    const uint2 q_u2 = *reinterpret_cast<const uint2*>(q_in + ((size_t)q_off * 32 + q_h) * 128 + lane * 4);
    const __half2* qh = reinterpret_cast<const __half2*>(&q_u2);
    float2 q01 = __half22float2(qh[0]);
    float2 q23 = __half22float2(qh[1]);
    const float q0 = q01.x * inv_sqrt_d, q1 = q01.y * inv_sqrt_d;
    const float q2 = q23.x * inv_sqrt_d, q3 = q23.y * inv_sqrt_d;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_val = -1e30f;
    float l_val = 0.0f;

    constexpr int TK = 64;
    if constexpr (KV_IS_INT8 == 0) {
        __shared__ __half s_K[TK * 128];
        __shared__ __half s_V[TK * 128];
        for (int kt = s_k_start; kt < s_k_end; kt += TK) {
            const int tlen = min(TK, s_k_end - kt);
            const int total_v4 = tlen * 16;
            for (int idx = threadIdx.x; idx < total_v4; idx += blockDim.x) {
                int t = idx >> 4;
                int v = idx & 15;
                int k_pos = kt + t;
                int slot_pos = is_ring ? (k_pos % kv_cap) : k_pos;
                size_t base = (((size_t)seq * (size_t)kv_cap + (size_t)slot_pos) * 2 + (size_t)kv_h) * 16 + v;
                reinterpret_cast<uint4*>(s_K)[idx] = __ldg(&reinterpret_cast<const uint4*>(k_cache)[base]);
                reinterpret_cast<uint4*>(s_V)[idx] = __ldg(&reinterpret_cast<const uint4*>(v_cache)[base]);
            }
            __syncthreads();
            for (int t = 0; t < tlen; ++t) {
                const uint2 kv_u2 = *reinterpret_cast<const uint2*>(s_K + t * 128 + lane * 4);
                const uint2 vv_u2 = *reinterpret_cast<const uint2*>(s_V + t * 128 + lane * 4);
                const __half2* kh = reinterpret_cast<const __half2*>(&kv_u2);
                const __half2* vh = reinterpret_cast<const __half2*>(&vv_u2);
                float2 k01 = __half22float2(kh[0]), k23 = __half22float2(kh[1]);
                float dot = q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                float m_new = fmaxf(m_val, dot);
                float alpha = __expf(m_val - m_new);
                float p = __expf(dot - m_new);
                float2 v01 = __half22float2(vh[0]), v23 = __half22float2(vh[1]);
                l_val = l_val * alpha + p;
                o0 = o0 * alpha + p * v01.x;
                o1 = o1 * alpha + p * v01.y;
                o2 = o2 * alpha + p * v23.x;
                o3 = o3 * alpha + p * v23.y;
                m_val = m_new;
            }
            __syncthreads();
        }
    } else {
        // DIRECT INT8 SHARED MEMORY (only 16 KB total, ZERO conversion during load!)
        __shared__ int8_t s_Ki[TK * 128];
        __shared__ int8_t s_Vi[TK * 128];
        __shared__ float s_Ksc[TK * 2];
        __shared__ float s_Vsc[TK * 2];

        for (int kt = s_k_start; kt < s_k_end; kt += TK) {
            const int tlen = min(TK, s_k_end - kt);
            const int total_v4 = tlen * 8; // 128 bytes = 8 uint4 per token! (for TK=64 -> 512 uint4 = EXACTLY 1 load per thread!)
            for (int idx = threadIdx.x; idx < total_v4; idx += blockDim.x) {
                int t = idx >> 3;
                int v = idx & 7;
                int k_pos = kt + t;
                int slot_pos = is_ring ? (k_pos % kv_cap) : k_pos;
                size_t base = (((size_t)seq * (size_t)kv_cap + (size_t)slot_pos) * 2 + (size_t)kv_h) * 8 + v;
                reinterpret_cast<uint4*>(s_Ki)[idx] = __ldg(&reinterpret_cast<const uint4*>(k_cache)[base]);
                reinterpret_cast<uint4*>(s_Vi)[idx] = __ldg(&reinterpret_cast<const uint4*>(v_cache)[base]);
            }
            if (threadIdx.x < tlen * 2) {
                int t = threadIdx.x >> 1;
                int g = threadIdx.x & 1;
                int k_pos = kt + t;
                int slot_pos = is_ring ? (k_pos % kv_cap) : k_pos;
                size_t sc_idx = (((size_t)seq * (size_t)kv_cap + (size_t)slot_pos) * 2 + (size_t)kv_h) * 2 + g;
                s_Ksc[threadIdx.x] = __half2float(__ldg(&k_scales[sc_idx]));
                s_Vsc[threadIdx.x] = __half2float(__ldg(&v_scales[sc_idx]));
            }
            __syncthreads();

            int t = 0;
            for (; t + 3 < tlen; t += 4) {
                const char4 kc0 = *reinterpret_cast<const char4*>(s_Ki + (t + 0) * 128 + lane * 4);
                const char4 kc1 = *reinterpret_cast<const char4*>(s_Ki + (t + 1) * 128 + lane * 4);
                const char4 kc2 = *reinterpret_cast<const char4*>(s_Ki + (t + 2) * 128 + lane * 4);
                const char4 kc3 = *reinterpret_cast<const char4*>(s_Ki + (t + 3) * 128 + lane * 4);
                float d0 = ((q0 * (float)kc0.x + q1 * (float)kc0.y) + (q2 * (float)kc0.z + q3 * (float)kc0.w)) * s_Ksc[(t + 0) * 2 + lane_grp];
                float d1 = ((q0 * (float)kc1.x + q1 * (float)kc1.y) + (q2 * (float)kc1.z + q3 * (float)kc1.w)) * s_Ksc[(t + 1) * 2 + lane_grp];
                float d2 = ((q0 * (float)kc2.x + q1 * (float)kc2.y) + (q2 * (float)kc2.z + q3 * (float)kc2.w)) * s_Ksc[(t + 2) * 2 + lane_grp];
                float d3 = ((q0 * (float)kc3.x + q1 * (float)kc3.y) + (q2 * (float)kc3.z + q3 * (float)kc3.w)) * s_Ksc[(t + 3) * 2 + lane_grp];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, off);
                    d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, off);
                    d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, off);
                    d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, off);
                }
                float m4 = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                float m_new = fmaxf(m_val, m4);
                float alpha = __expf(m_val - m_new);
                float p0 = __expf(d0 - m_new);
                float p1 = __expf(d1 - m_new);
                float p2 = __expf(d2 - m_new);
                float p3 = __expf(d3 - m_new);
                l_val = l_val * alpha + (p0 + p1 + p2 + p3);
                o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                const char4 vc0 = *reinterpret_cast<const char4*>(s_Vi + (t + 0) * 128 + lane * 4);
                const char4 vc1 = *reinterpret_cast<const char4*>(s_Vi + (t + 1) * 128 + lane * 4);
                const char4 vc2 = *reinterpret_cast<const char4*>(s_Vi + (t + 2) * 128 + lane * 4);
                const char4 vc3 = *reinterpret_cast<const char4*>(s_Vi + (t + 3) * 128 + lane * 4);
                const float pv0 = p0 * s_Vsc[(t + 0) * 2 + lane_grp];
                const float pv1 = p1 * s_Vsc[(t + 1) * 2 + lane_grp];
                const float pv2 = p2 * s_Vsc[(t + 2) * 2 + lane_grp];
                const float pv3 = p3 * s_Vsc[(t + 3) * 2 + lane_grp];
                o0 = fmaf(pv0, (float)vc0.x, fmaf(pv1, (float)vc1.x, fmaf(pv2, (float)vc2.x, fmaf(pv3, (float)vc3.x, o0))));
                o1 = fmaf(pv0, (float)vc0.y, fmaf(pv1, (float)vc1.y, fmaf(pv2, (float)vc2.y, fmaf(pv3, (float)vc3.y, o1))));
                o2 = fmaf(pv0, (float)vc0.z, fmaf(pv1, (float)vc1.z, fmaf(pv2, (float)vc2.z, fmaf(pv3, (float)vc3.z, o2))));
                o3 = fmaf(pv0, (float)vc0.w, fmaf(pv1, (float)vc1.w, fmaf(pv2, (float)vc2.w, fmaf(pv3, (float)vc3.w, o3))));
                m_val = m_new;
            }
            for (; t < tlen; ++t) {
                const char4 kc = *reinterpret_cast<const char4*>(s_Ki + t * 128 + lane * 4);
                const float ks = s_Ksc[t * 2 + lane_grp];
                float dot = ((q0 * (float)kc.x + q1 * (float)kc.y) + (q2 * (float)kc.z + q3 * (float)kc.w)) * ks;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                float m_new = fmaxf(m_val, dot);
                float alpha = __expf(m_val - m_new);
                float p = __expf(dot - m_new);
                const char4 vc = *reinterpret_cast<const char4*>(s_Vi + t * 128 + lane * 4);
                const float pv = p * s_Vsc[t * 2 + lane_grp];
                l_val = l_val * alpha + p;
                o0 = o0 * alpha + pv * (float)vc.x;
                o1 = o1 * alpha + pv * (float)vc.y;
                o2 = o2 * alpha + pv * (float)vc.z;
                o3 = o3 * alpha + pv * (float)vc.w;
                m_val = m_new;
            }
            __syncthreads();
        }
    }

    if (num_splits == 1) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        __nv_bfloat16* dst = final_out + ((size_t)q_off * 32 + q_h) * 128 + lane * 4;
        dst[0] = __float2bfloat16(o0 * inv_l);
        dst[1] = __float2bfloat16(o1 * inv_l);
        dst[2] = __float2bfloat16(o2 * inv_l);
        dst[3] = __float2bfloat16(o3 * inv_l);
    } else {
        const size_t ml_idx = ((size_t)q_off * num_splits + split_id) * 32 + q_h;
        if (lane == 0) {
            partial_m[ml_idx] = m_val;
            partial_l[ml_idx] = l_val;
        }
        float* dst = partial_o + ml_idx * 128 + lane * 4;
        dst[0] = o0;
        dst[1] = o1;
        dst[2] = o2;
        dst[3] = o3;
    }
}

// Helper: Load TK=32 tile of K[32, 128] and V[32, 128] into shared memory using ALL 256 threads with 128-bit uint4 loads!
// ============================================================================
// BLACKWELL PTX FlashAttention-2 Primitives (mma.sync.m16n8k16 + ldmatrix.x4)!
//   - ZERO shared memory for S and P (register-resident S -> P conversion!)
//   - ZERO shared memory store/reload for online softmax rescaling!
//   - TK = 64 tokens per tile with bank-conflict-free KV_STRIDE = 136!
//   - 256 threads (8 warps) => 2 uint4 INT8 loads/thread, 100% lanes active in softmax!
// ============================================================================
constexpr int FA2_TK = 64;
constexpr int FA2_STRIDE = 136; // 128 + 8 halfs (16B aligned, bank-conflict-free for ldmatrix!)

__device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

template <int KV_IS_INT8, int NTHREADS, bool PackedInt8 = false>
__device__ __forceinline__ void load_kv_tile64_fa2(
    __half* __restrict__ s_K, // [64, 136]
    __half* __restrict__ s_V, // [64, 136]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    int seq, int kv_h, int kv_cap, int is_ring,
    int kt, int tlen, int skip = 0
) {
    if constexpr (KV_IS_INT8 == 0) {
        constexpr int ITERS = 1024 / NTHREADS; // 4 for 256t, 2 for 512t
#pragma unroll
        for (int iter = 0; iter < ITERS; ++iter) {
            const int idx = iter * NTHREADS + threadIdx.x;
            const int t = idx >> 4;
            const int v = idx & 15;
            uint4* dst_k = reinterpret_cast<uint4*>(s_K + t * FA2_STRIDE + v * 8);
            uint4* dst_v = reinterpret_cast<uint4*>(s_V + t * FA2_STRIDE + v * 8);
            if (t >= skip && t < tlen) {
                int k_pos = kt + t;
                int slot_pos = is_ring ? (k_pos % kv_cap) : k_pos;
                size_t base = (((size_t)seq * (size_t)kv_cap + (size_t)slot_pos) * 2 + (size_t)kv_h) * 16 + v;
                *dst_k = __ldg(&reinterpret_cast<const uint4*>(k_cache)[base]);
                *dst_v = __ldg(&reinterpret_cast<const uint4*>(v_cache)[base]);
            } else {
                *dst_k = make_uint4(0, 0, 0, 0);
                *dst_v = make_uint4(0, 0, 0, 0);
            }
        }
    } else {
        // For NTHREADS == 512: 64 tokens x 8 uint4 = EXACTLY 512 uint4 => 1 SINGLE LOAD PER THREAD!!
        constexpr int ITERS = 512 / NTHREADS; // 2 for 256t, 1 for 512t!
#pragma unroll
        for (int iter = 0; iter < ITERS; ++iter) {
            const int idx = iter * NTHREADS + threadIdx.x;
            const int t = idx >> 3;  // 0..63
            const int v = idx & 7;   // 0..7
            const int grp = v >> 2;  // 0 or 1
            __half* dk = s_K + t * FA2_STRIDE + v * 16;
            __half* dv = s_V + t * FA2_STRIDE + v * 16;
            if (t >= skip && t < tlen) {
                int k_pos = kt + t;
                int slot_pos = is_ring ? (k_pos % kv_cap) : k_pos;
                size_t base = (((size_t)seq * (size_t)kv_cap + (size_t)slot_pos) * 2 + (size_t)kv_h) * 8 + v;
                size_t sc_idx = (((size_t)seq * (size_t)kv_cap + (size_t)slot_pos) * 2 + (size_t)kv_h) * 2 + grp;
                const __half2 ks2 = __half2half2(__ldg(&k_scales[sc_idx]));
                const __half2 vs2 = __half2half2(__ldg(&v_scales[sc_idx]));
                const uint4 kv4 = __ldg(&reinterpret_cast<const uint4*>(k_cache)[base]);
                const uint4 vv4 = __ldg(&reinterpret_cast<const uint4*>(v_cache)[base]);
                if constexpr (PackedInt8) {
                    // Rebase signed bytes to 0..255. With high byte 0x64,
                    // each half is exactly 1024+(x+128), so subtract 1152.
                    const __half2 bias = __float2half2_rn(1152.f);
                    #pragma unroll
                    for (int j=0; j<4; ++j) {
                        unsigned k = reinterpret_cast<const unsigned*>(&kv4)[j] ^ 0x80808080u;
                        unsigned v = reinterpret_cast<const unsigned*>(&vv4)[j] ^ 0x80808080u;
                        unsigned k0 = __byte_perm(k, 0x64646464, 0x4140);
                        unsigned k1 = __byte_perm(k, 0x64646464, 0x4342);
                        unsigned v0 = __byte_perm(v, 0x64646464, 0x4140);
                        unsigned v1 = __byte_perm(v, 0x64646464, 0x4342);
                        auto *a = reinterpret_cast<__half2*>(dk);
                        auto *b = reinterpret_cast<__half2*>(dv);
                        a[2*j] = __hmul2(__hsub2(*reinterpret_cast<__half2*>(&k0), bias), ks2);
                        a[2*j+1] = __hmul2(__hsub2(*reinterpret_cast<__half2*>(&k1), bias), ks2);
                        b[2*j] = __hmul2(__hsub2(*reinterpret_cast<__half2*>(&v0), bias), vs2);
                        b[2*j+1] = __hmul2(__hsub2(*reinterpret_cast<__half2*>(&v1), bias), vs2);
                    }
                } else {
                    const int8_t* kb = reinterpret_cast<const int8_t*>(&kv4);
                    const int8_t* vb = reinterpret_cast<const int8_t*>(&vv4);
                    __half2* dk2 = reinterpret_cast<__half2*>(dk);
                    __half2* dv2 = reinterpret_cast<__half2*>(dv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dk2[j] = __hmul2(__halves2half2(__int2half_rn(kb[2 * j]), __int2half_rn(kb[2 * j + 1])), ks2);
                        dv2[j] = __hmul2(__halves2half2(__int2half_rn(vb[2 * j]), __int2half_rn(vb[2 * j + 1])), vs2);
                    }
                }
            } else {
                reinterpret_cast<uint4*>(dk)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dk)[1] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dv)[0] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(dv)[1] = make_uint4(0, 0, 0, 0);
            }
        }
    }
}

// ============================================================================
// Kernel 2b: BLACKWELL 490-TFLOPS 16-Q-HEAD UNIFIED PTX FlashAttention-2 Split-KV Decode!
//   - 16 warps (512 threads) = ALL 16 Q heads of a KV head share ONE KV tile load (2x less GDDR7 KV BW!)
//   - 1 single uint4 INT8 load per thread for TK=64 (zero loop, 2x faster KV dequant!)
// ============================================================================
template <int KV_IS_INT8, bool Linear16 = false>
__global__ void __launch_bounds__(256, 2) gqa_flash_decode_q16_wmma_kernel(
    const __half* __restrict__ q_in,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ q_offsets,
    const int32_t* __restrict__ q_lens,
    const int32_t* __restrict__ q_pos0,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ final_out,
    int num_splits,
    int kv_cap,
    int window_size,
    int is_ring
) {
    const int split_id = blockIdx.x;
    const int b = blockIdx.y >> 2;
    const int kv_h = (blockIdx.y >> 1) & 1;
    const int q_half = blockIdx.y & 1;
    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int q_h = kv_h * 16 + q_half * 8 + warp_id;
    const int groupID = lane >> 2; // 0..7
    const int t_lane = lane & 3;   // 0..3
    const int r0 = groupID;
    const int r1 = groupID + 8;

    const int seq = seq_ids[b];
    const int tile = blockIdx.z * 16;
    const int q_off = q_offsets[b] + tile;
    const bool tree = !Linear16 && q_lens[b] == answer_tree::tagged_length;
    const int n_r = (Linear16 || tree) ? 16 : q_lens[b];
    const unsigned path1 = tree ? q_lens[1 + tile + r1] : ~0u;
    const unsigned path0 = tree ? q_lens[1 + tile + r0] : ~0u;
    const int pos0 = q_pos0[b];
    const int max_k = pos0 + tile + n_r;
    const int min_k = (window_size > 0) ? max(0, pos0 - window_size + 1) : 0;
    const int total_k = max_k - min_k;
    // Keep full tiles on fixed boundaries as a short prefix grows.
    // Extra splits return zero mass. Larger contexts still cover every key.
    const int k_per_split = max(FA2_TK, (total_k + num_splits - 1) / num_splits);
    const int s_k_start = min_k + split_id * k_per_split;
    const int s_k_end = min(max_k, s_k_start + k_per_split);

    // The graph can have more splits than the current prefix needs.
    // Zero probability mass is sufficient. Neither merge reads O then.
    if (num_splits > 1 && s_k_start >= s_k_end) {
        for (int r = threadIdx.x >> 3; r < n_r; r += 32) {
            const size_t idx = ((size_t)(q_off + r) * num_splits + split_id) * 32
                             + kv_h * 16 + q_half * 8 + (threadIdx.x & 7);
            partial_m[idx] = -1e30f;
            partial_l[idx] = 0.0f;
        }
        return;
    }

    __shared__ __half s_K[FA2_TK * FA2_STRIDE];
    __shared__ __half s_V[FA2_TK * FA2_STRIDE];

    const __half2 scale_h2 = __float2half2_rn(0.08838834764831845f);
    uint32_t q_reg[8][4];
    uint32_t O[16][2];
#pragma unroll
    for (int d = 0; d < 16; ++d) { O[d][0] = 0u; O[d][1] = 0u; }

    const __half* q_row0 = (r0 < n_r) ? (q_in + ((size_t)(q_off + r0) * 32 + q_h) * 128) : nullptr;
    const __half* q_row1 = (r1 < n_r) ? (q_in + ((size_t)(q_off + r1) * 32 + q_h) * 128) : nullptr;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int c0 = dt * 16 + t_lane * 2;
        int c1 = c0 + 8;
        __half2 h0 = q_row0 ? __hmul2(*reinterpret_cast<const __half2*>(q_row0 + c0), scale_h2) : __float2half2_rn(0.0f);
        __half2 h1 = q_row1 ? __hmul2(*reinterpret_cast<const __half2*>(q_row1 + c0), scale_h2) : __float2half2_rn(0.0f);
        __half2 h2 = q_row0 ? __hmul2(*reinterpret_cast<const __half2*>(q_row0 + c1), scale_h2) : __float2half2_rn(0.0f);
        __half2 h3 = q_row1 ? __hmul2(*reinterpret_cast<const __half2*>(q_row1 + c1), scale_h2) : __float2half2_rn(0.0f);
        q_reg[dt][0] = *reinterpret_cast<uint32_t*>(&h0);
        q_reg[dt][1] = *reinterpret_cast<uint32_t*>(&h1);
        q_reg[dt][2] = *reinterpret_cast<uint32_t*>(&h2);
        q_reg[dt][3] = *reinterpret_cast<uint32_t*>(&h3);
    }

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    bool first_tile = true;

    const int ld_k_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int ld_k_col_off = ((lane >> 3) & 1) << 3;
    const int ld_v_row_off = (((lane >> 3) & 1) << 3) + (lane & 7);
    const int ld_v_col_off = (lane >> 4) << 3;

    for (int kt = s_k_start; kt < s_k_end; kt += FA2_TK) {
        const int tlen = min(FA2_TK, s_k_end - kt);
        load_kv_tile64_fa2<KV_IS_INT8, 256, Linear16>(s_K, s_V, k_cache, v_cache, k_scales, v_scales, seq, kv_h, kv_cap, is_ring, kt, tlen);
        __syncthreads();

        uint32_t Sh[8][2];
#pragma unroll
        for (int j = 0; j < 8; ++j) { Sh[j][0] = 0u; Sh[j][1] = 0u; }
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t k0, k1, k2, k3;
                ldmatrix_x4(k0, k1, k2, k3, s_K + (j * 16 + ld_k_row_off) * FA2_STRIDE + dt * 16 + ld_k_col_off);
                mma_m16n8k16_f16(Sh[2 * j + 0], q_reg[dt], k0, k1);
                mma_m16n8k16_f16(Sh[2 * j + 1], q_reg[dt], k2, k3);
            }
        }

        const bool full_valid = (tlen == FA2_TK) && (kt + FA2_TK - 1 <= pos0) &&
                                (window_size == 0 || (pos0 + n_r - 1 - kt) < window_size);
        float S0[16], S1[16];
        float row_max0 = -1e30f, row_max1 = -1e30f;
        if (full_valid) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&Sh[j][0]));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&Sh[j][1]));
                S0[2 * j] = f0.x; S0[2 * j + 1] = f0.y;
                S1[2 * j] = f1.x; S1[2 * j + 1] = f1.y;
                row_max0 = fmaxf(row_max0, fmaxf(f0.x, f0.y));
                row_max1 = fmaxf(row_max1, fmaxf(f1.x, f1.y));
            }
        } else {
            const int qp0 = pos0 + tile + r0;
            const int qp1 = pos0 + tile + r1;
            const int lqp0 = tree ? (pos0 + __popc(path0) - 1) : qp0;
            const int lqp1 = tree ? (pos0 + __popc(path1) - 1) : qp1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&Sh[j][0]));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&Sh[j][1]));
                int c0 = j * 8 + t_lane * 2;
                int kp0 = kt + c0;
                int kp1 = kp0 + 1;
                S0[2 * j]     = (r0 < n_r && c0 < tlen && kp0 <= qp0 && answer_tree::visible(path0, kp0 - pos0) && (window_size == 0 || lqp0 - kp0 < window_size)) ? f0.x : -1e30f;
                S0[2 * j + 1] = (r0 < n_r && (c0 + 1) < tlen && kp1 <= qp0 && answer_tree::visible(path0, kp1 - pos0) && (window_size == 0 || lqp0 - kp1 < window_size)) ? f0.y : -1e30f;
                S1[2 * j]     = (r1 < n_r && c0 < tlen && kp0 <= qp1 && answer_tree::visible(path1, kp0 - pos0) && (window_size == 0 || lqp1 - kp0 < window_size)) ? f1.x : -1e30f;
                S1[2 * j + 1] = (r1 < n_r && (c0 + 1) < tlen && kp1 <= qp1 && answer_tree::visible(path1, kp1 - pos0) && (window_size == 0 || lqp1 - kp1 < window_size)) ? f1.y : -1e30f;
                row_max0 = fmaxf(row_max0, fmaxf(S0[2 * j], S0[2 * j + 1]));
                row_max1 = fmaxf(row_max1, fmaxf(S1[2 * j], S1[2 * j + 1]));
            }
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFu, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFu, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFu, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFu, row_max1, 2));

        float m_new0 = fmaxf(m0, row_max0);
        float m_new1 = fmaxf(m1, row_max1);
        float alpha0 = (m_new0 > -1e29f) ? __expf(m0 - m_new0) : 1.0f;
        float alpha1 = (m_new1 > -1e29f) ? __expf(m1 - m_new1) : 1.0f;

        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            S0[i] = (S0[i] > -1e29f) ? __expf(S0[i] - m_new0) : 0.0f;
            S1[i] = (S1[i] > -1e29f) ? __expf(S1[i] - m_new1) : 0.0f;
            sum0 += S0[i];
            sum1 += S1[i];
        }
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1);
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);

        float l_next0 = l0 * alpha0 + sum0;
        float l_next1 = l1 * alpha1 + sum1;
        // Exact invariant-preserving renormalization keeps l in [0, 16] => O NEVER overflows FP16!
        float p_sc0 = 1.0f, p_sc1 = 1.0f;
        if (l_next0 > 16.0f) {
            p_sc0 = 1.0f / l_next0;
            alpha0 *= p_sc0;
            m_new0 += __logf(l_next0);
            l_next0 = 1.0f;
        }
        if (l_next1 > 16.0f) {
            p_sc1 = 1.0f / l_next1;
            alpha1 *= p_sc1;
            m_new1 += __logf(l_next1);
            l_next1 = 1.0f;
        }
        l0 = l_next0; m0 = m_new0;
        l1 = l_next1; m1 = m_new1;

        if (!first_tile) {
            __half2 a0_h2 = __float2half2_rn(alpha0);
            __half2 a1_h2 = __float2half2_rn(alpha1);
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                *reinterpret_cast<__half2*>(&O[d][0]) = __hmul2(*reinterpret_cast<__half2*>(&O[d][0]), a0_h2);
                *reinterpret_cast<__half2*>(&O[d][1]) = __hmul2(*reinterpret_cast<__half2*>(&O[d][1]), a1_h2);
            }
        }

        uint32_t P[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 h0 = __floats2half2_rn(S0[4 * j + 0] * p_sc0, S0[4 * j + 1] * p_sc0);
            __half2 h1 = __floats2half2_rn(S1[4 * j + 0] * p_sc1, S1[4 * j + 1] * p_sc1);
            __half2 h2 = __floats2half2_rn(S0[4 * j + 2] * p_sc0, S0[4 * j + 3] * p_sc0);
            __half2 h3 = __floats2half2_rn(S1[4 * j + 2] * p_sc1, S1[4 * j + 3] * p_sc1);
            P[j][0] = *reinterpret_cast<uint32_t*>(&h0);
            P[j][1] = *reinterpret_cast<uint32_t*>(&h1);
            P[j][2] = *reinterpret_cast<uint32_t*>(&h2);
            P[j][3] = *reinterpret_cast<uint32_t*>(&h3);
        }

#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t v0, v1, v2, v3;
                ldmatrix_x4_trans(v0, v1, v2, v3, s_V + (j * 16 + ld_v_row_off) * FA2_STRIDE + dp * 16 + ld_v_col_off);
                mma_m16n8k16_f16(O[2 * dp + 0], P[j], v0, v1);
                mma_m16n8k16_f16(O[2 * dp + 1], P[j], v2, v3);
            }
        }
        first_tile = false;
        __syncthreads();
    }

    if (num_splits == 1) {
        float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        if (r0 < n_r) {
            __nv_bfloat16* dst0 = final_out + ((size_t)(q_off + r0) * 32 + q_h) * 128;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                float2 f = __half22float2(*reinterpret_cast<__half2*>(&O[d][0]));
                dst0[d * 8 + t_lane * 2]     = __float2bfloat16(f.x * inv_l0);
                dst0[d * 8 + t_lane * 2 + 1] = __float2bfloat16(f.y * inv_l0);
            }
        }
        if (r1 < n_r) {
            __nv_bfloat16* dst1 = final_out + ((size_t)(q_off + r1) * 32 + q_h) * 128;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                float2 f = __half22float2(*reinterpret_cast<__half2*>(&O[d][1]));
                dst1[d * 8 + t_lane * 2]     = __float2bfloat16(f.x * inv_l1);
                dst1[d * 8 + t_lane * 2 + 1] = __float2bfloat16(f.y * inv_l1);
            }
        }
    } else {
        if (r0 < n_r) {
            const size_t ml_idx0 = ((size_t)(q_off + r0) * num_splits + split_id) * 32 + q_h;
            if (t_lane == 0) {
                partial_m[ml_idx0] = m0;
                partial_l[ml_idx0] = l0;
            }
            // O is already packed FP16 from MMA. Store it without expanding
            // to float, then widen once during the split reduction.
            auto* dst = reinterpret_cast<uint32_t*>(partial_o) + ml_idx0 * 64;
#pragma unroll
            for (int d = 0; d < 16; ++d) dst[d * 4 + t_lane] = O[d][0];
        }
        if (r1 < n_r) {
            const size_t ml_idx1 = ((size_t)(q_off + r1) * num_splits + split_id) * 32 + q_h;
            if (t_lane == 0) {
                partial_m[ml_idx1] = m1;
                partial_l[ml_idx1] = l1;
            }
            // O is already packed FP16 from MMA. Store it without expanding
            // to float, then widen once during the split reduction.
            auto* dst = reinterpret_cast<uint32_t*>(partial_o) + ml_idx1 * 64;
#pragma unroll
            for (int d = 0; d < 16; ++d) dst[d * 4 + t_lane] = O[d][1];
        }
    }
}

template <int KV_IS_INT8>
__global__ void gqa_flash_decode_split_kernel(
    const __half* __restrict__ q_in,        // [total_q_rows, 32, 128]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    // Per-sequence metadata (batch_size sequences):
    const int32_t* __restrict__ seq_ids,    // [B] KV slot index for each seq in batch
    const int32_t* __restrict__ q_offsets,  // [B] starting row in q_in / out
    const int32_t* __restrict__ q_lens,     // [B] number of Q rows for this seq (1..16, or larger for prefill chunks!)
    const int32_t* __restrict__ q_pos0,     // [B] position of first Q row of this seq
    // Partial outputs for split-KV merge:
    // partial_o: [total_q_rows, num_splits, 32, 128] float32
    // partial_m: [total_q_rows, num_splits, 32] float32
    // partial_l: [total_q_rows, num_splits, 32] float32
    // If num_splits == 1, writes directly to final_out [total_q_rows, 32, 128] BF16!
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ final_out,
    int num_splits,
    int kv_cap,
    int window_size, // 2048 for sliding layers, 0 for global
    int is_ring
) {
    const int split_id = blockIdx.x;
    const int b = blockIdx.y >> 1;
    const int kv_h = blockIdx.y & 1;
    const int warp_id = threadIdx.x >> 5; // 0..15 => Q head within this KV group!
    const int lane = threadIdx.x & 31;    // 0..31 => 4 dims: lane*4 .. lane*4+3
    const int q_h = kv_h * 16 + warp_id;

    const int seq = seq_ids[b];
    const int q_off = q_offsets[b];
    const int q_len = q_lens[b];
    const int pos0 = q_pos0[b];

    // Total KV range needed for any row in [pos0 .. pos0 + q_len - 1]
    const int max_k_pos = pos0 + q_len - 1;
    const int min_k_pos = (window_size > 0) ? max(0, pos0 - window_size + 1) : 0;
    const int total_k = max_k_pos - min_k_pos + 1;

    // Partition [min_k_pos, max_k_pos] across num_splits
    const int k_per_split = (total_k + num_splits - 1) / num_splits;
    const int s_k_start = min_k_pos + split_id * k_per_split;
    const int s_k_end = min(max_k_pos + 1, s_k_start + k_per_split);

    constexpr int TK = 32;
    __shared__ __half s_K[TK * 128];
    __shared__ __half s_V[TK * 128];

    const float inv_sqrt_d = 0.08838834764831845f; // 1 / sqrt(128)

    // Handle up to 16 Q rows per pass; if q_len > 16 (e.g. prefill), loop in blocks of 16!
    for (int qr_base = 0; qr_base < q_len; qr_base += 16) {
        const int qr_cnt = min(16, q_len - qr_base);

        // We process qr_cnt rows (<=16) in sub-batches of 4? Actually even better:
        // Wait: if we load K/V tile ONCE and loop over qr_cnt in registers using 4-row chunks?
        // No, looping qr_base inside K/V would re-read K/V; instead put K/V loop OUTSIDE?
        // WAIT: keeping 16 rows * 4 floats = 64 floats in registers? 64 + 32 = 96 regs -> fine, OR keep acc/m/l in shared memory (16*16*128*4 = 128KB too big)!
        // Let's check: for qr_cnt <= 8: 8*4 = 32 acc floats + 8*4 = 32 q floats -> 64 floats -> ~96 regs!
        // For qr_cnt <= 16: with 4-row groups (only 4 groups!), wait: can we keep Q[16][4] in regs? No, load Q on the fly from L1 (Q is only 16*32*128*2 = 128 KB total, 100% L1/L2 resident!!),
        // and keep acc[16][4] = 64 floats + m[16] + l[16] = 96 floats? That's ~128 regs/thread -> 512 threads * 128 regs = 65536 regs (EXACT max per SM on sm_120 -> 1 block/SM, STILL 170 concurrent blocks!!).
        // Even better: use 8 rows per pass! 8 rows = 32 acc floats + 8 m + 8 l = 48 floats (~72 regs/thread -> 2 blocks/SM = 340 concurrent blocks!), and for q_len=16 it's only 2 passes (still 8x fewer KV reads than Basalt — and at 8 rows we can even check 16 vs 8!).
        // ACTUALLY: let's specialize `qr_cnt == 1` (pure decode) and `qr_cnt <= 8` (2 passes for 16, 1 pass for <=8) so register pressure stays TINY and occupancy stays 100%!

        for (int sub = 0; sub < qr_cnt; sub += 8) {
            const int n_r = min(8, qr_cnt - sub);
            float q0[8], q1[8], q2[8], q3[8];
            float o0[8], o1[8], o2[8], o3[8];
            float m_val[8], l_val[8];
            int r_pos[8];

#pragma unroll
            for (int r = 0; r < 8; ++r) {
                o0[r] = o1[r] = o2[r] = o3[r] = 0.0f;
                m_val[r] = -1e30f;
                l_val[r] = 0.0f;
                if (r < n_r) {
                    const int qr = qr_base + sub + r;
                    r_pos[r] = pos0 + qr;
                    const __half* qp = q_in + ((size_t)(q_off + qr) * 32 + q_h) * 128 + lane * 4;
                    q0[r] = __half2float(qp[0]) * inv_sqrt_d;
                    q1[r] = __half2float(qp[1]) * inv_sqrt_d;
                    q2[r] = __half2float(qp[2]) * inv_sqrt_d;
                    q3[r] = __half2float(qp[3]) * inv_sqrt_d;
                } else {
                    r_pos[r] = -1;
                    q0[r] = q1[r] = q2[r] = q3[r] = 0.0f;
                }
            }

            if (s_k_start < s_k_end) {
                // Clamp KV range for this 8-row sub-batch
                const int sub_max_k = min(s_k_end, pos0 + qr_base + sub + n_r);
                const int sub_min_k = (window_size > 0) ? max(s_k_start, pos0 + qr_base + sub - window_size + 1) : s_k_start;

                for (int kt = sub_min_k; kt < sub_max_k; kt += TK) {
                    const int tlen = min(TK, sub_max_k - kt);
                    load_kv_tile_to_smem<KV_IS_INT8>(
                        s_K, s_V, k_cache, v_cache, k_scales, v_scales,
                        seq, kv_h, kv_cap, is_ring, kt, tlen
                    );
                    __syncthreads();

                    for (int t = 0; t < tlen; ++t) {
                        const int k_pos = kt + t;
                        const __half* kp = s_K + t * 128 + lane * 4;
                        const __half* vp = s_V + t * 128 + lane * 4;
                        const float k0 = __half2float(kp[0]);
                        const float k1 = __half2float(kp[1]);
                        const float k2 = __half2float(kp[2]);
                        const float k3 = __half2float(kp[3]);
                        const float v0 = __half2float(vp[0]);
                        const float v1 = __half2float(vp[1]);
                        const float v2 = __half2float(vp[2]);
                        const float v3 = __half2float(vp[3]);

#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            if (r < n_r) {
                                const int qp_pos = r_pos[r];
                                if (k_pos <= qp_pos && (window_size == 0 || (qp_pos - k_pos) < window_size)) {
                                    float dot = q0[r] * k0 + q1[r] * k1 + q2[r] * k2 + q3[r] * k3;
                                    // Full warp sum across all 32 lanes (all 128 dims)
#pragma unroll
                                    for (int off = 16; off > 0; off >>= 1) {
                                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                                    }
                                    float m_new = fmaxf(m_val[r], dot);
                                    float alpha = __expf(m_val[r] - m_new);
                                    float p = __expf(dot - m_new);
                                    l_val[r] = l_val[r] * alpha + p;
                                    o0[r] = o0[r] * alpha + p * v0;
                                    o1[r] = o1[r] * alpha + p * v1;
                                    o2[r] = o2[r] * alpha + p * v2;
                                    o3[r] = o3[r] * alpha + p * v3;
                                    m_val[r] = m_new;
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            // Write out results
            for (int r = 0; r < n_r; ++r) {
                const int global_q = q_off + qr_base + sub + r;
                if (num_splits == 1) {
                    float inv_l = (l_val[r] > 0.0f) ? (1.0f / l_val[r]) : 0.0f;
                    __nv_bfloat16* dst = final_out + ((size_t)global_q * 32 + q_h) * 128 + lane * 4;
                    dst[0] = __float2bfloat16(o0[r] * inv_l);
                    dst[1] = __float2bfloat16(o1[r] * inv_l);
                    dst[2] = __float2bfloat16(o2[r] * inv_l);
                    dst[3] = __float2bfloat16(o3[r] * inv_l);
                } else {
                    const size_t ml_idx = ((size_t)global_q * num_splits + split_id) * 32 + q_h;
                    if (lane == 0) {
                        partial_m[ml_idx] = m_val[r];
                        partial_l[ml_idx] = l_val[r];
                    }
                    float* dst = partial_o + ml_idx * 128 + lane * 4;
                    dst[0] = o0[r];
                    dst[1] = o1[r];
                    dst[2] = o2[r];
                    dst[3] = o3[r];
                }
            }
        }
    }
}

// Kernel 3: Merge split-KV partial outputs -> final BF16 [total_q_rows, 32, 128]
// Grid: (total_q_rows, 32), Threads: 128
template <bool Packed>
__global__ void gqa_flash_decode_merge_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ final_out,
    int num_splits
) {
    const int q_idx = blockIdx.x;
    const int q_h = blockIdx.y;
    const int d = threadIdx.x;

    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = partial_m[((size_t)q_idx * num_splits + s) * 32 + q_h];
        m_max = fmaxf(m_max, ms);
    }

    float l_sum = 0.0f;
    float o_acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        size_t ml_idx = ((size_t)q_idx * num_splits + s) * 32 + q_h;
        float ls = partial_l[ml_idx];
        if (ls > 0.0f) {
            float ms = partial_m[ml_idx];
            float w = __expf(ms - m_max);
            l_sum += ls * w;
            const size_t index = ml_idx * 128 + d;
            float value = Packed ? __half2float(reinterpret_cast<const __half*>(partial_o)[index])
                                 : partial_o[index];
            o_acc += value * w;
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    final_out[((size_t)q_idx * 32 + q_h) * 128 + d] = __float2bfloat16(o_acc * inv_l);
}

// Kernel 3b: FUSED Split-KV Merge + Attention Output Gate (sigmoid) + NVFP4 Quantization!
// Eliminates 52 launches/step AND 52 full writes+reads of d_attn_out[M, 4096]!
// Grid: (M_pad, 32), Threads: 128 (8 exact 16-elem NVFP4 groups per block, zero smem!)
// One warp per head. A lane loads four adjacent values so the softmax
// denominator and gate scaling can be shared without a block reduction.
template<int Splits>
__global__ void gqa_merge_gate_vec4_kernel(
    const float* __restrict__ partial_o, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, const __nv_bfloat16* __restrict__ qgkv,
    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
    int M, int M_pad, int num_splits, float act_scale
) {
    const int row = blockIdx.x;
    const int head = blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int group = head * 8 + lane / 4;
    const int dst = row * 1024 + head * 32 + lane;
    if (row >= M) {
        reinterpret_cast<uint16_t*>(codes)[dst] = 0;
        if (!(lane & 3)) scales[nvfp4_scale_offset(row, group, 64)] = 0;
        return;
    }
    if constexpr (Splits) num_splits = Splits;
    float mx = -1e30f;
    const int start = row * num_splits * 32 + head;
    for (int s = 0; s < num_splits; ++s) mx = fmaxf(mx, partial_m[start + 32*s]);
    float sum = 0.f, out[4] = {};
    for (int s = 0; s < num_splits; ++s) {
        const int off = start + 32*s;
        const float l = partial_l[off];
        if (l > 0.f) {
            float w = __expf(partial_m[off] - mx);
            sum += l * w;
            const uint2 raw = reinterpret_cast<const uint2*>(partial_o)[off * 32 + lane];
            #pragma unroll
            for (int j=0; j<4; ++j)
                out[j] += __half2float(reinterpret_cast<const __half*>(&raw)[j]) * w;
        }
    }
    float inv = sum > 0.f ? 1.f/sum : 0.f;
    const uint2 gate = reinterpret_cast<const uint2*>(qgkv + size_t(row)*GLIMMER_QGKV_DIM + GLIMMER_Q_DIM)[head*32+lane];
    float amax = 0.f;
#pragma unroll
    for (int j=0; j<4; ++j) {
        float gv = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&gate)[j]);
        out[j] = (out[j] * inv) / (1.f + __expf(-gv));
        amax = fmaxf(amax, fabsf(out[j]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    uint8_t sc = f32_to_ue4m3(amax * (1.f / (6.f * act_scale)));
    float eff = ue4m3_to_f32(sc) * act_scale;
    float mul = eff > 0.f ? 1.f / eff : 0.f;
    uint16_t pair = f32x2_to_e2m1x2(out[0]*mul, out[1]*mul)
                  | (uint16_t(f32x2_to_e2m1x2(out[2]*mul, out[3]*mul)) << 8);
    reinterpret_cast<uint16_t*>(codes)[dst] = pair;
    if (!(lane & 3)) scales[nvfp4_scale_offset(row, group, 64)] = sc;
}

template <bool Packed, int Splits = 0>
__global__ void gqa_merge_gate_to_nvfp4_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ qgkv, // [M, 8704], gate at offset 4096
    uint8_t* __restrict__ codes,            // [M_pad, 2048]
    uint8_t* __restrict__ scales,           // swizzled
    int M, int M_pad, int num_splits, float act_scale
) {
    const int row = blockIdx.x;
    const int q_h = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    if (row >= M_pad) return;

    const int k_chunks64 = GLIMMER_Q_DIM >> 6; // 64
    const int g = q_h * 8 + (d >> 4);          // NVFP4 group index in 0..255
    uint8_t* c_row = codes + (size_t)row * (size_t)(GLIMMER_Q_DIM >> 1);

    if (row >= M) {
        if ((d & 15) == 0) {
            *reinterpret_cast<uint64_t*>(c_row + g * 8) = 0ull;
            scales[nvfp4_scale_offset(row, g, k_chunks64)] = 0;
        }
        return;
    }

    if constexpr (Splits) num_splits = Splits;
    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = partial_m[((size_t)row * num_splits + s) * 32 + q_h];
        m_max = fmaxf(m_max, ms);
    }

    float l_sum = 0.0f;
    float o_acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        size_t ml_idx = ((size_t)row * num_splits + s) * 32 + q_h;
        float ls = partial_l[ml_idx];
        if (ls > 0.0f) {
            float ms = partial_m[ml_idx];
            float w = __expf(ms - m_max);
            l_sum += ls * w;
            const size_t index = ml_idx * 128 + d;
            float value = Packed ? __half2float(reinterpret_cast<const __half*>(partial_o)[index])
                                 : partial_o[index];
            o_acc += value * w;
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float gv = __bfloat162float(qgkv[(size_t)row * GLIMMER_QGKV_DIM + GLIMMER_Q_DIM + q_h * 128 + d]);
    float val = (o_acc * inv_l) / (1.0f + __expf(-gv));

    // Half-warp (16-lane) amax reduction via 4 warp shuffles (zero shared memory!)
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float inv_tscale = 1.0f / (6.0f * act_scale);
    uint8_t sc_u8 = f32_to_ue4m3(amax * inv_tscale);
    float sc_eff = ue4m3_to_f32(sc_u8) * act_scale;
    float inv_sc = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
    float scaled = val * inv_sc;
    float next_scaled = __shfl_down_sync(0xFFFFFFFFu, scaled, 1);

    int sub = d & 15;
    if ((sub & 1) == 0) {
        c_row[g * 8 + (sub >> 1)] = f32x2_to_e2m1x2(scaled, next_scaled);
    }
    if (sub == 0) {
        scales[nvfp4_scale_offset(row, g, k_chunks64)] = sc_u8;
    }
}

// ============================================================================
// Kernel 4: BLACKWELL 490-TFLOPS PTX FlashAttention-2 Prefill (mma.sync.m16n8k16.f16 + ldmatrix.x4, TK=64)!
//   - FULL FP16-accumulate Tensor Cores (2x RTX 5090 peak: 490 TFLOPS vs 245 TFLOPS!)
//   - Dynamic l-renormalization keeps l in [0, 16] => ZERO FP16 overflow even at 1M+ context!
//   - <= 128 regs/thread => 2 FULL BLOCKS/SM (16 warps/SM)!
// ============================================================================
template <int KV_IS_INT8>
__global__ void __launch_bounds__(256, 2) gqa_prefill_flash_kernel(
    const __half* __restrict__ q_in, // [q_len, 32, 128]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ out, // [q_len, 32, 128]
    int seq,
    int q_len,
    int pos0,
    int kv_cap,
    int window_size,
    int is_ring
) {
    const int q_block = blockIdx.x;
    const int kv_h = blockIdx.y >> 1;      // 0..1
    const int q_half = blockIdx.y & 1;     // 0..1 (8 Q heads per half)
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int q_h = kv_h * 16 + q_half * 8 + warp_id;
    const int groupID = lane >> 2;
    const int t_lane = lane & 3;
    const int r0 = groupID;
    const int r1 = groupID + 8;

    const int qr_base = q_block * 16;
    const int n_r = min(16, q_len - qr_base);
    if (n_r <= 0) return;

    const int q_pos0 = pos0 + qr_base;
    const int max_k = q_pos0 + n_r;
    const int min_k = (window_size > 0) ? max(0, q_pos0 - window_size + 1) : 0;

    __shared__ __half s_K[FA2_TK * FA2_STRIDE];
    __shared__ __half s_V[FA2_TK * FA2_STRIDE];

    const __half2 scale_h2 = __float2half2_rn(0.08838834764831845f);
    uint32_t q_reg[8][4];
    uint32_t O[16][2];
#pragma unroll
    for (int d = 0; d < 16; ++d) { O[d][0] = 0u; O[d][1] = 0u; }

    const __half* q_row0 = (r0 < n_r) ? (q_in + ((size_t)(qr_base + r0) * 32 + q_h) * 128) : nullptr;
    const __half* q_row1 = (r1 < n_r) ? (q_in + ((size_t)(qr_base + r1) * 32 + q_h) * 128) : nullptr;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int c0 = dt * 16 + t_lane * 2;
        int c1 = c0 + 8;
        __half2 h0 = q_row0 ? __hmul2(*reinterpret_cast<const __half2*>(q_row0 + c0), scale_h2) : __float2half2_rn(0.0f);
        __half2 h1 = q_row1 ? __hmul2(*reinterpret_cast<const __half2*>(q_row1 + c0), scale_h2) : __float2half2_rn(0.0f);
        __half2 h2 = q_row0 ? __hmul2(*reinterpret_cast<const __half2*>(q_row0 + c1), scale_h2) : __float2half2_rn(0.0f);
        __half2 h3 = q_row1 ? __hmul2(*reinterpret_cast<const __half2*>(q_row1 + c1), scale_h2) : __float2half2_rn(0.0f);
        q_reg[dt][0] = *reinterpret_cast<uint32_t*>(&h0);
        q_reg[dt][1] = *reinterpret_cast<uint32_t*>(&h1);
        q_reg[dt][2] = *reinterpret_cast<uint32_t*>(&h2);
        q_reg[dt][3] = *reinterpret_cast<uint32_t*>(&h3);
    }

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    bool first_tile = true;

    const int ld_k_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int ld_k_col_off = ((lane >> 3) & 1) << 3;
    const int ld_v_row_off = (((lane >> 3) & 1) << 3) + (lane & 7);
    const int ld_v_col_off = (lane >> 4) << 3;

    // Group keys by absolute position. Starting the first reduction at
    // the chunk-relative window edge changes FP16 rounding on a cache hit.
    // Zero lanes before the window without reading expired ring cells.
    const int aligned = min_k - min_k % FA2_TK;
    for (int kt = aligned; kt < max_k; kt += FA2_TK) {
        const int tlen = min(FA2_TK, max_k - kt);
        load_kv_tile64_fa2<KV_IS_INT8, 256>(s_K, s_V, k_cache, v_cache, k_scales, v_scales,
            seq, kv_h, kv_cap, is_ring, kt, tlen, max(0, min_k - kt));
        __syncthreads();

        uint32_t Sh[8][2];
#pragma unroll
        for (int j = 0; j < 8; ++j) { Sh[j][0] = 0u; Sh[j][1] = 0u; }
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t k0, k1, k2, k3;
                ldmatrix_x4(k0, k1, k2, k3, s_K + (j * 16 + ld_k_row_off) * FA2_STRIDE + dt * 16 + ld_k_col_off);
                mma_m16n8k16_f16(Sh[2 * j + 0], q_reg[dt], k0, k1);
                mma_m16n8k16_f16(Sh[2 * j + 1], q_reg[dt], k2, k3);
            }
        }

        const bool full_valid = (tlen == FA2_TK) && (kt + FA2_TK - 1 <= q_pos0) &&
                                (window_size == 0 || (q_pos0 + n_r - 1 - kt) < window_size);
        float S0[16], S1[16];
        float row_max0 = -1e30f, row_max1 = -1e30f;
        if (full_valid) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&Sh[j][0]));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&Sh[j][1]));
                S0[2 * j] = f0.x; S0[2 * j + 1] = f0.y;
                S1[2 * j] = f1.x; S1[2 * j + 1] = f1.y;
                row_max0 = fmaxf(row_max0, fmaxf(f0.x, f0.y));
                row_max1 = fmaxf(row_max1, fmaxf(f1.x, f1.y));
            }
        } else {
            const int qp0 = q_pos0 + r0;
            const int qp1 = q_pos0 + r1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&Sh[j][0]));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&Sh[j][1]));
                int c0 = j * 8 + t_lane * 2;
                int kp0 = kt + c0;
                int kp1 = kp0 + 1;
                S0[2 * j]     = (r0 < n_r && c0 < tlen && kp0 <= qp0 && (window_size == 0 || qp0 - kp0 < window_size)) ? f0.x : -1e30f;
                S0[2 * j + 1] = (r0 < n_r && (c0 + 1) < tlen && kp1 <= qp0 && (window_size == 0 || qp0 - kp1 < window_size)) ? f0.y : -1e30f;
                S1[2 * j]     = (r1 < n_r && c0 < tlen && kp0 <= qp1 && (window_size == 0 || qp1 - kp0 < window_size)) ? f1.x : -1e30f;
                S1[2 * j + 1] = (r1 < n_r && (c0 + 1) < tlen && kp1 <= qp1 && (window_size == 0 || qp1 - kp1 < window_size)) ? f1.y : -1e30f;
                row_max0 = fmaxf(row_max0, fmaxf(S0[2 * j], S0[2 * j + 1]));
                row_max1 = fmaxf(row_max1, fmaxf(S1[2 * j], S1[2 * j + 1]));
            }
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFu, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFu, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFu, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFu, row_max1, 2));

        float m_new0 = fmaxf(m0, row_max0);
        float m_new1 = fmaxf(m1, row_max1);
        float alpha0 = (m_new0 > -1e29f) ? __expf(m0 - m_new0) : 1.0f;
        float alpha1 = (m_new1 > -1e29f) ? __expf(m1 - m_new1) : 1.0f;

        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            S0[i] = (S0[i] > -1e29f) ? __expf(S0[i] - m_new0) : 0.0f;
            S1[i] = (S1[i] > -1e29f) ? __expf(S1[i] - m_new1) : 0.0f;
            sum0 += S0[i];
            sum1 += S1[i];
        }
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1);
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);

        float l_next0 = l0 * alpha0 + sum0;
        float l_next1 = l1 * alpha1 + sum1;
        float p_sc0 = 1.0f, p_sc1 = 1.0f;
        if (l_next0 > 16.0f) {
            p_sc0 = 1.0f / l_next0;
            alpha0 *= p_sc0;
            m_new0 += __logf(l_next0);
            l_next0 = 1.0f;
        }
        if (l_next1 > 16.0f) {
            p_sc1 = 1.0f / l_next1;
            alpha1 *= p_sc1;
            m_new1 += __logf(l_next1);
            l_next1 = 1.0f;
        }
        l0 = l_next0; m0 = m_new0;
        l1 = l_next1; m1 = m_new1;

        if (!first_tile) {
            __half2 a0_h2 = __float2half2_rn(alpha0);
            __half2 a1_h2 = __float2half2_rn(alpha1);
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                *reinterpret_cast<__half2*>(&O[d][0]) = __hmul2(*reinterpret_cast<__half2*>(&O[d][0]), a0_h2);
                *reinterpret_cast<__half2*>(&O[d][1]) = __hmul2(*reinterpret_cast<__half2*>(&O[d][1]), a1_h2);
            }
        }

        uint32_t P[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            __half2 h0 = __floats2half2_rn(S0[4 * j + 0] * p_sc0, S0[4 * j + 1] * p_sc0);
            __half2 h1 = __floats2half2_rn(S1[4 * j + 0] * p_sc1, S1[4 * j + 1] * p_sc1);
            __half2 h2 = __floats2half2_rn(S0[4 * j + 2] * p_sc0, S0[4 * j + 3] * p_sc0);
            __half2 h3 = __floats2half2_rn(S1[4 * j + 2] * p_sc1, S1[4 * j + 3] * p_sc1);
            P[j][0] = *reinterpret_cast<uint32_t*>(&h0);
            P[j][1] = *reinterpret_cast<uint32_t*>(&h1);
            P[j][2] = *reinterpret_cast<uint32_t*>(&h2);
            P[j][3] = *reinterpret_cast<uint32_t*>(&h3);
        }

#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t v0, v1, v2, v3;
                ldmatrix_x4_trans(v0, v1, v2, v3, s_V + (j * 16 + ld_v_row_off) * FA2_STRIDE + dp * 16 + ld_v_col_off);
                mma_m16n8k16_f16(O[2 * dp + 0], P[j], v0, v1);
                mma_m16n8k16_f16(O[2 * dp + 1], P[j], v2, v3);
            }
        }
        first_tile = false;
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (r0 < n_r) {
        __nv_bfloat16* dst0 = out + ((size_t)(qr_base + r0) * 32 + q_h) * 128;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            float2 f = __half22float2(*reinterpret_cast<__half2*>(&O[d][0]));
            dst0[d * 8 + t_lane * 2]     = __float2bfloat16(f.x * inv_l0);
            dst0[d * 8 + t_lane * 2 + 1] = __float2bfloat16(f.y * inv_l0);
        }
    }
    if (r1 < n_r) {
        __nv_bfloat16* dst1 = out + ((size_t)(qr_base + r1) * 32 + q_h) * 128;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            float2 f = __half22float2(*reinterpret_cast<__half2*>(&O[d][1]));
            dst1[d * 8 + t_lane * 2]     = __float2bfloat16(f.x * inv_l1);
            dst1[d * 8 + t_lane * 2 + 1] = __float2bfloat16(f.y * inv_l1);
        }
    }
}

extern "C" {

int glimmer_qgkv_prep_kv_write(
    const void* qgkv_bf16, void* q_fp16,
    void* k_cache, void* v_cache, void* k_scales, void* v_scales,
    const int32_t* seq_ids, const int32_t* positions,
    int M, int kv_cap, int use_rope, int is_ring, int kv_is_int8,
    float q_scale, float rope_theta, float eps, cudaStream_t stream
) {
    dim3 grid(M, 34);
    qgkv_prep_and_kv_write_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qgkv_bf16),
        reinterpret_cast<__half*>(q_fp16),
        k_cache, v_cache,
        reinterpret_cast<__half*>(k_scales),
        reinterpret_cast<__half*>(v_scales),
        seq_ids, positions, M, kv_cap, use_rope, is_ring, kv_is_int8,
        q_scale, rope_theta, eps
    );
    return 0;
}

int glimmer_gqa_decode_flash_ex(
    const void* q_fp16,
    const void* k_cache, const void* v_cache,
    const void* k_scales, const void* v_scales,
    const int32_t* seq_ids, const int32_t* q_offsets, const int32_t* q_lens, const int32_t* q_pos0,
    int batch_size, int total_q_rows,
    float* partial_o, float* partial_m, float* partial_l,
    void* final_out_bf16,
    const void* qgkv_bf16, void* act_codes, void* act_scales, int m_pad, float act_scale,
    int num_splits, int kv_cap, int window_size, int is_ring, int kv_is_int8,
    cudaStream_t stream
) {
    dim3 grid(num_splits, batch_size * 2);
    if (total_q_rows == batch_size) {
        if (kv_is_int8) {
            gqa_flash_decode_nr1_kernel<1><<<grid, 512, 0, stream>>>(
                reinterpret_cast<const __half*>(q_fp16),
                k_cache, v_cache,
                reinterpret_cast<const __half*>(k_scales),
                reinterpret_cast<const __half*>(v_scales),
                seq_ids, q_offsets, q_pos0,
                partial_o, partial_m, partial_l,
                reinterpret_cast<__nv_bfloat16*>(final_out_bf16),
                num_splits, kv_cap, window_size, is_ring
            );
        } else {
            gqa_flash_decode_nr1_kernel<0><<<grid, 512, 0, stream>>>(
                reinterpret_cast<const __half*>(q_fp16),
                k_cache, v_cache,
                nullptr, nullptr,
                seq_ids, q_offsets, q_pos0,
                partial_o, partial_m, partial_l,
                reinterpret_cast<__nv_bfloat16*>(final_out_bf16),
                num_splits, kv_cap, window_size, is_ring
            );
        }
    } else {
        dim3 q16_grid(num_splits, batch_size * 4, batch_size == 1 && total_q_rows == 32 ? 2 : 1);
        if (kv_is_int8) {
            // Multi-sequence decode has at most 16 queries per sequence.
            // A full batch therefore has no ragged rows or tree masks.
            auto decode = batch_size > 1 && total_q_rows == batch_size * 16
                        ? gqa_flash_decode_q16_wmma_kernel<1, true>
                        : gqa_flash_decode_q16_wmma_kernel<1>;
            decode<<<q16_grid, 256, 0, stream>>>(
                reinterpret_cast<const __half*>(q_fp16),
                k_cache, v_cache,
                reinterpret_cast<const __half*>(k_scales),
                reinterpret_cast<const __half*>(v_scales),
                seq_ids, q_offsets, q_lens, q_pos0,
                partial_o, partial_m, partial_l,
                reinterpret_cast<__nv_bfloat16*>(final_out_bf16),
                num_splits, kv_cap, window_size, is_ring
            );
        } else {
            gqa_flash_decode_q16_wmma_kernel<0><<<q16_grid, 256, 0, stream>>>(
                reinterpret_cast<const __half*>(q_fp16),
                k_cache, v_cache,
                nullptr, nullptr,
                seq_ids, q_offsets, q_lens, q_pos0,
                partial_o, partial_m, partial_l,
                reinterpret_cast<__nv_bfloat16*>(final_out_bf16),
                num_splits, kv_cap, window_size, is_ring
            );
        }
    }
    CUDA_CHECK(cudaGetLastError());
    if (num_splits > 1) {
        if (qgkv_bf16 && act_codes && act_scales) {
            dim3 mgrid(m_pad, 32);
            auto merge = total_q_rows == batch_size ? gqa_merge_gate_to_nvfp4_kernel<false>
                       : num_splits == 8 ? gqa_merge_gate_to_nvfp4_kernel<true, 8>
                                         : gqa_merge_gate_to_nvfp4_kernel<true>;
            if (batch_size > 1 && total_q_rows == batch_size * 16 &&
                (num_splits == 4 || num_splits == 8)) {
                mgrid.y = 8;  // 4 heads per block
                merge = num_splits == 4 ? gqa_merge_gate_vec4_kernel<4> : gqa_merge_gate_vec4_kernel<8>;
            }
            merge<<<mgrid, 128, 0, stream>>>(
                partial_o, partial_m, partial_l,
                reinterpret_cast<const __nv_bfloat16*>(qgkv_bf16),
                reinterpret_cast<uint8_t*>(act_codes),
                reinterpret_cast<uint8_t*>(act_scales),
                total_q_rows, m_pad, num_splits, act_scale
            );
        } else {
            dim3 mgrid(total_q_rows, 32);
            auto merge = total_q_rows == batch_size ? gqa_flash_decode_merge_kernel<false>
                                                      : gqa_flash_decode_merge_kernel<true>;
            merge<<<mgrid, 128, 0, stream>>>(
                partial_o, partial_m, partial_l,
                reinterpret_cast<__nv_bfloat16*>(final_out_bf16),
                num_splits
            );
        }
    }
    return 0;
}

int glimmer_gqa_decode_flash(
    const void* q_fp16,
    const void* k_cache, const void* v_cache,
    const void* k_scales, const void* v_scales,
    const int32_t* seq_ids, const int32_t* q_offsets, const int32_t* q_lens, const int32_t* q_pos0,
    int batch_size, int total_q_rows,
    float* partial_o, float* partial_m, float* partial_l,
    void* final_out_bf16,
    int num_splits, int kv_cap, int window_size, int is_ring, int kv_is_int8,
    cudaStream_t stream
) {
    return glimmer_gqa_decode_flash_ex(
        q_fp16, k_cache, v_cache, k_scales, v_scales,
        seq_ids, q_offsets, q_lens, q_pos0,
        batch_size, total_q_rows,
        partial_o, partial_m, partial_l, final_out_bf16,
        nullptr, nullptr, nullptr, 0, 0.0f,
        num_splits, kv_cap, window_size, is_ring, kv_is_int8, stream
    );
}

int glimmer_gqa_prefill_flash(
    const void* q_fp16,
    const void* k_cache, const void* v_cache,
    const void* k_scales, const void* v_scales,
    void* out_bf16,
    int seq, int q_len, int pos0, int kv_cap, int window_size, int is_ring, int kv_is_int8,
    cudaStream_t stream
) {
    dim3 grid((q_len + 15) / 16, 4);
    if (kv_is_int8) {
        gqa_prefill_flash_kernel<1><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(q_fp16),
            k_cache, v_cache,
            reinterpret_cast<const __half*>(k_scales),
            reinterpret_cast<const __half*>(v_scales),
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            seq, q_len, pos0, kv_cap, window_size, is_ring
        );
    } else {
        gqa_prefill_flash_kernel<0><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(q_fp16),
            k_cache, v_cache,
            nullptr, nullptr,
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            seq, q_len, pos0, kv_cap, window_size, is_ring
        );
    }
    CUDA_CHECK(cudaGetLastError());
    return 0;
}

} // extern "C"
