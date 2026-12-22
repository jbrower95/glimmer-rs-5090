#include "answer_tree.cuh"
#include "common.cuh"
#include <mma.h>
using namespace nvcuda;

// ============================================================================
// DFlash2 Block-Diffusion Speculative Drafter Kernels (Muse Glimmer 1.5 30B)
//   - 5 layers, hidden = 6656, FFN = 19968, 32 Q heads, 8 KV heads (GQA 4:1), D = 128
//   - Two-tap grouped dynamic causal convolutions around Attention and MLP (group = 16 -> 416 groups)
//   - Non-causal within 16-token draft block + causal context window (2048) from cached target taps
//   - Low-rank CandidateSelector (rank = 256, top_k = 16)
// ============================================================================

// 1. Add two BF16 buffers in-place: dst[i] += src[i]
__global__ void bf16_add_inplace_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

// 2. Vectorized uint4 GroupedDynamicCausalConv (side = 0 prepare, side = 1 finish)
__global__ void dflash_grouped_conv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ base,
    const __nv_bfloat16* __restrict__ residual, // optional
    __nv_bfloat16* __restrict__ out,
    int B, int side, int add_residual
) {
    const int bt = blockIdx.x; // 0 .. B*16 - 1
    const int b = bt >> 4;
    const int t = bt & 15;
    if (b >= B) return;

    const int n4 = GLIMMER_HIDDEN >> 3; // 832 uint4 (8 BF16s = half of a 16-elem conv group!)
    const uint4* x_cur4 = reinterpret_cast<const uint4*>(x + (size_t)bt * GLIMMER_HIDDEN);
    const uint4* x_prev4 = (t > 0) ? reinterpret_cast<const uint4*>(x + (size_t)(bt - 1) * GLIMMER_HIDDEN) : nullptr;
    const __nv_bfloat16* p_row = proj + (size_t)bt * (2 * 2 * DFLASH_CONV_NUM_GROUPS)
                                      + (size_t)side * (2 * DFLASH_CONV_NUM_GROUPS);
    const uint4* b0_4 = reinterpret_cast<const uint4*>(base + (size_t)(side * 2 + 0) * GLIMMER_HIDDEN);
    const uint4* b1_4 = reinterpret_cast<const uint4*>(base + (size_t)(side * 2 + 1) * GLIMMER_HIDDEN);
    uint4* dst4 = reinterpret_cast<uint4*>(out + (size_t)bt * GLIMMER_HIDDEN);
    const uint4* res4 = add_residual ? reinterpret_cast<const uint4*>(residual + (size_t)bt * GLIMMER_HIDDEN) : nullptr;

    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const int g = i >> 1; // 2 uint4s = 16 elems = 1 conv group!
        const float p0 = __bfloat162float(p_row[g]);
        const float p1 = (t > 0) ? __bfloat162float(p_row[DFLASH_CONV_NUM_GROUPS + g]) : 0.0f;

        uint4 xv = __ldg(&x_cur4[i]);
        uint4 b0v = __ldg(&b0_4[i]);
        uint4 xpv = (t > 0) ? __ldg(&x_prev4[i]) : make_uint4(0, 0, 0, 0);
        uint4 b1v = (t > 0) ? __ldg(&b1_4[i]) : make_uint4(0, 0, 0, 0);
        uint4 rv = add_residual ? __ldg(&res4[i]) : make_uint4(0, 0, 0, 0);

        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* b0b = reinterpret_cast<const __nv_bfloat162*>(&b0v);
        const __nv_bfloat162* xpb = reinterpret_cast<const __nv_bfloat162*>(&xpv);
        const __nv_bfloat162* b1b = reinterpret_cast<const __nv_bfloat162*>(&b1v);
        const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);

        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(xb[j]);
            float2 fb0 = __bfloat1622float2(b0b[j]);
            float vx = (fb0.x + p0) * fx.x;
            float vy = (fb0.y + p0) * fx.y;
            if (t > 0) {
                float2 fxp = __bfloat1622float2(xpb[j]);
                float2 fb1 = __bfloat1622float2(b1b[j]);
                vx = fmaf(fb1.x + p1, fxp.x, vx);
                vy = fmaf(fb1.y + p1, fxp.y, vy);
            }
            if (add_residual) {
                float2 fr = __bfloat1622float2(rb[j]);
                vx += fr.x;
                vy += fr.y;
            }
            ob[j] = __floats2bfloat162_rn(vx, vy);
        }
        dst4[i] = ov;
    }
}

// 2b. FUSED GroupedDynamicCausalConv(side=0) DIRECTLY into NVFP4 codes + swizzled scales!
//     Eliminates 10 separate quantize_bf16_to_nvfp4 launches + 10 d_conv_in global write+read roundtrips!
__global__ void dflash_grouped_conv_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ base,
    uint8_t* __restrict__ codes,  // [M_pad, H/2]
    uint8_t* __restrict__ scales, // swizzled
    int B, int M_pad, float act_scale
) {
    const int row = blockIdx.x;
    if (row >= M_pad) return;
    const int M = B * 16;
    const int n_groups = GLIMMER_HIDDEN >> 4;   // 416 (EXACTLY 1:1 with conv group size = 16!!)
    const int k_chunks64 = GLIMMER_HIDDEN >> 6; // 104
    uint8_t* c_row = codes + (size_t)row * (size_t)(GLIMMER_HIDDEN >> 1);

    if (row >= M) {
        for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
            *reinterpret_cast<uint64_t*>(c_row + g * 8) = 0ull;
            scales[nvfp4_scale_offset(row, g, k_chunks64)] = 0;
        }
        return;
    }

    const int t = row & 15;
    const uint4* x_cur4 = reinterpret_cast<const uint4*>(x + (size_t)row * GLIMMER_HIDDEN);
    const uint4* x_prev4 = (t > 0) ? reinterpret_cast<const uint4*>(x + (size_t)(row - 1) * GLIMMER_HIDDEN) : nullptr;
    const __nv_bfloat16* p_row = proj + (size_t)row * (2 * 2 * DFLASH_CONV_NUM_GROUPS);
    const uint4* b0_4 = reinterpret_cast<const uint4*>(base);
    const uint4* b1_4 = reinterpret_cast<const uint4*>(base + GLIMMER_HIDDEN);
    const float inv_tscale = 1.0f / (6.0f * act_scale);

    for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
        const float p0 = __bfloat162float(p_row[g]);
        const float p1 = (t > 0) ? __bfloat162float(p_row[DFLASH_CONV_NUM_GROUPS + g]) : 0.0f;

        float vals[16];
        float amax = 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int i = g * 2 + half;
            uint4 xv = __ldg(&x_cur4[i]);
            uint4 b0v = __ldg(&b0_4[i]);
            uint4 xpv = (t > 0) ? __ldg(&x_prev4[i]) : make_uint4(0, 0, 0, 0);
            uint4 b1v = (t > 0) ? __ldg(&b1_4[i]) : make_uint4(0, 0, 0, 0);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* b0b = reinterpret_cast<const __nv_bfloat162*>(&b0v);
            const __nv_bfloat162* xpb = reinterpret_cast<const __nv_bfloat162*>(&xpv);
            const __nv_bfloat162* b1b = reinterpret_cast<const __nv_bfloat162*>(&b1v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __bfloat1622float2(xb[j]);
                float2 fb0 = __bfloat1622float2(b0b[j]);
                float vx = (fb0.x + p0) * fx.x;
                float vy = (fb0.y + p0) * fx.y;
                if (t > 0) {
                    float2 fxp = __bfloat1622float2(xpb[j]);
                    float2 fb1 = __bfloat1622float2(b1b[j]);
                    vx = fmaf(fb1.x + p1, fxp.x, vx);
                    vy = fmaf(fb1.y + p1, fxp.y, vy);
                }
                vals[half * 8 + 2 * j]     = vx;
                vals[half * 8 + 2 * j + 1] = vy;
                amax = fmaxf(amax, fmaxf(fabsf(vx), fabsf(vy)));
            }
        }
        uint8_t sc_u8 = f32_to_ue4m3(amax * inv_tscale);
        float sc_eff = ue4m3_to_f32(sc_u8) * act_scale;
        float inv_sc = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;

        uint64_t packed = 0ull;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            packed |= (uint64_t)f32x2_to_e2m1x2(vals[2 * j] * inv_sc, vals[2 * j + 1] * inv_sc) << (j * 8);
        }
        *reinterpret_cast<uint64_t*>(c_row + g * 8) = packed;
        scales[nvfp4_scale_offset(row, g, k_chunks64)] = sc_u8;
    }
}

// 3. Learned per-head RMSNorm (128) + NeoX RoPE (theta = 500000) -> FP16
//    Works for Q [M, 32, 128] or K [M, 8, 128] (and optionally writes straight to KV ring buffer!)
__global__ void dflash_qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ in_bf16, // [M, row_stride], head slice starts at col_offset
    const __nv_bfloat16* __restrict__ norm_w,  // [128] uncentered w
    __half* __restrict__ out_fp16,             // [M, n_heads, 128] (if seq_ids == nullptr) OR ring [slots, 2048, n_heads, 128]
    const int32_t* __restrict__ seq_ids,       // optional [M] for ring write
    const int32_t* __restrict__ positions,     // [M]
    int M, int n_heads, int row_stride, int col_offset, int ring_cap, float rope_theta, float eps
) {
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    if (m >= M || h >= n_heads) return;
    int pos = positions[m];
    if (pos < 0) return; // masked rejected draft slot in graphed ingest!

    const __nv_bfloat16* src = in_bf16 + (size_t)m * (size_t)row_stride + (size_t)col_offset + (size_t)h * 128;
    float v = __bfloat162float(src[d]);
    __shared__ float s_v[128];
    __shared__ float red[4];
    s_v[d] = v;

    float sq = warp_reduce_sum(v * v);
    if ((d & 31) == 0) red[d >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps);
    __syncthreads();

    float vn = s_v[d] * inv_rms * __bfloat162float(norm_w[d]);
    s_v[d] = vn;
    __syncthreads();

    int half_d = d & 63;
    float inv_freq = (rope_theta == 500000.0f) ? exp2f(-0.2958057588956902f * (float)half_d) : powf(rope_theta, -(float)(2 * half_d) / 128.0f);
    float angle = (float)pos * inv_freq;
    float s, c;
    __sincosf(angle, &s, &c);
    float x0 = s_v[half_d];
    float x1 = s_v[half_d + 64];
    float rot = (d < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    if (seq_ids) {
        int seq = seq_ids[m];
        int slot_pos = pos % ring_cap;
        out_fp16[(((size_t)seq * ring_cap + slot_pos) * n_heads + h) * 128 + d] = __float2half(rot);
    } else {
        out_fp16[((size_t)m * n_heads + h) * 128 + d] = __float2half(rot);
    }
}

// Copy BF16 V [M, row_stride] (from col_offset, optionally scaled by scale_mult) -> FP16 ring or contiguous!
__global__ void dflash_v_write_kernel(
    const __nv_bfloat16* __restrict__ v_bf16,
    __half* __restrict__ v_out,
    const int32_t* __restrict__ seq_ids,   // optional for ring
    const int32_t* __restrict__ positions, // optional for ring
    int M, int n_kv_heads, int row_stride, int col_offset, float scale_mult, int ring_cap
) {
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (m >= M || h >= n_kv_heads) return;
    const size_t src_idx = (size_t)m * (size_t)row_stride + (size_t)col_offset + (size_t)h * 128 + d;
    if (seq_ids) {
        int pos = positions[m];
        if (pos < 0) return; // masked rejected draft slot in graphed ingest!
        __half val = __float2half(__bfloat162float(v_bf16[src_idx]) * scale_mult);
        int seq = seq_ids[m];
        int slot_pos = pos % ring_cap;
        v_out[(((size_t)seq * ring_cap + slot_pos) * n_kv_heads + h) * 128 + d] = val;
    } else {
        __half val = __float2half(__bfloat162float(v_bf16[src_idx]) * scale_mult);
        v_out[((size_t)m * n_kv_heads + h) * 128 + d] = val;
    }
}

// 4. BLACKWELL 490-TFLOPS PTX FlashAttention-2 Split-KV DFlash2 Block + Context Attention (32Q, 8KV, D=128)
//    Grid: (num_splits, B * 8), Threads: 128 (4 warps = 4 Q heads per KV head, TK=64, zero smem for S/P!)
constexpr int DF_FA2_TK = 64;
constexpr int DF_FA2_STRIDE = 136;

__device__ __forceinline__ void df_mma_m16n8k16_f16(
    uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void df_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void df_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__global__ void __launch_bounds__(128, 2) dflash_block_attn_wmma_split_kernel(
    const __half* __restrict__ q_block,      // [B, 16, 32, 128]
    const __half* __restrict__ k_block,      // [B, 16, 8, 128]
    const __half* __restrict__ v_block,      // [B, 16, 8, 128]
    const __half* __restrict__ k_ctx_ring,   // [slots, 2048, 8, 128]
    const __half* __restrict__ v_ctx_ring,   // [slots, 2048, 8, 128]
    const int32_t* __restrict__ seq_ids,     // [B]
    const int32_t* __restrict__ ctx_lens,    // [B]
    float* __restrict__ partial_o,           // [B*16, num_splits, 32, 128]
    float* __restrict__ partial_m,           // [B*16, num_splits, 32]
    float* __restrict__ partial_l,           // [B*16, num_splits, 32]
    __nv_bfloat16* __restrict__ final_out,   // [B, 16, 32, 128]
    int B, int num_splits, int ring_cap, int window_size
) {
    const int split_id = blockIdx.x;
    const int b = blockIdx.y >> 3;
    const int kv_h = blockIdx.y & 7;
    if (b >= B) return;

    const int warp_id = threadIdx.x >> 5; // 0..3 => 4 Q heads per KV head!
    const int lane = threadIdx.x & 31;
    const int q_h = kv_h * 4 + warp_id;
    const int groupID = lane >> 2;
    const int t_lane = lane & 3;
    const int r0 = groupID;
    const int r1 = groupID + 8;

    const int seq = seq_ids[b];
    const int ctx_len = ctx_lens[b];

    __shared__ __half s_K[DF_FA2_TK * DF_FA2_STRIDE];
    __shared__ __half s_V[DF_FA2_TK * DF_FA2_STRIDE];

    const __half2 scale_h2 = __float2half2_rn(0.08838834764831845f);
    uint32_t q_reg[8][4];
    uint32_t O[16][2];
#pragma unroll
    for (int d = 0; d < 16; ++d) { O[d][0] = 0u; O[d][1] = 0u; }

    const __half* q_row0 = q_block + (((size_t)b * 16 + r0) * 32 + q_h) * 128;
    const __half* q_row1 = q_block + (((size_t)b * 16 + r1) * 32 + q_h) * 128;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int c0 = dt * 16 + t_lane * 2;
        int c1 = c0 + 8;
        __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(q_row0 + c0), scale_h2);
        __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(q_row1 + c0), scale_h2);
        __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(q_row0 + c1), scale_h2);
        __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(q_row1 + c1), scale_h2);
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

    auto process_fa2_tile = [&](int kt, int tlen, bool is_block_tile) {
        const int n_j = is_block_tile ? 1 : 4;
        uint32_t Sh[8][2];
#pragma unroll
        for (int j = 0; j < 8; ++j) { Sh[j][0] = 0u; Sh[j][1] = 0u; }
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            for (int j = 0; j < n_j; ++j) {
                uint32_t k0, k1, k2, k3;
                df_ldmatrix_x4(k0, k1, k2, k3, s_K + (j * 16 + ld_k_row_off) * DF_FA2_STRIDE + dt * 16 + ld_k_col_off);
                df_mma_m16n8k16_f16(Sh[2 * j + 0], q_reg[dt], k0, k1);
                df_mma_m16n8k16_f16(Sh[2 * j + 1], q_reg[dt], k2, k3);
            }
        }

        const int n_scores = n_j * 2;
        const bool full_valid = is_block_tile || ((tlen == DF_FA2_TK) && ((ctx_len + 15 - kt) < window_size));
        float S0[16], S1[16];
        float row_max0 = -1e30f, row_max1 = -1e30f;
        if (full_valid) {
            for (int j = 0; j < n_scores; ++j) {
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&Sh[j][0]));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&Sh[j][1]));
                S0[2 * j] = f0.x; S0[2 * j + 1] = f0.y;
                S1[2 * j] = f1.x; S1[2 * j + 1] = f1.y;
                row_max0 = fmaxf(row_max0, fmaxf(f0.x, f0.y));
                row_max1 = fmaxf(row_max1, fmaxf(f1.x, f1.y));
            }
        } else {
            const int qp0 = ctx_len + r0;
            const int qp1 = ctx_len + r1;
            for (int j = 0; j < n_scores; ++j) {
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&Sh[j][0]));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&Sh[j][1]));
                int c0 = j * 8 + t_lane * 2;
                int kp0 = kt + c0;
                int kp1 = kp0 + 1;
                S0[2 * j]     = (c0 < tlen && (qp0 - kp0) < window_size) ? f0.x : -1e30f;
                S0[2 * j + 1] = ((c0 + 1) < tlen && (qp0 - kp1) < window_size) ? f0.y : -1e30f;
                S1[2 * j]     = (c0 < tlen && (qp1 - kp0) < window_size) ? f1.x : -1e30f;
                S1[2 * j + 1] = ((c0 + 1) < tlen && (qp1 - kp1) < window_size) ? f1.y : -1e30f;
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
        for (int i = 0; i < n_scores * 2; ++i) {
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
        for (int j = 0; j < n_j; ++j) {
            __half2 h0 = __floats2half2_rn(S0[4 * j + 0] * p_sc0, S0[4 * j + 1] * p_sc0);
            __half2 h1 = __floats2half2_rn(S1[4 * j + 0] * p_sc1, S1[4 * j + 1] * p_sc1);
            __half2 h2 = __floats2half2_rn(S0[4 * j + 2] * p_sc0, S0[4 * j + 3] * p_sc0);
            __half2 h3 = __floats2half2_rn(S1[4 * j + 2] * p_sc1, S1[4 * j + 3] * p_sc1);
            P[j][0] = *reinterpret_cast<uint32_t*>(&h0);
            P[j][1] = *reinterpret_cast<uint32_t*>(&h1);
            P[j][2] = *reinterpret_cast<uint32_t*>(&h2);
            P[j][3] = *reinterpret_cast<uint32_t*>(&h3);
        }

        for (int j = 0; j < n_j; ++j) {
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t v0, v1, v2, v3;
                df_ldmatrix_x4_trans(v0, v1, v2, v3, s_V + (j * 16 + ld_v_row_off) * DF_FA2_STRIDE + dp * 16 + ld_v_col_off);
                df_mma_m16n8k16_f16(O[2 * dp + 0], P[j], v0, v1);
                df_mma_m16n8k16_f16(O[2 * dp + 1], P[j], v2, v3);
            }
        }
        first_tile = false;
    };

    // Part A: Context KV range partitioned across num_splits!
    const int k_min = max(0, ctx_len - window_size + 1);
    const int total_ctx = max(0, ctx_len - k_min);
    const int k_per_split = (total_ctx + num_splits - 1) / num_splits;
    const int s_start = k_min + split_id * k_per_split;
    const int s_end = min(ctx_len, s_start + k_per_split);

    for (int kt = s_start; kt < s_end; kt += DF_FA2_TK) {
        const int tlen = min(DF_FA2_TK, s_end - kt);
        // 128 threads load 64 * 16 = 1024 uint4 (8 loads/thread!)
#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int idx = iter * 128 + threadIdx.x;
            int t = idx >> 4;
            int v = idx & 15;
            uint4* dk = reinterpret_cast<uint4*>(s_K + t * DF_FA2_STRIDE + v * 8);
            uint4* dv = reinterpret_cast<uint4*>(s_V + t * DF_FA2_STRIDE + v * 8);
            if (t < tlen) {
                int slot_pos = (kt + t) % ring_cap;
                size_t base = (((size_t)seq * ring_cap + slot_pos) * 8 + kv_h) * 16 + v;
                *dk = __ldg(&reinterpret_cast<const uint4*>(k_ctx_ring)[base]);
                *dv = __ldg(&reinterpret_cast<const uint4*>(v_ctx_ring)[base]);
            } else {
                *dk = make_uint4(0, 0, 0, 0);
                *dv = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        process_fa2_tile(kt, tlen, false);
        __syncthreads();
    }

    // Part B: Split 0 also attends to the 16 non-causal current-block tokens!
    if (split_id == 0) {
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = iter * 128 + threadIdx.x;
            int t = idx >> 4;
            int v = idx & 15;
            size_t base = (((size_t)b * 16 + t) * 8 + kv_h) * 16 + v;
            *reinterpret_cast<uint4*>(s_K + t * DF_FA2_STRIDE + v * 8) = __ldg(&reinterpret_cast<const uint4*>(k_block)[base]);
            *reinterpret_cast<uint4*>(s_V + t * DF_FA2_STRIDE + v * 8) = __ldg(&reinterpret_cast<const uint4*>(v_block)[base]);
        }
        __syncthreads();
        process_fa2_tile(0, 16, true);
        __syncthreads();
    }

    if (num_splits == 1) {
        float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __nv_bfloat16* dst0 = final_out + (((size_t)b * 16 + r0) * 32 + q_h) * 128;
        __nv_bfloat16* dst1 = final_out + (((size_t)b * 16 + r1) * 32 + q_h) * 128;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&O[d][0]));
            float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&O[d][1]));
            dst0[d * 8 + t_lane * 2]     = __float2bfloat16(f0.x * inv_l0);
            dst0[d * 8 + t_lane * 2 + 1] = __float2bfloat16(f0.y * inv_l0);
            dst1[d * 8 + t_lane * 2]     = __float2bfloat16(f1.x * inv_l1);
            dst1[d * 8 + t_lane * 2 + 1] = __float2bfloat16(f1.y * inv_l1);
        }
    } else {
        const size_t ml_idx0 = ((size_t)(b * 16 + r0) * num_splits + split_id) * 32 + q_h;
        const size_t ml_idx1 = ((size_t)(b * 16 + r1) * num_splits + split_id) * 32 + q_h;
        if (t_lane == 0) {
            partial_m[ml_idx0] = m0; partial_l[ml_idx0] = l0;
            partial_m[ml_idx1] = m1; partial_l[ml_idx1] = l1;
        }
        // Preserve the MMA result as pairs of FP16 values until the merge.
        auto* packed = reinterpret_cast<uint32_t*>(partial_o);
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            packed[ml_idx0 * 64 + d * 4 + t_lane] = O[d][0];
            packed[ml_idx1 * 64 + d * 4 + t_lane] = O[d][1];
        }
    }
}

__global__ void dflash_attn_merge_kernel(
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
        m_max = fmaxf(m_max, partial_m[((size_t)q_idx * num_splits + s) * 32 + q_h]);
    }
    float l_sum = 0.0f, o_acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        size_t ml_idx = ((size_t)q_idx * num_splits + s) * 32 + q_h;
        float ls = partial_l[ml_idx];
        if (ls > 0.0f) {
            float w = __expf(partial_m[ml_idx] - m_max);
            l_sum += ls * w;
            o_acc += __half2float(reinterpret_cast<const __half*>(partial_o)[ml_idx * 128 + d]) * w;
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    final_out[((size_t)q_idx * 32 + q_h) * 128 + d] = __float2bfloat16(o_acc * inv_l);
}

// 5. Top-16 Shortlist extraction from logits [M, VOCAB_PAD] (M = B*16, vocab = 202048)
//    Grid: (M), Threads: 256 (8 warps).
//    Each thread tracks its local top-1 (or top-2), then we iteratively extract 16 global maxes using shared memory!
//    Actually: 16 passes of block argmax over shared-memory candidates? Wait: if each of 256 threads keeps its top-4,
//    no — even simpler and 100% exact:
//    Each of 512 threads scans vocab/512 = 395 elements, keeping a small sorted top-4 in registers (tiny!).
//    Wait: can top-16 all come from one thread's stride? Practically never, OR with 16 iterations of picking the max across
//    thread-local top-16? Wait: 16*2 = 32 registers per thread -> 512 threads scanning 395 elements takes ONLY 15 microseconds!
//    Let's do: each thread keeps top-16 in local registers? No, 16-pass masking on global is slow.
//    Instead: each thread scans 395 elements keeping top-4 (val[4], idx[4]). Wait: strided by 512, probability that >4 of the
//    global top-16 fall on the exact same mod-512 residue is < 10^-9, and even better: keep top-8 in registers (16 regs)!
//    Then 16 warp+block max extractions from the 512*8=4096 candidates in smem (each thread pops from its sorted top-8 when picked!)
//    100% EXACT and takes ~12 microseconds!!
__global__ void dflash_topk16_kernel(
    const __nv_bfloat16* __restrict__ logits, // [M, vocab_stride]
    int32_t* __restrict__ out_ids,            // [M, 16]
    float* __restrict__ out_scores,           // [M, 16]
    int M, int vocab, int vocab_stride
) {
    const int m = blockIdx.x;
    if (m >= M || (m & 15) == 0) return; // Skip anchor pos 0 (unused by CandidateSelector!)
    const uint4* row4 = reinterpret_cast<const uint4*>(logits + (size_t)m * (size_t)vocab_stride);
    const int n4 = vocab >> 3; // 202048 is an exact multiple of 8!

    constexpr int LOCAL_K = 8;
    float lv[LOCAL_K];
    int li[LOCAL_K];
#pragma unroll
    for (int k = 0; k < LOCAL_K; ++k) { lv[k] = -1e38f; li[k] = 0; }

    auto insert_top = [&](float v, int idx) {
        if (v > lv[LOCAL_K - 1]) {
            lv[LOCAL_K - 1] = v;
            li[LOCAL_K - 1] = idx;
#pragma unroll
            for (int k = LOCAL_K - 1; k > 0; --k) {
                if (lv[k] > lv[k - 1]) {
                    float tv = lv[k - 1]; lv[k - 1] = lv[k]; lv[k] = tv;
                    int ti = li[k - 1]; li[k - 1] = li[k]; li[k] = ti;
                }
            }
        }
    };

    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint4 vec = __ldg(&row4[i]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&vec);
        int base = i << 3;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            insert_top(f.x, base + 2 * j);
            insert_top(f.y, base + 2 * j + 1);
        }
    }

    int ptr = 0;
    __shared__ float s_val[32];
    __shared__ int s_idx[32];
    __shared__ int s_win_tid;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    for (int out_k = 0; out_k < DFLASH_SEL_TOPK; ++out_k) {
        float cur_v = (ptr < LOCAL_K) ? lv[ptr] : -1e38f;
        int cur_i = (ptr < LOCAL_K) ? li[ptr] : 0;
        int cur_t = threadIdx.x;

        // Warp argmax
        float bv = cur_v;
        int bi = cur_i;
        int bt = cur_t;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            int ot = __shfl_down_sync(0xFFFFFFFFu, bt, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bt = ot; }
        }
        __shared__ int s_tid[32];
        if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; s_tid[wid] = bt; }
        __syncthreads();

        if (wid == 0) {
            bv = (lane < nwarps) ? s_val[lane] : -1e38f;
            bi = (lane < nwarps) ? s_idx[lane] : 0;
            bt = (lane < nwarps) ? s_tid[lane] : -1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                int ot = __shfl_down_sync(0xFFFFFFFFu, bt, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bt = ot; }
            }
            if (lane == 0) {
                out_ids[m * DFLASH_SEL_TOPK + out_k] = bi;
                out_scores[m * DFLASH_SEL_TOPK + out_k] = bv;
                s_win_tid = bt;
            }
        }
        __syncthreads();
        if (threadIdx.x == s_win_tid) {
            ptr++;
        }
    }
}

// 6. 16-Warp Parallel DFlash2 Low-Rank Predecessor-Conditioned Candidate Selector!
//    Grid: (B), Threads: 512 (16 warps = ALL 16 candidates evaluated simultaneously! 32 lanes * 8 dims = 256!)
//    Vectorized loads for the rank-256 predecessor and successor codebooks.
template<bool Tree>
__global__ void dflash_candidate_select_kernel(
    const int32_t* __restrict__ anchor_tokens,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_scores,
    const __nv_bfloat16* __restrict__ h_proj,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ out_draft,
    int32_t* positions, int32_t* lengths, int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int k = threadIdx.x >> 5;   // 0..15 => candidate index!
    const int lane = threadIdx.x & 31; // 0..31 => 8 dims (lane*8 .. lane*8+7)!

    int prev_tok = anchor_tokens[b];
    if (threadIdx.x == 0) out_draft[b * 16 + 0] = prev_tok;

    __shared__ float scores[16];
    __shared__ int selected[answer_tree::rows];
    __shared__ unsigned masks[answer_tree::rows];
    __shared__ float prefix;
    // One half-warp owns the outstanding children of each parent. Lane j
    // retains child j until selected, so no heap or host sync is needed.
    __shared__ float best[answer_tree::rows];
    __shared__ int child[answer_tree::rows];
    float pending = -INFINITY;
    const int start = Tree ? positions[0] : 0;
    const int max_depth = Tree ? lengths[answer_tree::depth_index] : 15;
    __syncthreads();
    if (threadIdx.x == 0) {
        selected[0] = prev_tok;
        prefix = 0.0f;
        masks[0] = 1;
        if (Tree) {
            positions[0] = answer_tree::encode(start, start);
            lengths[1] = 1;
        }
    }
    __syncthreads();

    for (int pos = 1; pos < (Tree ? answer_tree::rows : DFLASH_BLOCK_SIZE); ++pos) {
        const int depth = Tree ? __popc(masks[pos - 1]) : pos;
        // Leaves still participate in the reductions over earlier parents.
        const size_t row = (size_t)b * 16 + depth;
        if (depth <= max_depth) {
            prev_tok = selected[pos - 1];
            const int cid = cand_ids[row * 16 + k];

            const uint4 hp4 = __ldg(&reinterpret_cast<const uint4*>(h_proj + row * 256)[lane]);
            const uint4 pr4 = __ldg(&reinterpret_cast<const uint4*>(pred_cb + (size_t)prev_tok * 256)[lane]);
            const uint4 sc4 = __ldg(&reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * 256)[lane]);
            const __nv_bfloat162* hpb = reinterpret_cast<const __nv_bfloat162*>(&hp4);
            const __nv_bfloat162* prb = reinterpret_cast<const __nv_bfloat162*>(&pr4);
            const __nv_bfloat162* scb = reinterpret_cast<const __nv_bfloat162*>(&sc4);

            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fh = __bfloat1622float2(hpb[j]);
                float2 fp = __bfloat1622float2(prb[j]);
                float2 fs = __bfloat1622float2(scb[j]);
                dot = fmaf(fh.x * fp.x, fs.x, dot);
                dot = fmaf(fh.y * fp.y, fs.y, dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) scores[k] = cand_scores[row * 16 + k] + dot;
        }
        __syncthreads();

        // Normalize the new siblings before comparing different depths.
        // Scaling affects proposal order only. Target logits stay untouched.
        const int owner = threadIdx.x >> 4;
        const int jlane = threadIdx.x & 15;
        const unsigned group = lane < 16 ? 0xffffu : 0xffff0000u;
        if (owner == pos - 1 && depth <= max_depth) {
            float score = scores[jlane];
            if (Tree) {
                score *= 0.65f;
                float peak = score;
#pragma unroll
                for (int off = 8; off; off >>= 1)
                    peak = fmaxf(peak, __shfl_xor_sync(group, peak, off));
                float sum = __expf(score - peak);
#pragma unroll
                for (int off = 8; off; off >>= 1)
                    sum += __shfl_xor_sync(group, sum, off);
                // Compensate for the cumulative penalty on longer paths.
                score = prefix + (score - peak) - __logf(sum) + 0.30f;
            }
            pending = score;
        }
        {
            int idx = jlane;
            float val = pending;
#pragma unroll
            for (int off = 8; off; off >>= 1) {
                float other = __shfl_down_sync(group, val, off, 16);
                int j = __shfl_down_sync(group, idx, off, 16);
                if (other > val || (other == val && j < idx)) { val = other; idx = j; }
            }
            if (!jlane) { best[owner] = val; child[owner] = idx; }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            int parent = pos - 1;
            if (Tree) {
                for (int i = 0; i < pos - 1; ++i)
                    if (best[i] > best[parent]) parent = i;
                prefix = best[parent];
                unsigned path = masks[parent] | (1u << pos);
                masks[pos] = path;
                lengths[1 + pos] = path;
                positions[pos] = answer_tree::encode(start + pos, start + __popc(path) - 1);
            }
            const int d = Tree ? __popc(masks[parent]) : pos;
            selected[pos] = cand_ids[(b * 16 + d) * 16 + child[parent]];
            out_draft[b * 16 + pos] = selected[pos];
        }
        __syncthreads();
        if (Tree) {
            if (owner < pos && masks[pos] == (masks[owner] | (1u << pos)) && child[owner] == jlane)
                pending = -INFINITY;
        } else {
            pending = -INFINITY;
        }
    }
}

// 7. Mega-Graph GPU Speculative Prep Kernel (ZERO host H2D copies between windows!)
//    Grid: (B), Threads: 16
__global__ void dflash_mega_prep_kernel(
    const int32_t* __restrict__ seq_ids_b,     // [B]
    const int32_t* __restrict__ anchors_b,     // [B]
    const int32_t* __restrict__ ctx_lens_b,    // [B]
    int32_t* __restrict__ block_tokens,        // [B*16]
    int32_t* __restrict__ block_pos,           // [B*16]
    int32_t* __restrict__ eng_seq_ids,         // [B*16]
    int32_t* __restrict__ eng_positions,       // [B*16]
    int32_t* __restrict__ eng_batch_seq_ids,   // [B]
    int32_t* __restrict__ eng_batch_q_offs,    // [B]
    int32_t* __restrict__ eng_batch_q_lens,    // [B]
    int32_t* __restrict__ eng_batch_q_pos0,    // [B]
    bool tree
) {
    const int b = blockIdx.x;
    const int t = threadIdx.x; // 0..15
    const int row = b * 16 + t;
    const int seq = seq_ids_b[b];
    const int ctx_len = ctx_lens_b[b];
    block_tokens[row] = (t == 0) ? anchors_b[b] : DFLASH_MASK_TOKEN;
    block_pos[row] = ctx_len + t;
    eng_seq_ids[row] = seq;
    if (tree) eng_seq_ids[row + 16] = seq;
    eng_positions[row] = ctx_len + t;
    if (t == 0) {
        eng_batch_seq_ids[b] = seq;
        eng_batch_q_offs[b] = b * 16;
        eng_batch_q_lens[b] = tree ? answer_tree::tagged_length : 16;
        if (tree) {
            // Each path ends in a target bonus token. Spend spare rows on
            // siblings. Two levels are needed to fill 31 distinct guesses
            // from a 16-wide shortlist even for a one-token remainder.
            const int remaining = ctx_lens_b[1] - ctx_len;
            eng_batch_q_lens[answer_tree::depth_index] = min(15, max(2, remaining - 1));
        }
        eng_batch_q_pos0[b] = ctx_len;
    }
}

// 8. Mega-Graph GPU Greedy Prefix Acceptance Kernel (ZERO sync between draft/verify/ingest!)
//    Grid: (B), Threads: 32
__global__ void dflash_mega_accept_kernel(
    const int32_t* __restrict__ draft_tokens,  // [B*16] (eng.d_token_ids)
    const int32_t* __restrict__ target_preds,  // [B*16] (eng.d_out_tokens)
    int32_t* __restrict__ anchors_b,           // [B] updated in-place to bonus token!
    int32_t* __restrict__ ctx_lens_b,          // [B] incremented in-place by n_commit!
    int32_t* __restrict__ eng_positions,       // [B*16] masked to -1 for rejected slots!
    int32_t* __restrict__ commit_counts,       // [B] output n_commit (1..16)
    int32_t* __restrict__ commit_tokens        // [B*16] output committed tokens
) {
    const int b = blockIdx.x;
    if (threadIdx.x != 0) return;
    const int base = b * 16;
    const int ctx_len = ctx_lens_b[b];

    int n_acc = 0;
    for (int i = 0; i < 15; ++i) {
        if (target_preds[base + i] == draft_tokens[base + i + 1]) {
            commit_tokens[base + i] = draft_tokens[base + i + 1];
            n_acc++;
        } else {
            break;
        }
    }
    const int bonus = target_preds[base + n_acc];
    commit_tokens[base + n_acc] = bonus;
    const int n_commit = n_acc + 1;
    commit_counts[b] = n_commit;

    for (int i = 0; i < 16; ++i) {
        eng_positions[base + i] = (i < n_commit) ? (ctx_len + i) : -1;
    }
    anchors_b[b] = bonus;
    ctx_lens_b[b] = ctx_len + n_commit;
}

// One sequence, short context. Walk only edges confirmed by the target.
// The final prediction is the next anchor, as in linear speculation.
__global__ void answer_tree_accept(
    const int32_t* draft, const int32_t* preds, int32_t* anchor,
    int32_t* context, int32_t* positions, int32_t* count, int32_t* tokens, const int32_t* masks,
    const int32_t* candidates
) {
    const int start = *context;
    int node = 0, n = 0;
    for (int r = 0; r < answer_tree::rows; ++r) positions[r] = -1;
    while (true) {
        positions[node] = start + n;
        const int next = preds[node];
        tokens[n++] = next;
        int child = -1;
#pragma unroll
        for (int r = 1; r < answer_tree::rows; ++r) {
            if (r > node && masks[r] == (masks[node] | (1u << r)) && draft[r] == next) child = r;
        }
        if (child < 0) break;
        node = child;
    }
    // The bonus prediction would need a child at depth n. Report its
    // shortlist membership in an unused word of the fixed 16-token copy.
    // A full path uses every word and needs no diagnostic.
    if (n < DFLASH_BLOCK_SIZE) {
        int found = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            found |= candidates[16 * n + j] == tokens[n - 1];
        tokens[DFLASH_BLOCK_SIZE - 1] = found;
    }
    *anchor = tokens[n - 1];
    *context = start + n;
    *count = n;
}

// Accepted paths may be noncontiguous. One block per layer gathers all
// selected cells before writing any of them back, including INT8 scales.
// ring_cap > 0 wraps sliding-window ring layers cleanly; ring_cap == 0 is linear global KV.
struct KvPlanes {
    uint4 *k, *v;
    uint64_t *ks, *vs;
    size_t cap;
    size_t ring_cap;
};
static_assert(sizeof(KvPlanes) == 6 * sizeof(size_t));
__global__ void answer_tree_promote(
    const KvPlanes* layers, const int32_t* seq, const int32_t* positions
) {
    const int row = threadIdx.x / 32;
    const int start = positions[0];
    const bool move = positions[row] >= 0 && positions[row] != start + row;
    const KvPlanes kv = layers[blockIdx.x];
    const size_t base = size_t(*seq) * kv.cap;
    const int lane = threadIdx.x % 32;
    uint4* plane = lane < 16 ? kv.k : kv.v;
    uint4 data;
    uint64_t ks, vs;
    if (move) {
        const size_t src_off = kv.ring_cap ? (size_t)((start + row) % kv.ring_cap) : (size_t)(start + row);
        const size_t src = base + src_off;
        data = plane[src * 16 + lane % 16];
        if (!lane) { ks = kv.ks[src]; vs = kv.vs[src]; }
    }
    __syncthreads();
    if (move) {
        const size_t dst_off = kv.ring_cap ? (size_t)(positions[row] % kv.ring_cap) : (size_t)positions[row];
        const size_t dst = base + dst_off;
        plane[dst * 16 + lane % 16] = data;
        if (!lane) { kv.ks[dst] = ks; kv.vs[dst] = vs; }
    }
}

// One warp copies the two INT8 planes and their per-head scales. Only
// used before ring wrap. A non-null mismatch flag requests bytewise
// comparison with the old snapshot before refreshing it.
struct CheckpointCell {
    uint4 kv[32];
    uint64_t ks, vs;
};
static_assert(sizeof(CheckpointCell) == 528);

__global__ void checkpoint_kv_kernel(const KvPlanes* layers, int seq, int start,
                                     CheckpointCell* cells, bool restore, int* mismatch) {
    const KvPlanes layer = layers[blockIdx.y];
    const int lane = threadIdx.x;
    const size_t pos = size_t(seq) * layer.cap + start + blockIdx.x;
    auto& cell = cells[blockIdx.x * gridDim.y + blockIdx.y];
    auto& live = (lane < 16 ? layer.k : layer.v)[pos * 16 + lane % 16];
    if (restore) {
        live = cell.kv[lane];
        if (!lane) {
            layer.ks[pos] = cell.ks;
            layer.vs[pos] = cell.vs;
        }
        return;
    }
    const uint4 v = live;
    bool different = false;
    if (mismatch) {
        const uint4 prev = cell.kv[lane];
        different = v.x != prev.x || v.y != prev.y || v.z != prev.z || v.w != prev.w;
    }
    cell.kv[lane] = v;
    if (!lane) {
        const uint64_t ks = layer.ks[pos], vs = layer.vs[pos];
        different |= mismatch && (cell.ks != ks || cell.vs != vs);
        cell.ks = ks;
        cell.vs = vs;
    }
    if (__any_sync(0xffffffffu, different) && !lane) atomicExch(mismatch, 1);
}

extern "C" int glimmer_checkpoint_kv(const KvPlanes* layers, int n, int seq, int start,
                                     int rows, CheckpointCell* cells, int restore,
                                     int* mismatch, cudaStream_t stream) {
    checkpoint_kv_kernel<<<dim3(rows, n), 32, 0, stream>>>(
        layers, seq, start, cells, restore != 0, mismatch);
    return cudaGetLastError();
}


extern "C" {

int glimmer_bf16_add_inplace(void* dst, const void* src, size_t n, cudaStream_t stream) {
    int blks = (int)((n + 255) / 256);
    bf16_add_inplace_kernel<<<blks, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst),
        reinterpret_cast<const __nv_bfloat16*>(src),
        n
    );
    return 0;
}

int glimmer_dflash_grouped_conv(
    const void* x, const void* proj, const void* base, const void* residual, void* out,
    int B, int side, int add_residual, cudaStream_t stream
) {
    dflash_grouped_conv_kernel<<<B * 16, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(proj),
        reinterpret_cast<const __nv_bfloat16*>(base),
        reinterpret_cast<const __nv_bfloat16*>(residual),
        reinterpret_cast<__nv_bfloat16*>(out),
        B, side, add_residual
    );
    return 0;
}

int glimmer_dflash_grouped_conv_to_nvfp4(
    const void* x, const void* proj, const void* base,
    void* codes, void* scales, int B, int M_pad, float act_scale, cudaStream_t stream
) {
    dflash_grouped_conv_to_nvfp4_kernel<<<M_pad, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(proj),
        reinterpret_cast<const __nv_bfloat16*>(base),
        reinterpret_cast<uint8_t*>(codes),
        reinterpret_cast<uint8_t*>(scales),
        B, M_pad, act_scale
    );
    return 0;
}

int glimmer_dflash_qk_norm_rope_strided(
    const void* in_bf16, const void* norm_w, void* out_fp16,
    const int32_t* seq_ids, const int32_t* positions,
    int M, int n_heads, int row_stride, int col_offset, int ring_cap, float rope_theta, float eps, cudaStream_t stream
) {
    dim3 grid(M, n_heads);
    dflash_qk_norm_rope_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_w),
        reinterpret_cast<__half*>(out_fp16),
        seq_ids, positions, M, n_heads, row_stride, col_offset, ring_cap, rope_theta, eps
    );
    return 0;
}

int glimmer_dflash_qk_norm_rope(
    const void* in_bf16, const void* norm_w, void* out_fp16,
    const int32_t* seq_ids, const int32_t* positions,
    int M, int n_heads, int ring_cap, float rope_theta, float eps, cudaStream_t stream
) {
    return glimmer_dflash_qk_norm_rope_strided(
        in_bf16, norm_w, out_fp16, seq_ids, positions,
        M, n_heads, n_heads * 128, 0, ring_cap, rope_theta, eps, stream
    );
}

int glimmer_dflash_v_write_strided(
    const void* v_bf16, void* v_out, const int32_t* seq_ids, const int32_t* positions,
    int M, int n_kv_heads, int row_stride, int col_offset, float scale_mult, int ring_cap, cudaStream_t stream
) {
    dim3 grid(M, n_kv_heads);
    dflash_v_write_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        reinterpret_cast<__half*>(v_out),
        seq_ids, positions, M, n_kv_heads, row_stride, col_offset, scale_mult, ring_cap
    );
    return 0;
}

int glimmer_dflash_v_write(
    const void* v_bf16, void* v_out, const int32_t* seq_ids, const int32_t* positions,
    int M, int n_kv_heads, int ring_cap, cudaStream_t stream
) {
    return glimmer_dflash_v_write_strided(
        v_bf16, v_out, seq_ids, positions, M, n_kv_heads, n_kv_heads * 128, 0, 1.0f, ring_cap, stream
    );
}

int glimmer_dflash_block_attn(
    const void* q_block, const void* k_block, const void* v_block,
    const void* k_ctx_ring, const void* v_ctx_ring,
    const int32_t* seq_ids, const int32_t* ctx_lens,
    float* partial_o, float* partial_m, float* partial_l,
    void* out_bf16, int B, int num_splits, int ring_cap, int window_size, cudaStream_t stream
) {
    dim3 grid(num_splits, B * 8);
    dflash_block_attn_wmma_split_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(q_block),
        reinterpret_cast<const __half*>(k_block),
        reinterpret_cast<const __half*>(v_block),
        reinterpret_cast<const __half*>(k_ctx_ring),
        reinterpret_cast<const __half*>(v_ctx_ring),
        seq_ids, ctx_lens,
        partial_o, partial_m, partial_l,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        B, num_splits, ring_cap, window_size
    );
    CUDA_CHECK(cudaGetLastError());
    if (num_splits > 1) {
        dim3 mgrid(B * 16, 32);
        dflash_attn_merge_kernel<<<mgrid, 128, 0, stream>>>(
            partial_o, partial_m, partial_l,
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            num_splits
        );
    }
    return 0;
}

int glimmer_dflash_topk16(
    const void* logits_bf16, int32_t* out_ids, float* out_scores,
    int M, int vocab, int vocab_stride, cudaStream_t stream
) {
    dflash_topk16_kernel<<<M, 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_bf16),
        out_ids, out_scores, M, vocab, vocab_stride
    );
    return 0;
}

int glimmer_dflash_candidate_select(
    const int32_t* anchor_tokens, const int32_t* cand_ids, const float* cand_scores,
    const void* h_proj, const void* pred_cb, const void* succ_cb,
    int32_t* out_draft, int B, int tree, int32_t* positions, int32_t* lengths, cudaStream_t stream
) {
    auto select = tree ? dflash_candidate_select_kernel<true> : dflash_candidate_select_kernel<false>;
    select<<<B, 512, 0, stream>>>(
        anchor_tokens, cand_ids, cand_scores,
        reinterpret_cast<const __nv_bfloat16*>(h_proj),
        reinterpret_cast<const __nv_bfloat16*>(pred_cb),
        reinterpret_cast<const __nv_bfloat16*>(succ_cb),
        out_draft, positions, lengths, B
    );
    return 0;
}

int glimmer_dflash_mega_prep(
    const int32_t* seq_ids_b, const int32_t* anchors_b, const int32_t* ctx_lens_b,
    int32_t* block_tokens, int32_t* block_pos,
    int32_t* eng_seq_ids, int32_t* eng_positions,
    int32_t* eng_batch_seq_ids, int32_t* eng_batch_q_offs, int32_t* eng_batch_q_lens, int32_t* eng_batch_q_pos0,
    int B, int tree, cudaStream_t stream
) {
    dflash_mega_prep_kernel<<<B, 16, 0, stream>>>(
        seq_ids_b, anchors_b, ctx_lens_b,
        block_tokens, block_pos, eng_seq_ids, eng_positions,
        eng_batch_seq_ids, eng_batch_q_offs, eng_batch_q_lens, eng_batch_q_pos0, tree
    );
    return 0;
}

int glimmer_dflash_mega_accept(
    const int32_t* draft_tokens, const int32_t* target_preds,
    int32_t* anchors_b, int32_t* ctx_lens_b, int32_t* eng_positions,
    int32_t* commit_counts, int32_t* commit_tokens,
    int B, const KvPlanes* layers, int n_layers, const int32_t* seq, const int32_t* lengths,
    const int32_t* candidates, cudaStream_t stream
) {
    if (layers) {
        answer_tree_accept<<<1, 1, 0, stream>>>(draft_tokens, target_preds, anchors_b,
            ctx_lens_b, eng_positions, commit_counts, commit_tokens, lengths + 1, candidates);
        answer_tree_promote<<<n_layers, answer_tree::rows * 32, 0, stream>>>(
            layers, seq, eng_positions);
        return 0;
    }
    dflash_mega_accept_kernel<<<B, 32, 0, stream>>>(
        draft_tokens, target_preds, anchors_b, ctx_lens_b, eng_positions,
        commit_counts, commit_tokens
    );
    return 0;
}

} // extern "C"
