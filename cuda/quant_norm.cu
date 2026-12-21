#include "common.cuh"

// The target normalizes each embedding. DFlash2 uses the raw embedding
// as the residual stream and applies its own learned attention norm.
template<bool Normalize>
__global__ void embed_lookup_rmsnorm_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ emb_codes,
    const uint8_t* __restrict__ emb_scales,
    __nv_bfloat16* __restrict__ out,
    int M, int H, float emb_scale, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tok = token_ids[m];
    const int k_chunks64 = H >> 6;
    const uint8_t* w_row = emb_codes + (size_t)tok * (size_t)(H >> 1);
    const size_t rt = (size_t)(tok >> 7);
    const size_t tile_row_base = (rt * (size_t)k_chunks64) << 9;
    const size_t in_tile_row = (size_t)((tok & 31) << 4) + (size_t)(((tok & 127) >> 5) << 2);

    extern __shared__ float smem[];
    // Pass 1: dequantize row into shared memory (6656 * 4 = 26.6 KB) and accumulate sum-of-squares!
    float* row_buf = smem;
    float* red_buf = smem + H;

    float sq = 0.0f;
    // 256 threads, each handles 16-element groups (H/16 = 416 groups)
    const int n_groups = H >> 4;
    for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
        const size_t gt = (size_t)(g >> 2);
        const uint8_t sc_u8 = emb_scales[tile_row_base + (gt << 9) + in_tile_row + (g & 3)];
        const float sc = ue4m3_to_f32(sc_u8) * emb_scale;
        const uint8_t* gp = w_row + (g << 3);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            float2 v = e2m1x2_to_f32x2(gp[b]);
            float a = v.x * sc;
            float c = v.y * sc;
            if constexpr (Normalize) {
                row_buf[g * 16 + b * 2] = a;
                row_buf[g * 16 + b * 2 + 1] = c;
                sq = fmaf(a, a, sq);
                sq = fmaf(c, c, sq);
            } else {
                auto* dst = reinterpret_cast<__nv_bfloat162*>(out + (size_t)m * H);
                dst[g * 8 + b] = __floats2bfloat162_rn(a, c);
            }
        }
    }
    if constexpr (!Normalize) return;
    float total_sq = block_reduce_sum(sq, red_buf);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        inv_rms = rsqrtf(total_sq / (float)H + eps);
    }
    __syncthreads();

    const float ir = inv_rms;
    __nv_bfloat16* dst = out + (size_t)m * (size_t)H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        dst[i] = __float2bfloat16(row_buf[i] * ir);
    }
}

// 2. Vectorized RMSNorm (centered: 1 + w, or uncentered: w) -> BF16 [M, H] (H % 8 == 0)
__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M, int H, float eps, bool centered
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const uint4* xm4 = reinterpret_cast<const uint4*>(x + (size_t)m * (size_t)H);
    const uint4* wm4 = reinterpret_cast<const uint4*>(w);
    uint4* ym4 = reinterpret_cast<uint4*>(y + (size_t)m * (size_t)H);
    const int n4 = H >> 3; // 8 bf16 per uint4 (6656/8 = 832!)

    __shared__ float red[32];
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint4 v = __ldg(&xm4[i]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
    }
    float total_sq = block_reduce_sum(sq, red);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) inv_rms = rsqrtf(total_sq / (float)H + eps);
    __syncthreads();
    const float ir = inv_rms;

    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint4 xv = __ldg(&xm4[i]);
        uint4 wv = __ldg(&wm4[i]);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 outv;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&outv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(xb[j]);
            float2 fw = __bfloat1622float2(wb[j]);
            if (centered) { fw.x += 1.0f; fw.y += 1.0f; }
            ob[j] = __floats2bfloat162_rn(fx.x * ir * fw.x, fx.y * ir * fw.y);
        }
        ym4[i] = outv;
    }
}

// 3. Vectorized Fused Residual Add + Post-Norm (1 + w_post, eps_post) + Next Pre-Norm!
//    Uses 128-bit uint4 loads (8 BF16s per load) with 512 threads => ~2 iterations for H=6656!
__global__ void residual_postnorm_fused_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ w_post,
    const __nv_bfloat16* __restrict__ w_next,
    __nv_bfloat16* __restrict__ y_next,
    int M, int H, float eps_post, float eps_next, bool next_centered
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    uint4* hm4 = reinterpret_cast<uint4*>(h + (size_t)m * (size_t)H);
    const uint4* sm4 = reinterpret_cast<const uint4*>(sub_out + (size_t)m * (size_t)H);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w_post);
    const int n4 = H >> 3;

    __shared__ float red[32];
    __shared__ uint4 s_buf[GLIMMER_HIDDEN >> 3]; // 13.3 KB -> eliminates 2nd global read of BOTH sub_out and h!
    // Step 1: RMS of sub_out (cache sub_out into s_buf!)
    float sq1 = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint4 v = __ldg(&sm4[i]);
        s_buf[i] = v;
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            sq1 = fmaf(f.x, f.x, sq1);
            sq1 = fmaf(f.y, f.y, sq1);
        }
    }
    float total_sq1 = block_reduce_sum(sq1, red);
    __shared__ float ir1;
    if (threadIdx.x == 0) ir1 = rsqrtf(total_sq1 / (float)H + eps_post);
    __syncthreads();
    const float inv1 = ir1;

    // Step 2: h = h + post_norm(sub_out) AND save updated h to s_buf + accumulate sq2!
    float sq2 = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint4 hv = hm4[i];
        uint4 sv = s_buf[i];
        uint4 wp = __ldg(&wp4[i]);
        __nv_bfloat162* hb = reinterpret_cast<__nv_bfloat162*>(&hv);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wp);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(hb[j]);
            float2 fs = __bfloat1622float2(sb[j]);
            float2 fw = __bfloat1622float2(wb[j]);
            float nx = fh.x + fs.x * inv1 * (1.0f + fw.x);
            float ny = fh.y + fs.y * inv1 * (1.0f + fw.y);
            hb[j] = __floats2bfloat162_rn(nx, ny);
            if (w_next) {
                sq2 = fmaf(nx, nx, sq2);
                sq2 = fmaf(ny, ny, sq2);
            }
        }
        hm4[i] = hv;
        s_buf[i] = hv;
    }

    if (w_next && y_next) {
        float total_sq2 = block_reduce_sum(sq2, red);
        __shared__ float ir2;
        if (threadIdx.x == 0) ir2 = rsqrtf(total_sq2 / (float)H + eps_next);
        __syncthreads();
        const float inv2 = ir2;
        const uint4* wn4 = reinterpret_cast<const uint4*>(w_next);
        uint4* ym4 = reinterpret_cast<uint4*>(y_next + (size_t)m * (size_t)H);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            uint4 hv = s_buf[i];
            uint4 wn = __ldg(&wn4[i]);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wn);
            uint4 outv;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&outv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fh = __bfloat1622float2(hb[j]);
                float2 fw = __bfloat1622float2(wb[j]);
                if (next_centered) { fw.x += 1.0f; fw.y += 1.0f; }
                ob[j] = __floats2bfloat162_rn(fh.x * inv2 * fw.x, fh.y * inv2 * fw.y);
            }
            ym4[i] = outv;
        }
    }
}

// 3b. ULTRA-FUSED Residual Add + Post-Norm (1+w_post, 1e-8) + Next Pre-Norm (1+w_next, 1e-5) + NVFP4 QUANTIZATION!
//     Eliminates d_normed write/read AND compute_amax AND separate quantize kernel in ONE shot!
//     Grid: (M_pad), Threads: 512 (or 256). Rows >= M are zero-padded in NVFP4 codes + scales!
__global__ void residual_postnorm_to_nvfp4_kernel(
    __nv_bfloat16* __restrict__ h,               // [M, H] updated in-place (for row < M)
    const __nv_bfloat16* __restrict__ sub_out,   // [M, H]
    const __nv_bfloat16* __restrict__ w_post,    // [H] centered 1+w
    const __nv_bfloat16* __restrict__ w_next,    // [H] centered 1+w (or uncentered if !next_centered)
    uint8_t* __restrict__ codes,                 // [M_pad, H/2]
    uint8_t* __restrict__ scales,                // swizzled [align128(M_pad) * H/16]
    __nv_bfloat16* __restrict__ tap_out,         // optional [M, H] inline tap copy (nullptr to skip)
    int M, int M_pad, int H,
    float eps_post, float eps_next, int next_centered, float act_scale
) {
    const int row = blockIdx.x;
    if (row >= M_pad) return;
    const int n_groups = H >> 4;   // 6656 / 16 = 416
    const int k_chunks64 = H >> 6; // 6656 / 64 = 104
    uint8_t* c_row = codes + (size_t)row * (size_t)(H >> 1);

    if (row >= M) {
        for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
            *reinterpret_cast<uint64_t*>(c_row + g * 8) = 0ull;
            scales[nvfp4_scale_offset(row, g, k_chunks64)] = 0;
        }
        return;
    }

    uint4* hm4 = reinterpret_cast<uint4*>(h + (size_t)row * (size_t)H);
    uint4* tap4 = tap_out ? reinterpret_cast<uint4*>(tap_out + (size_t)row * (size_t)H) : nullptr;
    const uint4* sm4 = reinterpret_cast<const uint4*>(sub_out + (size_t)row * (size_t)H);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w_post);
    const int n4 = H >> 3;

    __shared__ float red[32];
    __shared__ uint4 s_buf[GLIMMER_HIDDEN >> 3]; // 13.3 KB -> single global read of sub_out & h!
    float sq1 = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint4 v = __ldg(&sm4[i]);
        s_buf[i] = v;
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            sq1 = fmaf(f.x, f.x, sq1);
            sq1 = fmaf(f.y, f.y, sq1);
        }
    }
    float total_sq1 = block_reduce_sum(sq1, red);
    __shared__ float ir1;
    if (threadIdx.x == 0) ir1 = rsqrtf(total_sq1 / (float)H + eps_post);
    __syncthreads();
    const float inv1 = ir1;

    // Update h in-place, save to s_buf (and inline tap_out!), AND accumulate sq2 for next pre-norm
    float sq2 = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint4 hv = hm4[i];
        uint4 sv = s_buf[i];
        uint4 wp = __ldg(&wp4[i]);
        __nv_bfloat162* hb = reinterpret_cast<__nv_bfloat162*>(&hv);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wp);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(hb[j]);
            float2 fs = __bfloat1622float2(sb[j]);
            float2 fw = __bfloat1622float2(wb[j]);
            float nx = fh.x + fs.x * inv1 * (1.0f + fw.x);
            float ny = fh.y + fs.y * inv1 * (1.0f + fw.y);
            hb[j] = __floats2bfloat162_rn(nx, ny);
            sq2 = fmaf(nx, nx, sq2);
            sq2 = fmaf(ny, ny, sq2);
        }
        hm4[i] = hv;
        if (tap4) tap4[i] = hv;
        s_buf[i] = hv;
    }
    float total_sq2 = block_reduce_sum(sq2, red);
    __shared__ float ir2;
    if (threadIdx.x == 0) ir2 = rsqrtf(total_sq2 / (float)H + eps_next);
    __syncthreads();
    const float inv2 = ir2;
    const float inv_tscale = 1.0f / (6.0f * act_scale);
    const uint4* wn4 = reinterpret_cast<const uint4*>(w_next);

    // Quantize groups of 16 elements directly from s_buf (ZERO global h re-read!) + packed uint64_t code store!
    for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
        uint4 h0 = s_buf[g * 2];
        uint4 h1 = s_buf[g * 2 + 1];
        uint4 w0 = __ldg(&wn4[g * 2]);
        uint4 w1 = __ldg(&wn4[g * 2 + 1]);
        const __nv_bfloat162* hb0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
        const __nv_bfloat162* hb1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
        const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&w1);

        float vals[16];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh0 = __bfloat1622float2(hb0[j]);
            float2 fw0 = __bfloat1622float2(wb0[j]);
            if (next_centered) { fw0.x += 1.0f; fw0.y += 1.0f; }
            vals[2 * j]     = fh0.x * inv2 * fw0.x;
            vals[2 * j + 1] = fh0.y * inv2 * fw0.y;
            amax = fmaxf(amax, fmaxf(fabsf(vals[2 * j]), fabsf(vals[2 * j + 1])));

            float2 fh1 = __bfloat1622float2(hb1[j]);
            float2 fw1 = __bfloat1622float2(wb1[j]);
            if (next_centered) { fw1.x += 1.0f; fw1.y += 1.0f; }
            vals[8 + 2 * j]     = fh1.x * inv2 * fw1.x;
            vals[8 + 2 * j + 1] = fh1.y * inv2 * fw1.y;
            amax = fmaxf(amax, fmaxf(fabsf(vals[8 + 2 * j]), fabsf(vals[8 + 2 * j + 1])));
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

// 3c. FUSED Attention Gate (attn_out * sigmoid(gate)) directly into NVFP4 codes + swizzled scales!
__global__ void attn_gate_mul_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ attn_out, // [M, 4096]
    const __nv_bfloat16* __restrict__ qgkv,     // [M, 8704]
    uint8_t* __restrict__ codes,                // [M_pad, 2048]
    uint8_t* __restrict__ scales,               // swizzled
    int M, int M_pad, float act_scale
) {
    const int row = blockIdx.x;
    if (row >= M_pad) return;
    const int n_groups = GLIMMER_Q_DIM >> 4;   // 256
    const int k_chunks64 = GLIMMER_Q_DIM >> 6; // 64
    const int g_start = blockIdx.y * 128;
    const int g_end = min(n_groups, g_start + 128);
    uint8_t* c_row = codes + (size_t)row * (size_t)(GLIMMER_Q_DIM >> 1);

    if (row >= M) {
        for (int g = g_start + threadIdx.x; g < g_end; g += blockDim.x) {
            *reinterpret_cast<uint64_t*>(c_row + g * 8) = 0ull;
            scales[nvfp4_scale_offset(row, g, k_chunks64)] = 0;
        }
        return;
    }

    const uint4* a4 = reinterpret_cast<const uint4*>(attn_out + (size_t)row * GLIMMER_Q_DIM);
    const uint4* g4 = reinterpret_cast<const uint4*>(qgkv + (size_t)row * GLIMMER_QGKV_DIM + GLIMMER_Q_DIM);
    const float inv_tscale = 1.0f / (6.0f * act_scale);

    for (int g = g_start + threadIdx.x; g < g_end; g += blockDim.x) {
        uint4 av0 = __ldg(&a4[g * 2]), av1 = __ldg(&a4[g * 2 + 1]);
        uint4 gv0 = __ldg(&g4[g * 2]), gv1 = __ldg(&g4[g * 2 + 1]);
        const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
        const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
        const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&gv0);
        const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&gv1);

        float vals[16];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa0 = __bfloat1622float2(ab0[j]), fg0 = __bfloat1622float2(gb0[j]);
            vals[2 * j]     = fa0.x / (1.0f + __expf(-fg0.x));
            vals[2 * j + 1] = fa0.y / (1.0f + __expf(-fg0.y));
            amax = fmaxf(amax, fmaxf(fabsf(vals[2 * j]), fabsf(vals[2 * j + 1])));

            float2 fa1 = __bfloat1622float2(ab1[j]), fg1 = __bfloat1622float2(gb1[j]);
            vals[8 + 2 * j]     = fa1.x / (1.0f + __expf(-fg1.x));
            vals[8 + 2 * j + 1] = fa1.y / (1.0f + __expf(-fg1.y));
            amax = fmaxf(amax, fmaxf(fabsf(vals[8 + 2 * j]), fabsf(vals[8 + 2 * j + 1])));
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

// 4. Quantize BF16 [M, K] -> NVFP4_PLANES (E2M1 codes [M_pad, K/2] + swizzled 128x4 UE4M3 scales)
//    with a single tensor scale `act_scale` (so dequantized value = e2m1 * ue4m3 * act_scale).
//    Also zero-pads rows M..M_pad-1 so cublasLt padded GEMMs produce exact results!
//    If compute_per_tensor_scale is true, computes global amax / (6*448) into d_act_scale first.
__global__ void compute_amax_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    size_t total_elems,
    float* __restrict__ d_amax
) {
    __shared__ float red[32];
    float mx = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total_elems; i += (size_t)gridDim.x * blockDim.x) {
        mx = fmaxf(mx, fabsf(__bfloat162float(x[i])));
    }
    mx = block_reduce_max(mx, red);
    if (threadIdx.x == 0) {
        atomicMax(reinterpret_cast<int*>(d_amax), __float_as_int(mx)); // safe since mx >= 0
    }
}

__global__ void quantize_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x, // [M, K]
    uint8_t* __restrict__ codes,         // [M_pad, K/2]
    uint8_t* __restrict__ scales,        // swizzled [align128(M_pad) * K/16]
    int M, int M_pad, int K,
    float static_scale,                  // if > 0, use this; else use *d_amax / (6*448)
    float w_tensor_scale,                // weight_scale_2 to multiply into *d_out_alpha
    const float* __restrict__ d_amax,
    float* __restrict__ d_out_alpha      // optional: writes tensor_scale * w_tensor_scale
) {
    float tensor_scale = static_scale;
    if (tensor_scale <= 0.0f) {
        float am = d_amax ? *d_amax : 1.0f;
        tensor_scale = fmaxf(am / (6.0f * 448.0f), 1e-12f);
    }
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && d_out_alpha) {
        *d_out_alpha = tensor_scale * w_tensor_scale;
    }

    const int n_groups_per_row = K >> 4;
    const int k_chunks64 = K >> 6;
    const int row = blockIdx.x;
    if (row >= M_pad) return;

    const int g_per_blk = (n_groups_per_row + gridDim.y - 1) / gridDim.y;
    const int g_start = blockIdx.y * g_per_blk;
    const int g_end = min(n_groups_per_row, g_start + g_per_blk);

    if (row >= M) {
        // Zero-pad extra rows (needed for M_pad=64 cublasLt fast path)
        uint8_t* c_row = codes + (size_t)row * (size_t)(K >> 1);
        for (int g = g_start + threadIdx.x; g < g_end; g += blockDim.x) {
            *reinterpret_cast<uint64_t*>(c_row + g * 8) = 0ull;
            scales[nvfp4_scale_offset(row, g, k_chunks64)] = 0;
        }
        return;
    }

    const float inv_tscale = 1.0f / (6.0f * tensor_scale);
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)row * (size_t)K);
    uint8_t* c_row = codes + (size_t)row * (size_t)(K >> 1);

    for (int g = g_start + threadIdx.x; g < g_end; g += blockDim.x) {
        uint4 v0 = __ldg(&x4[g * 2]);
        uint4 v1 = __ldg(&x4[g * 2 + 1]);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        float vals[16];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]);
            vals[2 * j] = f0.x; vals[2 * j + 1] = f0.y;
            amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            float2 f1 = __bfloat1622float2(b1[j]);
            vals[8 + 2 * j] = f1.x; vals[8 + 2 * j + 1] = f1.y;
            amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        }
        uint8_t sc_u8 = f32_to_ue4m3(amax * inv_tscale);
        float sc_eff = ue4m3_to_f32(sc_u8) * tensor_scale;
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

// 5. FUSED SwiGLU on stacked gate_up [M, 2*FF] -> BF16 [M, FF] OR directly NVFP4_PLANES!
//    gate = gate_up[m, 0..FF-1], up = gate_up[m, FF..2*FF-1]
//    out = (gate / (1 + exp(-gate))) * up
__global__ void swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [M, 2*FF]
    __nv_bfloat16* __restrict__ out,           // [M, FF]
    int M, int FF
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int n4 = FF >> 3;
    const uint4* g4 = reinterpret_cast<const uint4*>(gate_up + (size_t)row * (size_t)(2 * FF));
    const uint4* u4 = reinterpret_cast<const uint4*>(gate_up + (size_t)row * (size_t)(2 * FF) + FF);
    uint4* dst4 = reinterpret_cast<uint4*>(out + (size_t)row * (size_t)FF);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint4 gv = __ldg(&g4[i]);
        uint4 uv = __ldg(&u4[i]);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = __bfloat1622float2(gb[j]);
            float2 fu = __bfloat1622float2(ub[j]);
            ob[j] = __floats2bfloat162_rn((fg.x / (1.0f + __expf(-fg.x))) * fu.x,
                                          (fg.y / (1.0f + __expf(-fg.y))) * fu.y);
        }
        dst4[i] = ov;
    }
}

__global__ void swiglu_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [M, 2*FF]
    uint8_t* __restrict__ codes,               // [M_pad, FF/2]
    uint8_t* __restrict__ scales,              // swizzled
    int M, int M_pad, int FF,
    float static_scale
) {
    const int row = blockIdx.x;
    if (row >= M_pad) return;
    const int n_groups = FF >> 4;
    const int k_chunks64 = FF >> 6;
    const int g_per_blk = (n_groups + gridDim.y - 1) / gridDim.y;
    const int g_start = blockIdx.y * g_per_blk;
    const int g_end = min(n_groups, g_start + g_per_blk);
    uint8_t* c_row = codes + (size_t)row * (size_t)(FF >> 1);

    if (row >= M) {
        for (int g = g_start + threadIdx.x; g < g_end; g += blockDim.x) {
            *reinterpret_cast<uint64_t*>(c_row + g * 8) = 0ull;
            scales[nvfp4_scale_offset(row, g, k_chunks64)] = 0;
        }
        return;
    }

    const uint4* g4 = reinterpret_cast<const uint4*>(gate_up + (size_t)row * (size_t)(2 * FF));
    const uint4* u4 = reinterpret_cast<const uint4*>(gate_up + (size_t)row * (size_t)(2 * FF) + FF);
    const float inv_tscale = 1.0f / (6.0f * static_scale);

    for (int g = g_start + threadIdx.x; g < g_end; g += blockDim.x) {
        uint4 gv0 = __ldg(&g4[g * 2]), gv1 = __ldg(&g4[g * 2 + 1]);
        uint4 uv0 = __ldg(&u4[g * 2]), uv1 = __ldg(&u4[g * 2 + 1]);
        const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&gv0);
        const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&gv1);
        const __nv_bfloat162* ub0 = reinterpret_cast<const __nv_bfloat162*>(&uv0);
        const __nv_bfloat162* ub1 = reinterpret_cast<const __nv_bfloat162*>(&uv1);

        float vals[16];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg0 = __bfloat1622float2(gb0[j]), fu0 = __bfloat1622float2(ub0[j]);
            vals[2 * j]     = (fg0.x / (1.0f + __expf(-fg0.x))) * fu0.x;
            vals[2 * j + 1] = (fg0.y / (1.0f + __expf(-fg0.y))) * fu0.y;
            amax = fmaxf(amax, fmaxf(fabsf(vals[2 * j]), fabsf(vals[2 * j + 1])));

            float2 fg1 = __bfloat1622float2(gb1[j]), fu1 = __bfloat1622float2(ub1[j]);
            vals[8 + 2 * j]     = (fg1.x / (1.0f + __expf(-fg1.x))) * fu1.x;
            vals[8 + 2 * j + 1] = (fg1.y / (1.0f + __expf(-fg1.y))) * fu1.y;
            amax = fmaxf(amax, fmaxf(fabsf(vals[8 + 2 * j]), fabsf(vals[8 + 2 * j + 1])));
        }
        uint8_t sc_u8 = f32_to_ue4m3(amax * inv_tscale);
        float sc_eff = ue4m3_to_f32(sc_u8) * static_scale;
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

// 6. Fused Attention Output Gate: out[m, i] = attn_out[m, i] * sigmoid(gate[m, i])
//    where gate is located at qgkv[m, 4096 + i]!
__global__ void attn_gate_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ attn_out, // [M, 4096]
    const __nv_bfloat16* __restrict__ qgkv,     // [M, 8704]
    __nv_bfloat16* __restrict__ out,            // [M, 4096]
    int M
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int n4 = GLIMMER_Q_DIM >> 3;
    const uint4* a4 = reinterpret_cast<const uint4*>(attn_out + (size_t)row * GLIMMER_Q_DIM);
    const uint4* g4 = reinterpret_cast<const uint4*>(qgkv + (size_t)row * GLIMMER_QGKV_DIM + GLIMMER_Q_DIM);
    uint4* dst4 = reinterpret_cast<uint4*>(out + (size_t)row * GLIMMER_Q_DIM);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint4 av = __ldg(&a4[i]);
        uint4 gv = __ldg(&g4[i]);
        const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = __bfloat1622float2(ab[j]);
            float2 fg = __bfloat1622float2(gb[j]);
            ob[j] = __floats2bfloat162_rn(fa.x / (1.0f + __expf(-fg.x)),
                                          fa.y / (1.0f + __expf(-fg.y)));
        }
        dst4[i] = ov;
    }
}

// 7. Fused Logit Softcap + Argmax (for greedy verification & fast decode!)
//    logits_bf16: [M, VOCAB_PAD], we only consider 0..VOCAB-1 (202048).
__global__ void logits_softcap_argmax_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16,
    int32_t* __restrict__ out_tokens,
    float* __restrict__ out_max_logits, // optional [M]
    int M, int vocab, int vocab_stride,
    float output_mult, float softcap
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* row = logits_bf16 + (size_t)m * (size_t)vocab_stride;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    const int n4 = vocab >> 3; // 202048 is an exact multiple of 8!

    float best_val = -1e38f;
    int best_idx = 0;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint4 v = __ldg(&row4[i]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        int base = i << 3;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            if (f.x > best_val) { best_val = f.x; best_idx = base + 2 * j; }
            if (f.y > best_val) { best_val = f.y; best_idx = base + 2 * j + 1; }
        }
    }

    // Warp reduce argmax
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_val, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }

    __shared__ float s_val[32];
    __shared__ int s_idx[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) { s_val[wid] = best_val; s_idx[wid] = best_idx; }
    __syncthreads();

    if (wid == 0) {
        best_val = (lane < nwarps) ? s_val[lane] : -1e38f;
        best_idx = (lane < nwarps) ? s_idx[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_val, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, best_idx, off);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0) {
            out_tokens[m] = best_idx;
            if (out_max_logits) {
                float scaled = best_val * output_mult;
                out_max_logits[m] = (softcap > 0.0f) ? (softcap * tanhf(scaled / softcap)) : scaled;
            }
        }
    }
}

extern "C" {

int glimmer_embed_lookup_rmsnorm(
    const int32_t* token_ids, const void* emb_codes, const void* emb_scales,
    void* out_bf16, int M, int H, float emb_scale, float eps, cudaStream_t stream
) {
    size_t smem = (size_t)(H + 32) * sizeof(float);
    embed_lookup_rmsnorm_kernel<true><<<M, 256, smem, stream>>>(
        token_ids,
        reinterpret_cast<const uint8_t*>(emb_codes),
        reinterpret_cast<const uint8_t*>(emb_scales),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        M, H, emb_scale, eps
    );
    return 0;
}

int glimmer_draft_embed(
    const int32_t* token_ids, const void* emb_codes, const void* emb_scales,
    void* out_bf16, int M, int H, float emb_scale, cudaStream_t stream
) {
    embed_lookup_rmsnorm_kernel<false><<<M, 256, 0, stream>>>(
        token_ids, static_cast<const uint8_t*>(emb_codes),
        static_cast<const uint8_t*>(emb_scales), static_cast<__nv_bfloat16*>(out_bf16),
        M, H, emb_scale, 0.0f
    );
    return 0;
}

int glimmer_rmsnorm_bf16(
    const void* x, const void* w, void* y,
    int M, int H, float eps, int centered, cudaStream_t stream
) {
    rmsnorm_bf16_kernel<<<M, 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(w),
        reinterpret_cast<__nv_bfloat16*>(y),
        M, H, eps, centered != 0
    );
    return 0;
}

int glimmer_residual_postnorm_fused(
    void* h, const void* sub_out, const void* w_post,
    const void* w_next, void* y_next,
    int M, int H, float eps_post, float eps_next, int next_centered, cudaStream_t stream
) {
    residual_postnorm_fused_kernel<<<M, 512, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(h),
        reinterpret_cast<const __nv_bfloat16*>(sub_out),
        reinterpret_cast<const __nv_bfloat16*>(w_post),
        reinterpret_cast<const __nv_bfloat16*>(w_next),
        reinterpret_cast<__nv_bfloat16*>(y_next),
        M, H, eps_post, eps_next, next_centered != 0
    );
    return 0;
}

int glimmer_residual_postnorm_to_nvfp4(
    void* h, const void* sub_out, const void* w_post, const void* w_next,
    void* codes, void* scales, void* tap_out,
    int M, int M_pad, int H, float eps_post, float eps_next, int next_centered, float act_scale,
    cudaStream_t stream
) {
    residual_postnorm_to_nvfp4_kernel<<<M_pad, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(h),
        reinterpret_cast<const __nv_bfloat16*>(sub_out),
        reinterpret_cast<const __nv_bfloat16*>(w_post),
        reinterpret_cast<const __nv_bfloat16*>(w_next),
        reinterpret_cast<uint8_t*>(codes),
        reinterpret_cast<uint8_t*>(scales),
        reinterpret_cast<__nv_bfloat16*>(tap_out),
        M, M_pad, H, eps_post, eps_next, next_centered, act_scale
    );
    return 0;
}

int glimmer_attn_gate_mul_to_nvfp4(
    const void* attn_out, const void* qgkv, void* codes, void* scales,
    int M, int M_pad, float act_scale, cudaStream_t stream
) {
    dim3 grid(M_pad, 2);
    attn_gate_mul_to_nvfp4_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn_out),
        reinterpret_cast<const __nv_bfloat16*>(qgkv),
        reinterpret_cast<uint8_t*>(codes),
        reinterpret_cast<uint8_t*>(scales),
        M, M_pad, act_scale
    );
    return 0;
}

int glimmer_quantize_bf16_to_nvfp4(
    const void* x_bf16, void* codes, void* scales,
    int M, int M_pad, int K,
    float static_scale, float w_tensor_scale, float* d_amax_scratch, float* d_out_alpha,
    cudaStream_t stream
) {
    if (static_scale <= 0.0f) {
        cudaMemsetAsync(d_amax_scratch, 0, sizeof(float), stream);
        size_t total = (size_t)M * (size_t)K;
        int blks = (int)((total + 255) / 256);
        if (blks > 512) blks = 512;
        compute_amax_bf16_kernel<<<blks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), total, d_amax_scratch
        );
    }
    int gy = (M_pad <= 64) ? 4 : 1;
    dim3 grid(M_pad, gy);
    quantize_bf16_to_nvfp4_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<uint8_t*>(codes),
        reinterpret_cast<uint8_t*>(scales),
        M, M_pad, K, static_scale, w_tensor_scale, d_amax_scratch, d_out_alpha
    );
    return 0;
}

int glimmer_swiglu_bf16(const void* gate_up, void* out, int M, int FF, cudaStream_t stream) {
    swiglu_bf16_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_up),
        reinterpret_cast<__nv_bfloat16*>(out),
        M, FF
    );
    return 0;
}

int glimmer_swiglu_to_nvfp4(
    const void* gate_up, void* codes, void* scales,
    int M, int M_pad, int FF, float static_scale, cudaStream_t stream
) {
    int gy = (M_pad <= 128) ? 8 : 2;
    dim3 grid(M_pad, gy);
    swiglu_to_nvfp4_kernel<<<grid, 160, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_up),
        reinterpret_cast<uint8_t*>(codes),
        reinterpret_cast<uint8_t*>(scales),
        M, M_pad, FF, static_scale
    );
    return 0;
}

int glimmer_attn_gate_mul_bf16(const void* attn_out, const void* qgkv, void* out, int M, cudaStream_t stream) {
    attn_gate_mul_bf16_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn_out),
        reinterpret_cast<const __nv_bfloat16*>(qgkv),
        reinterpret_cast<__nv_bfloat16*>(out),
        M
    );
    return 0;
}

int glimmer_logits_softcap_argmax(
    const void* logits_bf16, int32_t* out_tokens, float* out_max_logits,
    int M, int vocab, int vocab_stride, float output_mult, float softcap, cudaStream_t stream
) {
    logits_softcap_argmax_kernel<<<M, 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_bf16),
        out_tokens, out_max_logits, M, vocab, vocab_stride, output_mult, softcap
    );
    return 0;
}

} // extern "C"
