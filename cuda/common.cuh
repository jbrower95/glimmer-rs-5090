#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include <cstdio>
#include <cmath>

// Muse Glimmer 1.5 30B exact constants
constexpr int GLIMMER_LAYERS = 52;
constexpr int GLIMMER_HIDDEN = 6656;
constexpr int GLIMMER_FFN = 19968;
constexpr int GLIMMER_VOCAB = 202048;
constexpr int GLIMMER_VOCAB_PAD = 202112; // padded to multiple of 128
constexpr int GLIMMER_N_HEADS = 32;
constexpr int GLIMMER_N_KV_HEADS = 2;
constexpr int GLIMMER_HEAD_DIM = 128;
constexpr int GLIMMER_Q_DIM = GLIMMER_N_HEADS * GLIMMER_HEAD_DIM;     // 4096
constexpr int GLIMMER_KV_DIM = GLIMMER_N_KV_HEADS * GLIMMER_HEAD_DIM; // 256
constexpr int GLIMMER_QGKV_DIM = 4096 + 4096 + 256 + 256;             // 8704
constexpr int GLIMMER_SLIDING_WINDOW = 2048;
constexpr float GLIMMER_RMS_EPS = 1e-5f;
constexpr float GLIMMER_POST_NORM_EPS = 1e-8f;
constexpr float GLIMMER_Q_SCALE = 3.869999885559082f;
constexpr float GLIMMER_ROPE_THETA = 500000.0f;
constexpr float GLIMMER_OUTPUT_MULT = 0.1961161345243454f;
constexpr float GLIMMER_SOFTCAP = 20.0f;

// DFlash2 drafter exact constants
constexpr int DFLASH_LAYERS = 5;
constexpr int DFLASH_BLOCK_SIZE = 16;
constexpr int DFLASH_MASK_TOKEN = 201818;
constexpr int DFLASH_N_HEADS = 32;
constexpr int DFLASH_N_KV_HEADS = 8;
constexpr int DFLASH_HEAD_DIM = 128;
constexpr int DFLASH_FFN = 19968;
constexpr int DFLASH_CONV_K = 2;
constexpr int DFLASH_CONV_GROUP = 16;
constexpr int DFLASH_CONV_NUM_GROUPS = GLIMMER_HIDDEN / DFLASH_CONV_GROUP; // 416
constexpr int DFLASH_SEL_RANK = 256;
constexpr int DFLASH_SEL_TOPK = 16;
constexpr int DFLASH_WINDOW = 2048;

__device__ __host__ __forceinline__ bool is_global_layer(int layer) {
    return (layer & 3) == 3; // layers 3, 7, 11, ..., 51
}

// NVFP4_PLANES scale tile byte offset:
// Matrix has N rows (multiple of 128) and K cols (multiple of 64).
// Scale plane has N * (K / 16) bytes organized in 128-row x 4-group (512-byte) tiles,
// tile (rt = r/128, gt = g/4) stored row-block major: tile_idx = rt * (K/64) + gt.
// Inside tile: (r % 32) * 16 + ((r % 128) / 32) * 4 + (g % 4).
__device__ __host__ __forceinline__ size_t nvfp4_scale_offset(int r, int g, int k_groups_div4) {
    const size_t rt = (size_t)(r >> 7);
    const size_t gt = (size_t)(g >> 2);
    const size_t tile = rt * (size_t)k_groups_div4 + gt;
    const size_t in_tile = (size_t)((r & 31) << 4) + (size_t)(((r & 127) >> 5) << 2) + (size_t)(g & 3);
    return (tile << 9) + in_tile;
}

// UE4M3 (unsigned/non-negative E4M3FN byte 0..126) -> float32.
__device__ __forceinline__ float ue4m3_to_f32(uint8_t u) {
    return __half2float(__nv_cvt_fp8_to_halfraw(u, __NV_E4M3));
}

// Convert 2 packed UE4M3 bytes (low byte, high byte) -> half2 using sm_120 hardware cvt!
__device__ __forceinline__ __half2 ue4m3x2_to_f16x2(uint16_t packed) {
    __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    return *reinterpret_cast<__half2*>(&raw);
}

// Convert 4 packed UE4M3 bytes -> two half2
__device__ __forceinline__ void ue4m3x4_to_f16x2(uint32_t packed, __half2& lo, __half2& hi) {
    lo = ue4m3x2_to_f16x2((uint16_t)(packed & 0xFFFFu));
    hi = ue4m3x2_to_f16x2((uint16_t)(packed >> 16));
}

// Convert 2 packed E2M1 nibbles -> half2 using native Blackwell sm_120 hardware cvt!
__device__ __forceinline__ __half2 e2m1x2_to_f16x2(uint8_t byte_val) {
    __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2(byte_val, __NV_E2M1);
    return *reinterpret_cast<__half2*>(&raw);
}

// Convert 2 packed E2M1 nibbles -> float2
__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint8_t byte_val) {
    return __half22float2(e2m1x2_to_f16x2(byte_val));
}

// PTX 9.2 Blackwell sm_120a native 8x E2M1 (uint32_t) -> 4x __nv_bfloat162 in 5 instructions (zero shifts/masks!)
__device__ __forceinline__ void e2m1x8_to_bf16x2x4(
    uint32_t packed4,
    __nv_bfloat162& out0, __nv_bfloat162& out1, __nv_bfloat162& out2, __nv_bfloat162& out3
) {
    uint32_t r0, r1, r2, r3;
    asm volatile(
        "{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.bf16x2.e2m1x2 %3, b3; }\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(packed4)
    );
    out0 = *reinterpret_cast<__nv_bfloat162*>(&r0);
    out1 = *reinterpret_cast<__nv_bfloat162*>(&r1);
    out2 = *reinterpret_cast<__nv_bfloat162*>(&r2);
    out3 = *reinterpret_cast<__nv_bfloat162*>(&r3);
}

// Fast E2M1 rounding of 2 floats -> packed uint8_t using native Blackwell sm_120 hardware cvt!
__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float a, float b) {
    return (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
}

// Fast UE4M3 rounding of float >= 0 -> uint8_t using native Blackwell sm_120 PTX!
__device__ __forceinline__ uint8_t f32_to_ue4m3(float x) {
    x = fminf(fmaxf(x, 0.0f), 448.0f);
    return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < nwarps) ? smem[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < nwarps) ? smem[lane] : -1e38f;
    if (wid == 0) val = warp_reduce_max(val);
    return val;
}

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)err__, cudaGetErrorString(err__), __FILE__, __LINE__); \
        return (int)err__; \
    } \
} while (0)
