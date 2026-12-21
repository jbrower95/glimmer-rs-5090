#include "common.cuh"
#include <mutex>

// ============================================================================
// Experiment 3: Exact-M (1 <= M <= 16) Native Blackwell sm_120a NVFP4
// Tensor Core GEMM (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`)
//
// Computes:
//   Y[M, N] (BF16 row-major) = beta * Y[M, N]
//                            + alpha * (A[M, K] (NVFP4) @ W[N, K]^T (NVFP4))
//
// Exact NVFP4_PLANES tensor formats (matching nvfp4_cublas.cu / common.cuh):
//   - W_codes  : [N, K/2] row-major uint8_t (low nibble = even k, high = odd k)
//   - W_scales : swizzled 128x4 512-byte UE4M3 tiles (CUBLASLT VEC16_UE4M3)
//   - A_codes  : [M_pad, K/2] row-major uint8_t (only first M rows read!)
//   - A_scales : swizzled 128x4 512-byte UE4M3 tiles (nvfp4_scale_offset(m, g, K/64))
//   - Y_bf16   : [M, N] row-major __nv_bfloat16
//
// Architecture & PTX 9.2 mapping:
//   - Weights W are MMA Operand A (16 output rows n x 64 cols k, row-major).
//   - Activations A are MMA Operand B (8 batch rows m x 64 cols k -> 64x8 col-major).
//   - For 1 <= M <= 8  (M_TILES=1): ONE m16n8k64 handles ALL M batch rows!
//   - For 9 <= M <= 16 (M_TILES=2): TWO m16n8k64 reuse the EXACT SAME W tile!
//   - Macro-tile BK = 256 (128 bytes/row = 1 exact GDDR7 cacheline per 8 threads).
//   - 3-stage cp.async.cg.shared.global software pipeline with XOR 16B swizzle
//     (c16 ^ (row & 7)) for 0 bank conflicts on both cp.async and ldmatrix.x4/.x2.
//   - Prefetches W_scales & A_scales via __ldg before cp.async.wait_group so
//     scale latency overlaps completely with weight transfer.
//   - Supports BN = 32 (2 warps, 64 threads) and BN = 64 (4 warps, 128 threads),
//     plus optional Split-K (split_k=1 direct BF16 epilogue; split_k>1 FP32
//     partial workspace + coalesced BF16 reduction kernel).
// ============================================================================

namespace {

// ----------------------------------------------------------------------------
// PTX primitives (Blackwell sm_120a)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr) : "memory"
    );
}

__device__ __forceinline__ void cp_async_cg_16_pred(
    void* smem_ptr, const void* gmem_ptr, int src_size
) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size) : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_IN_FLIGHT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_IN_FLIGHT) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

// Native Blackwell sm_120a NVFP4 block-scaled MMA (16x8x64, scale_vec::4X, UE4M3):
//   - A (16x64 row-major E2M1): a0..a3 per lane via ldmatrix.m8n8.x4
//   - B (64x8  col-major E2M1): b0..b1 per lane via ldmatrix.m8n8.x2
//   - scale_a: uint32_t packing 4 UE4M3 scale bytes (k groups 0..3) for row
//              gid + (lane & 1) * 8; read from lanes (lane & 3) in {0, 1} (bidA=0, tidA=0)
//   - scale_b: uint32_t packing 4 UE4M3 scale bytes (k groups 0..3) for col
//              gid = lane >> 2; read from lane (lane & 3) == 0 (bidB=0, tidB=0)
//   - d0..d3 (16x8 row-major F32):
//       d0 = (gid,     2*tid),   d1 = (gid,     2*tid+1)
//       d2 = (gid + 8, 2*tid),   d3 = (gid + 8, 2*tid+1)
__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t scale_a, uint32_t scale_b
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col."
        "f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %11, %12, %13}, {%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(scale_a), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0)),
          "r"(scale_b), "n"(static_cast<uint16_t>(0)), "n"(static_cast<uint16_t>(0))
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)scale_a; (void)scale_b;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// ----------------------------------------------------------------------------
// Main Exact-M NVFP4 Tensor Core GEMM Kernel
//
// Template parameters:
//   BN      : 32 (2 warps = 64 threads) or 64 (4 warps = 128 threads)
//   M_TILES : 1 (for 1 <= M <= 8) or 2 (for 9 <= M <= 16)
//   SPLIT_K : false -> direct BF16 epilogue to Y_bf16
//             true  -> write FP32 partial sums to workspace [split_k, M, N]
// ----------------------------------------------------------------------------
template <int BN, int M_TILES, bool SPLIT_K>
__global__ void __launch_bounds__((BN / 16) * 32, (BN == 32) ? 5 : 3)
nvfp4_m16_tc_gemm_kernel(
    const uint8_t* __restrict__ W_codes,
    const uint8_t* __restrict__ W_scales,
    const uint8_t* __restrict__ A_codes,
    const uint8_t* __restrict__ A_scales,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ partial_f32,
    int M,
    int N,
    int K,
    int split_k,
    float alpha,
    const float* __restrict__ d_alpha,
    float beta
) {
    static_assert(BN == 32 || BN == 64, "BN must be 32 or 64");
    static_assert(M_TILES == 1 || M_TILES == 2, "M_TILES must be 1 or 2");

    constexpr int WARPS = BN / 16;
    constexpr int THREADS = WARPS * 32;
    constexpr int BK_BYTES = 128; // BK = 256 elements = 128 bytes/row
    constexpr int STAGES = 3;
    constexpr int A_ROWS = M_TILES * 8;
    constexpr int ROWS_PER_STEP = THREADS / 8; // 8 for BN=32, 16 for BN=64

    const int n_cta = (int)blockIdx.x * BN;
    if (n_cta >= N) return;

    const int split_idx = SPLIT_K ? (int)blockIdx.y : 0;
    const int k_chunks64 = K >> 6;
    const int k_macro = (k_chunks64 + 3) >> 2; // ceil(K / 256)
    const int macro_start = SPLIT_K ? ((k_macro * split_idx) / split_k) : 0;
    const int macro_end   = SPLIT_K ? ((k_macro * (split_idx + 1)) / split_k) : k_macro;
    const int kt_start    = macro_start << 2;
    const int kt_end_raw  = macro_end << 2;
    const int kt_end      = (kt_end_raw < k_chunks64) ? kt_end_raw : k_chunks64;
    const int num_iters   = macro_end - macro_start;
    if (num_iters <= 0) return;

    const int tid_blk = (int)threadIdx.x;
    const int wid = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int gid = lane >> 2;     // 0..7
    const int tid = lane & 3;      // 0..3

    // Shared memory layout: 3 stages of W [BN x 128B] and A [A_ROWS x 128B],
    // reused after the K-loop as FP32 epilogue staging [A_ROWS x (BN + 1)].
    union SharedStorage {
        struct {
            alignas(16) uint8_t W[STAGES][BN * BK_BYTES];
            alignas(16) uint8_t A[STAGES][A_ROWS * BK_BYTES];
        } pipe;
        alignas(16) float out[A_ROWS][BN + 1];
    };
    __shared__ SharedStorage smem;

    const size_t k_bytes_total = (size_t)(K >> 1);
    const int n_warp = n_cta + wid * 16;

    // Precompute cp.async thread coordinates (8 threads per 128B row)
    const int row_tid = tid_blk >> 3; // 0 .. ROWS_PER_STEP - 1
    const int c16 = tid_blk & 7;      // 0 .. 7 (16-byte chunk within 128B row)

    // Precompute W_scales base offset for this lane's MMA scale row:
    //   scale_row = n_warp + gid + (lane & 1) * 8
    // For any k_tile kt (groups 4*kt .. 4*kt+3), the 4 UE4M3 scale bytes are
    // contiguous and 4-byte aligned at W_scales + w_sc_base + (kt << 9).
    const int w_sc_row = n_warp + gid + ((lane & 1) << 3);
    const size_t w_sc_base = (((size_t)(w_sc_row >> 7) * (size_t)k_chunks64) << 9)
                           + (size_t)((w_sc_row & 31) << 4)
                           + (size_t)(((w_sc_row & 127) >> 5) << 2);

    // Precompute A_scales in-tile offsets (for M <= 16: rt == 0 and sub == 0!)
    //   nvfp4_scale_offset(m, 4*kt, k_chunks64) == (kt << 9) + (m << 4)
    const bool a_sc0_valid = (gid < M);
    const bool a_sc1_valid = (M_TILES == 2) && ((gid + 8) < M);
    const size_t a_sc0_off = (size_t)gid << 4;
    const size_t a_sc1_off = (size_t)(gid + 8) << 4;

    // Precompute ldmatrix row coordinates for this lane
    const int ldm_w_row = wid * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
    const int ldm_w_c16_lo = lane >> 4;        // 0 or 1
    const int ldm_a_row_lo = lane & 7;         // 0..7
    const int ldm_a_c16_lo = (lane >> 3) & 1;  // 0 or 1

    // Helper lambda to issue one BK=256 macro-tile copy into `stage`
    auto issue_tile_copy = [&](int stage, int kt_base) {
        const int n_kt = kt_end - kt_base;
        const size_t k_byte_base = (size_t)kt_base << 5; // kt_base * 32 bytes
        const size_t k_byte = k_byte_base + ((size_t)c16 << 4);
        uint8_t* smem_W = smem.pipe.W[stage];
        uint8_t* smem_A = smem.pipe.A[stage];

        if (n_kt >= 4) {
            // Fast path: full 128-byte (256-element) macro-tile (100% of iterations when K % 256 == 0)
            #pragma unroll
            for (int r_step = 0; r_step < BN; r_step += ROWS_PER_STEP) {
                const int r = r_step + row_tid;
                uint8_t* dst = smem_W + r * BK_BYTES + ((c16 ^ (r & 7)) << 4);
                const uint8_t* src = W_codes + (size_t)(n_cta + r) * k_bytes_total + k_byte;
                cp_async_cg_16(dst, src);
            }
            #pragma unroll
            for (int r_step = 0; r_step < A_ROWS; r_step += ROWS_PER_STEP) {
                const int r = r_step + row_tid;
                if (r < A_ROWS) {
                    uint8_t* dst = smem_A + r * BK_BYTES + ((c16 ^ (r & 7)) << 4);
                    const bool ok = (r < M);
                    const uint8_t* src = ok ? (A_codes + (size_t)r * k_bytes_total + k_byte) : A_codes;
                    cp_async_cg_16_pred(dst, src, ok ? 16 : 0);
                }
            }
        } else {
            // Tail macro-tile when K % 256 != 0 (n_kt in {1, 2, 3})
            const bool valid_k = (c16 < (n_kt << 1));
            #pragma unroll
            for (int r_step = 0; r_step < BN; r_step += ROWS_PER_STEP) {
                const int r = r_step + row_tid;
                uint8_t* dst = smem_W + r * BK_BYTES + ((c16 ^ (r & 7)) << 4);
                const uint8_t* src = valid_k
                    ? (W_codes + (size_t)(n_cta + r) * k_bytes_total + k_byte)
                    : W_codes;
                cp_async_cg_16_pred(dst, src, valid_k ? 16 : 0);
            }
            #pragma unroll
            for (int r_step = 0; r_step < A_ROWS; r_step += ROWS_PER_STEP) {
                const int r = r_step + row_tid;
                if (r < A_ROWS) {
                    uint8_t* dst = smem_A + r * BK_BYTES + ((c16 ^ (r & 7)) << 4);
                    const bool ok = valid_k && (r < M);
                    const uint8_t* src = ok ? (A_codes + (size_t)r * k_bytes_total + k_byte) : A_codes;
                    cp_async_cg_16_pred(dst, src, ok ? 16 : 0);
                }
            }
        }
    };

    // Accumulators: M_TILES x 4 FP32 registers per lane
    float acc[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    // Wait for prior PDL producer's outputs before reading A_codes/A_scales
    cudaGridDependencySynchronize();

    // Pipeline prologue: issue first STAGES - 1 = 2 macro-tiles
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_iters) {
            issue_tile_copy(s, kt_start + (s << 2));
        }
        cp_async_commit();
    }

    // Main K-loop (one __syncthreads per BK=256 macro-tile)
    for (int iter = 0; iter < num_iters; ++iter) {
        const int cur_stage = iter % STAGES;
        const int kt_base = kt_start + (iter << 2);
        const int rem_kt = kt_end - kt_base;

        // Prefetch W_scales and A_scales for all 4 k_tiles of `iter` BEFORE
        // waiting on cp.async so scale loads overlap with W/A transfer!
        uint32_t sA[4];
        uint32_t sB0[4];
        uint32_t sB1[4];

        if (rem_kt >= 4) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const size_t kt_off = (size_t)(kt_base + ks) << 9;
                sA[ks]  = __ldg(reinterpret_cast<const uint32_t*>(W_scales + w_sc_base + kt_off));
                sB0[ks] = a_sc0_valid
                    ? __ldg(reinterpret_cast<const uint32_t*>(A_scales + kt_off + a_sc0_off))
                    : 0u;
                if constexpr (M_TILES == 2) {
                    sB1[ks] = a_sc1_valid
                        ? __ldg(reinterpret_cast<const uint32_t*>(A_scales + kt_off + a_sc1_off))
                        : 0u;
                }
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                if (ks < rem_kt) {
                    const size_t kt_off = (size_t)(kt_base + ks) << 9;
                    sA[ks]  = __ldg(reinterpret_cast<const uint32_t*>(W_scales + w_sc_base + kt_off));
                    sB0[ks] = a_sc0_valid
                        ? __ldg(reinterpret_cast<const uint32_t*>(A_scales + kt_off + a_sc0_off))
                        : 0u;
                    if constexpr (M_TILES == 2) {
                        sB1[ks] = a_sc1_valid
                            ? __ldg(reinterpret_cast<const uint32_t*>(A_scales + kt_off + a_sc1_off))
                            : 0u;
                    }
                } else {
                    sA[ks] = 0u;
                    sB0[ks] = 0u;
                    sB1[ks] = 0u;
                }
            }
        }

        // Wait for cur_stage copy to complete (leave at most STAGES-2 = 1 group in flight)
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        // Issue next macro-tile copy into the now-free stage (iter + STAGES - 1) % STAGES
        const int prefetch_iter = iter + (STAGES - 1);
        const int prefetch_stage = prefetch_iter % STAGES;
        if (prefetch_iter < num_iters) {
            issue_tile_copy(prefetch_stage, kt_start + (prefetch_iter << 2));
        }
        cp_async_commit();

        // Compute 4 K64 steps on cur_stage via ldmatrix + native NVFP4 MMA
        const uint8_t* smem_W = smem.pipe.W[cur_stage];
        const uint8_t* smem_A = smem.pipe.A[cur_stage];
        const int n_steps = (rem_kt >= 4) ? 4 : rem_kt;

        if (n_steps == 4) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a0, a1, a2, a3;
                const int w_c16 = (ks << 1) + ldm_w_c16_lo;
                ldmatrix_x4(
                    a0, a1, a2, a3,
                    smem_W + ldm_w_row * BK_BYTES + ((w_c16 ^ (lane & 7)) << 4)
                );

                // Batch rows m = 0..7
                uint32_t b0, b1;
                const int a_c16 = (ks << 1) + ldm_a_c16_lo;
                ldmatrix_x2(
                    b0, b1,
                    smem_A + ldm_a_row_lo * BK_BYTES + ((a_c16 ^ ldm_a_row_lo) << 4)
                );
                mma_m16n8k64_nvfp4(
                    acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                    sA[ks], sB0[ks]
                );

                // Batch rows m = 8..15 (reuses exact same W registers a0..a3 and sA[ks]!)
                if constexpr (M_TILES == 2) {
                    uint32_t b10, b11;
                    ldmatrix_x2(
                        b10, b11,
                        smem_A + (8 + ldm_a_row_lo) * BK_BYTES + ((a_c16 ^ ldm_a_row_lo) << 4)
                    );
                    mma_m16n8k64_nvfp4(
                        acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                        a0, a1, a2, a3, b10, b11,
                        acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                        sA[ks], sB1[ks]
                    );
                }
            }
        } else {
            for (int ks = 0; ks < n_steps; ++ks) {
                uint32_t a0, a1, a2, a3;
                const int w_c16 = (ks << 1) + ldm_w_c16_lo;
                ldmatrix_x4(
                    a0, a1, a2, a3,
                    smem_W + ldm_w_row * BK_BYTES + ((w_c16 ^ (lane & 7)) << 4)
                );

                uint32_t b0, b1;
                const int a_c16 = (ks << 1) + ldm_a_c16_lo;
                ldmatrix_x2(
                    b0, b1,
                    smem_A + ldm_a_row_lo * BK_BYTES + ((a_c16 ^ ldm_a_row_lo) << 4)
                );
                mma_m16n8k64_nvfp4(
                    acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                    sA[ks], sB0[ks]
                );

                if constexpr (M_TILES == 2) {
                    uint32_t b10, b11;
                    ldmatrix_x2(
                        b10, b11,
                        smem_A + (8 + ldm_a_row_lo) * BK_BYTES + ((a_c16 ^ ldm_a_row_lo) << 4)
                    );
                    mma_m16n8k64_nvfp4(
                        acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                        a0, a1, a2, a3, b10, b11,
                        acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                        sA[ks], sB1[ks]
                    );
                }
            }
        }
    }

    // Drain any remaining cp.async commits before reusing smem for epilogue
    cp_async_wait<0>();
    __syncthreads();

    // Stage FP32 accumulators into smem.out[m][n_local] (0 bank conflicts)
    // Remember: MMA row = n (wid*16 + gid [+8]), MMA col = m (mt*8 + 2*tid [+1])
    const int n_w = wid * 16;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 8 + (tid << 1);
        smem.out[m0][n_w + gid]         = acc[mt][0];
        smem.out[m0 + 1][n_w + gid]     = acc[mt][1];
        smem.out[m0][n_w + gid + 8]     = acc[mt][2];
        smem.out[m0 + 1][n_w + gid + 8] = acc[mt][3];
    }
    __syncthreads();

    if constexpr (!SPLIT_K) {
        // Direct coalesced BF16x2 store to Y_bf16[M, N] (no PDL trigger needed since downstream kernels don't use PDL)
        const float alpha_val = d_alpha ? __ldg(d_alpha) : alpha;
        constexpr int PAIRS_PER_ROW = BN / 2;
        const int total_pairs = M * PAIRS_PER_ROW;
        for (int idx = tid_blk; idx < total_pairs; idx += THREADS) {
            const int m = idx / PAIRS_PER_ROW;
            const int n_local = (idx % PAIRS_PER_ROW) << 1;
            const size_t y_off = (size_t)m * (size_t)N + (size_t)(n_cta + n_local);
            float v0 = smem.out[m][n_local]     * alpha_val;
            float v1 = smem.out[m][n_local + 1] * alpha_val;
            if (beta != 0.0f) {
                const __nv_bfloat162 y_old = *reinterpret_cast<const __nv_bfloat162*>(Y_bf16 + y_off);
                const float2 yf = __bfloat1622float2(y_old);
                v0 = fmaf(beta, yf.x, v0);
                v1 = fmaf(beta, yf.y, v1);
            }
            *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + y_off) = __floats2bfloat162_rn(v0, v1);
        }
    } else {
        cudaTriggerProgrammaticLaunchCompletion();
        // Coalesced float4 store to partial_f32[split_idx, M, N]
        float* dst_split = partial_f32 + (size_t)split_idx * (size_t)M * (size_t)N;
        constexpr int VEC4_PER_ROW = BN / 4;
        const int total_vec4 = M * VEC4_PER_ROW;
        for (int idx = tid_blk; idx < total_vec4; idx += THREADS) {
            const int m = idx / VEC4_PER_ROW;
            const int n_local = (idx % VEC4_PER_ROW) << 2;
            const float4 v = make_float4(
                smem.out[m][n_local],
                smem.out[m][n_local + 1],
                smem.out[m][n_local + 2],
                smem.out[m][n_local + 3]
            );
            *reinterpret_cast<float4*>(dst_split + (size_t)m * (size_t)N + n_cta + n_local) = v;
        }
    }
}

// ----------------------------------------------------------------------------
// Coalesced Split-K FP32 -> BF16 Reduction Kernel
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
nvfp4_m16_splitk_reduce_kernel(
    const float* __restrict__ partial_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M,
    int N,
    int split_k,
    float alpha,
    const float* __restrict__ d_alpha,
    float beta
) {
    const int n_pairs = N >> 1;
    const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= M * n_pairs) return;

    const int m = idx / n_pairs;
    const int n_col = (idx % n_pairs) << 1;
    const size_t elem_off = (size_t)m * (size_t)N + (size_t)n_col;
    const size_t split_stride = (size_t)M * (size_t)N;
    cudaGridDependencySynchronize();

    float s0 = 0.0f;
    float s1 = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        const float2 p = *reinterpret_cast<const float2*>(
            partial_f32 + (size_t)s * split_stride + elem_off
        );
        s0 += p.x;
        s1 += p.y;
    }

    const float alpha_val = d_alpha ? __ldg(d_alpha) : alpha;
    float v0 = s0 * alpha_val;
    float v1 = s1 * alpha_val;
    if (beta != 0.0f) {
        const __nv_bfloat162 y_old = *reinterpret_cast<const __nv_bfloat162*>(Y_bf16 + elem_off);
        const float2 yf = __bfloat1622float2(y_old);
        v0 = fmaf(beta, yf.x, v0);
        v1 = fmaf(beta, yf.y, v1);
    }
    *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + elem_off) = __floats2bfloat162_rn(v0, v1);
}

// ----------------------------------------------------------------------------
// Persistent CUDA-Graph-safe Split-K Workspace
// ----------------------------------------------------------------------------
struct SplitKWorkspace {
    float* buf = nullptr;
    size_t bytes = 0;
    std::mutex mu;

    int ensure(size_t need_bytes, cudaStream_t stream) {
        if (need_bytes <= bytes && buf != nullptr) return 0;
        std::lock_guard<std::mutex> lk(mu);
        if (need_bytes <= bytes && buf != nullptr) return 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        if (cap_st != cudaStreamCaptureStatusNone) {
            fprintf(stderr, "nvfp4_m16_tc: Split-K workspace too small during CUDA graph capture "
                            "(need %zu, have %zu); call glimmer_nvfp4_m16_tc_init() beforehand.\n",
                    need_bytes, bytes);
            return -2;
        }
        if (buf) cudaFree(buf);
        // Allocate at least 16 MB so typical M<=16 Split-K shapes never reallocate
        const size_t alloc_bytes = (need_bytes > (16ULL << 20)) ? need_bytes : (16ULL << 20);
        cudaError_t err = cudaMalloc(&buf, alloc_bytes);
        if (err != cudaSuccess) {
            buf = nullptr;
            bytes = 0;
            return (int)err;
        }
        bytes = alloc_bytes;
        return 0;
    }

    ~SplitKWorkspace() {
        if (buf) cudaFree(buf);
    }
};

SplitKWorkspace g_m16_ws;

// Heuristic for optimal Split-K on Blackwell RTX 5090 (170 SMs):
// Target >= ~680 CTAs (~4 CTAs/SM) for latency hiding & low wave quantization,
// while keeping >= 2 BK=256 macro-tiles (512 K) per split and avoiding Split-K
// entirely when N already yields >= 512 CTAs.
int choose_split_k(int N, int K, int bn) {
    const int k_macro = (K + 255) >> 8;
    if (N >= 8704 || k_macro < 4) return 1;
    // Empirically optimal on RTX 5090 (170 SMs) for BN=64:
    // N=6656 (K=6656 or 19968), N=4096, N=1024 all peak at SK=4!
    int sk = (N <= 1024) ? 6 : 4;
    int max_by_k = k_macro >> 1;
    if (max_by_k < 1) max_by_k = 1;
    if (sk > max_by_k) sk = max_by_k;
    return (sk < 1) ? 1 : sk;
}

template <int BN, int M_TILES>
int launch_m16_tc_impl(
    int M, int N, int K,
    const uint8_t* W_codes, const uint8_t* W_scales,
    const uint8_t* A_codes, const uint8_t* A_scales,
    __nv_bfloat16* Y_bf16,
    float alpha, const float* d_alpha, float beta,
    int split_k,
    cudaStream_t stream
) {
    constexpr int THREADS = (BN / 16) * 32;
    const int n_tiles = (N + BN - 1) / BN;
    const int k_macro = (K + 255) >> 8;
    if (split_k > k_macro) split_k = (k_macro > 0) ? k_macro : 1;
    if (split_k < 1) split_k = 1;

    cudaLaunchAttribute pdl_attr[1];
    pdl_attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl_attr[0].val.programmaticStreamSerializationAllowed = 1;

    if (split_k == 1) {
        nvfp4_m16_tc_gemm_kernel<BN, M_TILES, false><<<n_tiles, THREADS, 0, stream>>>(
            W_codes, W_scales, A_codes, A_scales, Y_bf16, nullptr,
            M, N, K, 1, alpha, d_alpha, beta
        );
    } else {
        const size_t need = (size_t)split_k * (size_t)M * (size_t)N * sizeof(float);
        int rc = g_m16_ws.ensure(need, stream);
        if (rc != 0) return rc;

        nvfp4_m16_tc_gemm_kernel<BN, M_TILES, true><<<dim3(n_tiles, split_k, 1), THREADS, 0, stream>>>(
            W_codes, W_scales, A_codes, A_scales, Y_bf16, g_m16_ws.buf,
            M, N, K, split_k, alpha, d_alpha, beta
        );
        const int total_pairs = M * (N >> 1);
        const int red_blocks = (total_pairs + 255) >> 8;
        cudaLaunchConfig_t rcfg{};
        rcfg.gridDim = dim3(red_blocks, 1, 1);
        rcfg.blockDim = dim3(256, 1, 1);
        rcfg.dynamicSmemBytes = 0;
        rcfg.stream = stream;
        rcfg.attrs = pdl_attr;
        rcfg.numAttrs = 1;
        cudaLaunchKernelEx(
            &rcfg, nvfp4_m16_splitk_reduce_kernel,
            g_m16_ws.buf, Y_bf16, M, N, split_k, alpha, d_alpha, beta
        );
    }
    return 0;
}

} // namespace

extern "C" {

// Pre-allocate the persistent Split-K workspace (safe to call before CUDA graph capture).
int glimmer_nvfp4_m16_tc_init() {
    return g_m16_ws.ensure(16ULL << 20, nullptr);
}

// Configurable entrypoint for benchmarking / tuning (bn in {32, 64}, split_k == 0 => auto).
int glimmer_nvfp4_m16_tc_gemm_ex(
    int M, int N, int K,
    const void* W_codes, const void* W_scales,
    const void* A_codes, const void* A_scales,
    void* Y_bf16,
    float alpha, const float* d_alpha, float beta,
    int bn, int split_k,
    cudaStream_t stream
) {
    if (M < 1 || M > 16 || (N & 31) != 0 || (K & 63) != 0) {
        fprintf(stderr, "glimmer_nvfp4_m16_tc_gemm_ex: invalid dims M=%d N=%d K=%d "
                        "(require 1<=M<=16, N%%32==0, K%%64==0)\n", M, N, K);
        return -1;
    }
    if (bn != 32 && bn != 64) bn = 32;
    if (bn == 64 && (N & 63) != 0) bn = 32;
    if (split_k <= 0) split_k = choose_split_k(N, K, bn);

    const auto* Wc = reinterpret_cast<const uint8_t*>(W_codes);
    const auto* Ws = reinterpret_cast<const uint8_t*>(W_scales);
    const auto* Ac = reinterpret_cast<const uint8_t*>(A_codes);
    const auto* As = reinterpret_cast<const uint8_t*>(A_scales);
    auto* Y = reinterpret_cast<__nv_bfloat16*>(Y_bf16);

    if (bn == 64) {
        if (M <= 8) {
            return launch_m16_tc_impl<64, 1>(M, N, K, Wc, Ws, Ac, As, Y, alpha, d_alpha, beta, split_k, stream);
        } else {
            return launch_m16_tc_impl<64, 2>(M, N, K, Wc, Ws, Ac, As, Y, alpha, d_alpha, beta, split_k, stream);
        }
    } else {
        if (M <= 8) {
            return launch_m16_tc_impl<32, 1>(M, N, K, Wc, Ws, Ac, As, Y, alpha, d_alpha, beta, split_k, stream);
        } else {
            return launch_m16_tc_impl<32, 2>(M, N, K, Wc, Ws, Ac, As, Y, alpha, d_alpha, beta, split_k, stream);
        }
    }
}

// Drop-in exact-M NVFP4 Tensor Core GEMM (host alpha, beta).
int glimmer_nvfp4_m16_tc_gemm(
    int M, int N, int K,
    const void* W_codes, const void* W_scales,
    const void* A_codes, const void* A_scales,
    void* Y_bf16,
    float alpha, float beta,
    cudaStream_t stream
) {
    return glimmer_nvfp4_m16_tc_gemm_ex(
        M, N, K, W_codes, W_scales, A_codes, A_scales, Y_bf16,
        alpha, nullptr, beta, 64, 0, stream
    );
}

// Drop-in exact-M NVFP4 Tensor Core GEMM with device-pointer alpha (CUDA-Graph safe!).
int glimmer_nvfp4_m16_tc_gemm_dev_alpha(
    int M, int N, int K,
    const void* W_codes, const void* W_scales,
    const void* A_codes, const void* A_scales,
    void* Y_bf16,
    const float* d_alpha,
    cudaStream_t stream
) {
    return glimmer_nvfp4_m16_tc_gemm_ex(
        M, N, K, W_codes, W_scales, A_codes, A_scales, Y_bf16,
        1.0f, d_alpha, 0.0f, 64, 0, stream
    );
}

} // extern "C"
