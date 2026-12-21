#include "common.cuh"
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Streaming bandwidth test kernel (uint4 read + accumulate)
__global__ void bw_read_kernel(const uint4* __restrict__ src, uint64_t n_vec, float* __restrict__ out) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (uint64_t i = tid; i < n_vec; i += stride) {
        uint4 v = __ldg(&src[i]);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) out[0] = (float)acc;
}

// Streaming copy kernel
__global__ void bw_copy_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, uint64_t n_vec) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n_vec; i += stride) {
        dst[i] = src[i];
    }
}

extern "C" int glimmer_hw_bench() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int mem_clock_khz = 0, bus_width = 0;
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, 0);
    double spec_bw_gbs = 2.0 * (double)mem_clock_khz * 1e3 * ((double)bus_width / 8.0) / 1e9;
    printf("=== RTX 5090 HARDWARE PROBE ===\n");
    printf("Device: %s (SM %d.%d, %d SMs, L2 %.1f MB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1e6);
    printf("Memory: %.2f GiB, bus %d-bit, memClock %.0f MHz => spec BW %.1f GB/s\n",
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), bus_width, mem_clock_khz / 1e3, spec_bw_gbs);

    // 1. Measure GDDR7 read & copy bandwidth on 512 MB buffer
    const size_t bytes = 512ULL << 20;
    const uint64_t n_vec = bytes / sizeof(uint4);
    uint4 *d_a = nullptr, *d_b = nullptr;
    float *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, 16));
    CUDA_CHECK(cudaMemset(d_a, 0x3C, bytes));
    CUDA_CHECK(cudaMemset(d_b, 0x00, bytes));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    int blocks = prop.multiProcessorCount * 16;
    // Warmup
    for (int i = 0; i < 5; ++i) bw_read_kernel<<<blocks, 256>>>(d_a, n_vec, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());

    const int iters = 30;
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) bw_read_kernel<<<blocks, 256>>>(d_a, n_vec, d_out);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    double read_bw = ((double)bytes * iters) / (ms * 1e-3) / 1e9;
    printf("Empirical GDDR7 Read BW (512 MB): %.1f GB/s (%.1f%% of spec)\n", read_bw, 100.0 * read_bw / spec_bw_gbs);

    for (int i = 0; i < 5; ++i) bw_copy_kernel<<<blocks, 256>>>(d_a, d_b, n_vec);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) bw_copy_kernel<<<blocks, 256>>>(d_a, d_b, n_vec);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    double copy_bw = (2.0 * (double)bytes * iters) / (ms * 1e-3) / 1e9;
    printf("Empirical GDDR7 Copy BW (512 MB): %.1f GB/s (%.1f%% of spec)\n", copy_bw, 100.0 * copy_bw / spec_bw_gbs);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);

    // 2. Measure cuBLASLt NVFP4 W4A4 Tensor Core GEMM across Glimmer shapes & batch sizes
    printf("\n=== cuBLASLt NVFP4 (E2M1 x E2M1, VEC16_UE4M3) GEMM BENCHMARK ===\n");
    cublasLtHandle_t lt;
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasLtCreate failed\n");
        return -1;
    }
    const size_t ws_bytes = 64ULL << 20;
    void* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    // Test shapes: C[M, N] = A[M, K] @ W[N, K]^T
    // In column-major for cublasLt: C_cm[N, M] = W_cm[K, N]^T @ A_cm[K, M]
    // i.e. opA = T on W (K x N col-major == N x K row-major!), opB = N on A (K x M col-major == M x K row-major!)
    // Output D is N x M col-major == M x N row-major!
    struct Shape { const char* name; int N; int K; };
    Shape shapes[] = {
        {"attn_qgkv",   8704,  6656},
        {"attn_o",      6656,  4096},
        {"ffn_gate_up", 39936, 6656},
        {"ffn_down",    6656, 19968},
        {"lm_head",    202112, 6656},
    };
    int ms_list[] = {16, 32, 64, 128, 256, 512, 2048};

    // Allocate max sizes
    const size_t max_N = 202112, max_K = 19968, max_M = 2048;
    void *d_W = nullptr, *d_Wsc = nullptr, *d_X = nullptr, *d_Xsc = nullptr, *d_Y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_W, max_N * max_K / 2));
    CUDA_CHECK(cudaMalloc(&d_Wsc, max_N * (max_K / 16)));
    CUDA_CHECK(cudaMalloc(&d_X, max_M * max_K / 2));
    CUDA_CHECK(cudaMalloc(&d_Xsc, ((max_M + 127) / 128) * 128 * (max_K / 16)));
    CUDA_CHECK(cudaMalloc(&d_Y, max_M * max_N * 2));
    CUDA_CHECK(cudaMemset(d_W, 0x22, max_N * max_K / 2));
    CUDA_CHECK(cudaMemset(d_Wsc, 0x38, max_N * (max_K / 16)));
    CUDA_CHECK(cudaMemset(d_X, 0x22, max_M * max_K / 2));
    CUDA_CHECK(cudaMemset(d_Xsc, 0x38, ((max_M + 127) / 128) * 128 * (max_K / 16)));

    printf("%-12s | %5s | %8s | %8s | %9s\n", "Matrix", "M", "us", "TFLOPS", "Eff GB/s");
    printf("--------------------------------------------------------\n");

    for (auto& sh : shapes) {
        for (int M : ms_list) {
            if (sh.N == 202112 && M > 256) continue; // skip huge LM head at 2048
            cublasLtMatmulDesc_t desc;
            cublasLtMatrixLayout_t layA, layB, layC;
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_Wsc, sizeof(d_Wsc));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_Xsc, sizeof(d_Xsc));

            cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, sh.K, sh.N, sh.K);
            cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, sh.K, M, sh.K);
            cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, sh.N, M, sh.N);

            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

            cublasLtMatmulHeuristicResult_t heur[16];
            int returned = 0;
            cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, 16, heur, &returned);
            if (st != CUBLAS_STATUS_SUCCESS || returned == 0) {
                printf("%-12s | %5d | FAILED (st=%d, ret=%d)\n", sh.name, M, (int)st, returned);
            } else {
                float alpha = 1.0f, beta = 0.0f;
                // Find fastest heuristic among returned
                float best_us = 1e30f;
                int best_idx = 0;
                int reps = (M <= 128) ? 20 : 10;
                for (int hi = 0; hi < returned && hi < 8; ++hi) {
                    st = cublasLtMatmul(lt, desc, &alpha, d_W, layA, d_X, layB, &beta, d_Y, layC, d_Y, layC,
                                        &heur[hi].algo, d_ws, ws_bytes, 0);
                    if (st != CUBLAS_STATUS_SUCCESS) continue;
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaEventRecord(ev0));
                    for (int r = 0; r < reps; ++r) {
                        cublasLtMatmul(lt, desc, &alpha, d_W, layA, d_X, layB, &beta, d_Y, layC, d_Y, layC,
                                       &heur[hi].algo, d_ws, ws_bytes, 0);
                    }
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float tms = 0;
                    CUDA_CHECK(cudaEventElapsedTime(&tms, ev0, ev1));
                    float us = tms * 1000.0f / reps;
                    if (us < best_us) { best_us = us; best_idx = hi; }
                }
                double flops = 2.0 * (double)M * (double)sh.N * (double)sh.K;
                double tflops = flops / (best_us * 1e-6) / 1e12;
                double w_bytes = (double)sh.N * (double)sh.K * 9.0 / 16.0;
                double eff_bw = w_bytes / (best_us * 1e-6) / 1e9;
                printf("%-12s | %5d | %8.1f | %8.1f | %9.1f (h%d)\n", sh.name, M, best_us, tflops, eff_bw, best_idx);
            }
            cublasLtMatmulPreferenceDestroy(pref);
            cublasLtMatrixLayoutDestroy(layA);
            cublasLtMatrixLayoutDestroy(layB);
            cublasLtMatrixLayoutDestroy(layC);
            cublasLtMatmulDescDestroy(desc);
        }
    }

    cudaFree(d_W); cudaFree(d_Wsc); cudaFree(d_X); cudaFree(d_Xsc); cudaFree(d_Y); cudaFree(d_ws);
    cublasLtDestroy(lt);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return 0;
}
