#include "common.cuh"
#include <cublasLt.h>
#include <cublas_v2.h>
#include <unordered_map>
#include <vector>
#include <mutex>

extern "C" {
int glimmer_nvfp4_m16_tc_init();
int glimmer_nvfp4_m16_tc_gemm_ex(
    int M, int N, int K, const void* W_codes, const void* W_scales,
    const void* A_codes, const void* A_scales, void* Y_bf16,
    float alpha, const float* d_alpha, float beta, int bn, int split_k, cudaStream_t stream);
int glimmer_nvfp4_m16_tc_gemm(
    int M, int N, int K,
    const void* W_codes, const void* W_scales,
    const void* A_codes, const void* A_scales,
    void* Y_bf16, float alpha, float beta, cudaStream_t stream
);
int glimmer_nvfp4_m16_tc_gemm_dev_alpha(
    int M, int N, int K,
    const void* W_codes, const void* W_scales,
    const void* A_codes, const void* A_scales,
    void* Y_bf16, const float* d_alpha, cudaStream_t stream
);
}

namespace {

struct GemmKey {
    int N, K, M;
    int mode; // 0 = NVFP4, 1 = BF16, 2 = NVFP4 prefill with sequential K
    bool operator==(const GemmKey& o) const { return N == o.N && K == o.K && M == o.M && mode == o.mode; }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const {
        size_t h = (size_t)k.N * 1000003ull ^ ((size_t)k.K << 17) ^ ((size_t)k.M << 3) ^ (size_t)k.mode;
        return h;
    }
};

bool unsplit(const cublasLtMatmulHeuristicResult_t& h) {
    int split = 0;
    size_t bytes = 0;
    return h.state == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulAlgoConfigGetAttribute(&h.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
            &split, sizeof(split), &bytes) == CUBLAS_STATUS_SUCCESS && split == 1;
}

// The short attention output projection has a small reduction dimension.
// Timing noise between split and unsplit variants can change rounding
// enough to perturb subsequent greedy decoding. Prefer the first unsplit
// heuristic here, falling back to normal tuning if none is available.
int short_projection(const GemmKey& key, const cublasLtMatmulHeuristicResult_t* heur, int count) {
    if (key.M > 256 || key.K != 4096 || key.N != 6656) return -1;
    for (int i = 0; i < count; ++i) {
        if (unsplit(heur[i])) return i;
    }
    return -1;
}

struct CachedAlgo {
    cublasLtMatmulAlgo_t algo;
    bool valid = false;
};

struct CublasCtx {
    cublasLtHandle_t lt = nullptr;
    void* workspace = nullptr;
    size_t ws_bytes = 64ULL << 20;
    float* d_zero = nullptr;
    std::unordered_map<GemmKey, CachedAlgo, GemmKeyHash> cache;
    std::mutex mu;

    void init() {
        if (lt) return;
        cublasLtCreate(&lt);
        cudaMalloc(&workspace, ws_bytes);
        cudaMalloc(&d_zero, sizeof(float));
        cudaMemset(d_zero, 0, sizeof(float));
        glimmer_nvfp4_m16_tc_init();
    }

    ~CublasCtx() {
        if (d_zero) cudaFree(d_zero);
        if (workspace) cudaFree(workspace);
        if (lt) cublasLtDestroy(lt);
    }
};

CublasCtx g_cublas;

// Compute optimal padded M:
//   - For M <= 32: exact M via our native Blackwell sm_120a m16n8k64 NVFP4 TC kernel (ZERO padding waste!)
//   - For 33 <= M <= 64: M_pad = 64 for cublasLt 128x128x256 tile
int nvfp4_pad_m(int M) {
    if (M <= 32) return M;
    if (M <= 64) return 64;
    if (M <= 128) return 128;
    // Align up to 16 for NVFP4 tensor core tiles
    return (M + 15) & ~15;
}

__global__ void l2_flush_kernel(uint4* __restrict__ buf, size_t n_vec4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec4; i += stride) {
        buf[i] = make_uint4((uint32_t)i, 0u, 0u, 0u);
    }
}

void flush_l2(void* d_flush, size_t bytes, cudaStream_t stream) {
    if (!d_flush || bytes == 0) return;
    size_t n4 = bytes / sizeof(uint4);
    l2_flush_kernel<<<512, 256, 0, stream>>>(reinterpret_cast<uint4*>(d_flush), n4);
}

// Helper: try candidate algo (optionally with explicit splitK) using L2-COLD timing!
struct TuneCand {
    cublasLtMatmulAlgo_t algo;
    int splitk;
};

static std::vector<TuneCand> build_candidates(
    const cublasLtMatmulHeuristicResult_t* heur, int returned, int max_base, bool try_splitk
) {
    std::vector<TuneCand> cands;
    int n_base = (returned < max_base) ? returned : max_base;
    for (int i = 0; i < n_base; ++i) {
        cands.push_back({heur[i].algo, 1});
    }
    if (try_splitk) {
        int n_sk_base = (returned < 4) ? returned : 4;
        for (int i = 0; i < n_sk_base; ++i) {
            int sk_sup = 0;
            size_t sz = 0;
            cublasLtMatmulAlgoCapGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &sk_sup, sizeof(sk_sup), &sz);
            if (!sk_sup) continue;
            uint32_t red_mask = 0;
            cublasLtMatmulAlgoCapGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask), &sz);
            int red_scheme = (red_mask & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)
                                 ? (int)CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
                                 : ((red_mask & CUBLASLT_REDUCTION_SCHEME_INPLACE)
                                        ? (int)CUBLASLT_REDUCTION_SCHEME_INPLACE
                                        : 0);
            if (red_scheme == 0) continue;
            for (int sk : {2, 4, 8}) {
                cublasLtMatmulAlgo_t a = heur[i].algo;
                if (cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme, sizeof(red_scheme)) == CUBLAS_STATUS_SUCCESS) {
                    cands.push_back({a, sk});
                }
            }
        }
    }
    return cands;
}

} // namespace

extern "C" {

int glimmer_cublas_init() {
    g_cublas.init();
    return 0;
}

// The 64-row cuBLASLt tile can round even a nominally unsplit projection
// differently. Use the same 128-row packing for short prefill chunks.
// Input codes, output and scales must all have room for the padded rows.
int glimmer_prefill_padded_m(int M) {
    return M > 32 && M <= 64 ? 128 : nvfp4_pad_m(M);
}

int glimmer_nvfp4_padded_m(int M) {
    return nvfp4_pad_m(M);
}

// W4A4 NVFP4 Tensor Core GEMM:
// Y[M, N] (BF16 row-major, allocate M_pad rows) = alpha * (X[M_pad, K] (NVFP4) @ W[N, K]^T (NVFP4)) + beta * Y
// where:
//   W_codes: [N, K/2] uint8 E2M1, W_scales: swizzled 128x4 UE4M3 tiles (N * K/16 bytes)
//   X_codes: [M_pad, K/2] uint8 E2M1, X_scales: swizzled 128x4 UE4M3 tiles (align128(M_pad) * K/16 bytes)
//   alpha = x_tensor_scale * w_tensor_scale (float32)
static int nvfp4_project(bool prefill,
    int M, int N, int K,
    const void* W_codes, const void* W_scales,
    const void* X_codes, const void* X_scales,
    void* Y_bf16,
    float alpha, float beta,
    cudaStream_t stream
) {
    g_cublas.init();
    if (M >= 1 && M <= 32 && (N & 63) == 0 && (K & 63) == 0) {
        if (prefill) {
            return glimmer_nvfp4_m16_tc_gemm_ex(
                M, N, K, W_codes, W_scales, X_codes, X_scales, Y_bf16,
                alpha, nullptr, beta, 64, 1, stream);
        }
        return glimmer_nvfp4_m16_tc_gemm(
            M, N, K, W_codes, W_scales, X_codes, X_scales, Y_bf16, alpha, beta, stream
        );
    }
    // Avoid writing unused BF16 rows in the widest projections. The
    // SwiGLU packer pads independently and sampling reads only M rows.
    // Keep the input packing and the 128-row scale layout unchanged.
    const bool exact_rows = beta == 0.f && K == 6656 &&
        ((N == 39936 && (M == 48 || M == 80)) ||
         (N == 202112 && (M == 48 || M == 80 || M == 96 || M == 112)));
    const int M_eff = prefill ? glimmer_prefill_padded_m(M) : (exact_rows ? M : nvfp4_pad_m(M));

    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t layA, layB, layC;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W_scales, sizeof(W_scales));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &X_scales, sizeof(X_scales));

    cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, K, M_eff, K);
    cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, N, M_eff, N);

    GemmKey key{N, K, M_eff, prefill ? 2 : 0};
    CachedAlgo cached;
    {
        std::lock_guard<std::mutex> lk(g_cublas.mu);
        auto it = g_cublas.cache.find(key);
        if (it != g_cublas.cache.end()) {
            cached = it->second;
        }
    }

    if (!cached.valid) {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_cublas.ws_bytes, sizeof(g_cublas.ws_bytes));
        // Splitting K rounds the same prefix differently depending on which
        // rows happened to be cached. Ask for sequential dot products up
        // front. A short down projection can have 32 split results in a row.
        if (prefill) {
            const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                &mask, sizeof(mask));
        }
        cublasLtMatmulHeuristicResult_t heur[32];
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_cublas.lt, desc, layA, layB, layC, layC, pref, 32, heur, &returned);
        if (prefill && (st != CUBLAS_STATUS_SUCCESS || returned == 0)) {
            // Preserve inference on drivers without a matching heuristic.
            const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_MASK;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                &mask, sizeof(mask));
            st = cublasLtMatmulAlgoGetHeuristic(g_cublas.lt, desc, layA, layB, layC, layC, pref, 32, heur, &returned);
        }
        cublasLtMatmulPreferenceDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || returned == 0) {
            fprintf(stderr, "cublasLt NVFP4 heuristic failed for M=%d N=%d K=%d (st=%d ret=%d)\n", M_eff, N, K, (int)st, returned);
            cublasLtMatrixLayoutDestroy(layA); cublasLtMatrixLayoutDestroy(layB); cublasLtMatrixLayoutDestroy(layC);
            cublasLtMatmulDescDestroy(desc);
            return -1;
        }
        // L2-COLD online autotune across top heuristics + Split-K ONLY when NOT capturing a CUDA graph
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        int preferred = short_projection(key, heur, returned);
        if (prefill) {
            preferred = 0;
            for (int i = 0; i < returned; ++i) {
                if (unsplit(heur[i])) { preferred = i; break; }
            }
        }
        cublasLtMatmulAlgo_t best_algo = heur[preferred >= 0 ? preferred : 0].algo;
        if (preferred < 0 && cap_st == cudaStreamCaptureStatusNone && beta == 0.0f) {
            bool try_sk = (M_eff <= 128 && N <= 10240);
            auto cands = build_candidates(heur, returned, 16, try_sk);
            if (cands.size() > 1) {
                void* d_flush = nullptr;
                const size_t flush_bytes = 128ULL << 20;
                cudaMalloc(&d_flush, flush_bytes);
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                float best_ms = 1e30f;
                float zero_beta = 0.0f;
                for (auto& cand : cands) {
                    st = cublasLtMatmul(g_cublas.lt, desc, &alpha, W_codes, layA, X_codes, layB, &zero_beta,
                                        Y_bf16, layC, Y_bf16, layC, &cand.algo, g_cublas.workspace, g_cublas.ws_bytes, stream);
                    if (st != CUBLAS_STATUS_SUCCESS) continue;
                    cudaStreamSynchronize(stream);
                    float total_ms = 0.0f;
                    const int reps = 3;
                    for (int r = 0; r < reps; ++r) {
                        flush_l2(d_flush, flush_bytes, stream);
                        cudaEventRecord(e0, stream);
                        cublasLtMatmul(g_cublas.lt, desc, &alpha, W_codes, layA, X_codes, layB, &zero_beta,
                                       Y_bf16, layC, Y_bf16, layC, &cand.algo, g_cublas.workspace, g_cublas.ws_bytes, stream);
                        cudaEventRecord(e1, stream);
                        cudaEventSynchronize(e1);
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, e0, e1);
                        total_ms += ms;
                    }
                    if (total_ms < best_ms) { best_ms = total_ms; best_algo = cand.algo; }
                }
                cudaEventDestroy(e0); cudaEventDestroy(e1);
                if (d_flush) cudaFree(d_flush);
            }
        }
        cached.algo = best_algo;
        cached.valid = true;
        std::lock_guard<std::mutex> lk(g_cublas.mu);
        g_cublas.cache[key] = cached;
    }

    cublasStatus_t st = cublasLtMatmul(
        g_cublas.lt, desc, &alpha,
        W_codes, layA, X_codes, layB, &beta,
        Y_bf16, layC, Y_bf16, layC,
        &cached.algo, g_cublas.workspace, g_cublas.ws_bytes, stream
    );
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatmulDescDestroy(desc);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasLtMatmul NVFP4 failed st=%d (M=%d N=%d K=%d)\n", (int)st, M_eff, N, K);
        return (int)st;
    }
    return 0;
}

int glimmer_nvfp4_gemm(
    int M, int N, int K,
    const void* W_codes, const void* W_scales,
    const void* X_codes, const void* X_scales,
    void* Y_bf16,
    float alpha, float beta,
    cudaStream_t stream
) {
    return nvfp4_project(false, M, N, K, W_codes, W_scales, X_codes, X_scales, Y_bf16, alpha, beta, stream);
}

int glimmer_nvfp4_prefill(
    int M, int N, int K,
    const void* W_codes, const void* W_scales,
    const void* X_codes, const void* X_scales,
    void* Y_bf16,
    float alpha, float beta,
    cudaStream_t stream
) {
    return nvfp4_project(true, M, N, K, W_codes, W_scales, X_codes, X_scales, Y_bf16, alpha, beta, stream);
}

// DFlash sums five projections with beta=1 after the first. Even unsplit
// algorithms can round the multiply/add differently across M. Keep the
// same epilogue by always processing complete 128-row scale tiles.
// Both the zero-padded input and output have ceil(M/128)*128 rows.
int glimmer_prefill_taps(
    int M, int N, int K,
    const void* W_codes, const void* W_scales,
    const void* X_codes, const void* X_scales,
    void* Y_bf16,
    float alpha, float beta,
    cudaStream_t stream
) {
    for (int row = 0; row < M; row += 128) {
        const auto* codes = static_cast<const uint8_t*>(X_codes) + size_t(row) * K / 2;
        const auto* scales = static_cast<const uint8_t*>(X_scales) + size_t(row) * K / 16;
        auto* out = static_cast<__nv_bfloat16*>(Y_bf16) + size_t(row) * N;
        int rc = nvfp4_project(true, 128, N, K, W_codes, W_scales, codes, scales, out,
                               alpha, beta, stream);
        if (rc != 0) return rc;
    }
    return 0;
}

// Same as glimmer_nvfp4_gemm but alpha is read from a GPU device pointer (zero sync, CUDA-Graph safe!)
int glimmer_nvfp4_gemm_dev_alpha(
    int M, int N, int K,
    const void* W_codes, const void* W_scales,
    const void* X_codes, const void* X_scales,
    void* Y_bf16,
    const float* d_alpha,
    cudaStream_t stream
) {
    g_cublas.init();
    if (M >= 1 && M <= 32 && (N & 63) == 0 && (K & 63) == 0) {
        return glimmer_nvfp4_m16_tc_gemm_dev_alpha(
            M, N, K, W_codes, W_scales, X_codes, X_scales, Y_bf16, d_alpha, stream
        );
    }
    const int M_eff = nvfp4_pad_m(M);

    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t layA, layB, layC;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm));
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W_scales, sizeof(W_scales));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &X_scales, sizeof(X_scales));

    cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, K, M_eff, K);
    cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, N, M_eff, N);

    GemmKey key{N, K, M_eff, 0};
    CachedAlgo cached;
    {
        std::lock_guard<std::mutex> lk(g_cublas.mu);
        auto it = g_cublas.cache.find(key);
        if (it != g_cublas.cache.end()) cached = it->second;
    }
    if (!cached.valid) {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_cublas.ws_bytes, sizeof(g_cublas.ws_bytes));
        cublasLtMatmulHeuristicResult_t heur[16];
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_cublas.lt, desc, layA, layB, layC, layC, pref, 16, heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || returned == 0) {
            cublasLtMatrixLayoutDestroy(layA); cublasLtMatrixLayoutDestroy(layB); cublasLtMatrixLayoutDestroy(layC);
            cublasLtMatmulDescDestroy(desc);
            return -1;
        }
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        const int preferred = short_projection(key, heur, returned);
        int best_idx = preferred >= 0 ? preferred : 0;
        if (preferred < 0 && cap_st == cudaStreamCaptureStatusNone && returned > 1) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            float best_ms = 1e30f;
            int n_try = (returned < 8) ? returned : 8;
            for (int hi = 0; hi < n_try; ++hi) {
                st = cublasLtMatmul(g_cublas.lt, desc, d_alpha, W_codes, layA, X_codes, layB, g_cublas.d_zero,
                                    Y_bf16, layC, Y_bf16, layC, &heur[hi].algo, g_cublas.workspace, g_cublas.ws_bytes, stream);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                cudaStreamSynchronize(stream);
                cudaEventRecord(e0, stream);
                for (int r = 0; r < 5; ++r) {
                    cublasLtMatmul(g_cublas.lt, desc, d_alpha, W_codes, layA, X_codes, layB, g_cublas.d_zero,
                                   Y_bf16, layC, Y_bf16, layC, &heur[hi].algo, g_cublas.workspace, g_cublas.ws_bytes, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; best_idx = hi; }
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        cached.algo = heur[best_idx].algo;
        cached.valid = true;
        std::lock_guard<std::mutex> lk(g_cublas.mu);
        g_cublas.cache[key] = cached;
    }

    cublasStatus_t st = cublasLtMatmul(
        g_cublas.lt, desc, d_alpha,
        W_codes, layA, X_codes, layB, g_cublas.d_zero,
        Y_bf16, layC, Y_bf16, layC,
        &cached.algo, g_cublas.workspace, g_cublas.ws_bytes, stream
    );
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatmulDescDestroy(desc);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

// Standard BF16 GEMM via cublasLt (used for DFlash2 BF16 conv projection & selector):
// Y[M, N] (BF16) = alpha * (X[M, K] (BF16) @ W[N, K]^T (BF16)) + beta * Y
int glimmer_bf16_gemm(
    int M, int N, int K,
    const void* W_bf16,
    const void* X_bf16,
    void* Y_bf16,
    float alpha, float beta,
    cudaStream_t stream
) {
    g_cublas.init();
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t layA, layB, layC;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, N, M, N);

    GemmKey key{N, K, M, 1};
    CachedAlgo cached;
    {
        std::lock_guard<std::mutex> lk(g_cublas.mu);
        auto it = g_cublas.cache.find(key);
        if (it != g_cublas.cache.end()) cached = it->second;
    }
    if (!cached.valid) {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_cublas.ws_bytes, sizeof(g_cublas.ws_bytes));
        cublasLtMatmulHeuristicResult_t heur[16];
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_cublas.lt, desc, layA, layB, layC, layC, pref, 16, heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || returned == 0) {
            cublasLtMatrixLayoutDestroy(layA); cublasLtMatrixLayoutDestroy(layB); cublasLtMatrixLayoutDestroy(layC);
            cublasLtMatmulDescDestroy(desc);
            return -1;
        }
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        cublasLtMatmulAlgo_t best_algo = heur[0].algo;
        if (cap_st == cudaStreamCaptureStatusNone && beta == 0.0f) {
            auto cands = build_candidates(heur, returned, 12, M <= 64);
            if (cands.size() > 1) {
                void* d_flush = nullptr;
                const size_t flush_bytes = 128ULL << 20;
                cudaMalloc(&d_flush, flush_bytes);
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                float best_ms = 1e30f;
                float zero_beta = 0.0f;
                for (auto& cand : cands) {
                    st = cublasLtMatmul(g_cublas.lt, desc, &alpha, W_bf16, layA, X_bf16, layB, &zero_beta,
                                        Y_bf16, layC, Y_bf16, layC, &cand.algo, g_cublas.workspace, g_cublas.ws_bytes, stream);
                    if (st != CUBLAS_STATUS_SUCCESS) continue;
                    cudaStreamSynchronize(stream);
                    float total_ms = 0.0f;
                    for (int r = 0; r < 3; ++r) {
                        flush_l2(d_flush, flush_bytes, stream);
                        cudaEventRecord(e0, stream);
                        cublasLtMatmul(g_cublas.lt, desc, &alpha, W_bf16, layA, X_bf16, layB, &zero_beta,
                                       Y_bf16, layC, Y_bf16, layC, &cand.algo, g_cublas.workspace, g_cublas.ws_bytes, stream);
                        cudaEventRecord(e1, stream);
                        cudaEventSynchronize(e1);
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, e0, e1);
                        total_ms += ms;
                    }
                    if (total_ms < best_ms) { best_ms = total_ms; best_algo = cand.algo; }
                }
                cudaEventDestroy(e0); cudaEventDestroy(e1);
                if (d_flush) cudaFree(d_flush);
            }
        }
        cached.algo = best_algo;
        cached.valid = true;
        std::lock_guard<std::mutex> lk(g_cublas.mu);
        g_cublas.cache[key] = cached;
    }
    cublasStatus_t st = cublasLtMatmul(
        g_cublas.lt, desc, &alpha,
        W_bf16, layA, X_bf16, layB, &beta,
        Y_bf16, layC, Y_bf16, layC,
        &cached.algo, g_cublas.workspace, g_cublas.ws_bytes, stream
    );
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatmulDescDestroy(desc);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

} // extern "C"
