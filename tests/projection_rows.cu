// Compare live rows against padded cuBLASLt outputs for parallel decode.
// nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --expt-relaxed-constexpr tests/projection_rows.cu cuda/nvfp4_m16_tc.cu -lcublasLt -o target/check-projections
#include "../cuda/nvfp4_cublas.cu"
#include <cassert>
#include <cstring>
#include <cstdlib>

__global__ void fill_bytes(uint8_t* data, int size, unsigned seed, bool scale) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
        unsigned x = unsigned(i) + seed * 917443u;
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        data[i] = scale ? 32 + x % 44 : uint8_t(x);
    }
}

// A cached prefix must have the same projected rows as a complete prompt.
// Include the prefill splits that changed a sampled token on the live model.
int main() {
    auto alloc = [](int bytes, int seed, bool scales) {
        uint8_t* p;
        if (cudaMalloc(&p, bytes) != cudaSuccess) std::abort();
        fill_bytes<<<4096, 256>>>(p, bytes, seed, scales);
        return p;
    };
    for (auto [n, k] : {std::pair{8704, 6656}, {6656, 4096}, {39936, 6656}, {6656, 19968},
                        {6656, 6656}, {10240, 6656}}) {
        auto w = alloc(n*k/2, 1, false), ws = alloc(n*k/16, 2, true);
        auto a = alloc(512*k/2, 3, false), as = alloc(512*k/16, 4, true);
        auto out = alloc(512*n*2, 5, false);
        std::vector<uint16_t> ref(481*n);
        for (int m : {481, 149, 332, 41, 64, 1, 16, 32, 8, 17, 31, 33, 65, 128, 129, 252, 256, 260, 480}) {
            const bool taps = n == 6656 && k == 6656;
            auto project = taps ? glimmer_prefill_taps : glimmer_nvfp4_prefill;
            const int padded = taps ? (m + 127) / 128 * 128 : glimmer_prefill_padded_m(m);
            assert(padded >= m && padded <= 512);
            CUDA_CHECK(cudaMemset(out, m, 512*n*2));
            if (project(m, n, k, w, ws, a, as, out,
                    .0023473f, 0.f, nullptr)) return 1;
            if (taps) {
                // The drafter accumulates five feature projections with beta=1.
                for (int i = 1; i < 5; ++i) {
                    if (project(m, n, k, w, ws, a, as, out,
                            .001f * i, 1.f, nullptr)) return 1;
                }
            }
            std::vector<uint16_t> got(m*n);
            CUDA_CHECK(cudaMemcpy(got.data(), out, m*n*2, cudaMemcpyDeviceToHost));
            if (m == 481) ref = got;
            if (taps && m == 481) {
                // Rebase the final tile as the first tile. This catches a
                // wrong stride even if all prefix calls share the bug.
                const int offset = 384;
                const auto scale = nvfp4_scale_offset(offset, 0, k/64);
                for (int i = 0; i < 5; ++i) {
                    if (project(m-offset, n, k, w, ws, a + size_t(offset)*k/2, as + scale,
                                out, i ? .001f * i : .0023473f, i ? 1.f : 0.f, nullptr)) return 1;
                }
                std::vector<uint16_t> tail((m-offset)*n);
                CUDA_CHECK(cudaMemcpy(tail.data(), out, tail.size()*2, cudaMemcpyDeviceToHost));
                assert(!std::memcmp(ref.data() + offset*n, tail.data(), tail.size()*2));
            }
            if (std::memcmp(ref.data(), got.data(), m*n*2)) {
                fprintf(stderr, "Prefix mismatch for M=%d N=%d K=%d\n", m, n, k);
                return 1;
            }
            if (m > 32 || taps) {
                cublasLtMatmulHeuristicResult_t h{};
                h.state = CUBLAS_STATUS_SUCCESS;
                h.algo = g_cublas.cache.at({n, k, taps ? 128 : padded, 2}).algo;
                assert(unsplit(h));
            }
        }
        for (auto p : {w, ws, a, as, out}) CUDA_CHECK(cudaFree(p));
    }
    puts("Verified 114 prefix projections against full-length rows.");
    constexpr int k = 6656;
    for (int n : {39936, 202112}) {
        auto w = alloc(n*k/2, 1, false), ws = alloc(n*k/16, 2, true);
        auto a = alloc(128*k/2, 3, false), as = alloc(128*k/16, 4, true);
        auto out = alloc(128*n*2, 5, false);
        for (int rows : {48, 80, 96, 112}) {
            const int padded = glimmer_nvfp4_padded_m(rows);
            const int bytes = rows * n * 2;
            std::vector<uint8_t> ref(bytes), got(bytes);
            for (int count : {padded, rows}) {
                CUDA_CHECK(cudaMemset(out, count, padded * n * 2));
                if (glimmer_nvfp4_gemm(count, n, k, w, ws, a, as, out,
                        .003457f, 0.f, nullptr)) return 1;
                CUDA_CHECK(cudaMemcpy(count == padded ? ref.data() : got.data(),
                    out, bytes, cudaMemcpyDeviceToHost));
            }
            if (got != ref) {
                fprintf(stderr, "Projection mismatch for M=%d N=%d\n", rows, n);
                return 1;
            }
        }
        for (auto p : {w, ws, a, as, out}) CUDA_CHECK(cudaFree(p));
    }
    return 0;
}
