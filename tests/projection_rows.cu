// Compare live rows against padded cuBLASLt outputs for parallel decode.
// nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --expt-relaxed-constexpr tests/projection_rows.cu cuda/nvfp4_m16_tc.cu -lcublasLt -o target/check-projections
#include "../cuda/nvfp4_cublas.cu"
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

int main() {
    constexpr int k = 6656;
    for (int n : {39936, 202112}) {
        auto alloc = [](int bytes, int seed, bool scales) {
            uint8_t* p;
            if (cudaMalloc(&p, bytes) != cudaSuccess) std::abort();
            fill_bytes<<<4096, 256>>>(p, bytes, seed, scales);
            return p;
        };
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
