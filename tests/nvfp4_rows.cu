// Check the small-row tensor core path against exactly representable CPU dots.
#include "../cuda/nvfp4_m16_tc.cu"
#include <cassert>
#include <random>

template<typename T> T* managed(size_t count) {
    T* p;
    if (cudaMallocManaged(&p, count * sizeof(T)) != cudaSuccess) std::abort();
    return p;
}

int main() {
    constexpr int N = 256, KMax = 1280;
    auto a = managed<uint8_t>(32 * KMax / 2);
    auto w = managed<uint8_t>(N * KMax / 2);
    auto as = managed<uint8_t>(128 * KMax / 16);
    auto ws = managed<uint8_t>(N * KMax / 16);
    auto out = managed<__nv_bfloat16>(32 * N);
    std::mt19937 rng(1234);
    for (int k : {1088, 1280}) {
        for (int i = 0; i < 32*k/2; i++) a[i] = rng();
        for (int i = 0; i < N*k/2; i++) w[i] = rng();
        // E4M3 powers of two from 1/4 through 2.
        for (int i = 0; i < 128*k/16; i++) as[i] = 40 + (rng()%4)*8;
        for (int i = 0; i < N*k/16; i++) ws[i] = 40 + (rng()%4)*8;
        auto read = [k](const uint8_t* codes, const uint8_t* scales, int r, int i) {
            constexpr float values[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
            int code = (codes[(r*k+i)/2] >> ((i&1)*4)) & 15;
            int scale = scales[nvfp4_scale_offset(r, i/16, k/64)];
            return (code & 8 ? -1 : 1) * values[code & 7] * (1 << ((scale-40)/8)) * .25f;
        };
        for (int m : {1, 8, 9, 16, 17, 24, 31, 32}) for (int split : {1, 4}) {
            for (int i = 0; i < 32*N; ++i) out[i] = __float2bfloat16(1.f);
            assert(!glimmer_nvfp4_m16_tc_gemm_ex(m,N,k,w,ws,a,as,out,
                   .5f,nullptr,1.f,64,split,nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int r = 0; r < m; r++) for (int j = 0; j < N; ++j) {
                float sum = 0;
                for (int i = 0; i < k; i++) sum += read(a,as,r,i) * read(w,ws,j,i);
                assert(__bfloat162float(out[r*N+j]) ==
                       __bfloat162float(__float2bfloat16(.5f*sum+1.f)));
            }
            for (int i = m*N; i < 32*N; ++i) assert(__bfloat162float(out[i]) == 1.f);
        }
    }
    puts("Native NVFP4 rows match CPU reference with direct and split-K accumulation.");
}
