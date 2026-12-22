// Compare batched decode with the generic Q16 kernel and scalar merge.
// nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --expt-relaxed-constexpr tests/attention_decode.cu -o target/check-attention
#include "../cuda/attention.cu"
#include <cstdlib>
#include <cstring>
#include <random>

template <typename T>
T* managed(size_t count) {
    T* ptr;
    if (cudaMallocManaged(&ptr, count * sizeof(T)) != cudaSuccess) std::abort();
    return ptr;
}

int main() {
    constexpr int batch = 5, rows = 16 * batch, pad = 128, cap = 2112;
    constexpr int cells = batch * cap * 256, codes = pad * 2048, bytes = codes + pad * 256;
    auto q = managed<__half>(rows * GLIMMER_Q_DIM);
    auto gate = managed<__nv_bfloat16>(rows * GLIMMER_QGKV_DIM);
    auto k = managed<int8_t>(cells), v = managed<int8_t>(cells);
    auto ks = managed<__half>(cells / 64), vs = managed<__half>(cells / 64);
    auto ids = managed<int>(batch), off = managed<int>(batch);
    auto len = managed<int>(batch), pos = managed<int>(batch);
    auto o = managed<float>(rows * 8 * GLIMMER_Q_DIM / 2);
    auto m = managed<float>(rows * 8 * 32), l = managed<float>(rows * 8 * 32);
    auto ref = managed<uint8_t>(bytes), actual = managed<uint8_t>(bytes);

    std::mt19937 rng(871);
    for (int i = 0; i < cells; ++i) {
        k[i] = int8_t(rng());
        v[i] = int8_t(rng());
    }
    for (int i = 0; i < cells / 64; ++i) {
        ks[i] = __float2half((1 + rng() % 127) * .00008f);
        vs[i] = __float2half((1 + rng() % 127) * .00008f);
    }
    for (int i = 0; i < rows * GLIMMER_Q_DIM; ++i)
        q[i] = __float2half((int(rng() % 255) - 127) * .005f);
    for (int i = 0; i < rows * GLIMMER_QGKV_DIM; ++i)
        gate[i] = __float2bfloat16((int(rng() % 255) - 127) * .01f);

    for (int ring : {0, 1}) for (int splits : {2, 4, 8}) for (int last : {7, 16}) {
        const int window = ring ? 2048 : 0;
        const int count = rows - 16 + last;
        for (int i = 0; i < batch; ++i) {
            ids[i] = batch - i - 1;
            off[i] = i * 16;
            len[i] = i == batch - 1 ? last : 16;
            pos[i] = i == 0 ? 9 : (ring ? 2 * cap - 8 : 2050) - (i - 1) * 91;
        }
        // Include empty splits and padded rows. Poison both buffers independently.
        CUDA_CHECK(cudaMemset(ref, 0xaa, bytes));
        CUDA_CHECK(cudaMemset(actual, 0x55, bytes));
        gqa_flash_decode_q16_wmma_kernel<1><<<dim3(splits, batch * 4), 256>>>(
            q, k, v, ks, vs, ids, off, len, pos, o, m, l, nullptr, splits, cap, window, ring);
        gqa_merge_gate_to_nvfp4_kernel<true><<<dim3(pad, 32), 128>>>(
            o, m, l, gate, ref, ref + codes, count, pad, splits, .02f);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemset(o, 0xff, rows * 8 * GLIMMER_Q_DIM * sizeof(__half)));
        CUDA_CHECK(cudaMemset(m, 0xff, rows * 8 * 32 * sizeof(float)));
        CUDA_CHECK(cudaMemset(l, 0xff, rows * 8 * 32 * sizeof(float)));
        if (glimmer_gqa_decode_flash_ex(q, k, v, ks, vs, ids, off, len, pos, batch,
                count, o, m, l, nullptr, gate, actual, actual + codes, pad, .02f,
                splits, cap, window, ring, 1, nullptr)) return 1;
        CUDA_CHECK(cudaDeviceSynchronize());
        if (std::memcmp(ref, actual, bytes)) {
            fprintf(stderr, "Mismatch ring=%d splits=%d last=%d\n", ring, splits, last);
            return 1;
        }
    }
    return 0;
}
