// Compare production QGKV writes and sliding-window prefill with a
// non-wrapping copy of the same K/V history. No model weights required.
#include "../cuda/attention.cu"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

template <typename T>
T* allocate(size_t count) {
    T* ptr;
    if (cudaMalloc(&ptr, count * sizeof(T)) != cudaSuccess) std::abort();
    return ptr;
}

__global__ void fill_chunk(__nv_bfloat16* a, int* positions, int len, int pos) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < len * GLIMMER_QGKV_DIM; i += gridDim.x * blockDim.x) {
        unsigned x = unsigned(pos) * GLIMMER_QGKV_DIM + i;
        x ^= x >> 16;
        x *= 0x7feb352d;
        x ^= x >> 15;
        x *= 0x846ca68b;
        x ^= x >> 16;
        a[i] = __float2bfloat16(float(int(x % 255) - 127) * .008f);
        if (i < len) positions[i] = pos + i;
    }
}

int main() {
    constexpr int window = 2048, max_chunk = 4096, linear_cap = 24576;
    auto input = allocate<__nv_bfloat16>(max_chunk * GLIMMER_QGKV_DIM);
    auto out = allocate<__nv_bfloat16>(max_chunk * GLIMMER_Q_DIM);
    auto q = allocate<__half>(max_chunk * GLIMMER_Q_DIM);
    auto ks = allocate<__half>(linear_cap * 4), vs = allocate<__half>(linear_cap * 4);
    auto k = allocate<int8_t>(linear_cap * 256), v = allocate<int8_t>(linear_cap * 256);
    auto seq = allocate<int>(max_chunk), positions = allocate<int>(max_chunk);
    CUDA_CHECK(cudaMemset(seq, 0, max_chunk * sizeof(int)));

    struct Case { int pos, count; };
    for (auto [pos, count] : std::vector<Case>{{0, 2048}, {0, 4096}, {2048, 2048},
            {4096, 4096}, {8192, 2048}, {14325, 1024}, {16384, 32}}) {
        std::vector<uint16_t> ref(count * GLIMMER_Q_DIM), got(ref.size());
        for (int ring : {0, 1}) {
            const int cap = ring ? window + max_chunk : linear_cap;
            // First populate exactly the preceding window. Then store the
            // entire new chunk in one launch, as the prefill path does.
            for (auto [start, rows] : std::vector<Case>{
                    {std::max(0, pos - window), std::min(pos, window)}, {pos, count}}) {
                if (!rows) continue;
                fill_chunk<<<1024, 256>>>(input, positions, rows, start);
                if (glimmer_qgkv_prep_kv_write(input, q, k, v, ks, vs, seq, positions,
                        rows, cap, 1, ring, 1, 3.8699999f, 500000.f, 1e-5f, nullptr)) return 1;
                CUDA_CHECK(cudaGetLastError());
            }
            if (glimmer_gqa_prefill_flash(q, k, v, ks, vs, out, 0, count, pos, cap,
                    window, ring, 1, nullptr)) return 1;
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(ring ? got.data() : ref.data(), out,
                ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            // Replay the same tail with a different first query in each
            // warp. Sliding attention must group the same absolute K rows.
            for (int cut : {1, 7, 15, 17, 31, 63}) {
                if (cut >= count) continue;
                if (glimmer_gqa_prefill_flash(q + cut * GLIMMER_Q_DIM, k, v, ks, vs,
                        out, 0, count - cut, pos + cut, cap, window, ring, 1, nullptr)) return 1;
                CUDA_CHECK(cudaGetLastError());
                std::vector<uint16_t> tail((count - cut) * GLIMMER_Q_DIM);
                CUDA_CHECK(cudaMemcpy(tail.data(), out, tail.size() * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost));
                if (!std::equal(tail.begin(), tail.end(), ref.begin() + cut * GLIMMER_Q_DIM)) {
                    fprintf(stderr, "Suffix mismatch pos=%d rows=%d cut=%d ring=%d\n",
                            pos, count, cut, ring);
                    return 1;
                }
            }
        }
        if (ref != got) {
            fprintf(stderr, "Prefill mismatch at position %d with %d rows\n", pos, count);
            return 1;
        }
    }
    return 0;
}
