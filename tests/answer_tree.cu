// Run independently of the model. See README for the nvcc invocation.
#include "../cuda/attention.cu"
#include "../cuda/dflash2.cu"
#include <cassert>
#include <cstring>

template<typename T>
T* buffer(size_t n) {
    T* p = nullptr;
    if (cudaMallocManaged(&p, n * sizeof(T)) != cudaSuccess) std::abort();
    std::memset(p, 0, n * sizeof(T));
    return p;
}

int main() {
    constexpr int cap = 2048, slots = 2, rows = 16;
    auto k = buffer<int8_t>(slots * cap * 256);
    auto v = buffer<int8_t>(slots * cap * 256);
    auto ks = buffer<__half>(slots * cap * 4);
    auto vs = buffer<__half>(slots * cap * 4);
    auto q = buffer<__half>(rows * 4096);
    auto out = buffer<__nv_bfloat16>(rows * 4096);
    auto tmp = buffer<float>(rows * 4096 * 4);
    auto m = buffer<float>(rows * 32 * 4);
    auto l = buffer<float>(rows * 32 * 4);
    auto seq = buffer<int>(1), offset = buffer<int>(1), length = buffer<int>(1);
    auto pos = buffer<int>(1);
    *seq = 1;
    for (int i = 0; i < slots * cap * 4; ++i) ks[i] = vs[i] = __float2half(1);
    // Q=K=0 yields uniform attention. Give every draft row its own V
    // channel so even a single leaked sibling or missing ancestor is visible.
    for (int start : {0, 63, 246, 300, 2032}) {
        *pos = start;
        std::memset(v, 0, slots * cap * 256);
        for (int i = 0; i < rows; ++i)
            for (int h = 0; h < 2; ++h)
                v[(cap + start + i) * 256 + h * 128 + i] = 1;
        for (bool tree : {false, true}) {
            *length = tree ? answer_tree::tagged_length : rows;
            for (int splits : {1, 4}) {
                int err = glimmer_gqa_decode_flash(q, k, v, ks, vs, seq, offset, length,
                    pos, 1, rows, tmp, m, l, out, splits, cap, cap, 1, 1, nullptr);
                assert(err == 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                for (int i = 0; i < rows; ++i) {
                    const int n = start + 1 + (tree ? answer_tree::depth(i) : i);
                    for (int j = 0; j < rows; ++j) {
                        bool visible = tree ? (answer_tree::path(i) & (1u << j)) : j <= i;
                        float actual = __bfloat162float(out[i * 4096 + j]);
                        assert(fabsf(actual * n - (visible ? 1.f : 0.f)) < .01f);
                    }
                }
            }
        }
    }

    // Equal scores break ties by shortlist order. Distinct rows at each
    // depth make querying the physical row instead of depth observable.
    auto ids = buffer<int>(rows * 16);
    auto scores = buffer<float>(rows * 16);
    auto projection = buffer<__nv_bfloat16>(rows * 256);
    auto codebook = buffer<__nv_bfloat16>(rows * 16 * 256);
    auto proposals = buffer<int>(rows);
    auto first = buffer<int>(1);
    for (int i = 0; i < rows * 16; ++i) ids[i] = i;
    glimmer_dflash_candidate_select(first, ids, scores, projection, codebook,
                                    codebook, proposals, 1, 1, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 1; i < rows; ++i)
        assert(proposals[i] == 16 * answer_tree::depth(i) + answer_tree::rank(i));

    // Force every possible accepted path. Check bonus token, logical tap
    // positions and all four promoted KV planes at a nonzero slot offset.
    auto layers = buffer<KvPlanes>(1);
    *layers = {reinterpret_cast<uint4*>(k), reinterpret_cast<uint4*>(v),
               reinterpret_cast<uint64_t*>(ks), reinterpret_cast<uint64_t*>(vs), cap};
    auto draft = buffer<int>(rows), target = buffer<int>(rows), taps = buffer<int>(rows);
    auto anchor = buffer<int>(1), count = buffer<int>(1), tokens = buffer<int>(rows);
    for (int leaf = 0; leaf < rows; ++leaf) {
        *pos = 199;
        for (int i = 0; i < rows; ++i) {
            draft[i] = i;
            target[i] = 100;
            const int cell = cap + *pos + i;
            k[cell * 256] = i;
            v[cell * 256 + 255] = 40 + i;
            layers->ks[cell] = 80 + i;
            layers->vs[cell] = 120 + i;
        }
        for (int i = leaf; i; i = answer_tree::parent(i))
            target[answer_tree::parent(i)] = i;
        glimmer_dflash_mega_accept(draft, target, anchor, pos, taps, count, tokens,
                                   1, layers, 1, seq, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        assert(*anchor == 100 && tokens[*count - 1] == 100);
        assert(*count == answer_tree::depth(leaf) + 1 && *pos == 199 + *count);
        for (int i = 0; i < rows; ++i) {
            if (!(answer_tree::path(leaf) & (1u << i))) {
                assert(taps[i] == -1);
                continue;
            }
            const int d = answer_tree::depth(i);
            assert(taps[i] == 199 + d);
            if (d) assert(tokens[d - 1] == i);
            const int cell = cap + taps[i];
            assert(k[cell * 256] == i && v[cell * 256 + 255] == 40 + i);
            assert(layers->ks[cell] == 80 + i && layers->vs[cell] == 120 + i);
        }
    }
    puts("Verified linear and tree attention, all 16 paths, tap positions and KV promotion.");
}
