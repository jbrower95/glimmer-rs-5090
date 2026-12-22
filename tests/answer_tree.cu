// Run independently of the model. See README for the nvcc invocation.
#include "../cuda/attention.cu"
#include "../cuda/dflash2.cu"
#include "../cuda/quant_norm.cu"
#include <algorithm>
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
    // E2M1 1s with E4M3 scale 1 and tensor scale 1/4. Only the main
    // model should normalize this row to unit RMS.
    auto codes = buffer<uint8_t>(GLIMMER_HIDDEN / 2);
    auto scales = buffer<uint8_t>(128 * GLIMMER_HIDDEN / 16);
    auto token = buffer<int>(1);
    auto raw = buffer<__nv_bfloat16>(GLIMMER_HIDDEN);
    auto normalized = buffer<__nv_bfloat16>(GLIMMER_HIDDEN);
    std::memset(codes, 0x22, GLIMMER_HIDDEN / 2);
    std::memset(scales, 0x38, 128 * GLIMMER_HIDDEN / 16);
    glimmer_draft_embed(token, codes, scales, raw, 1, GLIMMER_HIDDEN, .25f, nullptr);
    glimmer_embed_lookup_rmsnorm(token, codes, scales, normalized, 1, GLIMMER_HIDDEN,
                               .25f, GLIMMER_RMS_EPS, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < GLIMMER_HIDDEN; ++i) {
        assert(__bfloat162float(raw[i]) == .25f);
        assert(__bfloat162float(normalized[i]) == 1.f);
    }

    // Check 21-bit logical + 5-bit delta encoding all the way past 1M context!
    for (int base : {0, 2048, 32768, 65536, 1048500}) {
        for (int r = 0; r < 32; ++r) {
            for (int d = 0; d <= r && d < 16; ++d) {
                int enc = answer_tree::encode(base + r, base + d);
                assert(enc < 0);
                assert((~enc & 0x1FFFFF) == base + d);
                assert(((~enc & 0x1FFFFF) + ((~enc >> 21) & 31)) == base + r);
            }
        }
    }

    constexpr int cap = 2112, window = 2048, slots = 2, rows = 32;
    auto k = buffer<int8_t>(slots * cap * 256);
    auto v = buffer<int8_t>(slots * cap * 256);
    auto ks = buffer<__half>(slots * cap * 4);
    auto vs = buffer<__half>(slots * cap * 4);
    auto q = buffer<__half>(rows * 4096);
    auto out = buffer<__nv_bfloat16>(rows * 4096);
    auto tmp = buffer<float>(rows * 4096 * 8);
    auto m = buffer<float>(rows * 32 * 8);
    auto l = buffer<float>(rows * 32 * 8);
    auto seq = buffer<int>(1), offset = buffer<int>(1), length = buffer<int>(64);
    // An irregular path with overlapping move destinations (e.g. 2 -> 1, 3 -> 2).
    constexpr int parent[] = {-1,0,0,2,3,1,4,6,7,8,2,5,6,3,0,10,9,6,8,15,18,19,12,0,23,24,21,22,14,0,26,30};
    int depth[rows] = {}, path[rows] = {1};
    for (int i = 1; i < rows; ++i) {
        path[i] = path[parent[i]] | (1u << i);
        depth[i] = depth[parent[i]] + 1;
    }
    std::memcpy(length + 1, path, sizeof path);
    auto pos = buffer<int>(1);
    *seq = 1;
    for (int i = 0; i < slots * cap * 4; ++i) ks[i] = vs[i] = __float2half(1);
    // Q=K=0 yields uniform attention. Give every draft row its own V
    // channel so even a single leaked sibling or missing ancestor is visible.
    // Test across sliding-window ring wraps (2030, 2100, 4210)!
    for (int start : {0, 63, 246, 300, 2016, 2030, 2100, 4210}) {
        *pos = start;
        std::memset(v, 0, slots * cap * 256);
        for (int i = 0; i < rows; ++i)
            for (int h = 0; h < 2; ++h)
                v[(cap + ((start + i) % cap)) * 256 + h * 128 + i] = 1;
        for (bool tree : {false, true}) {
            *length = tree ? answer_tree::tagged_length : 16;
            const int nrows = tree ? rows : 16;
            for (int splits : {1, 4, 8}) {
                int err = glimmer_gqa_decode_flash(q, k, v, ks, vs, seq, offset, length,
                    pos, 1, nrows, tmp, m, l, out, splits, cap, window, 1, 1, nullptr);
                assert(err == 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                for (int i = 0; i < nrows; ++i) {
                    const int lpos = start + (tree ? depth[i] : i);
                    const int min_vis = lpos - window + 1 > 0 ? lpos - window + 1 : 0;
                    const int n = (start - min_vis) + 1 + (tree ? depth[i] : i);
                    for (int j = 0; j < rows; ++j) {
                        bool visible = tree ? (path[i] & (1u << j)) : j <= i;
                        float actual = __bfloat162float(out[i * 4096 + j]);
                        assert(fabsf(actual * n - (visible ? 1.f : 0.f)) < .02f);
                    }
                }
            }
        }
    }

    // Fused and unfused reductions must interpret the packed scratch
    // identically. Include empty splits with stale data from the last call.
    constexpr int splits = 8;
    auto expanded = buffer<float>(rows * 4096 * splits);
    auto gate = buffer<__nv_bfloat16>(rows * GLIMMER_QGKV_DIM);
    auto ref_codes = buffer<uint8_t>(rows * 2048);
    auto ref_scales = buffer<uint8_t>(128 * 256);
    auto got_codes = buffer<uint8_t>(rows * 2048);
    auto got_scales = buffer<uint8_t>(128 * 256);
    for (int i = 0; i < rows * GLIMMER_QGKV_DIM; ++i)
        gate[i] = __float2bfloat16(float(i % 17 - 8) / 4);
    for (int start : {4210, 63, 246, 0}) {
        *pos = start;
        for (int i = 0; i < slots * cap * 256; ++i)
            v[i] = (i * 11 + i / 256) % 17 - 8;
        for (int n : {1, 16, rows}) {
            *length = n == rows ? answer_tree::tagged_length : n;
            assert(!glimmer_gqa_decode_flash_ex(q, k, v, ks, vs, seq, offset, length,
                pos, 1, n, tmp, m, l, out, gate, got_codes, got_scales, n, .02f,
                splits, cap, window, 1, 1, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int i = 0; i < n * 4096 * splits; ++i)
                expanded[i] = n == 1 ? tmp[i] : __half2float(reinterpret_cast<__half*>(tmp)[i]);
            gqa_merge_gate_to_nvfp4_kernel<false><<<dim3(n, 32), 128>>>(
                expanded, m, l, gate, ref_codes, ref_scales, n, n, splits, .02f);
            CUDA_CHECK(cudaDeviceSynchronize());
            assert(!std::memcmp(ref_codes, got_codes, n * 2048));
            assert(!std::memcmp(ref_scales, got_scales, 128 * 256));
        }
    }

    // Uniform attention over 16 draft tokens and 16 context tokens.
    // Different values in every lane exercise both halves of every pair.
    auto block = buffer<__half>(16 * 1024);
    auto values = buffer<__half>(16 * 1024);
    for (int i = 0; i < 16 * 1024; ++i)
        values[i] = __float2half(float(i % 128 - 64 + (i / 128) % 8));
    *seq = 0;
    *pos = 16;
    for (int ns : {1, 4, 16}) {
        assert(!glimmer_dflash_block_attn(q, block, values, block, values, seq, pos,
            tmp, m, l, out, 1, ns, 16, 2048, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int i = 0; i < 16 * 4096; ++i)
            assert(__bfloat162float(out[i]) == float(i % 128 - 64 + (i / 512) % 8));
    }
    *seq = 1;

    // Equal scores break ties by shortlist order. Distinct rows at each
    // depth make querying the physical row instead of depth observable.
    auto ids = buffer<int>(DFLASH_BLOCK_SIZE * 16);
    auto scores = buffer<float>(DFLASH_BLOCK_SIZE * 16);
    auto projection = buffer<__nv_bfloat16>(DFLASH_BLOCK_SIZE * 256);
    auto codebook = buffer<__nv_bfloat16>(DFLASH_BLOCK_SIZE * 16 * 256);
    auto proposals = buffer<int>(rows);
    auto first = buffer<int>(1);
    for (int i = 0; i < DFLASH_BLOCK_SIZE * 16; ++i) ids[i] = i;
    auto cells = buffer<int>(rows);
    auto ctx = buffer<int>(2);
    auto draft_block = buffer<int>(16), block_positions = buffer<int>(16);
    auto seq_rows = buffer<int>(rows), batch_seq = buffer<int>(1);
    ctx[1] = 230;
    for (int remaining : {31, 16, 15, 8, 4, 3, 2, 1}) {
        ctx[0] = ctx[1] - remaining;
        glimmer_dflash_mega_prep(seq, first, ctx, draft_block, block_positions, seq_rows,
                               cells, batch_seq, offset, length, pos, 1, 1, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const int limit = std::min(15, std::max(2, remaining - 1));
        assert(length[answer_tree::depth_index] == limit);
        for (int i = 0; i < DFLASH_BLOCK_SIZE; ++i) scores[i * 16] = 80.f;
        glimmer_dflash_candidate_select(first, ids, scores, projection, codebook,
                                       codebook, proposals, 1, 1, cells, length, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int i = 1; i < rows; ++i) {
            const unsigned mask = length[1 + i];
            const int d = __builtin_popcount(mask) - 1;
            assert(d >= 1 && d <= limit && proposals[i] / 16 == d);
            assert(cells[i] == answer_tree::encode(ctx[0] + i, ctx[0] + d));
            if (i <= limit) assert(d == i && proposals[i] == 16 * i);
        }
    }
    length[answer_tree::depth_index] = 15;
    for (bool confident : {false, true}) {
        cells[0] = 199;
        for (int i = 0; i < DFLASH_BLOCK_SIZE; ++i) scores[i * 16] = confident ? 80.0f : 0.0f;
        glimmer_dflash_candidate_select(first, ids, scores, projection, codebook,
                                        codebook, proposals, 1, 1, cells, length, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        // At most 15 edges can be accepted, even if 31 are proposed.
        for (int i = 1; i < rows; ++i) {
            const unsigned path = length[1 + i];
            const unsigned parents = path ^ (1u << i);
            const int depth = __builtin_popcount(parents);
            assert(depth > 0 && depth < DFLASH_BLOCK_SIZE);
            assert((unsigned)length[1 + (31 - __builtin_clz(parents))] == parents);
            assert(proposals[i] / 16 == depth);
            assert(cells[i] == answer_tree::encode(199 + i, 199 + depth));
            for (int j = 1; j < i; ++j) {
                const unsigned other = length[1 + j] ^ (1u << j);
                assert(other != parents || proposals[j] != proposals[i]);
            }
        }
        for (int i = 1; i < DFLASH_BLOCK_SIZE; ++i) {
            assert(proposals[i] == (confident ? 16 * i : 16 + i - 1));
            assert(length[1 + i] == (confident ? (2 << i) - 1 : 1 + (1u << i)));
            assert(cells[i] == answer_tree::encode(199 + i, confident ? 199 + i : 200));
        }
    }
    // A close runner-up at depth 1 must stay available even after the
    // winning branch grows. Equal scores at depth 3 make it more likely
    // to start the runner-up than to keep following the first branch.
    cells[0] = 23;
    for (int j = 0; j < DFLASH_BLOCK_SIZE * 16; ++j) scores[j] = -80.0f;
    scores[16 + 3] = 2.0f;
    scores[16 + 6] = 1.0f;
    scores[32 + 2] = 5.0f;
    glimmer_dflash_candidate_select(first, ids, scores, projection, codebook,
                                    codebook, proposals, 1, 1, cells, length, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    assert(proposals[1] == 19 && proposals[2] == 34 && proposals[3] == 22);
    assert(length[2] == 3 && length[3] == 7 && length[4] == 9);
    assert(cells[3] == answer_tree::encode(26, 24));
    // Linear selection always follows the top candidate at the next depth.
    glimmer_dflash_candidate_select(first, ids, scores, projection, codebook,
                                    codebook, proposals, 1, 0, nullptr, nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    assert(proposals[1] == 19 && proposals[2] == 34 && proposals[3] == 48);

    std::memcpy(length + 1, path, sizeof path);

    // Force every possible accepted path. Check bonus token, logical tap
    // positions and all four promoted KV planes at a nonzero slot offset,
    // BOTH linear (ring_cap=0) and wrapping across ring boundary (start=2100, ring_cap=2112)!
    auto layers = buffer<KvPlanes>(1);
    auto draft = buffer<int>(rows), target = buffer<int>(rows), taps = buffer<int>(rows);
    auto anchor = buffer<int>(1), count = buffer<int>(1), tokens = buffer<int>(rows);
    for (int test_case = 0; test_case < 2; ++test_case) {
        const size_t rcap = test_case == 0 ? 0 : (size_t)cap;
        const int start_pos = test_case == 0 ? 199 : 2100;
        *layers = {reinterpret_cast<uint4*>(k), reinterpret_cast<uint4*>(v),
                   reinterpret_cast<uint64_t*>(ks), reinterpret_cast<uint64_t*>(vs), (size_t)cap, rcap};
        for (int leaf = 0; leaf < rows; ++leaf) {
            *pos = start_pos;
            for (int i = 0; i < rows; ++i) {
                draft[i] = i;
                target[i] = 100;
                const int off = rcap ? ((start_pos + i) % (int)rcap) : (start_pos + i);
                const int cell = cap + off;
                k[cell * 256] = i;
                v[cell * 256 + 255] = 40 + i;
                layers->ks[cell] = 80 + i;
                layers->vs[cell] = 120 + i;
            }
            for (int i = leaf; i; i = parent[i])
                target[parent[i]] = i;
            // The bonus is present only in the second case, at the last
            // candidate of the next depth. It must never be accepted twice.
            std::fill_n(ids, 16 * DFLASH_BLOCK_SIZE, 0);
            if (test_case) ids[(depth[leaf] + 1) * 16 + 15] = 100;
            glimmer_dflash_mega_accept(draft, target, anchor, pos, taps, count, tokens,
                                       1, layers, 1, seq, length, ids, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            assert(*anchor == 100 && tokens[*count - 1] == 100);
            assert(tokens[DFLASH_BLOCK_SIZE - 1] == test_case);
            assert(*count == depth[leaf] + 1 && *pos == start_pos + *count);
            for (int i = 0; i < rows; ++i) {
                if (!(path[leaf] & (1u << i))) {
                    assert(taps[i] == -1);
                    continue;
                }
                const int d = depth[i];
                assert(taps[i] == start_pos + d);
                if (d) assert(tokens[d - 1] == i);
                const int off = rcap ? (taps[i] % (int)rcap) : taps[i];
                const int cell = cap + off;
                assert(k[cell * 256] == i && v[cell * 256 + 255] == 40 + i);
                assert(layers->ks[cell] == 80 + i && layers->vs[cell] == 120 + i);
            }
        }
    }
    // The last word is a real token when all 15 edges match. No shortlist
    // exists for the bonus at depth 16.
    *pos = 199;
    for (int i = 0; i < rows; ++i) {
        draft[i] = i;
        target[i] = i == 15 ? 777 : i + 1;
        length[1 + i] = i < 16 ? (2u << i) - 1 : (1u << i) | 1u;
    }
    glimmer_dflash_mega_accept(draft, target, anchor, pos, taps, count, tokens,
                               1, layers, 1, seq, length, ids, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    assert(*count == 16 && *anchor == 777 && tokens[15] == 777);
    for (int i = 0; i < 15; ++i) assert(tokens[i] == i + 1);

    // Checkpoint roundtrip at a nonzero offset and slot. A single changed
    // byte in either plane or scale must invalidate a previously exact key.
    auto saved = buffer<CheckpointCell>(rows);
    auto changed = buffer<int>(1);
    auto snapshot = [&](bool restore, int* mismatch) {
        assert(glimmer_checkpoint_kv(layers, 1, 1, 2016, rows, saved, restore, mismatch, nullptr) == 0);
        assert(cudaDeviceSynchronize() == cudaSuccess);
    };
    auto live = cap + 2016 + rows - 1;
    uint8_t* fields[] = {
        reinterpret_cast<uint8_t*>(k + live * 256 + 255),
        reinterpret_cast<uint8_t*>(v + live * 256),
        reinterpret_cast<uint8_t*>(layers->ks + live) + 7,
        reinterpret_cast<uint8_t*>(layers->vs + live)
    };
    for (auto field : fields) {
        *field = 7;
        snapshot(false, nullptr);
        *field = 42;
        snapshot(true, nullptr);
        assert(*field == 7);
        *changed = 0;
        snapshot(false, changed);
        assert(*changed == 0);
        *field ^= 1;
        snapshot(false, changed);
        assert(*changed == 1);
        *changed = 0;
        snapshot(false, changed);
        assert(*changed == 0);
    }

    // The retry path supplies an untrusted linear draft. A mismatch at
    // any position must emit the target's bonus and invalidate the tail.
    for (int n = 0; n < DFLASH_BLOCK_SIZE; ++n) {
        *pos = 199;
        for (int i = 0; i < DFLASH_BLOCK_SIZE; ++i) {
            draft[i] = 10 + i;
            target[i] = i == n ? 101 : 11 + i;
        }
        glimmer_dflash_mega_accept(draft, target, anchor, pos, taps, count, tokens,
                                   1, nullptr, 0, seq, length, nullptr, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        assert(*count == n + 1 && *pos == 200 + n && *anchor == 101);
        for (int i = 0; i < DFLASH_BLOCK_SIZE; ++i) {
            assert(taps[i] == (i <= n ? 199 + i : -1));
            if (i <= n) assert(tokens[i] == target[i]);
        }
    }
    puts("Verified linear and tree attention, all 32 paths, tap positions and KV promotion.");
}
