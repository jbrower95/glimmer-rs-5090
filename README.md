# `glimmer-rs-5090`

A from-scratch **Rust + Blackwell `sm_120a` CUDA** inference engine custom-tailored for **Meta's Muse-Glimmer-1.5-30B-NVFP4** (with built-in **DFlash2** 16-token block-diffusion speculative decoding) on a single **NVIDIA RTX 5090** (32 GiB GDDR7, Blackwell `sm_120a`).

Built to push the RTX 5090 to its physical silicon limits across single-stream latency, 1M-token context length, and extreme multi-agent parallelism.

---

## Key Highlights

- **Custom Blackwell `sm_120a` NVFP4 Tensor Core GEMM (`cuda/nvfp4_m16_tc.cu`)**:
  - Hand-assembled native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` with XOR shared-memory swizzling, split-K and Blackwell Programmatic Dependent Launch (PDL). The `cp.async.cg` pipeline uses three stages for up to 16 rows and two for 17–32 rows. Full 16- and 32-row projections skip tail checks when K is divisible by 256.
  - Beats **NVIDIA `cuBLASLt 13.2` by 2.09×–4.62×** at `M ≤ 16` with `0.00000` max error, hitting **100.3% of empirical GDDR7 read bandwidth** on `ffn_gate_up`.
- **Zero-Sync Single-Mega-Graph DFlash2 Loop (`src/dflash.rs`, `cuda/dflash2.cu`)**:
  - The default uncached path runs `prep → DFlash2 5-layer draft → 52-layer target verify → GPU prefix accept → tap ingest` inside **one CUDA Graph launch** (13.4 ms per pass in the [fresh Mesh benchmark](#fresh-generation-with-verification-caching-disabled)) with GPU-resident state, pinned host D2H buffers, zero draft/verify syncs, and zero H2D token roundtrips.
- **Native PTX 9.2 FP4→BF16 & Deep Kernel Fusion (`cuda/nvfp4_gemv.cu`, `cuda/quant_norm.cu`, `cuda/attention.cu`)**:
  - `cvt.rn.bf16x2.e2m1x2` + `BFMA2` GEMV (`85.3 tok/s` raw `M=1` short ctx, `80.5 tok/s` @ 2K — **91.5% of empirical GDDR7 roofline**).
  - Single-pass 13 KB shared-memory `residual_postnorm_to_nvfp4` with inline tap writes, fused split-KV `gqa_merge_gate_to_nvfp4`, stacked DFlash QKV/KV projections, native PTX `mma.sync.m16n8k16` drafter attention (`2.2×`), and 16-warp parallel `CandidateSelector` (`5.8×`).
- **Full 1,048,576 (1M) Context on a Single RTX 5090 (`src/engine.rs`)**:
  - For 16 slots sharing 1,048,576 tokens, the hybrid INT8 KV cache uses about 8.59 GiB including scales. Each of the 39 sliding layers reserves 6,144 cells per slot. Prefill writes up to 4,096 positions before any query reads the previous 2,048-token window. A smaller ring can overwrite keys or values the earliest queries still need. The 13 global layers retain the full context.
- **Host DDR5 RAM Prefix Cache over Pinned PCIe DMA (`src/ram_cache.rs`)**:
  - Snapshots & restores a full **262K-token KV state in `76.5 ms`** (`24.6 GB/s` = `3.43M eff tok/s`, **633× faster than recomputing prefill**).
- **Extreme Multi-Agent Parallelism**:
  - Up to **32 concurrent Batched DFlash2 agents** (`M=512`, **`4,895.0 tok/s`**) and **256 concurrent Raw W4A4 agents** (**`5,498.5 tok/s`**) on one RTX 5090.

---

## Mesh benchmark with answer budgeting

### Fresh generation with verification caching disabled

On December 21, 2026, the [depth-limited tree build](https://github.com/jbrower95/glimmer-rs-5090/commit/1ee135a6db0062ec5a062a143a8ab4b7129ad63b)
averaged **417.6 tok/s** on one RTX 5090. The **500 tok/s goal remains open**.
This is the arithmetic mean of all 15 single-stream `decode-v1` samples
from five consecutive standard Mesh 1.0.4 runs. Mesh displays each run's
peak. The mean including prefill and transport was 366.5 tok/s.

| Build in test order | Trials | Mean tok/s | Peak tok/s | GSM8K per run |
|---|---:|---:|---:|---:|
| Packed attention and full tiles | 15 | 405.2 | 416.1 | 15/16 |
| Original kernels | 15 | 407.9 | 412.0 | 15/16 |
| Packed attention and full tiles | 15 | 412.7 | 419.4 | 15/16 |
| Depth-limited tree | 15 | 417.6 | 420.3 | 15/16 |

[Depth-limited trials](benchmarks/mesh-acceptance-2026-12-21.csv) · [Packed attention trials](benchmarks/mesh-decode-fresh-2026-12-21.csv) · [Original kernel trials](benchmarks/mesh-decode-fresh-baseline-2026-12-21.csv)

Each set began with a service restart. Exact greedy verification and
answer budgeting were enabled. Mesh repeats one prompt and ordinary prompt
KV reuse was enabled. All trials generated 128 tokens, including reasoning
and control tokens, with **zero verification-cache hits and zero retry
windows**. All 16 math answers parsed in every run.

The [previous build](https://github.com/jbrower95/glimmer-rs-5090/commit/90272124ca441a8c95b2334a405fd8d3a5b4feb3)
averaged 408.9 tok/s over its two sets. Both builds used five passes to
reach the switch at token 66 and 17 answer passes. The timing difference
on this prompt cannot be attributed to fewer verification passes.

#### Where speculation stops

The switch adds six header tokens and the first answer token. The tree
then generates the remaining 55 tokens. In each trial, eight answer passes
ended because the target token was missing from the draft's top 16, eight
because it was on the shortlist but absent from the selected branch,
and one because the request reached its output limit.

The server averaged 306.5 ms per request during decode, including 11.7 ms
for the switch and 13.4 ms per pass. At that cost, 500 tok/s allows
18 passes in 256 ms, including 13 after the switch.

A separate diagnostic recorded draft coverage at every possible starting
offset of one fixed answer segment. The [coverage data](benchmarks/mesh-answer-coverage-2026-12-21.csv)
contains only offsets and lengths. A blank observed length marks a position
inside a pass. Each maximum includes the target bonus token.
Starting at the end with zero passes, take one plus the minimum pass count
over all offsets reachable in one step. This gives an optimistic lower
bound with perfect knowledge of the next tokens and no extra drafting cost.

| Draft shortlist width | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|
| Minimum answer passes on that sequence | 14 | 13 | 12 | 9 | 9 |

With the current shortlist, even 14 answer passes plus the five earlier
passes would give about 481 tok/s at the measured cost. These estimates
apply only to the recorded sequence. Wider lists require more scoring,
and a different tree can change the generated sequence.

In a [separate paired check](benchmarks/tree-depth-2026-12-21.csv), 12
prompts spanning prose, explanations and code ran with seven output limits
from 64 to 160 tokens. Each build started with a fresh server and used the
same request order. Limiting tree depth reduced total answer passes from
1,211 to 1,204. Seven requests saved one pass each. The rest were unchanged
in pass count. One of 84 messages differed. Each accepted edge must still
match the target argmax, but different row layouts can change rounding.

#### Reproduction

To reproduce the fresh benchmark, start the server with the model path
set as in [Serving Glimmer locally](#serving-glimmer-locally).

```bash
./target/release/glimmer-rs serve --host 127.0.0.1 --port 8090 \
  --slots 16 --slot-ctx 65536 --reserve-answer --no-verification-cache
```

In another shell, confirm that `/v1/status` reports `reserve_answer: true`
and `verification_cache: false`. With this model registered in Mesh, run
the full benchmark five times on an idle host without restarting.

```bash
for run in 1 2 3 4 5; do
  mesh benchmark --model glimmer-15-30b > "mesh-run-$run.json" || break
done
```

### Historical result with verification caching enabled

On December 21, 2026, the RTX 5090 averaged **881.3 tok/s** across 15
single-stream decode trials. Mesh repeats one prompt. The fresh request ran
at **403.4 tok/s**, the second request populated the verification cache at
**404.0 tok/s**, and the 13 warm trials averaged **954.8 tok/s**. Expect the
benefit on repeated prefixes. The previous build averaged 410.2 tok/s on
the same five-run test.

| Run | Trial 1 (tok/s) | Trial 2 (tok/s) | Trial 3 (tok/s) | Mean (tok/s) | GSM8K |
|---:|---:|---:|---:|---:|---:|
| 1 | 403.4 | 404.0 | 925.0 | 577.5 | 15/16 |
| 2 | 960.4 | 963.4 | 945.2 | 956.3 | 15/16 |
| 3 | 965.1 | 961.5 | 965.4 | 964.0 | 15/16 |
| 4 | 930.4 | 943.7 | 963.8 | 946.0 | 15/16 |
| 5 | 964.1 | 964.9 | 959.6 | 962.9 | 15/16 |

[Trial data](benchmarks/mesh-decode-2026-12-21.csv) · [Engine revision](https://github.com/jbrower95/glimmer-rs-5090/commit/f66371c0e1ed34f491423656b006e36c724f009d) · [How verification caching works](#verification-cache-for-repeated-prefixes)

The arithmetic mean includes all three `decode-v1` samples from each run.
Mesh displays the best sample per run. Dividing all 1,920 tokens by total
decode time gives 807.7 tok/s. The mean end-to-end rate including prefill
and transport was 683.3 tok/s. All trials switched to the answer after
66 tokens, used the full 128-token budget and recorded zero retry windows.
Every math run parsed all 16 answers.

This earlier test used the same loop with verification caching enabled
on a freshly started server. The two warm-up trials count toward the mean.

For comparison, eight additional pairs of direct API calls gave identical
responses with the verification cache disabled and warm. Those prompts
covered prose, explanations and code. They averaged 367.6 tok/s with the
cache disabled and 859.5 tok/s warm.

## Benchmarks vs. Basalt (RTX 5090, `Muse-Glimmer-1.5-30B-NVFP4.basalt`)

### Head-to-Head Summary

| Benchmark Scenario | Basalt | `glimmer-rs` | Speedup |
|---|---:|---:|---:|
| **Single-Stream Rust Coding (`code_lru`, 512 tok)** | `295.5 tok/s` | **`569.0 tok/s`** (`15.00 ms/win`) | **1.93×** |
| **Single-Stream JSON (peak)** | `817.0 tok/s` | **`923.9 tok/s`** *(512-tok: `772.2`)* | **1.13×** |
| **Long-Context Decode @ 65K ctx** | `175.6 tok/s` | **`374.5 tok/s`** | **2.13×** |
| **Long-Context Decode @ 131K ctx** | `141.6 tok/s` | **`360.1 tok/s`** | **2.54×** |
| **Long-Context Decode @ 262K ctx** | `122.6 tok/s` | **`315.0 tok/s`** | **2.57×** |
| **Prefill (2K → 262K ctx)** | `17,248 → 4,918 tok/s` | **`17,730 → 5,414 tok/s`** | **1.03×–1.10×** |
| **4 Concurrent Agents @ 1K ctx** (Batched DFlash2) | `519.3 tok/s` | **`1,429.2 tok/s`** (`357 tok/s/agent`) | **2.75×** |
| **8 Concurrent Agents @ 1K ctx** (Batched DFlash2) | `661.5 tok/s` | **`2,301.8 tok/s`** (`288 tok/s/agent`) | **3.48×** |
| **16 Concurrent Agents @ 1K ctx** (Batched DFlash2) | `1,240.7 tok/s` | **`4,497.4 tok/s`** (`281 tok/s/agent`) | **3.62×** |
| **32 Concurrent Agents @ 1K ctx** (Batched DFlash2) | `675.7 tok/s` | **`4,895.0 tok/s`** (`153 tok/s/agent`) | **7.24×** |
| **16 Concurrent Agents @ 16K ctx** (Batched DFlash2) | `185.0 tok/s` | **`2,974.8 tok/s`** (`186 tok/s/agent`) | **16.08×** |
| **256 Concurrent Agents @ 1K ctx** (Raw W4A4) | — | **`5,498.5 tok/s`** (`21.5 tok/s/agent`) | **Peak record** |
| **1,048,576 (1M) Context Verify** | — | **`29.82 ms` verify** (`~180–260 tok/s`) | Full 1M INT8 KV |

### Custom `nvfp4_m16_tc.cu` vs. NVIDIA `cuBLASLt 13.2` (`M = 16`)

| Projection | Shape (`N × K`) | `cuBLASLt 13.2` | `nvfp4_m16_tc` | Speedup | Max Error |
|---|---|---:|---:|---:|---:|
| `attn_qgkv` | `8704 × 6656` | `25.89 µs` | **`11.02 µs`** | **2.35×** | `0.00000` |
| `attn_o` | `6656 × 4096` | `18.47 µs` | **`7.99 µs`** | **2.31×** | `0.00000` |
| `ffn_down` | `6656 × 19968` | `41.94 µs` | **`20.07 µs`** | **2.09×** | `0.00000` |
| `ffn_gate_up` | `39936 × 6656` | `110.57 µs` | **`105.52 µs`** | **1.05×** (`100.3%` BW) | `0.00000` |
| `dflash_fc` | `6656 × 6656` | `20.35 µs` | **`8.79 µs`** | **2.32×** | `0.00000` |
| `dflash_kv` | `1024 × 6656` | `18.46 µs` | **`3.99 µs`** | **4.62×** | `0.00000` |

---

## Architecture

```text
glimmer-rs/
├── build.rs                # Compiles Blackwell sm_120a CUDA kernels via nvcc (PTX 9.2)
├── src/
│   ├── main.rs             # CLI, HTTP server entry point and benchmark suites
│   ├── server.rs           # Request scheduling, streaming, metrics and lifecycle
│   ├── checkpoint.rs       # Bounded verification cache for exact repeated prefixes
│   ├── chat.rs             # Chat templates, recipient parsing and tool calls
│   ├── basalt_loader.rs    # Zero-copy mmap loader for .basalt NVFP4 checkpoints
│   ├── tokenizer.rs        # Native Rust BPE tokenizer loaded from checkpoint metadata
│   ├── cuda_ffi.rs         # Zero-overhead CUDA Runtime, Graph, and kernel FFI bindings
│   ├── engine.rs           # 52-layer hybrid sliding/global engine, INT8 KV, CUDA Graphs
│   ├── dflash.rs           # 5-layer DFlash2 drafter, Zero-Sync Mega-Graph, Batched DFlash2
│   └── ram_cache.rs        # Pinned host DDR5 RAM KV prefix cache over PCIe DMA
└── cuda/
    ├── common.cuh          # Blackwell PTX 9.2 helpers (cvt.rn.bf16x2.e2m1x2, warp ops)
    ├── nvfp4_m16_tc.cu     # Custom sm_120a mma.sync.m16n8k64 NVFP4 Tensor Core GEMM + PDL
    ├── nvfp4_cublas.cu     # L2-cold Split-K cuBLASLt NVFP4 & BF16 GEMM wrapper
    ├── nvfp4_gemv.cu       # Bandwidth-optimal M=1 W4A16 NVFP4 GEMV
    ├── quant_norm.cu       # Fused smem RMSNorm + Residual + Tap Write + NVFP4 quantizers
    ├── attention.cu        # FlashAttention-2 prefill + Split-KV GQA decode + INT8 KV
    ├── dflash2.cu          # PTX mma.sync drafter attn, grouped conv, TopK-16, selector, Mega-Graph
    └── hw_bench.cu         # Empirical GDDR7 STREAM & Tensor Core roofline microbenchmark
```

---

## Requirements & Building

- **GPU**: NVIDIA RTX 5090 (Blackwell `sm_120a`, 32 GiB VRAM)
- **CUDA Toolkit**: CUDA 13.2+ (`nvcc` supporting `-gencode=arch=compute_120a,code=sm_120a` and PTX ISA 9.2)
- **Rust**: Rust 1.85+ (Edition 2024)
- **Model**: `Muse-Glimmer-1.5-30B-NVFP4.basalt`

```bash
# Point CUDA_HOME to your CUDA 13.2+ toolkit if not at /usr/local/cuda
export CUDA_HOME=/usr/local/cuda
# Optional: extra shared library directory for libcudart/libcublasLt if installed separately
# export CUDA_LIB_DIR=/path/to/cuda/libs

cargo build --release
```

The [cuBLASLt 13.11 runtime trial](benchmarks/cublaslt-2026-12-24.md)
compares sustained and synchronized workloads on an RTX 5090 and explains
how to validate a library upgrade. The build requirements are unchanged.

### Serving Glimmer locally

The server reads the tokenizer, chat template and weights from a single
`.basalt` file. It runs independently of the Basalt server. Keep the listener
on loopback because the inference and model lifecycle endpoints have no
built-in authentication.

```bash
export GLIMMER_MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4.basalt
./target/release/glimmer-rs serve --host 127.0.0.1 --port 8090 \
  --slots 16 --slot-ctx 65536 --reserve-answer
```

The 16 slots share 1,048,576 context tokens. A long prompt can occupy
multiple contiguous slots, reducing concurrency. The API supports text
input and output. The optional `--reserve-answer` flag switches from
reasoning to the answer at the first decode window crossing half the
output budget if the model is still reasoning. This applies to chat
without tools. The control tokens count toward the original output limit.

A single output token needs one free context position. For larger budgets,
the server needs at least 16 free positions for a physical verification
window. Requests without that space receive HTTP 400 before streaming.
A generation error after streaming starts produces an error event.

#### Tool calls and Messages

Both chat APIs check the whole group of tool calls before releasing any
of them. A named choice permits only that name. Calls that violate the
choice produce an error, and a token limit still discards pending calls.
The names `self`, `user` and `commentary` are reserved Glimmer channels.
Declarations or prior tool calls using these names receive HTTP 400.

On `/v1/messages`, a failed tool result keeps its original content with a
`[Tool error]` prefix. Setting `"thinking": {"type": "disabled"}` skips
the reasoning preamble for plain answers and omits thinking blocks in
both JSON and streaming responses. Automatic tool selection can still
use internal tokens at Glimmer's lowest reasoning level. Those tokens
count toward the budget and usage.

#### Sampling

The serving endpoints use the [Meta NVFP4 generation settings](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/main/generation_config.json)
when sampling fields are omitted. Set these fields at the top level of each request.

| Field | Default | Behavior |
|---|---:|---|
| `temperature` | 1.0 | Zero selects the original greedy path. |
| `top_k` | 64 | Keep the best K tokens. Use 0 or −1 for the whole vocabulary. |
| `top_p` | 0.95 | Keep the smallest prefix reaching this mass, including the crossing token. |
| `min_p` | 0 | Optional minimum weight relative to the best token, before nucleus filtering. |
| `seed` | random per request | Optional 64-bit integer. |

For the greedy benchmarks above, explicitly send `"temperature": 0`.
The CLI benchmarks remain greedy. Penalty fields are unsupported.
Top-k 1 and top-p 0 also select greedy decoding.

The target model samples after logit scaling and softcapping. Filtering
excludes padded vocabulary entries and breaks exact logit ties by token ID.
The draw counter follows the generated position, including any forced
answer header. Rejected draft rows and other clients do not advance it.
Each DFlash draft token must match the target draw for the corresponding
prefix. Both linear and tree verification commit a single path and the
next target prediction. Sampling may reduce draft acceptance and throughput.
A fixed seed repeats the draws, though rounding can change logits under
different batching, prefix cache and attention layouts.

For batches in which every sampled lane uses top-k at most 64, the GPU
keeps the best 64 tokens in each 4,096-token tile and merges those lists
with a stable sort. Draft selection uses the same algorithm for the top 16.
The Kth largest thread maximum gives a lower bound on the Kth largest
tile score. Compact all scores at or above that bound in vocabulary order
to preserve ties. If more than 256 qualify, sort the entire tile. Target
sampling and draft selection reuse the same workspace on one stream.

Any sampled lane requesting a wider or
unbounded distribution selects the original full sort for the batch.
Greedy lanes keep their argmax result. The CUDA graph cache distinguishes
all three modes. Both sampling paths share the filter, RNG and workspace.

The GPU test compares a captured graph to a CPU reference using synthetic
logits and checks the full target and draft shortlists against a stable CPU
ranking, including ties, concentrated winners and padded rows. The HTTP test needs an idle server on port 8090.

```bash
nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --expt-relaxed-constexpr \
  -I"$CUDA_HOME/include/cccl" tests/sampling.cu -o target/check-sampling
./target/check-sampling
python3 tests/serve_sampling.py
```

#### Draft verification

Both linear and 32-row tree drafters use raw unnormalized token embeddings
(`glimmer_draft_embed`), matching Muse-Glimmer's DFlash2 training recipe, while
the target model retains embedding RMSNorm.

For single-sequence requests up to 32,768 context tokens (chat, coding, tool
calls, and messages), the GPU ranks continuations by cumulative log
probability with a small bonus per edge. Each 16-position DFlash block supplies
candidates for up to 15 steps. The target verifies the anchor and 31 guesses
together using two attention tiles, with 21-bit logical / 5-bit delta position
encoding (supporting >1M context) and a 2,112-cell sliding KV ring (`2048 + 64`
guard cells) so tree writes and KV compaction wrap cleanly across the 2,048-token
sliding window without colliding with live keys. Each row sees only its ancestors
and itself, and sliding-window masking uses each node's true logical depth. The
engine commits a single matching path plus the next prediction (at most 16 tokens
per pass). Near the output limit, the tree reserves one token for that
bonus and redirects deeper guesses to siblings. The minimum depth is two
so the 16-wide shortlist can still fill 31 distinct edges. The server
truncates output at the requested limit. Batches (`B >= 2`) and contexts above 32,768 tokens use linear drafts.

The draft and multi-row target attention kernels store pairs of FP16
accumulators directly in the split buffer. They widen them to FP32 at
merge time, halving the bytes transferred for these partial outputs.
The single-token path still uses FP32 scratch. Empty target splits write
zero probability mass so the merge can skip their output vectors.

Set `"answer_tree": false` on a chat request to compare linear decoding
with the same answer budget. Greedy wording can differ across the two
attention layouts. Non-streaming chat replies include `timings.budget`
when the switch occurs, with the window and token counts before the switch,
transition time, header length and number of tree windows after the switch.
Four counters partition those windows. `tree_output_limit` counts paths
that fill the remaining token budget. For other paths, `tree_full_block`
counts all 15 guesses matching, `tree_outside_shortlist` counts missing
draft candidates, and `tree_pruned` counts shortlisted tokens missing
from the verified parent's children. These describe GPU paths before
the server applies stop tokens.

When a prompt repeats, the server prefers to keep its KV prefix in a
free slot. A different request sharing fewer than 256 tokens can use an
empty slot instead. On equal prefix matches, the server prefers to keep
the repeated prompt. This never reserves capacity or skips generation.

For a multi-slot request, the server checks all free contiguous spans for
the longest usable prefix. Only matching rows from the previous input are
eligible. The server processes the assistant's generated suffix again as
input, so a client can omit reasoning or reserialize a tool call without
losing the unchanged history. In `timings`, `cache_n` counts reused rows and
`prompt_n` counts newly processed rows.

Prefill uses separate projection choices for the target and draft model.
It prefers unsplit reductions, accumulates draft features in fixed 128-row
tiles and groups sliding attention keys by absolute position. These choices
limit rounding differences when a cache hit changes the prefill chunk size.

### Verification cache for repeated prefixes

The first request runs the normal graph. When a prompt repeats in the same
slot, the engine can record intermediate activations after layer 38 of 52.
A later request still runs DFlash and generates its own candidate tree.
For each window, the engine compares the position, candidate IDs, ancestor
masks and the exact earlier-layer KV bytes (including scales). It checks
the entire prefilled prefix on the first window and newly committed cells
thereafter. A mismatch discards that window and all later checkpoints.

On a hit, the engine restores the residual, packed input, hidden-state taps
and speculative KV cells. The final 14 layers, vocabulary head, acceptance
and KV promotion run normally. The cache holds no output scores or finished
answers. It stores one trace of up to 64 windows, consumes about 192 MiB
of GPU memory on demand, and is freed on unload. It falls back to the
normal graph for batches, linear drafts, retries, low memory during
allocation and contexts beyond the first 2,048 tokens.

`timings.checkpoint_hits` counts reused windows. Set
`"verification_cache": false` to bypass recording and reuse for a request.
To disable both recording and reuse across the entire server, pass
`--no-verification-cache` or set `GLIMMER_VERIFICATION_CACHE=0` before
launch. A request cannot override the server-wide disable. The switch
leaves ordinary prompt KV reuse and the separate opt-in retry setting
unchanged. Mesh repeats its speed prompt. Report fresh and warm rates separately
when interpreting its average, since different prompts usually see no hits.

### Serving regression checks

Run `cargo test --release --locked` for the allocator, stop matching and tool policy tests.
The capacity test exercises the same admission checks as the GPU worker
without launching a window outside the allocation. Run both HTTP suites
on an idle instance at `127.0.0.1:8090` configured with 16 slots of 65,536 tokens each.
Run `python3 tests/serve_contracts.py -v` and `python3 tests/serve_regressions.py -v`.
The first suite checks tool failure history, forced choices, reserved names,
disabled thinking and invalid streaming requests. Both suites warm the prompt
cache. The second checks reuse after appending a generated
token and after overwriting part of a 66k-token prompt. It also checks split
and within-token stops, Messages tool choice, streaming event order and
truncated tool input. The tests inspect generated calls without executing them.

### Attention retrieval regression

Run `python3 tests/attention_retrieval.py` to check the fixtures and scorer offline.
With an idle Glimmer server on port 8090 and at least 65,536 tokens available,
run the live check before and after changes to prefill, attention or caching.
Use fresh output files for each run.

```bash
python3 tests/attention_retrieval.py --live --report retrieval.md > retrieval.jsonl
```

Include the Markdown table in performance reports. The 12 seeded prompts use
low reasoning effort and the server's sampling defaults. They test three
markers near 10%, 50% and 90% of each prompt and a fourth, absent key.
The six varied-note prompts rotate all assignments of names to positions.
Each answer must match the JSON array in the requested order with a real
null for the missing key and a normal stop. The command exits nonzero on
a miss or an incomplete run. Only complete runs produce the Markdown file.

The [reference run](benchmarks/attention-retrieval-2026-12-23.md) scored
12/12 after the sliding-ring fix and 2/12 before. Recheck misses with the
same checkpoint and settings. The CUDA prefill test below compares against
non-wrapping storage independently of sampled text.

### Draft cache after interrupted output

A verification window can commit more rows than the client receives.
The server tracks the GPU's actual position. If a shorter prompt needs
draft entries that have already wrapped, the server rebuilds its last
2,048 rows. Target attention also needs an intact window before the replay.
The server falls back to a full prefill when that history is unavailable.

On an idle server, run the following checks.

- `python3 tests/draft_wrap.py` covers interrupted output and generated continuations across the wrap boundary.
- `python3 tests/chat_prefix.py` alternates tool results and user messages, then repeats the final input.
- `python3 tests/prefix_reuse.py` compares seeded outputs after full, partial and repeated prefills.

### Tool-loop regression checks

With tools available, the server adds a short advisory to the last tool
result in the rendered prompt after three identical inspection groups or
an A/B/A/B cycle. This applies to matching read calls and a limited subset
of grep and sed commands. Arguments and results must match after alignment
by call ID, ignoring source handles on context excerpts. Forced tool openings
skip the advisory. It does not block calls, change client history or verify
completion. Set `"loop_guard": false` to opt out, also when counting tokens.

Run `python3 tests/tool_loops.py` for offline scoring tests. With a local
server on port 8090, `python3 tests/tool_history.py` checks rendering,
including 108 turns with 216 out-of-order read results and a changed last
result. Rendering uses no GPU generation.

For a bounded behavioral comparison on an idle GPU, run

```bash
python3 tests/tool_loops.py --live --compare --seeds 11 47 81 97 > tool-loops.jsonl
python3 tests/tool_loops.py --live --incident --compare --seeds 11 47 81 97 > paired-reads.jsonl
```

Each synthetic Swift history starts with successful repeated inspections.
The probes cover one read, paired reads, grep, sed and alternating commands
with either full results or shortened excerpts. For each case they try greedy
decoding and one sampled run per seed at high reasoning effort. The comparison
alternates which variant runs first. The warning variant enables the server
advisory. Use `--notice` for that variant alone or omit both flags to
explicitly disable the advisory. `--incident` starts with 108 synthetic
paired reads, reversed result order and changing source handles. It models
the shape of a runaway session without replaying private prompts.

The harness never runs commands or edits files. It accepts only one
structured request for the exact edit. A retry followed by that request
counts as recovery. Three more consecutive turns containing only previously
successful inspections count as a loop, even with fresh call IDs. A different
query stops the replay and is reported separately. The live probe exits
nonzero if any tested case misses the edit, including the baseline. Keep
this diagnostic separate from deterministic CI. In production, the caller
owns the retry limit and verification of actual file changes.

### Coding throughput

Run `python3 tests/coding_workers.py` to validate the grader, broken fixtures
and cutoff handling. Requires Linux, bubblewrap with user namespaces,
prlimit and Python under /usr. Each generated solution runs with an isolated
network, read-only runtime, a single read-only input file and resource limits.
Expected values stay with the grader outside the sandbox. There is no
unsandboxed fallback.

On an idle local server, add `--live` to run the same 16 Python tickets at
1, 4 and 16 concurrent workers. Eight repair tasks have two tickets each.
Workers get up to five requests, two writes and eight checks per solution.
Scores include model, tool, sandbox and retry time, excluding idle checks
between batches. `--retry-length` discards a truncated turn and allows one
retry within the five requests. This is a benchmark option only. It does
not change production retry policy. These short exercises measure tested
repairs per minute and cannot predict full repository task completion.

### Optional retry drafts

For repeated chat requests, set `"retry_draft": true` on both the first
request and its retry. This is off by default. After a forced answer
transition, a matching slot can suggest blocks of 15 tokens from the
previous continuation. The entire token prefix must match, including
the prompt, reasoning, control tokens and answer so far. The target
runs on every block and stops accepting guesses at the first mismatch.
Normal speculation resumes on divergence or when fewer than 15 guesses
remain. As with other changes in attention layout, the wording may vary.
This mode uses the existing slot history and bypasses verification checkpoints.

`timings.budget.retry_windows` counts these verification passes and
`retry_accepted` counts their accepted guesses, excluding bonus tokens.
Keep retries disabled and check for zero checkpoint hits when measuring fresh generation.

On an idle server started as above, run `python3 tests/answer_budget.py` to
check short and long contexts. Run `python3 tests/verification_cache.py`
to compare complete responses with caching on and off, including a budget
change and a continuation past the trace limit. With server-wide caching
disabled, the same test checks that repeated requests cannot enable it.
The CUDA test checks packed attention reductions, embeddings,
attention masks, branch selection, acceptance and cache updates without
loading weights.

```bash
nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --expt-relaxed-constexpr \
  tests/answer_tree.cu -o target/check-answer-tree
./target/check-answer-tree

nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --expt-relaxed-constexpr \
  tests/nvfp4_rows.cu -o target/check-nvfp4-rows
./target/check-nvfp4-rows

nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --expt-relaxed-constexpr \
  tests/attention_decode.cu -o target/check-attention
./target/check-attention

nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --expt-relaxed-constexpr \
  tests/prefill_ring.cu -o target/check-prefill-ring
./target/check-prefill-ring

nvcc -O3 -std=c++20 -arch=sm_120a --use_fast_math --expt-relaxed-constexpr \
  tests/projection_rows.cu cuda/nvfp4_m16_tc.cu -lcublasLt -o target/check-projections
./target/check-projections
```

Use this backend block in the Mesh configuration and keep clients pointed
at Mesh. The `llama-cpp` adapter verifies slot capacity through `/props`.
The model owner remains `glimmer-rs`.

```json
{
  "backend": {
    "kind": "llama-cpp",
    "url": "http://127.0.0.1:8090",
    "slots": 16,
    "tokenizer_path": "/v1/mesh/count_tokens",
    "idle_path": "/v1/status"
  }
}
```

Once `/v1/status` reports `loaded: true`, check the live server with
`python3 tests/serve_smoke.py`. The test sends a short generation to the
local GPU. Run `mesh doctor` to verify registration. During startup and
after an unload, `/v1/models` omits the model until it is ready to serve.

### Running Benchmarks & Verification

```bash
export GLIMMER_MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4.basalt

# 1. Measure empirical GDDR7 & Tensor Core hardware roofline
./target/release/glimmer-rs hw-bench

# 2. Verify numerical greedy accuracy (W4A16 and FullW4A4)
./target/release/glimmer-rs verify centered w4a16
./target/release/glimmer-rs verify centered w4a4

# 3. Quick single-stream + prefill KPI benchmark (+ optional X-ray profiler)
./target/release/glimmer-rs bench-exp
./target/release/glimmer-rs bench-exp xray

# 4. Full benchmark suite (workloads, 512..262K sweep, 1M ctx, 1..32 DFlash2 & 1..256 Raw W4A4 agents)
./target/release/glimmer-rs bench-all
```
