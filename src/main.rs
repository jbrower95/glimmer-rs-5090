mod basalt_loader;
mod chat;
mod checkpoint;
mod cuda_ffi;
mod dflash;
mod engine;
mod ram_cache;
mod sampling;
mod server;
mod tokenizer;

use crate::basalt_loader::BasaltMmap;
use crate::dflash::DFlashDrafter;
use crate::engine::{GlimmerEngine, PrecisionMode};
use crate::ram_cache::HostRamKvCache;
use crate::tokenizer::BpeTokenizer;
use std::env;
use std::time::Instant;

fn model_path() -> String {
    env::var("GLIMMER_MODEL_PATH")
        .unwrap_or_else(|_| "Muse-Glimmer-1.5-30B-NVFP4.basalt".to_string())
}

fn make_long_code_prompt(tok: &BpeTokenizer, target_tokens: usize) -> Vec<i32> {
    let base_doc = "// Systems reference: Rust lock-free ring buffer, CUDA Blackwell sm_120 NVFP4 tensor cores, paged KV cache, and continuous batching.\n";
    let question = "\n// Implement a complete Rust LRU cache with O(1) get and put using arena indices:\nuse std::collections::HashMap;\n\npub struct LruCache<K, V> {\n";
    let base_ids = tok.encode(base_doc);
    let q_ids = tok.encode(question);
    if target_tokens <= q_ids.len() + 16 {
        return q_ids;
    }
    let mut out = Vec::with_capacity(target_tokens + 64);
    let mut section = 0usize;
    while out.len() + q_ids.len() < target_tokens {
        let hdr = tok.encode(&format!("// Module {}: ", section));
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&base_ids);
        section += 1;
    }
    out.truncate(target_tokens.saturating_sub(q_ids.len()));
    out.extend_from_slice(&q_ids);
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("hw-bench");
    match cmd {
        "hw-bench" => {
            let rc = unsafe { cuda_ffi::glimmer_hw_bench() };
            assert_eq!(rc, 0, "glimmer_hw_bench failed with {rc}");
        }
        "verify" => {
            let centered = args.get(2).map(|s| s != "uncentered").unwrap_or(true);
            let prec = match args.get(3).map(|s| s.as_str()).unwrap_or("w4a16") {
                "w4a4" => PrecisionMode::FullW4A4,
                "hybrid" => PrecisionMode::HybridMlpFp4,
                _ => PrecisionMode::W4A16,
            };
            let mf = BasaltMmap::open(&model_path()).expect("open basalt (set GLIMMER_MODEL_PATH)");
            let tok = BpeTokenizer::from_basalt(&mf).expect("tokenizer");
            let mut eng = GlimmerEngine::load(&mf, 1, 8192, false, 2048).expect("load engine");
            eng.output_norm_centered = centered;
            println!(
                "\n=== VERIFICATION (output_norm_centered={}, prec={:?}) ===",
                centered, prec
            );

            let prompts = [
                ("raw_france", "The capital of France is"),
                ("raw_code", "fn fibonacci(n: u64) -> u64 {\n"),
                ("raw_math", "1 + 1 = 2\n2 + 2 = 4\n3 + 3 = 6\n4 + 4 ="),
            ];
            for (name, text) in prompts {
                let ids = tok.encode(text);
                let mut next = eng.prefill(0, &ids, 0, prec);
                let mut generated = vec![next];
                let mut pos = ids.len();
                next = eng.decode_one(0, pos, next, prec);
                generated.push(next);
                pos += 1;
                let t0 = Instant::now();
                for _ in 2..64 {
                    next = eng.decode_one(0, pos, next, prec);
                    generated.push(next);
                    pos += 1;
                }
                let dt = t0.elapsed().as_secs_f64();
                let decoded = tok.decode(&generated[..32]);
                println!(
                    "[{name}] graphed decode = {:.1} tok/s ({:.2} ms/tok) | out32: {:?}",
                    62.0 / dt,
                    dt * 1000.0 / 62.0,
                    decoded
                );
            }
        }
        "bench-exp" => {
            let mf = BasaltMmap::open(&model_path()).expect("open basalt (set GLIMMER_MODEL_PATH)");
            let tok = BpeTokenizer::from_basalt(&mf).expect("tokenizer");
            let mut eng = GlimmerEngine::load(&mf, 1, 65536 + 2048, true, 4096).expect("load exp");
            let mut df = DFlashDrafter::load(&mf, 1, 1).expect("load df");
            // Warmup + accuracy sanity check
            let code_check = tok.encode("fn fibonacci(n: u64) -> u64 {\n");
            let mut nx = eng.prefill(0, &code_check, 0, PrecisionMode::W4A16);
            let mut out_check = vec![nx];
            for s in 0..16 { nx = eng.decode_one(0, code_check.len() + s, nx, PrecisionMode::W4A16); out_check.push(nx); }
            println!("[ACC W4A16] {:?}", tok.decode(&out_check));

            // KPI-1: M=1 Raw W4A16 (64 steps after warmup)
            let p64 = make_long_code_prompt(&tok, 64);
            let mut cur = eng.prefill(0, &p64, 0, PrecisionMode::FullW4A4);
            cur = eng.decode_one(0, p64.len(), cur, PrecisionMode::W4A16);
            let t0 = Instant::now();
            for s in 1..65 { cur = eng.decode_one(0, p64.len() + s, cur, PrecisionMode::W4A16); }
            let dt1 = t0.elapsed().as_secs_f64();
            println!("[KPI-1 M=1 W4A16] {:.1} tok/s ({:.2} ms/tok)", 64.0 / dt1, dt1 * 1000.0 / 64.0);

            // KPI-1b: M=1 FullW4A4 (using our native sm_120a m16n8k64 TC GEMM!)
            let mut cur4 = eng.prefill(0, &p64, 0, PrecisionMode::FullW4A4);
            cur4 = eng.decode_one(0, p64.len(), cur4, PrecisionMode::FullW4A4);
            let t04 = Instant::now();
            for s in 1..65 { cur4 = eng.decode_one(0, p64.len() + s, cur4, PrecisionMode::FullW4A4); }
            let dt14 = t04.elapsed().as_secs_f64();
            println!("[KPI-1b M=1 W4A4] {:.1} tok/s ({:.2} ms/tok)", 64.0 / dt14, dt14 * 1000.0 / 64.0);

            // Warmup DFlash mega-graphs (both <256 and >=256 split buckets so zero capture happens during timing!)
            let w_ids = make_long_code_prompt(&tok, 300);
            df.generate_single_spec(&mut eng, 0, &w_ids, 32, PrecisionMode::FullW4A4, PrecisionMode::FullW4A4, true);
            let w_short = tok.encode("Warmup short mega-graph.");
            df.generate_single_spec(&mut eng, 0, &w_short, 32, PrecisionMode::FullW4A4, PrecisionMode::FullW4A4, true);

            // KPI-2: B=1 DFlash2 code_lru (256 tok)
            let p_code = tok.encode("Write a complete, well-commented Rust module implementing an LRU cache with O(1) get/put using arena indices, plus unit tests.\n\n```rust\nuse std::collections::HashMap;\n");
            let (g2, w2, o2, a2, _ps2, d2) = df.generate_single_spec(&mut eng, 0, &p_code, 256, PrecisionMode::FullW4A4, PrecisionMode::FullW4A4, true);
            println!("[KPI-2 B=1 DFlash2 code_lru] {:.1} tok/s | {:.2} ms/win | acc={:.1}% | tok/win={:.2}",
                g2.len() as f64 / d2, d2 * 1000.0 / w2.max(1) as f64, 100.0 * a2 as f64 / o2.max(1) as f64, g2.len() as f64 / w2.max(1) as f64);

            // KPI-3: B=1 DFlash2 json_struct (256 tok)
            let p_json = tok.encode("Output a JSON array of 30 server inventory objects, each with fields id, hostname, region, cpu_cores, ram_gb, gpu_model, status, and rack_id.\n\n[\n  {\"id\": 1, \"hostname\": \"srv-us-east-01\", \"region\": \"us-east\", \"cpu_cores\": 64, \"ram_gb\": 256, \"gpu_model\": \"RTX-5090\", \"status\": \"online\", \"rack_id\": \"R01\"},\n");
            let (g3, w3, o3, a3, _ps3, d3) = df.generate_single_spec(&mut eng, 0, &p_json, 256, PrecisionMode::FullW4A4, PrecisionMode::FullW4A4, true);
            println!("[KPI-3 B=1 DFlash2 json]     {:.1} tok/s | {:.2} ms/win | acc={:.1}% | tok/win={:.2}",
                g3.len() as f64 / d3, d3 * 1000.0 / w3.max(1) as f64, 100.0 * a3 as f64 / o3.max(1) as f64, g3.len() as f64 / w3.max(1) as f64);

            // KPI-4: Prefill 2K, 16K, 64K (with 1 warmup call so cuBLASLt autotune is excluded!)
            let w_pf = make_long_code_prompt(&tok, 4096);
            eng.prefill(0, &w_pf, 0, PrecisionMode::FullW4A4);
            let w_pf2 = make_long_code_prompt(&tok, 2048);
            eng.prefill(0, &w_pf2, 0, PrecisionMode::FullW4A4);
            for &ctx in &[2048usize, 16384, 65536] {
                let ids = make_long_code_prompt(&tok, ctx);
                let tp = Instant::now();
                eng.prefill(0, &ids, 0, PrecisionMode::FullW4A4);
                let dp = tp.elapsed().as_secs_f64();
                println!("[KPI-4 Prefill {:5}] {:9.1} tok/s ({:7.1} ms)", ids.len(), ids.len() as f64 / dp, dp * 1000.0);
            }

            // Detailed X-Ray profile if "xray" arg passed
            if args.get(2).map(|s| s.as_str()) == Some("xray") {
                eng.profile_step(1, 64, PrecisionMode::W4A16);
                eng.profile_step(16, 1024, PrecisionMode::FullW4A4);
                df.profile_draft(&eng, 1024);
            }
        }
        "bench-prefill" => {
            let mf = BasaltMmap::open(&model_path()).expect("open basalt (set GLIMMER_MODEL_PATH)");
            let tok = BpeTokenizer::from_basalt(&mf).expect("tokenizer");
            let mut eng = GlimmerEngine::load(&mf, 1, 131072 + 2048, true, 4096).expect("load 128k");
            // Warmup
            let w_ids = make_long_code_prompt(&tok, 2048);
            eng.prefill(0, &w_ids, 0, PrecisionMode::FullW4A4);
            for &ctx in &[2048usize, 16384, 65536, 131072] {
                let ids = make_long_code_prompt(&tok, ctx);
                let t0 = Instant::now();
                let next = eng.prefill(0, &ids, 0, PrecisionMode::FullW4A4);
                let dt = t0.elapsed().as_secs_f64();
                let mut cur = eng.decode_one(0, ids.len(), next, PrecisionMode::W4A16);
                let tr0 = Instant::now();
                for s in 1..33 { cur = eng.decode_one(0, ids.len() + s, cur, PrecisionMode::W4A16); }
                let raw_tps = 32.0 / tr0.elapsed().as_secs_f64();
                println!("ctx={:6} | prefill={:9.1} tok/s ({:7.1} ms) | raw_m1={:6.1} tok/s",
                    ids.len(), ids.len() as f64 / dt, dt * 1000.0, raw_tps);
            }
        }
        "bench-all" => {
            let mf = BasaltMmap::open(&model_path()).expect("open basalt (set GLIMMER_MODEL_PATH)");
            let tok = BpeTokenizer::from_basalt(&mf).expect("tokenizer");

            // ================================================================
            // PART 0: SINGLE-STREAM WORKLOADS (512 out tok: Prose, Code LRU, JSON Struct)
            // ================================================================
            {
                println!("\n===================================================================================================");
                println!("PART 0: GLIMMER-RS WORKLOAD BREAKDOWN (1 agent, 512 out tok: Prose vs Code vs JSON Struct)");
                println!("===================================================================================================");
                let mut eng = GlimmerEngine::load(&mf, 1, 8192, true, 2048).expect("load workloads");
                let mut df = DFlashDrafter::load(&mf, 1, 1).expect("load dflash");
                // Warmup both <256 and >=256 Mega-Graph split buckets so zero capture happens during timing
                let w = tok.encode("Warmup prompt for CUDA graph capture.");
                df.generate_single_spec(&mut eng, 0, &w, 32, PrecisionMode::FullW4A4, PrecisionMode::FullW4A4, true);
                let w320 = make_long_code_prompt(&tok, 320);
                df.generate_single_spec(&mut eng, 0, &w320, 32, PrecisionMode::FullW4A4, PrecisionMode::FullW4A4, true);

                let workloads = [
                    ("prose", "Write a detailed essay explaining how volcanic island arcs form at oceanic subduction zones and how their geochemistry evolves over millions of years.\n\n"),
                    ("code_lru", "Write a complete, well-commented Rust module implementing an LRU cache with O(1) get/put using arena indices, plus unit tests.\n\n```rust\nuse std::collections::HashMap;\n"),
                    ("json_struct", "Output a JSON array of 30 server inventory objects, each with fields id, hostname, region, cpu_cores, ram_gb, gpu_model, status, and rack_id.\n\n[\n  {\"id\": 1, \"hostname\": \"srv-us-east-01\", \"region\": \"us-east\", \"cpu_cores\": 64, \"ram_gb\": 256, \"gpu_model\": \"RTX-5090\", \"status\": \"online\", \"rack_id\": \"R01\"},\n"),
                ];
                println!(
                    "{:<12} | {:>12} | {:>8} | {:>8} | {:>8} | {:>9}",
                    "Workload", "DFlash2 t/s", "Acc%", "Tok/Win", "ms/win", "Out Tok"
                );
                println!("---------------------------------------------------------------------------------------------------");
                for (name, text) in workloads {
                    let ids = tok.encode(text);
                    let (generated, wins, off, acc, _ps, ddt) = df.generate_single_spec(
                        &mut eng, 0, &ids, 512, PrecisionMode::FullW4A4, PrecisionMode::FullW4A4, true,
                    );
                    let df_tps = generated.len() as f64 / ddt;
                    let acc_pct = 100.0 * acc as f64 / off.max(1) as f64;
                    let tok_win = generated.len() as f64 / wins.max(1) as f64;
                    let ms_win = ddt * 1000.0 / wins.max(1) as f64;
                    println!(
                        "{:<12} | {:12.1} | {:7.1}% | {:8.2} | {:8.2} | {:9}",
                        name, df_tps, acc_pct, tok_win, ms_win, generated.len()
                    );
                }
            }

            // ================================================================
            // PART 1: CONTEXT LENGTH SWEEP (512 .. 262,144) — Prefill + Raw M=1 + DFlash2!
            //         PLUS Host DDR5 RAM Prefix Cache DMA (16K, 64K, 256K)!
            // ================================================================
            {
                println!("\n===================================================================================================");
                println!("PART 1: GLIMMER-RS CONTEXT SWEEP (512 .. 262,144 tokens, INT8 KV, W4A4 Prefill + DFlash2 + Raw M=1)");
                println!("===================================================================================================");
                let mut eng = GlimmerEngine::load(&mf, 1, 262144 + 2048, true, 4096).expect("load 256k");
                let mut df = DFlashDrafter::load(&mf, 1, 1).expect("load dflash");
                let mut ram = HostRamKvCache::new(32.0);

                // Warmup prefill + graphs
                let w_ids = make_long_code_prompt(&tok, 2048);
                df.generate_single_spec(&mut eng, 0, &w_ids, 32, PrecisionMode::FullW4A4, PrecisionMode::FullW4A4, true);

                println!(
                    "{:>8} | {:>13} | {:>9} | {:>12} | {:>13} | {:>7} | {:>7}",
                    "Context", "Prefill tok/s", "TTFT (ms)", "Raw M=1 t/s", "DFlash2 t/s", "Acc%", "ms/win"
                );
                println!("---------------------------------------------------------------------------------------------------");

                for &ctx in &[512usize, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144] {
                    let ids = make_long_code_prompt(&tok, ctx);
                    // 1. Single Prefill + DFlash2 Decode at this exact context (256 output tokens!)
                    let (generated, wins, off, acc, prefill_s, ddt) = df.generate_single_spec(
                        &mut eng, 0, &ids, 256, PrecisionMode::FullW4A4, PrecisionMode::FullW4A4, true,
                    );
                    let prefill_tps = ids.len() as f64 / prefill_s;
                    let df_tps = generated.len() as f64 / ddt;
                    let acc_pct = 100.0 * acc as f64 / off.max(1) as f64;
                    let ms_win = ddt * 1000.0 / wins.max(1) as f64;

                    // 2. Measure Raw M=1 Decode at this exact context (32 tokens right after)
                    let base_pos = ids.len() + generated.len();
                    let mut cur = eng.decode_one(0, base_pos, *generated.last().unwrap(), PrecisionMode::W4A16);
                    let tr0 = Instant::now();
                    for step in 1..33 {
                        cur = eng.decode_one(0, base_pos + step, cur, PrecisionMode::W4A16);
                    }
                    let raw_tps = 32.0 / tr0.elapsed().as_secs_f64();

                    println!(
                        "{:8} | {:13.1} | {:9.1} | {:12.1} | {:13.1} | {:6.1}% | {:7.2}",
                        ids.len(), prefill_tps, prefill_s * 1000.0, raw_tps, df_tps, acc_pct, ms_win
                    );

                    // Save & restore DDR5 RAM prefix cache at 16K, 64K, 256K
                    if ctx == 16384 || ctx == 65536 || ctx == 262144 {
                        let (sb, sdt) = ram.save_slot(ctx as u64, &eng, 0, ids.len());
                        let (rb, rdt) = ram.restore_slot(ctx as u64, &eng, 0);
                        println!(
                            "    [DDR5 RAM Prefix Cache ctx={:6}] {:.1} MB | Save {:.1} ms ({:.1} GB/s) | Restore {:.1} ms ({:.1} GB/s => {:.0}K eff tok/s!)",
                            ctx, sb as f64 / 1e6, sdt * 1000.0, (sb as f64 / 1e9) / sdt,
                            rdt * 1000.0, (rb as f64 / 1e9) / rdt, (ids.len() as f64 / rdt) / 1000.0
                        );
                    }
                }
            }

            // ================================================================
            // PART 2: FULL 1,048,576 (1 MILLION) CONTEXT CAPACITY & DECODE PROOF!
            // ================================================================
            {
                println!("\n===================================================================================================");
                println!("PART 2: FULL 1,048,576 (1 MILLION) CONTEXT VERIFICATION ON SINGLE RTX 5090 (INT8 KV)");
                println!("===================================================================================================");
                let mut eng = GlimmerEngine::load(&mf, 1, 1_048_576 + 128, true, 2048).expect("load 1M");
                // Measure decode latency directly at pos = 524,288 (512K) and pos = 1,048,576 (1M)!
                for &pos in &[524_288usize, 1_048_575usize] {
                    // Warmup + graph capture
                    let mut tok_id = eng.decode_one(0, pos, 100, PrecisionMode::W4A16);
                    let t0 = Instant::now();
                    for s in 1..17 {
                        tok_id = eng.decode_one(0, pos + s, tok_id, PrecisionMode::W4A16);
                    }
                    let dt = t0.elapsed().as_secs_f64();
                    println!(
                        "  ctx={:7} | Raw M=1 decode = {:6.1} tok/s ({:.2} ms/tok)",
                        pos, 16.0 / dt, dt * 1000.0 / 16.0
                    );
                }
                // Also verify DFlash-16 Q16 verify pass at 1M context!
                let df = DFlashDrafter::load(&mf, 1, 1).expect("load dflash 1M");
                let sids16 = [0i32; 16];
                let pos16: Vec<i32> = (0..16).map(|i| (1_048_576 + i) as i32).collect();
                let draft16 = [100i32; 16];
                eng.d_token_ids.copy_from_slice_async(&draft16, eng.stream);
                eng.d_seq_ids.copy_from_slice_async(&sids16, eng.stream);
                eng.d_positions.copy_from_slice_async(&pos16, eng.stream);
                eng.d_batch_seq_ids.copy_from_slice_async(&[0i32], eng.stream);
                eng.d_batch_q_offs.copy_from_slice_async(&[0i32], eng.stream);
                eng.d_batch_q_lens.copy_from_slice_async(&[16i32], eng.stream);
                eng.d_batch_q_pos0.copy_from_slice_async(&[1_048_576i32], eng.stream);
                eng.run_decode_graphed(16, 1, 1_048_576 + 16, PrecisionMode::FullW4A4, true);
                let tv0 = Instant::now();
                for _ in 0..10 {
                    eng.run_decode_graphed(16, 1, 1_048_576 + 16, PrecisionMode::FullW4A4, true);
                }
                cuda_ffi::cuda_check(unsafe { cuda_ffi::cudaStreamSynchronize(eng.stream) }, "1M q16 sync");
                let v_ms = tv0.elapsed().as_secs_f64() * 1000.0 / 10.0;
                println!(
                    "  ctx=1048576 | DFlash-16 WMMA Shared-KV Verify = {:.2} ms/win (+ 2.6ms draft => ~{:.2} ms/win!)",
                    v_ms, v_ms + 2.6
                );
                drop(df);
            }

            // ================================================================
            // PART 3: MULTI-AGENT BATCHED DFLASH2 (1..32 CONCURRENT AGENTS @ 1K & 1..16 @ 16K CONTEXT!)
            // ================================================================
            {
                println!("\n===================================================================================================");
                println!("PART 3: MULTI-AGENT BATCHED DFLASH2 (1..32 AGENTS @ 1K & 1..16 AGENTS @ 16K, ZERO-SYNC MEGA-GRAPH!)");
                println!("===================================================================================================");
                // 3a. Up to 32 concurrent DFlash2 agents (M=512!) @ 1K context
                {
                    let mut eng = GlimmerEngine::load(&mf, 32, 4096, true, 2048).expect("load 32x4k");
                    let mut df = DFlashDrafter::load(&mf, 32, 32).expect("load dflash 32");
                    println!("\n--- Batched DFlash2 @ ~1024 prompt tokens (256 out tok/agent, 1..32 concurrent agents!) ---");
                    let prompt = make_long_code_prompt(&tok, 1024);
                    for &b in &[1usize, 2, 4, 8, 16, 32] {
                        let (emitted, wins, off, acc, dt) = df.bench_batched_spec(
                            &mut eng, b, &prompt, 256, PrecisionMode::FullW4A4,
                        );
                        let agg = emitted as f64 / dt;
                        let acc_pct = 100.0 * acc as f64 / off.max(1) as f64;
                        let ms_win = dt * 1000.0 / wins.max(1) as f64;
                        println!(
                            "  agents={:2} (M={:3}) | agg={:8.1} tok/s | per-agent={:6.1} tok/s | acc={:5.1}% | ms/win={:5.2}",
                            b, b * 16, agg, agg / b as f64, acc_pct, ms_win
                        );
                    }
                }
                // 3b. Up to 16 concurrent DFlash2 agents @ 16K context
                {
                    let mut eng = GlimmerEngine::load(&mf, 16, 16384 + 1024, true, 2048).expect("load 16x16k");
                    let mut df = DFlashDrafter::load(&mf, 16, 16).expect("load dflash 16");
                    println!("\n--- Batched DFlash2 @ ~16384 prompt tokens (256 out tok/agent, 1..16 concurrent agents!) ---");
                    let prompt = make_long_code_prompt(&tok, 16384);
                    for &b in &[1usize, 2, 4, 8, 16] {
                        let (emitted, wins, off, acc, dt) = df.bench_batched_spec(
                            &mut eng, b, &prompt, 256, PrecisionMode::FullW4A4,
                        );
                        let agg = emitted as f64 / dt;
                        let acc_pct = 100.0 * acc as f64 / off.max(1) as f64;
                        let ms_win = dt * 1000.0 / wins.max(1) as f64;
                        println!(
                            "  agents={:2} (M={:3}) | agg={:8.1} tok/s | per-agent={:6.1} tok/s | acc={:5.1}% | ms/win={:5.2}",
                            b, b * 16, agg, agg / b as f64, acc_pct, ms_win
                        );
                    }
                }
            }

            // ================================================================
            // PART 4: EXTREME PARALLELISM — RAW W4A4 BATCHED DECODE UP TO 256 CONCURRENT AGENTS!
            // ================================================================
            {
                println!("\n===================================================================================================");
                println!("PART 4: EXTREME PARALLELISM — 1..256 CONCURRENT AGENTS (W4A4 + m16n8k64 TC + CUDA Graphs, ctx=1024)");
                println!("===================================================================================================");
                let mut eng = GlimmerEngine::load(&mf, 256, 1280, true, 512).expect("load 256 agents");
                for &b in &[1usize, 2, 4, 8, 16, 32, 64, 128, 256] {
                    let prec = if b == 1 { PrecisionMode::W4A16 } else { PrecisionMode::FullW4A4 };
                    let sids: Vec<i32> = (0..b as i32).collect();
                    let mut poss = vec![1024i32; b];
                    let mut toks = vec![100i32; b];
                    toks = eng.decode_batch(&sids, &poss, &toks, prec);
                    for p in &mut poss { *p += 1; }
                    let steps = 64usize;
                    let t0 = Instant::now();
                    for _ in 0..steps {
                        toks = eng.decode_batch(&sids, &poss, &toks, prec);
                        for p in &mut poss { *p += 1; }
                    }
                    let dt = t0.elapsed().as_secs_f64();
                    let agg = (b * steps) as f64 / dt;
                    println!(
                        "  agents={:3} ({:?}) | agg={:8.1} tok/s | per-agent={:6.1} tok/s | step={:5.2} ms",
                        b, prec, agg, agg / b as f64, dt * 1000.0 / steps as f64
                    );
                }
            }
        }
        "serve" => {
            let mut host = "127.0.0.1".to_string();
            let mut port = 8090u16;
            let mut model = model_path();
            let mut slots = server::DEFAULT_SLOTS;
            let mut slot_ctx = server::SLOT_GLOBAL_CTX;
            let mut reserve_answer = false;
            let mut verification_cache = std::env::var("GLIMMER_VERIFICATION_CACHE").as_deref() != Ok("0");
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--host" if i + 1 < args.len() => {
                        host = args[i + 1].clone();
                        i += 2;
                    }
                    "--port" if i + 1 < args.len() => {
                        port = args[i + 1].parse().expect("valid port");
                        i += 2;
                    }
                    "--model" if i + 1 < args.len() => {
                        model = args[i + 1].clone();
                        i += 2;
                    }
                    "--slots" if i + 1 < args.len() => {
                        slots = args[i + 1].parse().expect("valid slots");
                        i += 2;
                    }
                    "--no-verification-cache" => {
                        verification_cache = false;
                        i += 1;
                    }
                    "--reserve-answer" => {
                        reserve_answer = true;
                        i += 1;
                    }
                    "--slot-ctx" if i + 1 < args.len() => {
                        slot_ctx = args[i + 1].parse().expect("valid slot-ctx");
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            server::run_server(server::ServerConfig {
                host,
                port,
                model_path: model,
                slots,
                slot_global_ctx: slot_ctx,
                reserve_answer,
                verification_cache,
            });
        }
        "test-tok" => {
            let mf = BasaltMmap::open(&model_path()).expect("open basalt (set GLIMMER_MODEL_PATH)");
            let tok = BpeTokenizer::from_basalt(&mf).expect("tokenizer");
            let chat = chat::ChatRenderer::from_basalt(&mf).expect("chat template");
            let msgs = vec![
                serde_json::json!({"role": "system", "content": "You are helpful."}),
                serde_json::json!({"role": "user", "content": "Hello world! 12345 🚀"}),
            ];
            let rendered = chat.render(&msgs, None, Some("low"), None, true, None, false).expect("render");
            println!("RENDERED: {rendered}");
            let ids = tok.encode("<|begin_of_text|><|start|>user<|message|>Hello world! 12345 🚀<|eot|><|start|>assistant");
            println!("TOKENS: {:?}", ids);
        }
        _ => {
            eprintln!("Usage: glimmer-rs <serve|hw-bench|verify|bench-exp|bench-all|test-tok>");
        }
    }
}
