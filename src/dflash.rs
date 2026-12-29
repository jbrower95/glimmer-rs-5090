#![allow(dead_code)]

use crate::basalt_loader::BasaltMmap;
use crate::sampling::{Sampler, Sampling};
use crate::checkpoint::{self, Checkpoints};
use crate::cuda_ffi::*;
use crate::engine::{GlimmerEngine, Nvfp4Matrix, PrecisionMode, FFN, HIDDEN, RMS_EPS, ROPE_THETA, VOCAB, VOCAB_PAD};
use std::ffi::c_void;
use std::time::Instant;

pub const DFLASH_LAYERS: usize = 5;
pub const DFLASH_BLOCK: usize = 16;
// Each depth can have several candidates. Match answer_tree::rows in CUDA.
pub const TREE_ROWS: usize = 32;
pub const DFLASH_MASK_TOKEN: i32 = 201818;
pub const DFLASH_Q_HEADS: usize = 32;
pub const DFLASH_KV_HEADS: usize = 8;
pub const DFLASH_HEAD_DIM: usize = 128;
pub const DFLASH_Q_DIM: usize = DFLASH_Q_HEADS * DFLASH_HEAD_DIM;   // 4096
pub const DFLASH_KV_DIM: usize = DFLASH_KV_HEADS * DFLASH_HEAD_DIM; // 1024
pub const DFLASH_QKV_DIM: usize = DFLASH_Q_DIM + 2 * DFLASH_KV_DIM; // 6144
pub const DFLASH_ALL_KV_DIM: usize = DFLASH_LAYERS * 2 * DFLASH_KV_DIM; // 10240
pub const DFLASH_CONV_OUT: usize = 1664; // 2 * 2 * (6656/16)
pub const DFLASH_WINDOW: usize = 2048;
pub const DFLASH_SEL_RANK: usize = 256;
pub const DFLASH_SEL_TOPK: usize = 16;

#[derive(Clone, Copy)]
pub enum Proposal {
    Linear,
    Tree,
    // Anchor followed by untrusted guesses. Use ordinary linear target verification.
    Retry([i32; DFLASH_BLOCK]),
}

#[derive(Clone, Copy)]
pub enum TreeEnd {
    OutputLimit,
    FullBlock,
    OutsideShortlist,
    Pruned,
}

pub struct DFlashLayerWeights {
    pub attn_norm: DevBuf,
    pub post_attn_norm: DevBuf,
    pub q_norm: DevBuf,
    pub k_norm: DevBuf,
    pub attn_conv_base: DevBuf,
    pub attn_conv_w: DevBuf,
    pub ffn_conv_base: DevBuf,
    pub ffn_conv_w: DevBuf,
    pub attn_q: Nvfp4Matrix,      // [4096, 6656]
    pub attn_k: Nvfp4Matrix,      // [1024, 6656]
    pub attn_v: Nvfp4Matrix,      // [1024, 6656]
    pub attn_qkv: Nvfp4Matrix,    // stacked [6144, 6656] (Q + K + V!)
    pub v_scale_ratio: f32,       // attn_v.scale / attn_q.scale
    pub attn_o: Nvfp4Matrix,      // [6656, 4096]
    pub ffn_gate_up: Nvfp4Matrix, // [39936, 6656]
    pub ffn_down: Nvfp4Matrix,    // [6656, 19968]
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Stage { Full, Draft, Early, Finish }

pub struct DFlashDrafter {
    d_sampling: DevBuf,
    sample_workspace: DevBuf,
    checkpoints: Option<Checkpoints>,
    // The graph holds pointers to this engine's INT8 KV planes.
    tree_kv: Option<DevBuf>,
    pub fc: Vec<Nvfp4Matrix>, // 5 x [6656, 6656]
    pub hidden_norm: DevBuf,
    pub final_norm: DevBuf,
    pub sel_hidden: DevBuf,   // [256, 6656] BF16
    pub sel_pred: DevBuf,     // [202048, 256] BF16
    pub sel_succ: DevBuf,     // [202048, 256] BF16
    pub layers: Vec<DFlashLayerWeights>,
    pub ingest_kv_all: Nvfp4Matrix, // stacked [10240, 6656] = 5xK + 5xV for 1-GEMM ingest!
    pub ingest_v_ratios: Vec<f32>,  // per-layer v.scale / ingest_kv_all.scale

    // Context KV ring buffers per DFlash layer: [max_slots, 2048, 8, 128] FP16
    pub max_slots: usize,
    pub k_ctx_rings: Vec<DevBuf>,
    pub v_ctx_rings: Vec<DevBuf>,

    // Scratch buffers (sized for max_batch * 16 rows, max_batch up to 16 => 256 rows)
    pub max_batch: usize,
    pub d_ctx_accum: DevBuf,  // [max_ctx_ingest, 6656] BF16
    pub d_ctx_tmp: DevBuf,    // [max_ctx_ingest_pad, 6656] BF16
    pub d_ctx_norm: DevBuf,   // [max_ctx_ingest, 6656] BF16
    pub d_ctx_k_bf16: DevBuf, // [max_ctx_ingest_pad, 1024] BF16
    pub d_ctx_v_bf16: DevBuf, // [max_ctx_ingest_pad, 1024] BF16
    pub d_ctx_kv_all: DevBuf, // [max_ctx_ingest_pad, 10240] BF16
    pub d_qkv_bf16: DevBuf,   // [max_b16_pad, 6144] BF16

    pub d_block_tokens: DevBuf,   // [max_batch * 16] i32
    pub d_block_pos: DevBuf,      // [max_batch * 16] i32
    pub d_block_seq_ids: DevBuf,  // [max_batch] i32
    pub d_block_ctx_lens: DevBuf, // [max_batch] i32
    pub d_anchors: DevBuf,        // [max_batch] i32

    pub d_h: DevBuf,          // [max_b16, 6656] BF16
    pub d_norm: DevBuf,       // [max_b16, 6656] BF16
    pub d_conv_proj: DevBuf,  // [max_b16, 1664] BF16
    pub d_conv_in: DevBuf,    // [max_b16, 6656] BF16
    pub d_q_bf16: DevBuf,     // [max_b16_pad, 4096] BF16
    pub d_k_bf16: DevBuf,     // [max_b16_pad, 1024] BF16
    pub d_v_bf16: DevBuf,     // [max_b16_pad, 1024] BF16
    pub d_q_fp16: DevBuf,     // [max_b16, 32, 128] FP16
    pub d_k_fp16: DevBuf,     // [max_b16, 8, 128] FP16
    pub d_v_fp16: DevBuf,     // [max_b16, 8, 128] FP16
    pub d_attn_out: DevBuf,   // [max_b16, 4096] BF16
    pub d_sub_out: DevBuf,    // [max_b16_pad, 6656] BF16
    pub d_ffn_gu: DevBuf,     // [max_b16_pad, 39936] BF16
    pub d_ffn_act: DevBuf,    // [max_b16, 19968] BF16
    pub d_h_proj: DevBuf,     // [max_b16, 256] BF16
    pub d_cand_ids: DevBuf,   // [max_b16, 16] i32
    pub d_cand_scores: DevBuf,// [max_b16, 16] f32
    pub d_out_draft: DevBuf,  // [max_b16] i32
    pub d_commit_counts: DevBuf, // [max_batch] i32
    pub d_commit_tokens: DevBuf, // [max_b16] i32
    pub h_commit_counts: *mut i32, // pinned host mirror
    pub h_commit_tokens: *mut i32, // pinned host mirror

    // Dual-stream overlapped tap projection (runs fc[0..4] + hidden_norm + ingest_kv_all in parallel with target L50-51 + lm_head!)
    pub stream_aux: CudaStream,
    pub ev_aux_done: CudaEvent,
    pub d_aux_codes: DevBuf,
    pub d_aux_scales: DevBuf,

    // Captured CUDA Graphs for zero-overhead DFlash2 draft, ingest, AND unified Single-Mega-Graph!
    pub draft_graphs: std::collections::HashMap<(usize, bool), CudaGraphExec>,
    pub ingest_graphs: std::collections::HashMap<(usize, bool), CudaGraphExec>,
    mega_graphs: std::collections::HashMap<(usize, usize, usize, u8, Stage, Sampler), CudaGraphExec>,
}

impl DFlashDrafter {
    pub fn load(mf: &BasaltMmap, max_slots: usize, max_batch: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let (free0, _) = vram_info_gb();
        let mut fc = Vec::with_capacity(5);
        for k in 0..5 {
            fc.push(Nvfp4Matrix::from_tensor(mf, &format!("dflash.fc.{k}"), HIDDEN, HIDDEN, false)?);
        }
        let hidden_norm = DevBuf::from_bytes(mf.tensor_bytes("dflash.hidden_norm.weight")?.1);
        let final_norm = DevBuf::from_bytes(mf.tensor_bytes("dflash.norm.weight")?.1);
        let sel_hidden = DevBuf::from_bytes(mf.tensor_bytes("dflash.selector.hidden.weight")?.1);
        let sel_pred = DevBuf::from_bytes(mf.tensor_bytes("dflash.selector.pred")?.1);
        let sel_succ = DevBuf::from_bytes(mf.tensor_bytes("dflash.selector.succ")?.1);

        let mut layers = Vec::with_capacity(DFLASH_LAYERS);
        let mut kv_all_slices: Vec<(&[u8], usize)> = Vec::with_capacity(DFLASH_LAYERS * 2);
        let mut k_slices: Vec<(&[u8], usize)> = Vec::with_capacity(DFLASH_LAYERS);
        let mut v_slices: Vec<(&[u8], usize)> = Vec::with_capacity(DFLASH_LAYERS);
        let mut ingest_v_ratios = Vec::with_capacity(DFLASH_LAYERS);
        let base_ingest_scale = mf.tensor_f32("dflash.blk.0.attn_k.scale")?;

        for l in 0..DFLASH_LAYERS {
            let p = format!("dflash.blk.{l}");
            let (_, q_b) = mf.tensor_bytes(&format!("{p}.attn_q.weight"))?;
            let (_, k_b) = mf.tensor_bytes(&format!("{p}.attn_k.weight"))?;
            let (_, v_b) = mf.tensor_bytes(&format!("{p}.attn_v.weight"))?;
            let q_sc = mf.tensor_f32(&format!("{p}.attn_q.scale"))?;
            let v_sc = mf.tensor_f32(&format!("{p}.attn_v.scale"))?;
            k_slices.push((k_b, DFLASH_KV_DIM));
            v_slices.push((v_b, DFLASH_KV_DIM));
            ingest_v_ratios.push(v_sc / base_ingest_scale);

            let (qkv_buf, qkv_cb) = DevBuf::from_many_nvfp4_stacked(
                &[(q_b, DFLASH_Q_DIM), (k_b, DFLASH_KV_DIM), (v_b, DFLASH_KV_DIM)],
                HIDDEN,
            );
            layers.push(DFlashLayerWeights {
                attn_norm: DevBuf::from_bytes(mf.tensor_bytes(&format!("{p}.attn_norm.weight"))?.1),
                post_attn_norm: DevBuf::from_bytes(mf.tensor_bytes(&format!("{p}.post_attention_norm.weight"))?.1),
                q_norm: DevBuf::from_bytes(mf.tensor_bytes(&format!("{p}.attn_q_norm.weight"))?.1),
                k_norm: DevBuf::from_bytes(mf.tensor_bytes(&format!("{p}.attn_k_norm.weight"))?.1),
                attn_conv_base: DevBuf::from_bytes(mf.tensor_bytes(&format!("{p}.attn_conv.base"))?.1),
                attn_conv_w: DevBuf::from_bytes(mf.tensor_bytes(&format!("{p}.attn_conv.weight"))?.1),
                ffn_conv_base: DevBuf::from_bytes(mf.tensor_bytes(&format!("{p}.ffn_conv.base"))?.1),
                ffn_conv_w: DevBuf::from_bytes(mf.tensor_bytes(&format!("{p}.ffn_conv.weight"))?.1),
                attn_q: Nvfp4Matrix::from_tensor(mf, &format!("{p}.attn_q"), DFLASH_Q_DIM, HIDDEN, false)?,
                attn_k: Nvfp4Matrix::from_tensor(mf, &format!("{p}.attn_k"), DFLASH_KV_DIM, HIDDEN, false)?,
                attn_v: Nvfp4Matrix::from_tensor(mf, &format!("{p}.attn_v"), DFLASH_KV_DIM, HIDDEN, false)?,
                attn_qkv: Nvfp4Matrix {
                    buf: qkv_buf,
                    rows: DFLASH_QKV_DIM,
                    cols: HIDDEN,
                    code_bytes: qkv_cb,
                    scale: q_sc,
                    input_scale: 0.0,
                },
                v_scale_ratio: v_sc / q_sc,
                attn_o: Nvfp4Matrix::from_tensor(mf, &format!("{p}.attn_output"), HIDDEN, DFLASH_Q_DIM, false)?,
                ffn_gate_up: {
                    let (_, g_b) = mf.tensor_bytes(&format!("{p}.ffn_gate.weight"))?;
                    let (_, u_b) = mf.tensor_bytes(&format!("{p}.ffn_up.weight"))?;
                    let scale = mf.tensor_f32(&format!("{p}.ffn_gate.scale"))?;
                    let buf = DevBuf::from_two_nvfp4_stacked(g_b, u_b, FFN, HIDDEN);
                    Nvfp4Matrix {
                        buf,
                        rows: FFN * 2,
                        cols: HIDDEN,
                        code_bytes: FFN * HIDDEN,
                        scale,
                        input_scale: 0.0,
                    }
                },
                ffn_down: Nvfp4Matrix::from_tensor(mf, &format!("{p}.ffn_down"), HIDDEN, FFN, false)?,
            });
        }
        kv_all_slices.extend_from_slice(&k_slices);
        kv_all_slices.extend_from_slice(&v_slices);
        let (kv_all_buf, kv_all_cb) = DevBuf::from_many_nvfp4_stacked(&kv_all_slices, HIDDEN);
        let ingest_kv_all = Nvfp4Matrix {
            buf: kv_all_buf,
            rows: DFLASH_ALL_KV_DIM,
            cols: HIDDEN,
            code_bytes: kv_all_cb,
            scale: base_ingest_scale,
            input_scale: 0.0,
        };

        let mut k_ctx_rings = Vec::with_capacity(DFLASH_LAYERS);
        let mut v_ctx_rings = Vec::with_capacity(DFLASH_LAYERS);
        let ring_bytes = max_slots * DFLASH_WINDOW * DFLASH_KV_HEADS * DFLASH_HEAD_DIM * 2;
        for _ in 0..DFLASH_LAYERS {
            k_ctx_rings.push(DevBuf::alloc(ring_bytes));
            v_ctx_rings.push(DevBuf::alloc(ring_bytes));
        }

        let max_ctx_ingest = 2048usize;
        let max_ctx_ingest_pad = 2048usize;
        let max_b16 = (max_batch * DFLASH_BLOCK).max(64);
        let max_b16_pad = ((max_b16 + 127) / 128) * 128;

        let mut h_commit_counts: *mut c_void = std::ptr::null_mut();
        let mut h_commit_tokens: *mut c_void = std::ptr::null_mut();
        let mut stream_aux: CudaStream = std::ptr::null_mut();
        let mut ev_aux_done: CudaEvent = std::ptr::null_mut();
        unsafe {
            cuda_check(cudaMallocHost(&mut h_commit_counts, max_batch.max(32) * 4), "pinned counts");
            cuda_check(cudaMallocHost(&mut h_commit_tokens, max_b16 * 4), "pinned tokens");
            cuda_check(cudaStreamCreate(&mut stream_aux), "stream_aux");
            cuda_check(cudaEventCreate(&mut ev_aux_done), "ev_aux_done");
        }
        let d = Self {
            tree_kv: None,
            fc,
            hidden_norm,
            final_norm,
            sel_hidden,
            sel_pred,
            sel_succ,
            layers,
            ingest_kv_all,
            ingest_v_ratios,
            max_slots,
            k_ctx_rings,
            v_ctx_rings,
            max_batch,
            d_ctx_accum: DevBuf::alloc(max_ctx_ingest * HIDDEN * 2),
            d_ctx_tmp: DevBuf::alloc(max_ctx_ingest_pad * HIDDEN * 2),
            d_ctx_norm: DevBuf::alloc(max_ctx_ingest * HIDDEN * 2),
            d_ctx_k_bf16: DevBuf::alloc(max_ctx_ingest_pad * DFLASH_KV_DIM * 2),
            d_ctx_v_bf16: DevBuf::alloc(max_ctx_ingest_pad * DFLASH_KV_DIM * 2),
            d_ctx_kv_all: DevBuf::alloc(max_ctx_ingest_pad * DFLASH_ALL_KV_DIM * 2),
            d_qkv_bf16: DevBuf::alloc(max_b16_pad * DFLASH_QKV_DIM * 2),
            d_block_tokens: DevBuf::alloc(max_b16 * 4),
            d_block_pos: DevBuf::alloc(max_b16 * 4),
            d_block_seq_ids: DevBuf::alloc(max_batch.max(16) * 4),
            d_block_ctx_lens: DevBuf::alloc(max_batch.max(16) * 4),
            d_sampling: DevBuf::alloc(max_batch * size_of::<Sampling>()),
            sample_workspace: DevBuf::alloc(unsafe { glimmer_sampling_bytes(VOCAB_PAD as i32) }),
            d_anchors: DevBuf::alloc(max_batch.max(16) * 4),
            d_h: DevBuf::alloc(max_b16 * HIDDEN * 2),
            d_norm: DevBuf::alloc(max_b16 * HIDDEN * 2),
            d_conv_proj: DevBuf::alloc(max_b16 * DFLASH_CONV_OUT * 2),
            d_conv_in: DevBuf::alloc(max_b16 * HIDDEN * 2),
            d_q_bf16: DevBuf::alloc(max_b16_pad * DFLASH_Q_DIM * 2),
            d_k_bf16: DevBuf::alloc(max_b16_pad * DFLASH_KV_DIM * 2),
            d_v_bf16: DevBuf::alloc(max_b16_pad * DFLASH_KV_DIM * 2),
            d_q_fp16: DevBuf::alloc(max_b16 * DFLASH_Q_DIM * 2),
            d_k_fp16: DevBuf::alloc(max_b16 * DFLASH_KV_DIM * 2),
            d_v_fp16: DevBuf::alloc(max_b16 * DFLASH_KV_DIM * 2),
            d_attn_out: DevBuf::alloc(max_b16 * DFLASH_Q_DIM * 2),
            d_sub_out: DevBuf::alloc(max_b16_pad * HIDDEN * 2),
            d_ffn_gu: DevBuf::alloc(max_b16_pad * (2 * FFN) * 2),
            d_ffn_act: DevBuf::alloc(max_b16 * FFN * 2),
            d_h_proj: DevBuf::alloc(max_b16 * DFLASH_SEL_RANK * 2),
            d_cand_ids: DevBuf::alloc(max_b16 * DFLASH_SEL_TOPK * 4),
            d_cand_scores: DevBuf::alloc(max_b16 * DFLASH_SEL_TOPK * 4),
            d_out_draft: DevBuf::alloc(max_b16 * 4),
            d_commit_counts: DevBuf::alloc(max_batch.max(32) * 4),
            d_commit_tokens: DevBuf::alloc(max_b16 * 4),
            h_commit_counts: h_commit_counts as *mut i32,
            h_commit_tokens: h_commit_tokens as *mut i32,
            stream_aux,
            ev_aux_done,
            d_aux_codes: DevBuf::alloc(max_b16_pad * (HIDDEN / 2)),
            d_aux_scales: DevBuf::alloc(max_b16_pad * (HIDDEN / 16)),
            draft_graphs: std::collections::HashMap::new(),
            ingest_graphs: std::collections::HashMap::new(),
            checkpoints: None,
            mega_graphs: std::collections::HashMap::new(),
        };
        let (free1, _) = vram_info_gb();
        println!(
            "Loaded DFlash2 drafter (5 layers + rings for {} slots) in {:.2}s ({:.2} GB, free VRAM: {:.2} GB)",
            max_slots,
            t0.elapsed().as_secs_f64(),
            free0 - free1,
            free1
        );
        Ok(d)
    }

    fn linear_df(
        &self,
        eng: &GlimmerEngine,
        mat: &Nvfp4Matrix,
        x_bf16: *const c_void,
        y_bf16: *mut c_void,
        m: usize,
        use_w4a4: bool,
    ) {
        unsafe {
            if !use_w4a4 {
                cuda_check(
                    glimmer_nvfp4_w4a16_matmul(
                        m as i32,
                        mat.rows as i32,
                        mat.cols as i32,
                        mat.codes_ptr(),
                        mat.scales_ptr(),
                        x_bf16,
                        y_bf16,
                        mat.scale,
                        eng.stream,
                    ),
                    "df w4a16",
                );
            } else {
                const DF_ACT_SCALE: f32 = 0.02;
                let m_pad = glimmer_nvfp4_padded_m(m as i32);
                cuda_check(
                    glimmer_quantize_bf16_to_nvfp4(
                        x_bf16,
                        eng.d_act_codes.ptr,
                        eng.d_act_scales.ptr,
                        m as i32,
                        m_pad,
                        mat.cols as i32,
                        DF_ACT_SCALE,
                        mat.scale,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        eng.stream,
                    ),
                    "df quant",
                );
                cuda_check(
                    glimmer_nvfp4_gemm(
                        m as i32,
                        mat.rows as i32,
                        mat.cols as i32,
                        mat.codes_ptr(),
                        mat.scales_ptr(),
                        eng.d_act_codes.ptr,
                        eng.d_act_scales.ptr,
                        y_bf16,
                        DF_ACT_SCALE * mat.scale,
                        0.0,
                        eng.stream,
                    ),
                    "df gemm",
                );
            }
        }
    }

    /// CUDA-Graphed masked tap ingest for `m = b * 16` rows from `eng.d_taps[0..4]`!
    /// Pass `positions[i] = -1` for rejected draft slots so they are skipped in-kernel without re-capturing.
    pub fn ingest_taps_graphed(
        &mut self,
        eng: &GlimmerEngine,
        seq_ids: &[i32],
        positions: &[i32],
        use_w4a4: bool,
    ) {
        let n = seq_ids.len();
        assert!(n > 0 && n <= 2048);
        eng.d_seq_ids.copy_from_slice_async(seq_ids, eng.stream);
        eng.d_positions.copy_from_slice_async(positions, eng.stream);

        let key = (n, use_w4a4);
        if let Some(&exec) = self.ingest_graphs.get(&key) {
            cuda_check(unsafe { cudaGraphLaunch(exec, eng.stream) }, "ingestGraphLaunch");
            return;
        }

        // Warmup once outside capture
        self.ingest_taps_body(eng, 0, n, use_w4a4, false);
        cuda_check(unsafe { cudaStreamSynchronize(eng.stream) }, "ingest pre-cap sync");
        unsafe {
            cuda_check(cudaStreamBeginCapture(eng.stream, 0), "ingest begin cap");
            self.ingest_taps_body(eng, 0, n, use_w4a4, false);
            let mut g: CudaGraph = std::ptr::null_mut();
            cuda_check(cudaStreamEndCapture(eng.stream, &mut g), "ingest end cap");
            let mut exec: CudaGraphExec = std::ptr::null_mut();
            cuda_check(cudaGraphInstantiateWithFlags(&mut exec, g, 0), "ingest inst");
            cudaGraphDestroy(g);
            self.ingest_graphs.insert(key, exec);
        }
    }

    fn ingest_taps_body(&self, eng: &GlimmerEngine, tap_row_offset: usize, n: usize, use_w4a4: bool, prefill: bool) {
        let project = if prefill { glimmer_nvfp4_prefill } else { glimmer_nvfp4_gemm };
        let padded = if prefill { glimmer_prefill_padded_m } else { glimmer_nvfp4_padded_m };
        let byte_off = tap_row_offset * HIDDEN * 2;
        if use_w4a4 {
            const DF_ACT_SCALE: f32 = 0.02;
            unsafe {
                let m_pad = if prefill { n.next_multiple_of(128) as i32 } else { padded(n as i32) };
                let accumulate = if prefill { glimmer_prefill_taps } else { project };
                for k in 0..5 {
                    glimmer_quantize_bf16_to_nvfp4(
                        eng.d_taps[k].ptr_at(byte_off),
                        eng.d_act_codes.ptr,
                        eng.d_act_scales.ptr,
                        n as i32,
                        m_pad,
                        HIDDEN as i32,
                        DF_ACT_SCALE,
                        1.0,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        eng.stream,
                    );
                    cuda_check(
                        accumulate(
                            n as i32,
                            HIDDEN as i32,
                            HIDDEN as i32,
                            self.fc[k].codes_ptr(),
                            self.fc[k].scales_ptr(),
                            eng.d_act_codes.ptr,
                            eng.d_act_scales.ptr,
                            self.d_ctx_accum.ptr,
                            DF_ACT_SCALE * self.fc[k].scale,
                            if k == 0 { 0.0 } else { 1.0 },
                            eng.stream,
                        ),
                        "df fc beta accum",
                    );
                }
            }
        } else {
            self.linear_df(eng, &self.fc[0], eng.d_taps[0].ptr_at(byte_off), self.d_ctx_accum.ptr, n, false);
            for k in 1..5 {
                self.linear_df(eng, &self.fc[k], eng.d_taps[k].ptr_at(byte_off), self.d_ctx_tmp.ptr, n, false);
                unsafe {
                    glimmer_bf16_add_inplace(self.d_ctx_accum.ptr, self.d_ctx_tmp.ptr, n * HIDDEN, eng.stream);
                }
            }
        }
        unsafe {
            glimmer_rmsnorm_bf16(
                self.d_ctx_accum.ptr,
                self.hidden_norm.ptr,
                self.d_ctx_norm.ptr,
                n as i32,
                HIDDEN as i32,
                RMS_EPS,
                0,
                eng.stream,
            );
        }
        // ONE SINGLE wide [10240, 6656] GEMM for ALL 5 layers' K and V!!
        if use_w4a4 {
            const DF_ACT_SCALE: f32 = 0.02;
            unsafe {
                let m_pad = padded(n as i32);
                glimmer_quantize_bf16_to_nvfp4(
                    self.d_ctx_norm.ptr,
                    eng.d_act_codes.ptr,
                    eng.d_act_scales.ptr,
                    n as i32,
                    m_pad,
                    HIDDEN as i32,
                    DF_ACT_SCALE,
                    1.0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    eng.stream,
                );
                cuda_check(
                    project(
                        n as i32,
                        DFLASH_ALL_KV_DIM as i32,
                        HIDDEN as i32,
                        self.ingest_kv_all.codes_ptr(),
                        self.ingest_kv_all.scales_ptr(),
                        eng.d_act_codes.ptr,
                        eng.d_act_scales.ptr,
                        self.d_ctx_kv_all.ptr,
                        DF_ACT_SCALE * self.ingest_kv_all.scale,
                        0.0,
                        eng.stream,
                    ),
                    "df ctx kv all",
                );
                for l in 0..DFLASH_LAYERS {
                    let lw = &self.layers[l];
                    glimmer_dflash_qk_norm_rope_strided(
                        self.d_ctx_kv_all.ptr, lw.k_norm.ptr, self.k_ctx_rings[l].ptr,
                        eng.d_seq_ids.ptr as *const i32, eng.d_positions.ptr as *const i32,
                        n as i32, DFLASH_KV_HEADS as i32, DFLASH_ALL_KV_DIM as i32,
                        (l * DFLASH_KV_DIM) as i32,
                        DFLASH_WINDOW as i32, ROPE_THETA, RMS_EPS, eng.stream,
                    );
                    glimmer_dflash_v_write_strided(
                        self.d_ctx_kv_all.ptr, self.v_ctx_rings[l].ptr,
                        eng.d_seq_ids.ptr as *const i32, eng.d_positions.ptr as *const i32,
                        n as i32, DFLASH_KV_HEADS as i32, DFLASH_ALL_KV_DIM as i32,
                        ((DFLASH_LAYERS + l) * DFLASH_KV_DIM) as i32,
                        self.ingest_v_ratios[l],
                        DFLASH_WINDOW as i32, eng.stream,
                    );
                }
            }
        } else {
            for l in 0..DFLASH_LAYERS {
                let lw = &self.layers[l];
                self.linear_df(eng, &lw.attn_k, self.d_ctx_norm.ptr, self.d_ctx_k_bf16.ptr, n, false);
                self.linear_df(eng, &lw.attn_v, self.d_ctx_norm.ptr, self.d_ctx_v_bf16.ptr, n, false);
                unsafe {
                    glimmer_dflash_qk_norm_rope(
                        self.d_ctx_k_bf16.ptr, lw.k_norm.ptr, self.k_ctx_rings[l].ptr,
                        eng.d_seq_ids.ptr as *const i32, eng.d_positions.ptr as *const i32,
                        n as i32, DFLASH_KV_HEADS as i32, DFLASH_WINDOW as i32, ROPE_THETA, RMS_EPS, eng.stream,
                    );
                    glimmer_dflash_v_write(
                        self.d_ctx_v_bf16.ptr, self.v_ctx_rings[l].ptr,
                        eng.d_seq_ids.ptr as *const i32, eng.d_positions.ptr as *const i32,
                        n as i32, DFLASH_KV_HEADS as i32, DFLASH_WINDOW as i32, eng.stream,
                    );
                }
            }
        }
    }

    /// Ingest `n` newly accepted rows from `eng.d_taps[0..4]` (ungraphed, used for variable-len prefill chunks)
    pub fn ingest_taps(
        &self,
        eng: &GlimmerEngine,
        tap_row_offset: usize,
        seq_ids: &[i32],
        positions: &[i32],
        use_w4a4: bool,
    ) {
        let n = seq_ids.len();
        if n == 0 {
            return;
        }
        assert!(n <= 2048);
        eng.d_seq_ids.copy_from_slice_async(seq_ids, eng.stream);
        eng.d_positions.copy_from_slice_async(positions, eng.stream);
        self.ingest_taps_body(eng, tap_row_offset, n, use_w4a4, true);
    }

    /// Draft a 16-token block in parallel for each of `B` sequences (CUDA-Graphed!).
    pub fn draft_blocks(
        &mut self,
        eng: &GlimmerEngine,
        seq_ids: &[i32],
        ctx_lens: &[i32],
        anchor_tokens: &[i32],
        use_w4a4: bool,
    ) -> Vec<i32> {
        let b = seq_ids.len();
        assert!(b >= 1 && b <= self.max_batch);
        let m = b * DFLASH_BLOCK;

        let mut block_tokens = vec![DFLASH_MASK_TOKEN; m];
        let mut block_pos = vec![0i32; m];
        for bi in 0..b {
            block_tokens[bi * DFLASH_BLOCK] = anchor_tokens[bi];
            for t in 0..DFLASH_BLOCK {
                block_pos[bi * DFLASH_BLOCK + t] = ctx_lens[bi] + t as i32;
            }
        }

        self.d_block_tokens.copy_from_slice_async(&block_tokens, eng.stream);
        self.d_block_pos.copy_from_slice_async(&block_pos, eng.stream);
        self.d_block_seq_ids.copy_from_slice_async(seq_ids, eng.stream);
        self.d_block_ctx_lens.copy_from_slice_async(ctx_lens, eng.stream);
        self.d_anchors.copy_from_slice_async(anchor_tokens, eng.stream);

        let key = (b, use_w4a4);
        if let Some(&exec) = self.draft_graphs.get(&key) {
            cuda_check(unsafe { cudaGraphLaunch(exec, eng.stream) }, "draftGraphLaunch");
        } else {
            self.draft_blocks_body(eng, b, use_w4a4);
            cuda_check(unsafe { cudaStreamSynchronize(eng.stream) }, "draft pre-cap sync");
            unsafe {
                cuda_check(cudaStreamBeginCapture(eng.stream, 0), "draft begin cap");
                self.draft_blocks_body(eng, b, use_w4a4);
                let mut g: CudaGraph = std::ptr::null_mut();
                cuda_check(cudaStreamEndCapture(eng.stream, &mut g), "draft end cap");
                let mut exec: CudaGraphExec = std::ptr::null_mut();
                cuda_check(cudaGraphInstantiateWithFlags(&mut exec, g, 0), "draft inst");
                cudaGraphDestroy(g);
                self.draft_graphs.insert(key, exec);
            }
        }
        cuda_check(unsafe { cudaStreamSynchronize(eng.stream) }, "dflash draft sync");
        let mut out = vec![0i32; m];
        self.d_out_draft.copy_to_slice(&mut out);
        out
    }

    fn draft_blocks_body_into(&self, eng: &GlimmerEngine, b: usize, use_w4a4: bool, out_draft_ptr: *mut i32, tree: bool) {
        let m = b * DFLASH_BLOCK;

        // DFlash2 was trained on raw unnormalized token embeddings (confirmed in Muse-Glimmer spec);
        // use glimmer_draft_embed for BOTH linear and tree speculation!
        unsafe {
            glimmer_draft_embed(
                self.d_block_tokens.ptr.cast(),
                eng.token_embd.codes_ptr(),
                eng.token_embd.scales_ptr(),
                self.d_h.ptr,
                m as i32,
                HIDDEN as i32,
                eng.token_embd.scale,
                eng.stream,
            );
        }

        // 2. Run 5 DFlash2 layers
        for l in 0..DFLASH_LAYERS {
            let lw = &self.layers[l];
            unsafe {
                // Attention norm (uncentered)
                glimmer_rmsnorm_bf16(
                    self.d_h.ptr,
                    lw.attn_norm.ptr,
                    self.d_norm.ptr,
                    m as i32,
                    HIDDEN as i32,
                    RMS_EPS,
                    0,
                    eng.stream,
                );
                // Dynamic conv projection (BF16 GEMM) + Prepare conv (side 0)
                cuda_check(
                    glimmer_bf16_gemm(
                        m as i32,
                        DFLASH_CONV_OUT as i32,
                        HIDDEN as i32,
                        lw.attn_conv_w.ptr,
                        self.d_norm.ptr,
                        self.d_conv_proj.ptr,
                        1.0,
                        0.0,
                        eng.stream,
                    ),
                    "df attn_conv_w",
                );
            }
            // FUSED Prepare conv (side 0) -> NVFP4 + ONE stacked QKV [6144, 6656] GEMM!
            if use_w4a4 {
                const DF_ACT_SCALE: f32 = 0.02;
                unsafe {
                    let m_pad = glimmer_nvfp4_padded_m(m as i32);
                    glimmer_dflash_grouped_conv_to_nvfp4(
                        self.d_norm.ptr,
                        self.d_conv_proj.ptr,
                        lw.attn_conv_base.ptr,
                        eng.d_act_codes.ptr,
                        eng.d_act_scales.ptr,
                        b as i32,
                        m_pad,
                        DF_ACT_SCALE,
                        eng.stream,
                    );
                    cuda_check(
                        glimmer_nvfp4_gemm(
                            m as i32,
                            DFLASH_QKV_DIM as i32,
                            HIDDEN as i32,
                            lw.attn_qkv.codes_ptr(),
                            lw.attn_qkv.scales_ptr(),
                            eng.d_act_codes.ptr,
                            eng.d_act_scales.ptr,
                            self.d_qkv_bf16.ptr,
                            DF_ACT_SCALE * lw.attn_qkv.scale,
                            0.0,
                            eng.stream,
                        ),
                        "df qkv stacked",
                    );
                    glimmer_dflash_qk_norm_rope_strided(
                        self.d_qkv_bf16.ptr, lw.q_norm.ptr, self.d_q_fp16.ptr,
                        std::ptr::null(), self.d_block_pos.ptr as *const i32,
                        m as i32, DFLASH_Q_HEADS as i32, DFLASH_QKV_DIM as i32, 0,
                        DFLASH_WINDOW as i32, ROPE_THETA, RMS_EPS, eng.stream,
                    );
                    glimmer_dflash_qk_norm_rope_strided(
                        self.d_qkv_bf16.ptr, lw.k_norm.ptr, self.d_k_fp16.ptr,
                        std::ptr::null(), self.d_block_pos.ptr as *const i32,
                        m as i32, DFLASH_KV_HEADS as i32, DFLASH_QKV_DIM as i32, DFLASH_Q_DIM as i32,
                        DFLASH_WINDOW as i32, ROPE_THETA, RMS_EPS, eng.stream,
                    );
                    glimmer_dflash_v_write_strided(
                        self.d_qkv_bf16.ptr, self.d_v_fp16.ptr,
                        std::ptr::null(), std::ptr::null(),
                        m as i32, DFLASH_KV_HEADS as i32, DFLASH_QKV_DIM as i32, (DFLASH_Q_DIM + DFLASH_KV_DIM) as i32,
                        lw.v_scale_ratio, DFLASH_WINDOW as i32, eng.stream,
                    );
                }
            } else {
                unsafe {
                    glimmer_dflash_grouped_conv(
                        self.d_norm.ptr, self.d_conv_proj.ptr, lw.attn_conv_base.ptr,
                        std::ptr::null(), self.d_conv_in.ptr, b as i32, 0, 0, eng.stream,
                    );
                }
                self.linear_df(eng, &lw.attn_q, self.d_conv_in.ptr, self.d_q_bf16.ptr, m, false);
                self.linear_df(eng, &lw.attn_k, self.d_conv_in.ptr, self.d_k_bf16.ptr, m, false);
                self.linear_df(eng, &lw.attn_v, self.d_conv_in.ptr, self.d_v_bf16.ptr, m, false);
                unsafe {
                    glimmer_dflash_qk_norm_rope(
                        self.d_q_bf16.ptr, lw.q_norm.ptr, self.d_q_fp16.ptr,
                        std::ptr::null(), self.d_block_pos.ptr as *const i32,
                        m as i32, DFLASH_Q_HEADS as i32, DFLASH_WINDOW as i32, ROPE_THETA, RMS_EPS, eng.stream,
                    );
                    glimmer_dflash_qk_norm_rope(
                        self.d_k_bf16.ptr, lw.k_norm.ptr, self.d_k_fp16.ptr,
                        std::ptr::null(), self.d_block_pos.ptr as *const i32,
                        m as i32, DFLASH_KV_HEADS as i32, DFLASH_WINDOW as i32, ROPE_THETA, RMS_EPS, eng.stream,
                    );
                    glimmer_dflash_v_write(
                        self.d_v_bf16.ptr, self.d_v_fp16.ptr,
                        std::ptr::null(), std::ptr::null(),
                        m as i32, DFLASH_KV_HEADS as i32, DFLASH_WINDOW as i32, eng.stream,
                    );
                }
            }

            unsafe {
                let df_splits: i32 = if b <= 2 { 16 } else if b <= 4 { 8 } else if b <= 8 { 4 } else { 2 };
                glimmer_dflash_block_attn(
                    self.d_q_fp16.ptr,
                    self.d_k_fp16.ptr,
                    self.d_v_fp16.ptr,
                    self.k_ctx_rings[l].ptr,
                    self.v_ctx_rings[l].ptr,
                    self.d_block_seq_ids.ptr as *const i32,
                    self.d_block_ctx_lens.ptr as *const i32,
                    eng.d_partial_o.ptr as *mut f32,
                    eng.d_partial_m.ptr as *mut f32,
                    eng.d_partial_l.ptr as *mut f32,
                    self.d_attn_out.ptr,
                    b as i32,
                    df_splits,
                    DFLASH_WINDOW as i32,
                    DFLASH_WINDOW as i32,
                    eng.stream,
                );
            }

            // O projection + Finish conv (side 1) + Residual add
            self.linear_df(eng, &lw.attn_o, self.d_attn_out.ptr, self.d_sub_out.ptr, m, use_w4a4);
            unsafe {
                glimmer_dflash_grouped_conv(
                    self.d_sub_out.ptr,
                    self.d_conv_proj.ptr,
                    lw.attn_conv_base.ptr,
                    self.d_h.ptr,
                    self.d_h.ptr,
                    b as i32,
                    1,
                    1,
                    eng.stream,
                );

                // Post-attention norm (uncentered) + FFN conv prepare (side 0)
                glimmer_rmsnorm_bf16(
                    self.d_h.ptr,
                    lw.post_attn_norm.ptr,
                    self.d_norm.ptr,
                    m as i32,
                    HIDDEN as i32,
                    RMS_EPS,
                    0,
                    eng.stream,
                );
                cuda_check(
                    glimmer_bf16_gemm(
                        m as i32,
                        DFLASH_CONV_OUT as i32,
                        HIDDEN as i32,
                        lw.ffn_conv_w.ptr,
                        self.d_norm.ptr,
                        self.d_conv_proj.ptr,
                        1.0,
                        0.0,
                        eng.stream,
                    ),
                    "df ffn_conv_w",
                );
            }
            // FUSED FFN Prepare conv (side 0) -> NVFP4 + gate_up -> SwiGLU-NVFP4 -> down!
            if use_w4a4 {
                const DF_ACT_SCALE: f32 = 0.02;
                const DF_FFN_SCALE: f32 = 0.05;
                unsafe {
                    let m_pad = glimmer_nvfp4_padded_m(m as i32);
                    glimmer_dflash_grouped_conv_to_nvfp4(
                        self.d_norm.ptr,
                        self.d_conv_proj.ptr,
                        lw.ffn_conv_base.ptr,
                        eng.d_act_codes.ptr,
                        eng.d_act_scales.ptr,
                        b as i32,
                        m_pad,
                        DF_ACT_SCALE,
                        eng.stream,
                    );
                    cuda_check(
                        glimmer_nvfp4_gemm(
                            m as i32, (2 * FFN) as i32, HIDDEN as i32,
                            lw.ffn_gate_up.codes_ptr(), lw.ffn_gate_up.scales_ptr(),
                            eng.d_act_codes.ptr, eng.d_act_scales.ptr,
                            self.d_ffn_gu.ptr, DF_ACT_SCALE * lw.ffn_gate_up.scale, 0.0, eng.stream,
                        ),
                        "df ffn_gu",
                    );
                    glimmer_swiglu_to_nvfp4(self.d_ffn_gu.ptr, eng.d_act_codes.ptr, eng.d_act_scales.ptr, m as i32, m_pad, FFN as i32, DF_FFN_SCALE, eng.stream);
                    cuda_check(
                        glimmer_nvfp4_gemm(
                            m as i32, HIDDEN as i32, FFN as i32,
                            lw.ffn_down.codes_ptr(), lw.ffn_down.scales_ptr(),
                            eng.d_act_codes.ptr, eng.d_act_scales.ptr,
                            self.d_sub_out.ptr, DF_FFN_SCALE * lw.ffn_down.scale, 0.0, eng.stream,
                        ),
                        "df ffn_down",
                    );
                }
            } else {
                unsafe {
                    glimmer_dflash_grouped_conv(
                        self.d_norm.ptr, self.d_conv_proj.ptr, lw.ffn_conv_base.ptr,
                        std::ptr::null(), self.d_conv_in.ptr, b as i32, 0, 0, eng.stream,
                    );
                }
                self.linear_df(eng, &lw.ffn_gate_up, self.d_conv_in.ptr, self.d_ffn_gu.ptr, m, false);
                unsafe {
                    glimmer_swiglu_bf16(self.d_ffn_gu.ptr, self.d_ffn_act.ptr, m as i32, FFN as i32, eng.stream);
                }
                self.linear_df(eng, &lw.ffn_down, self.d_ffn_act.ptr, self.d_sub_out.ptr, m, false);
            }
            unsafe {
                glimmer_dflash_grouped_conv(
                    self.d_sub_out.ptr,
                    self.d_conv_proj.ptr,
                    lw.ffn_conv_base.ptr,
                    self.d_h.ptr,
                    self.d_h.ptr,
                    b as i32,
                    1,
                    1,
                    eng.stream,
                );
            }
        }

        // 3. Final norm + Target LM head (raw logits, NO output_multiplier and NO softcap!)
        unsafe {
            glimmer_rmsnorm_bf16(
                self.d_h.ptr,
                self.final_norm.ptr,
                self.d_norm.ptr,
                m as i32,
                HIDDEN as i32,
                RMS_EPS,
                0,
                eng.stream,
            );
        }
        self.linear_df(eng, &eng.output_head, self.d_norm.ptr, eng.d_logits.ptr, m, use_w4a4);

        // 4. Top-16 shortlist + Low-rank CandidateSelector
        unsafe {
            // Draft selection and target sampling run on the same stream.
            // No shortlist survives verification in the shared sort workspace.
            cuda_check(glimmer_draft_select(
                eng.d_logits.ptr, self.d_cand_ids.ptr.cast(), self.d_cand_scores.ptr.cast(),
                m as i32, VOCAB as i32, VOCAB_PAD as i32,
                self.sample_workspace.ptr, self.sample_workspace.bytes, eng.stream,
            ), "draft shortlist");
            cuda_check(
                glimmer_bf16_gemm(
                    m as i32,
                    DFLASH_SEL_RANK as i32,
                    HIDDEN as i32,
                    self.sel_hidden.ptr,
                    self.d_norm.ptr,
                    self.d_h_proj.ptr,
                    1.0,
                    0.0,
                    eng.stream,
                ),
                "df sel_hidden",
            );
            glimmer_dflash_candidate_select(
                self.d_anchors.ptr as *const i32,
                self.d_cand_ids.ptr as *const i32,
                self.d_cand_scores.ptr as *const f32,
                self.d_h_proj.ptr,
                self.sel_pred.ptr,
                self.sel_succ.ptr,
                out_draft_ptr,
                b as i32,
                tree as i32,
                eng.d_positions.ptr.cast(),
                eng.d_batch_q_lens.ptr.cast(),
                eng.stream,
            );
        }
    }

    fn draft_blocks_body(&self, eng: &GlimmerEngine, b: usize, use_w4a4: bool) {
        self.draft_blocks_body_into(eng, b, use_w4a4, self.d_out_draft.ptr as *mut i32, false);
    }

    /// Execute or capture+execute ONE unified Zero-Sync Single-Mega-Graph:
    ///   prep -> draft (into eng.d_token_ids) -> target_verify -> gpu_accept -> ingest_taps!
    pub fn run_mega_window(
        &mut self,
        eng: &GlimmerEngine,
        b: usize,
        max_kv_len: usize,
        verify_prec: PrecisionMode,
        draft_w4a4: bool,
        proposal: Proposal,
    ) {
        self.run_stage(eng, b, max_kv_len, verify_prec, draft_w4a4, proposal, Stage::Full, Sampler::Greedy);
    }

    fn run_stage(
        &mut self,
        eng: &GlimmerEngine,
        b: usize,
        max_kv_len: usize,
        verify_prec: PrecisionMode,
        draft_w4a4: bool,
        proposal: Proposal,
        stage: Stage,
        sampler: Sampler,
    ) {
        // The graph reads the same input buffer on each launch. Stage new
        // guesses on its stream *before* launch, never during capture.
        let tree = matches!(proposal, Proposal::Tree);
        let retry = matches!(proposal, Proposal::Retry(_));
        if let Proposal::Retry(ref rows) = proposal {
            assert_eq!(b, 1);
            eng.d_token_ids.copy_from_slice_async(rows, eng.stream);
        }
        if tree {
            assert!(b == 1 && eng.kv_is_int8);
            self.tree_kv.get_or_insert_with(|| {
                // Same layout as KvPlanes in dflash2.cu. Initialize once before capture.
                let planes: Vec<[usize; 6]> = eng.kv_layers.iter().map(|kv| [
                    kv.k_cache.ptr as usize, kv.v_cache.ptr as usize,
                    kv.k_scales.as_ref().unwrap().ptr as usize,
                    kv.v_scales.as_ref().unwrap().ptr as usize, kv.cap,
                    if kv.is_ring { kv.cap } else { 0 },
                ]).collect();
                let table = DevBuf::alloc(std::mem::size_of_val(planes.as_slice()));
                table.copy_from_slice_async(&planes, eng.stream);
                cuda_check(unsafe { cudaStreamSynchronize(eng.stream) }, "tree KV table");
                table
            });
        }
        let total_m = if tree { TREE_ROWS } else { b * DFLASH_BLOCK };
        let (sg, ss) = if (tree || retry) && max_kv_len <= crate::engine::SLIDING_WINDOW {
            // One 64-key tile per split, rounded up for graph reuse. Keep
            // fused merge/gate/FP4 packing even for a short prefix.
            let splits = max_kv_len.div_ceil(64).next_power_of_two().max(8);
            assert!(splits <= eng.max_splits);
            (splits, splits)
        } else if tree {
            (eng.choose_splits(b, total_m, max_kv_len).max(2),
             eng.choose_splits(b, total_m, crate::engine::SLIDING_WINDOW).max(2))
        } else {
            (eng.choose_splits(b, total_m, max_kv_len),
             eng.choose_splits(b, total_m, max_kv_len.min(crate::engine::SLIDING_WINDOW)))
        };
        let prec_id = (match verify_prec {
            PrecisionMode::W4A16 => 0u8,
            PrecisionMode::HybridMlpFp4 => 1u8,
            PrecisionMode::FullW4A4 => 2u8,
        }) | (if draft_w4a4 { 16u8 } else { 0u8 }) | ((tree as u8) << 5) | ((retry as u8) << 6);
        let key = (b, sg, ss, prec_id, stage, sampler);

        if let Some(&exec) = self.mega_graphs.get(&key) {
            cuda_check(unsafe { cudaGraphLaunch(exec, eng.stream) }, "megaGraphLaunch");
            return;
        }

        let run_body = |this: &Self| {
            if matches!(stage, Stage::Full | Stage::Draft) {
                unsafe {
                    glimmer_dflash_mega_prep(
                        this.d_block_seq_ids.ptr as *const i32,
                        this.d_anchors.ptr as *const i32,
                        this.d_block_ctx_lens.ptr as *const i32,
                        this.d_block_tokens.ptr as *mut i32,
                        this.d_block_pos.ptr as *mut i32,
                        eng.d_seq_ids.ptr as *mut i32,
                        eng.d_positions.ptr as *mut i32,
                        eng.d_batch_seq_ids.ptr as *mut i32,
                        eng.d_batch_q_offs.ptr as *mut i32,
                        eng.d_batch_q_lens.ptr as *mut i32,
                        eng.d_batch_q_pos0.ptr as *mut i32,
                        b as i32,
                        tree as i32,
                        eng.stream,
                    );
                }
                if !retry {
                    this.draft_blocks_body_into(eng, b, draft_w4a4, eng.d_token_ids.ptr as *mut i32, tree);
                }
            }
            match stage {
                Stage::Full => eng.run_decode_body(total_m, b, sg, ss, verify_prec, true),
                Stage::Draft => return,
                Stage::Early => {
                    eng.decode_range(total_m, b, sg, ss, verify_prec, true, 0..checkpoint::LAYERS);
                    return;
                }
                Stage::Finish => eng.decode_range(total_m, b, sg, ss, verify_prec, true,
                    checkpoint::LAYERS..crate::engine::N_LAYERS),
            }

            // DUAL-STREAM OVERLAPPED TAP PROJECTION (Experiment 12):
            // Tested on RTX 5090: target L50-51 + lm_head is already 100% GDDR7-BW saturated,
            // so concurrent split_k=1 tap GEMMs on stream_aux contend for L2/DRAM vs split_k=4 on main stream!
            let use_dual_stream = false;
            if use_dual_stream {
                const DF_ACT_SCALE: f32 = 0.02;
                unsafe {
                    cudaStreamWaitEvent(this.stream_aux, eng.ev_taps_ready, 0);
                    let m_pad = glimmer_nvfp4_padded_m(total_m as i32);
                    for k in 0..5 {
                        glimmer_quantize_bf16_to_nvfp4(
                            eng.d_taps[k].ptr,
                            this.d_aux_codes.ptr,
                            this.d_aux_scales.ptr,
                            total_m as i32,
                            m_pad,
                            HIDDEN as i32,
                            DF_ACT_SCALE,
                            1.0,
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            this.stream_aux,
                        );
                        // Use split_k=1 (zero shared workspace -> 100% race-free with eng.stream!)
                        cuda_check(
                            glimmer_nvfp4_m16_tc_gemm_ex(
                                total_m as i32,
                                HIDDEN as i32,
                                HIDDEN as i32,
                                this.fc[k].codes_ptr(),
                                this.fc[k].scales_ptr(),
                                this.d_aux_codes.ptr,
                                this.d_aux_scales.ptr,
                                this.d_ctx_accum.ptr,
                                DF_ACT_SCALE * this.fc[k].scale,
                                std::ptr::null(),
                                if k == 0 { 0.0 } else { 1.0 },
                                64,
                                1,
                                this.stream_aux,
                            ),
                            "aux fc",
                        );
                    }
                    glimmer_rmsnorm_bf16(
                        this.d_ctx_accum.ptr,
                        this.hidden_norm.ptr,
                        this.d_ctx_norm.ptr,
                        total_m as i32,
                        HIDDEN as i32,
                        RMS_EPS,
                        0,
                        this.stream_aux,
                    );
                    glimmer_quantize_bf16_to_nvfp4(
                        this.d_ctx_norm.ptr,
                        this.d_aux_codes.ptr,
                        this.d_aux_scales.ptr,
                        total_m as i32,
                        m_pad,
                        HIDDEN as i32,
                        DF_ACT_SCALE,
                        1.0,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        this.stream_aux,
                    );
                    cuda_check(
                        glimmer_nvfp4_m16_tc_gemm_ex(
                            total_m as i32,
                            DFLASH_ALL_KV_DIM as i32,
                            HIDDEN as i32,
                            this.ingest_kv_all.codes_ptr(),
                            this.ingest_kv_all.scales_ptr(),
                            this.d_aux_codes.ptr,
                            this.d_aux_scales.ptr,
                            this.d_ctx_kv_all.ptr,
                            DF_ACT_SCALE * this.ingest_kv_all.scale,
                            std::ptr::null(),
                            0.0,
                            64,
                            1,
                            this.stream_aux,
                        ),
                        "aux kv_all",
                    );
                    cudaEventRecord(this.ev_aux_done, this.stream_aux);
                }
            }

            // Draw from the *target* at each logical depth. The verifier
            // accepts only edges equal to that draw. Siblings at the same
            // depth share a counter, but only one path can be committed.
            if sampler != Sampler::Greedy {
                this.sample_target(eng, total_m, total_m / b, eng.d_positions.ptr.cast(), sampler);
            }
            unsafe {
                glimmer_dflash_mega_accept(
                    eng.d_token_ids.ptr as *const i32,
                    eng.d_out_tokens.ptr as *const i32,
                    this.d_anchors.ptr as *mut i32,
                    this.d_block_ctx_lens.ptr as *mut i32,
                    eng.d_positions.ptr as *mut i32,
                    this.d_commit_counts.ptr as *mut i32,
                    this.d_commit_tokens.ptr as *mut i32,
                    b as i32,
                    if tree { this.tree_kv.as_ref().unwrap().ptr } else { std::ptr::null() },
                    eng.kv_layers.len() as i32,
                    this.d_block_seq_ids.ptr as *const i32,
                    eng.d_batch_q_lens.ptr.cast(),
                    this.d_cand_ids.ptr.cast(),
                    eng.stream,
                );
            }

            if use_dual_stream {
                unsafe {
                    cudaStreamWaitEvent(eng.stream, this.ev_aux_done, 0);
                    for l in 0..DFLASH_LAYERS {
                        let lw = &this.layers[l];
                        glimmer_dflash_qk_norm_rope_strided(
                            this.d_ctx_kv_all.ptr, lw.k_norm.ptr, this.k_ctx_rings[l].ptr,
                            eng.d_seq_ids.ptr as *const i32, eng.d_positions.ptr as *const i32,
                            total_m as i32, DFLASH_KV_HEADS as i32, DFLASH_ALL_KV_DIM as i32,
                            (l * DFLASH_KV_DIM) as i32,
                            DFLASH_WINDOW as i32, ROPE_THETA, RMS_EPS, eng.stream,
                        );
                        glimmer_dflash_v_write_strided(
                            this.d_ctx_kv_all.ptr, this.v_ctx_rings[l].ptr,
                            eng.d_seq_ids.ptr as *const i32, eng.d_positions.ptr as *const i32,
                            total_m as i32, DFLASH_KV_HEADS as i32, DFLASH_ALL_KV_DIM as i32,
                            ((DFLASH_LAYERS + l) * DFLASH_KV_DIM) as i32,
                            this.ingest_v_ratios[l],
                            DFLASH_WINDOW as i32, eng.stream,
                        );
                    }
                }
            } else {
                this.ingest_taps_body(eng, 0, total_m, draft_w4a4, false);
            }
        };

        // Warmup once outside capture so cublasLt/m16_tc workspaces & autotune initialize!
        // Note: warmup advances GPU state by 1 real verified window, so caller reads committed tokens right after!
        run_body(self);
        cuda_check(unsafe { cudaStreamSynchronize(eng.stream) }, "mega pre-cap sync");
        // Capture graph WITHOUT advancing state by capturing on a fresh graph (note: capture doesn't execute kernels!)
        unsafe {
            cuda_check(cudaStreamBeginCapture(eng.stream, 0), "mega begin cap");
            run_body(self);
            let mut g: CudaGraph = std::ptr::null_mut();
            cuda_check(cudaStreamEndCapture(eng.stream, &mut g), "mega end cap");
            let mut exec: CudaGraphExec = std::ptr::null_mut();
            cuda_check(cudaGraphInstantiateWithFlags(&mut exec, g, 0), "mega inst");
            cudaGraphDestroy(g);
            self.mega_graphs.insert(key, exec);
        }
    }

    fn sample_target(&self, eng: &GlimmerEngine, rows: usize, per_seq: usize, positions: *const i32, sampler: Sampler) {
        cuda_check(unsafe {
            glimmer_sample(
                eng.d_logits.ptr, eng.d_out_tokens.ptr.cast(), rows as i32,
                VOCAB as i32, VOCAB_PAD as i32, crate::engine::OUTPUT_MULT,
                crate::engine::SOFTCAP, self.d_sampling.ptr, positions, per_seq as i32,
                (sampler == Sampler::Tile64) as i32, self.sample_workspace.ptr,
                self.sample_workspace.bytes, eng.stream,
            )
        }, "target sampling");
    }

    pub fn profile_draft(&mut self, eng: &GlimmerEngine, ctx_len: usize) {
        let b = 1usize;
        let m = 16usize;
        let sids = [0i32];
        let clens = [ctx_len as i32];
        let anch = [100i32];
        // Warmup
        self.draft_blocks(eng, &sids, &clens, &anch, true);

        let mut e0: CudaEvent = std::ptr::null_mut();
        let mut e1: CudaEvent = std::ptr::null_mut();
        unsafe { cudaEventCreate(&mut e0); cudaEventCreate(&mut e1); }
        let meas = |f: &dyn Fn()| -> f32 {
            f();
            unsafe {
                cudaStreamSynchronize(eng.stream);
                cudaEventRecord(e0, eng.stream);
                for _ in 0..10 { f(); }
                cudaEventRecord(e1, eng.stream);
                cudaEventSynchronize(e1);
                let mut ms = 0.0f32;
                cudaEventElapsedTime(&mut ms, e0, e1);
                ms / 10.0
            }
        };
        let lw = &self.layers[0];
        let t_conv = meas(&|| unsafe {
            glimmer_bf16_gemm(m as i32, DFLASH_CONV_OUT as i32, HIDDEN as i32, lw.attn_conv_w.ptr, self.d_norm.ptr, self.d_conv_proj.ptr, 1.0, 0.0, eng.stream);
            glimmer_dflash_grouped_conv(self.d_norm.ptr, self.d_conv_proj.ptr, lw.attn_conv_base.ptr, std::ptr::null(), self.d_conv_in.ptr, b as i32, 0, 0, eng.stream);
        });
        let t_attn = meas(&|| unsafe {
            glimmer_dflash_block_attn(
                self.d_q_fp16.ptr, self.d_k_fp16.ptr, self.d_v_fp16.ptr,
                self.k_ctx_rings[0].ptr, self.v_ctx_rings[0].ptr,
                self.d_block_seq_ids.ptr as *const i32, self.d_block_ctx_lens.ptr as *const i32,
                eng.d_partial_o.ptr as *mut f32, eng.d_partial_m.ptr as *mut f32, eng.d_partial_l.ptr as *mut f32,
                self.d_attn_out.ptr, b as i32, 16, DFLASH_WINDOW as i32, DFLASH_WINDOW as i32, eng.stream,
            );
        });
        let t_head = meas(&|| {
            self.linear_df(eng, &eng.output_head, self.d_norm.ptr, eng.d_logits.ptr, m, true);
        });
        let t_topk = meas(&|| unsafe {
            cuda_check(glimmer_draft_select(eng.d_logits.ptr, self.d_cand_ids.ptr.cast(), self.d_cand_scores.ptr.cast(), m as i32, VOCAB as i32, VOCAB_PAD as i32, self.sample_workspace.ptr, self.sample_workspace.bytes, eng.stream), "profile draft shortlist");
        });
        let t_sel = meas(&|| unsafe {
            glimmer_bf16_gemm(m as i32, DFLASH_SEL_RANK as i32, HIDDEN as i32, self.sel_hidden.ptr, self.d_norm.ptr, self.d_h_proj.ptr, 1.0, 0.0, eng.stream);
            glimmer_dflash_candidate_select(self.d_anchors.ptr as *const i32, self.d_cand_ids.ptr as *const i32, self.d_cand_scores.ptr as *const f32, self.d_h_proj.ptr, self.sel_pred.ptr, self.sel_succ.ptr, self.d_out_draft.ptr as *mut i32, b as i32, 0, eng.d_positions.ptr.cast(), eng.d_batch_q_lens.ptr.cast(), eng.stream);
        });
        println!(
            "\n=== DFLASH DRAFT X-RAY (B=1, ctx={}) ===\n  conv(x10): {:.3}ms (tot {:.2}ms)\n  attn(x5) : {:.3}ms (tot {:.2}ms)\n  lm_head  : {:.3}ms\n  topk16   : {:.3}ms\n  selector : {:.3}ms",
            ctx_len, t_conv, t_conv * 10.0, t_attn, t_attn * 5.0, t_head, t_topk, t_sel
        );
        unsafe { cudaEventDestroy(e0); cudaEventDestroy(e1); }
    }

    /// Prefill a (delta) slice of prompt tokens starting at `start_pos`, capturing DFlash2 taps
    /// on the tail <= DFLASH_WINDOW tokens, and returning the first sampled next token.
    pub fn prefill_delta_with_taps(
        &mut self,
        eng: &mut GlimmerEngine,
        seq: usize,
        delta_tokens: &[i32],
        start_pos: usize,
        prefill_prec: PrecisionMode,
        mut sampling: Sampling,
    ) -> i32 {
        assert!(!delta_tokens.is_empty());
        let total_len = start_pos + delta_tokens.len();
        let mut off = 0usize;
        let mut first_tok = 0i32;
        while off < delta_tokens.len() {
            let pos0 = start_pos + off;
            let rem = delta_tokens.len() - off;
            // Use 4096-token chunks while strictly before the DFlash tap tail, and <= 2048 when capturing taps!
            let tap_start = total_len.saturating_sub(DFLASH_WINDOW);
            let (chunk, need_taps) = if pos0 < tap_start {
                let to_tap = tap_start - pos0;
                (rem.min(eng.max_m).min(to_tap), false)
            } else {
                (rem.min(eng.max_m.min(2048)), true)
            };
            let seq_ids = vec![seq as i32; chunk];
            let positions: Vec<i32> = (0..chunk).map(|i| (pos0 + i) as i32).collect();
            eng.d_token_ids
                .copy_from_slice_async(&delta_tokens[off..off + chunk], eng.stream);
            eng.d_seq_ids.copy_from_slice_async(&seq_ids, eng.stream);
            eng.d_positions.copy_from_slice_async(&positions, eng.stream);
            unsafe {
                glimmer_embed_lookup_rmsnorm(
                    eng.d_token_ids.ptr as *const i32,
                    eng.token_embd.codes_ptr(),
                    eng.token_embd.scales_ptr(),
                    eng.d_h.ptr,
                    chunk as i32,
                    HIDDEN as i32,
                    eng.token_embd.scale,
                    RMS_EPS,
                    eng.stream,
                );
            }
            eng.forward_layers_ex(chunk, true, seq, pos0, 1, 1, 1, prefill_prec, need_taps);
            if need_taps {
                self.ingest_taps(eng, 0, &seq_ids, &positions, true);
            }
            if off + chunk == delta_tokens.len() {
                let last_norm = eng.d_normed.ptr_at((chunk - 1) * HIDDEN * 2);
                unsafe {
                    glimmer_nvfp4_w4a16_matmul(
                        1,
                        VOCAB_PAD as i32,
                        HIDDEN as i32,
                        eng.output_head.codes_ptr(),
                        eng.output_head.scales_ptr(),
                        last_norm,
                        eng.d_logits.ptr,
                        eng.output_head.scale,
                        eng.stream,
                    );
                    glimmer_logits_softcap_argmax(
                        eng.d_logits.ptr,
                        eng.d_out_tokens.ptr as *mut i32,
                        eng.d_out_max_logits.ptr as *mut f32,
                        1,
                        VOCAB as i32,
                        VOCAB_PAD as i32,
                        crate::engine::OUTPUT_MULT,
                        crate::engine::SOFTCAP,
                        eng.stream,
                    );
                    if !sampling.greedy() {
                        // For both the initial prompt and a forced answer handoff
                        // use the absolute output offset, never restart the RNG.
                        sampling.prefill_offset = total_len as i32 - sampling.prompt_len;
                        self.d_sampling.copy_from_slice_async(&[sampling], eng.stream);
                        self.sample_target(eng, 1, 1, std::ptr::null(), Sampler::for_batch(&[sampling]));
                    }
                    cuda_check(cudaStreamSynchronize(eng.stream), "delta prefill sync");
                }
                let mut t = [0i32; 1];
                eng.d_out_tokens.copy_to_slice(&mut t);
                first_tok = t[0];
            }
            off += chunk;
        }
        first_tok
    }

    /// Execute one lockstep Zero-Sync Mega-Graph speculative decode window across `b` active slots.
    /// Only retries supply draft tokens from the host. Anchors and lengths advance on the GPU.
    pub fn step_mega_batch(
        &mut self,
        eng: &GlimmerEngine,
        seq_ids: &[i32],
        anchors: &[i32],
        ctx_lens: &[i32],
        seed_state: bool,
        max_kv_len: usize,
        verify_prec: PrecisionMode,
        draft_w4a4: bool,
        proposal: Proposal,
        remaining: usize,
        checkpoint_window: Option<usize>,
        sampling: &[Sampling],
    ) -> (Vec<Vec<i32>>, bool, Option<TreeEnd>) {
        let b = seq_ids.len();
        assert!(b >= 1 && b <= self.max_batch);
        assert_eq!(sampling.len(), b);
        let sampler = Sampler::for_batch(sampling);
        if sampler != Sampler::Greedy {
            // A prefill may have overwritten the same buffer even if the
            // previous active batch survived, so refresh on every launch.
            self.d_sampling.copy_from_slice_async(sampling, eng.stream);
        }
        if seed_state {
            self.d_block_seq_ids.copy_from_slice_async(seq_ids, eng.stream);
            self.d_anchors.copy_from_slice_async(anchors, eng.stream);
            if b == 1 {
                // The solo tree reads a fixed end position from the unused second
                // slot. Acceptance advances slot zero on device. A batch change
                // or a forced answer transition reseeds both together.
                let end = ctx_lens[0].saturating_add(remaining.min(i32::MAX as usize) as i32);
                self.d_block_ctx_lens.copy_from_slice_async(&[ctx_lens[0], end], eng.stream);
            } else {
                self.d_block_ctx_lens.copy_from_slice_async(ctx_lens, eng.stream);
            }
        }
        if let Proposal::Retry(ref rows) = proposal {
            assert_eq!(anchors, &[rows[0]]);
        }
        // The normal path stays a single graph. Only matching short
        // prefixes need a decision between drafting and verification.
        let mut hit = false;
        if checkpoint_window == Some(0) && self.checkpoints.is_none() {
            self.checkpoints = Checkpoints::try_new();
        }
        if let Some(window) = checkpoint_window.filter(|_| self.checkpoints.is_some()) {
            assert!(b == 1 && matches!(proposal, Proposal::Tree) && verify_prec == PrecisionMode::FullW4A4);
            self.run_stage(eng, b, max_kv_len, verify_prec, draft_w4a4, proposal, Stage::Draft, sampler);
            hit = self.checkpoints.as_mut().unwrap().lookup(
                eng, self.tree_kv.as_ref().unwrap(), seq_ids[0] as usize, window, ctx_lens[0] as usize);
            if !hit {
                self.run_stage(eng, b, max_kv_len, verify_prec, draft_w4a4, proposal, Stage::Early, sampler);
            }
            self.checkpoints.as_ref().unwrap().transfer(eng, self.tree_kv.as_ref().unwrap(), window, hit);
            self.run_stage(eng, b, max_kv_len, verify_prec, draft_w4a4, proposal, Stage::Finish, sampler);
        } else {
            self.run_stage(eng, b, max_kv_len, verify_prec, draft_w4a4, proposal, Stage::Full, sampler);
        }
        unsafe {
            cuda_check(
                cudaMemcpyAsync(
                    self.h_commit_counts as *mut c_void,
                    self.d_commit_counts.ptr,
                    b * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    eng.stream,
                ),
                "step_mega d2h counts",
            );
            cuda_check(
                cudaMemcpyAsync(
                    self.h_commit_tokens as *mut c_void,
                    self.d_commit_tokens.ptr,
                    b * DFLASH_BLOCK * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    eng.stream,
                ),
                "step_mega d2h toks",
            );
            cuda_check(cudaStreamSynchronize(eng.stream), "step_mega sync");
        }
        let mut out = Vec::with_capacity(b);
        for bi in 0..b {
            let nc = (unsafe { *self.h_commit_counts.add(bi) } as usize).clamp(1, DFLASH_BLOCK);
            let mut toks = Vec::with_capacity(nc);
            for j in 0..nc {
                toks.push(unsafe { *self.h_commit_tokens.add(bi * DFLASH_BLOCK + j) });
            }
            out.push(toks);
        }
        let tree_end = matches!(proposal, Proposal::Tree).then(|| {
            let n = out[0].len();
            if n >= remaining {
                TreeEnd::OutputLimit
            } else if n == DFLASH_BLOCK {
                TreeEnd::FullBlock
            } else if unsafe { *self.h_commit_tokens.add(DFLASH_BLOCK - 1) } != 0 {
                // Only a partial path has a spare word for the CUDA flag.
                TreeEnd::Pruned
            } else {
                TreeEnd::OutsideShortlist
            }
        });
        (out, hit, tree_end)
    }

    /// Run a full single-sequence speculative generation with DFlash2 (fully CUDA-Graphed!).
    /// Returns (generated_tokens, num_windows, total_drafts_offered, total_drafts_accepted, prefill_secs, decode_secs)
    pub fn generate_single_spec(
        &mut self,
        eng: &mut GlimmerEngine,
        seq: usize,
        prompt_tokens: &[i32],
        max_new_tokens: usize,
        prefill_prec: PrecisionMode,
        verify_prec: PrecisionMode,
        draft_w4a4: bool,
    ) -> (Vec<i32>, usize, usize, usize, f64, f64) {
        // 1. Prefill prompt WITH tap capture on the last <=2048 tokens so DFlash has full context!
        let t_prefill = Instant::now();
        let mut off = 0usize;
        let chunk_size = eng.max_m.min(DFLASH_WINDOW);
        let mut first_tok = 0i32;
        while off < prompt_tokens.len() {
            let chunk = (prompt_tokens.len() - off).min(chunk_size);
            let pos0 = off;
            let seq_ids = vec![seq as i32; chunk];
            let positions: Vec<i32> = (0..chunk).map(|i| (pos0 + i) as i32).collect();
            eng.d_token_ids.copy_from_slice_async(&prompt_tokens[off..off + chunk], eng.stream);
            eng.d_seq_ids.copy_from_slice_async(&seq_ids, eng.stream);
            eng.d_positions.copy_from_slice_async(&positions, eng.stream);
            unsafe {
                glimmer_embed_lookup_rmsnorm(
                    eng.d_token_ids.ptr as *const i32,
                    eng.token_embd.codes_ptr(),
                    eng.token_embd.scales_ptr(),
                    eng.d_h.ptr,
                    chunk as i32,
                    HIDDEN as i32,
                    eng.token_embd.scale,
                    RMS_EPS,
                    eng.stream,
                );
            }
            let need_taps = (off + chunk) + DFLASH_WINDOW > prompt_tokens.len();
            eng.forward_layers_ex(chunk, true, seq, pos0, 1, 1, 1, prefill_prec, need_taps);

            if need_taps {
                self.ingest_taps(eng, 0, &seq_ids, &positions, true);
            }

            if off + chunk == prompt_tokens.len() {
                let last_norm = eng.d_normed.ptr_at((chunk - 1) * HIDDEN * 2);
                unsafe {
                    glimmer_nvfp4_w4a16_matmul(
                        1,
                        VOCAB_PAD as i32,
                        HIDDEN as i32,
                        eng.output_head.codes_ptr(),
                        eng.output_head.scales_ptr(),
                        last_norm,
                        eng.d_logits.ptr,
                        eng.output_head.scale,
                        eng.stream,
                    );
                    glimmer_logits_softcap_argmax(
                        eng.d_logits.ptr,
                        eng.d_out_tokens.ptr as *mut i32,
                        eng.d_out_max_logits.ptr as *mut f32,
                        1,
                        VOCAB as i32,
                        VOCAB_PAD as i32,
                        crate::engine::OUTPUT_MULT,
                        crate::engine::SOFTCAP,
                        eng.stream,
                    );
                    cuda_check(cudaStreamSynchronize(eng.stream), "spec prefill sync");
                }
                let mut t = [0i32; 1];
                eng.d_out_tokens.copy_to_slice(&mut t);
                first_tok = t[0];
            }
            off += chunk;
        }

        let prefill_s = t_prefill.elapsed().as_secs_f64();
        let mut generated = vec![first_tok];
        let mut cur_pos = prompt_tokens.len();
        let mut windows = 0usize;
        let mut offered = 0usize;
        let mut accepted = 0usize;

        // Seed GPU-resident speculative state ONCE (ZERO H2D copies inside the decode loop!)
        self.d_block_seq_ids.copy_from_slice_async(&[seq as i32], eng.stream);
        self.d_anchors.copy_from_slice_async(&[first_tok], eng.stream);
        self.d_block_ctx_lens.copy_from_slice_async(&[cur_pos as i32], eng.stream);

        let t_dec = Instant::now();
        while generated.len() < max_new_tokens {
            self.run_mega_window(eng, 1, cur_pos + DFLASH_BLOCK, verify_prec, draft_w4a4, Proposal::Linear);
            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        self.h_commit_counts as *mut c_void,
                        self.d_commit_counts.ptr,
                        4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        eng.stream,
                    ),
                    "mega d2h count",
                );
                cuda_check(
                    cudaMemcpyAsync(
                        self.h_commit_tokens as *mut c_void,
                        self.d_commit_tokens.ptr,
                        DFLASH_BLOCK * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        eng.stream,
                    ),
                    "mega d2h toks",
                );
                cuda_check(cudaStreamSynchronize(eng.stream), "mega win sync");
            }
            let n_commit = unsafe { *self.h_commit_counts } as usize;
            let n_acc = n_commit.saturating_sub(1);
            for i in 0..n_commit {
                if generated.len() < max_new_tokens {
                    generated.push(unsafe { *self.h_commit_tokens.add(i) });
                }
            }
            cur_pos += n_commit;
            windows += 1;
            offered += DFLASH_BLOCK - 1;
            accepted += n_acc;
        }
        let dt = t_dec.elapsed().as_secs_f64();
        if windows > 0 {
            eprintln!(
                "    [dflash mega-graph] total={:.2}ms/win (ZERO draft/verify sync, ZERO H2D bounce!)",
                dt * 1000.0 / windows as f64
            );
        }
        (generated, windows, offered, accepted, prefill_s, dt)
    }

    /// Batched multi-agent DFlash2 speculative decoding across B concurrent agents simultaneously!
    /// All B agents draft 16 tokens in ONE CUDA-Graphed DFlash pass and verify B*16 tokens in ONE CUDA-Graphed target pass!
    pub fn bench_batched_spec(
        &mut self,
        eng: &mut GlimmerEngine,
        b: usize,
        prompt_tokens: &[i32],
        target_new_per_agent: usize,
        verify_prec: PrecisionMode,
    ) -> (usize, usize, usize, usize, f64) {
        assert!(b >= 1 && b <= self.max_batch);
        // Prefill prompt into each of the B slots (chunked by eng.max_m so 16K+ prompts work cleanly!)
        let mut anchors = vec![0i32; b];
        let mut ctx_lens = vec![prompt_tokens.len() as i32; b];
        let seq_ids: Vec<i32> = (0..b as i32).collect();

        for bi in 0..b {
            let mut off = 0usize;
            let chunk_size = eng.max_m.min(DFLASH_WINDOW);
            while off < prompt_tokens.len() {
                let chunk = (prompt_tokens.len() - off).min(chunk_size);
                let pos0 = off;
                let sids = vec![bi as i32; chunk];
                let poss: Vec<i32> = (0..chunk).map(|i| (pos0 + i) as i32).collect();
                eng.d_token_ids.copy_from_slice_async(&prompt_tokens[off..off + chunk], eng.stream);
                eng.d_seq_ids.copy_from_slice_async(&sids, eng.stream);
                eng.d_positions.copy_from_slice_async(&poss, eng.stream);
                unsafe {
                    glimmer_embed_lookup_rmsnorm(
                        eng.d_token_ids.ptr as *const i32,
                        eng.token_embd.codes_ptr(),
                        eng.token_embd.scales_ptr(),
                        eng.d_h.ptr,
                        chunk as i32,
                        HIDDEN as i32,
                        eng.token_embd.scale,
                        RMS_EPS,
                        eng.stream,
                    );
                }
                let need_taps = (off + chunk) + DFLASH_WINDOW > prompt_tokens.len();
                eng.forward_layers_ex(chunk, true, bi, pos0, 1, 1, 1, PrecisionMode::FullW4A4, need_taps);
                if need_taps {
                    self.ingest_taps(eng, 0, &sids, &poss, true);
                }
                if off + chunk == prompt_tokens.len() {
                    let last_norm = eng.d_normed.ptr_at((chunk - 1) * HIDDEN * 2);
                    unsafe {
                        glimmer_nvfp4_w4a16_matmul(
                            1,
                            VOCAB_PAD as i32,
                            HIDDEN as i32,
                            eng.output_head.codes_ptr(),
                            eng.output_head.scales_ptr(),
                            last_norm,
                            eng.d_logits.ptr,
                            eng.output_head.scale,
                            eng.stream,
                        );
                        glimmer_logits_softcap_argmax(
                            eng.d_logits.ptr,
                            eng.d_out_tokens.ptr as *mut i32,
                            eng.d_out_max_logits.ptr as *mut f32,
                            1,
                            VOCAB as i32,
                            VOCAB_PAD as i32,
                            crate::engine::OUTPUT_MULT,
                            crate::engine::SOFTCAP,
                            eng.stream,
                        );
                        cuda_check(cudaStreamSynchronize(eng.stream), "batch spec prefill");
                    }
                    let mut t = [0i32; 1];
                    eng.d_out_tokens.copy_to_slice(&mut t);
                    anchors[bi] = t[0];
                }
                off += chunk;
            }
        }

        // Seed GPU-resident speculative state for all B agents ONCE!
        self.d_block_seq_ids.copy_from_slice_async(&seq_ids, eng.stream);
        self.d_anchors.copy_from_slice_async(&anchors, eng.stream);
        self.d_block_ctx_lens.copy_from_slice_async(&ctx_lens, eng.stream);

        let mut total_emitted = 0usize;
        let mut windows = 0usize;
        let mut offered = 0usize;
        let mut accepted = 0usize;
        let mut t_dec = Instant::now();

        let target_total = b * target_new_per_agent;
        while total_emitted < target_total {
            if windows == 1 {
                t_dec = Instant::now();
                total_emitted = 0;
                offered = 0;
                accepted = 0;
            }
            let max_kv = ctx_lens.iter().copied().max().unwrap_or(0) as usize + DFLASH_BLOCK;
            self.run_mega_window(eng, b, max_kv, verify_prec, true, Proposal::Linear);
            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        self.h_commit_counts as *mut c_void,
                        self.d_commit_counts.ptr,
                        b * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        eng.stream,
                    ),
                    "mega batch counts",
                );
                cuda_check(cudaStreamSynchronize(eng.stream), "mega batch sync");
            }
            for bi in 0..b {
                let n_commit = unsafe { *self.h_commit_counts.add(bi) } as usize;
                ctx_lens[bi] += n_commit as i32;
                total_emitted += n_commit;
                offered += DFLASH_BLOCK - 1;
                accepted += n_commit.saturating_sub(1);
            }
            windows += 1;
        }
        let dt = t_dec.elapsed().as_secs_f64();
        (total_emitted, windows.saturating_sub(1), offered, accepted, dt)
    }
}

impl Drop for DFlashDrafter {
    fn drop(&mut self) {
        unsafe {
            for &exec in self.mega_graphs.values()
                .chain(self.draft_graphs.values()).chain(self.ingest_graphs.values()) {
                cudaGraphExecDestroy(exec);
            }
            if !self.h_commit_counts.is_null() {
                cudaFreeHost(self.h_commit_counts as *mut c_void);
            }
            if !self.h_commit_tokens.is_null() {
                cudaFreeHost(self.h_commit_tokens as *mut c_void);
            }
        }
    }
}
