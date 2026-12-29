#![allow(dead_code)]

use crate::basalt_loader::BasaltMmap;
use crate::cuda_ffi::*;
use std::ffi::c_void;
use std::time::Instant;

pub const N_LAYERS: usize = 52;
pub const TAP_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];
pub const HIDDEN: usize = 6656;
pub const FFN: usize = 19968;
pub const VOCAB: usize = 202048;
pub const VOCAB_PAD: usize = 202112;
pub const N_HEADS: usize = 32;
pub const N_KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = N_HEADS * HEAD_DIM; // 4096
pub const QGKV_DIM: usize = 4096 + 4096 + 256 + 256; // 8704
pub const SLIDING_WINDOW: usize = 2048;
// QGKV stores the entire chunk before any query in it reads the cache.
// Reserve disjoint cells for the oldest query's history and every new
// position, including when the chunk crosses the end of the ring.
fn sliding_ring_capacity(max_prefill_rows: usize) -> usize {
    SLIDING_WINDOW + max_prefill_rows.max(64)
}

#[test]
fn sliding_ring_retains_the_full_prefill_span() {
    for max_rows in [32, 512, 2048, 4096] {
        let cap = sliding_ring_capacity(max_rows);
        let mut ring = vec![usize::MAX; cap];
        let mut pos: usize = 0;
        for chunk in [max_rows, max_rows, 17, max_rows, max_rows.min(2048), 32, 16] {
            let end = pos + chunk;
            for i in pos..end {
                ring[i % cap] = i;
            }
            for i in pos.saturating_sub(SLIDING_WINDOW - 1)..end {
                assert_eq!(ring[i % cap], i, "max_rows={max_rows} pos={pos} chunk={chunk}");
            }
            pos = end;
        }
    }
}
pub const RMS_EPS: f32 = 1e-5;
pub const POST_NORM_EPS: f32 = 1e-8;
pub const Q_SCALE: f32 = 3.869999885559082;
pub const ROPE_THETA: f32 = 500000.0;
pub const OUTPUT_MULT: f32 = 0.1961161345243454;
pub const SOFTCAP: f32 = 20.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionMode {
    /// Exact W4A16 (BF16 activations) — matches Basalt's decode arithmetic
    W4A16,
    /// Meta's official mixed recipe: MLP in W4A4 NVFP4 Tensor Cores (static input_scale), Attention/Head in W4A16
    HybridMlpFp4,
    /// Full W4A4 NVFP4 Tensor Cores for ALL projections (maximum throughput on Blackwell sm_120!)
    FullW4A4,
}

pub struct Nvfp4Matrix {
    pub buf: DevBuf,
    pub rows: usize,
    pub cols: usize,
    pub code_bytes: usize,
    pub scale: f32,
    pub input_scale: f32, // 0.0 if dynamic
}

impl Nvfp4Matrix {
    pub fn from_tensor(mf: &BasaltMmap, name: &str, rows: usize, cols: usize, has_input_scale: bool) -> Result<Self, String> {
        let (_, bytes) = mf.tensor_bytes(&format!("{name}.weight"))?;
        let scale = mf.tensor_f32(&format!("{name}.scale"))?;
        let input_scale = if has_input_scale {
            mf.tensor_f32(&format!("{name}.input_scale"))?
        } else {
            0.0
        };
        let code_bytes = rows * cols / 2;
        let expected = code_bytes + rows * cols / 16;
        if bytes.len() != expected {
            return Err(format!("{name}.weight byte len {} != expected {}", bytes.len(), expected));
        }
        let buf = DevBuf::from_bytes(bytes);
        Ok(Self { buf, rows, cols, code_bytes, scale, input_scale })
    }

    pub fn from_stacked(mf: &BasaltMmap, g_name: &str, u_name: &str, rows_each: usize, cols: usize) -> Result<Self, String> {
        let (_, g_bytes) = mf.tensor_bytes(&format!("{g_name}.weight"))?;
        let (_, u_bytes) = mf.tensor_bytes(&format!("{u_name}.weight"))?;
        let scale = mf.tensor_f32(&format!("{g_name}.scale"))?;
        let input_scale = mf.tensor_f32(&format!("{g_name}.input_scale"))?;
        let buf = DevBuf::from_two_nvfp4_stacked(g_bytes, u_bytes, rows_each, cols);
        let rows = rows_each * 2;
        let code_bytes = rows * cols / 2;
        Ok(Self { buf, rows, cols, code_bytes, scale, input_scale })
    }

    #[inline]
    pub fn codes_ptr(&self) -> *const c_void {
        self.buf.ptr
    }

    #[inline]
    pub fn scales_ptr(&self) -> *const c_void {
        self.buf.ptr_at(self.code_bytes)
    }
}

pub struct LayerWeights {
    pub attn_norm: DevBuf,
    pub attn_qgkv: Nvfp4Matrix,    // [8704, 6656]
    pub attn_output: Nvfp4Matrix,  // [6656, 4096]
    pub post_attn_norm: DevBuf,
    pub ffn_norm: DevBuf,
    pub ffn_gate_up: Nvfp4Matrix,  // stacked [39936, 6656]
    pub ffn_down: Nvfp4Matrix,     // [6656, 19968]
    pub post_ffw_norm: DevBuf,
}

pub struct KvLayer {
    pub k_cache: DevBuf,
    pub v_cache: DevBuf,
    pub k_scales: Option<DevBuf>,
    pub v_scales: Option<DevBuf>,
    pub cap: usize,
    pub is_ring: bool,
}

pub struct GlimmerEngine {
    pub token_embd: Nvfp4Matrix,   // [202112, 6656]
    pub output_head: Nvfp4Matrix,  // [202112, 6656]
    pub output_norm: DevBuf,       // [6656] BF16
    pub layers: Vec<LayerWeights>,
    pub kv_layers: Vec<KvLayer>,
    pub kv_is_int8: bool,
    pub max_slots: usize,
    pub max_global_ctx: usize,
    pub output_norm_centered: bool,

    // Scratch buffers (sized for max_batch_tokens up to 2048)
    pub max_m: usize,
    pub stream: CudaStream,
    pub d_token_ids: DevBuf,
    pub d_seq_ids: DevBuf,
    pub d_positions: DevBuf,
    pub d_batch_seq_ids: DevBuf,
    pub d_batch_q_offs: DevBuf,
    pub d_batch_q_lens: DevBuf,
    pub d_batch_q_pos0: DevBuf,

    pub d_h: DevBuf,               // [max_m, 6656] BF16 residual stream
    pub d_normed: DevBuf,          // [max_m, 6656] BF16
    pub d_qgkv: DevBuf,            // [max_m_pad, 8704] BF16
    pub d_q_fp16: DevBuf,          // [max_m, 32, 128] FP16
    pub d_attn_out: DevBuf,        // [max_m, 4096] BF16
    pub d_gated: DevBuf,           // [max_m, 4096] BF16
    pub d_sub_out: DevBuf,         // [max_m_pad, 6656] BF16
    pub d_ffn_gu: DevBuf,          // [max_m_pad, 39936] BF16
    pub d_ffn_act: DevBuf,         // [max_m, 19968] BF16
    pub d_logits: DevBuf,          // [max_logits_m_pad, 202112] BF16
    pub d_out_tokens: DevBuf,      // [max_logits_m] i32
    pub d_out_max_logits: DevBuf,  // [max_logits_m] f32

    // NVFP4 activation quantization scratch
    pub d_act_codes: DevBuf,       // [max_m_pad, 19968/2] u8
    pub d_act_scales: DevBuf,      // [align128(max_m_pad) * 19968/16] u8
    pub d_amax: DevBuf,            // 4 bytes f32
    pub d_alpha: DevBuf,           // 4 bytes f32

    // Split-KV FlashDecoding scratch
    pub max_splits: usize,
    pub max_decode_q: usize,
    pub d_partial_o: DevBuf,
    pub d_partial_m: DevBuf,
    pub d_partial_l: DevBuf,

    // Target hidden-state taps for DFlash2 (layers 1, 13, 25, 37, 49)
    // Stores last M rows of h at each of the 5 tapped layers!
    pub d_taps: [DevBuf; 5],

    // Optional event recorded right after Layer 49 tap write for Dual-Stream overlapped DFlash2 ingest!
    pub ev_taps_ready: CudaEvent,

    // Captured CUDA Graphs for decode (keyed by (M, batch_size, splits_global, splits_sliding, prec_id))
    pub graph_cache: std::collections::HashMap<(usize, usize, usize, usize, u8), CudaGraphExec>,
}

impl GlimmerEngine {
    pub fn load(
        mf: &BasaltMmap,
        max_slots: usize,
        max_global_ctx: usize,
        kv_is_int8: bool,
        max_m: usize,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        unsafe { glimmer_cublas_init() };

        let (free0, total0) = vram_info_gb();
        println!(
            "Loading Muse-Glimmer-1.5-30B-NVFP4 onto RTX 5090 (VRAM free: {:.2}/{:.2} GB)...",
            free0, total0
        );

        let token_embd = Nvfp4Matrix::from_tensor(mf, "token_embd", VOCAB_PAD, HIDDEN, false)?;
        let output_head = Nvfp4Matrix::from_tensor(mf, "output", VOCAB_PAD, HIDDEN, false)?;
        let output_norm = DevBuf::from_bytes(mf.tensor_bytes("output_norm.weight")?.1);

        let mut layers = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let p = format!("blk.{l}");
            let attn_norm = DevBuf::from_bytes(mf.tensor_bytes(&format!("{p}.attn_norm.weight"))?.1);
            let attn_qgkv = Nvfp4Matrix::from_tensor(mf, &format!("{p}.attn_qgkv"), QGKV_DIM, HIDDEN, false)?;
            let attn_output = Nvfp4Matrix::from_tensor(mf, &format!("{p}.attn_output"), HIDDEN, Q_DIM, false)?;
            let post_attn_norm = DevBuf::from_bytes(mf.tensor_bytes(&format!("{p}.post_attention_norm.weight"))?.1);
            let ffn_norm = DevBuf::from_bytes(mf.tensor_bytes(&format!("{p}.ffn_norm.weight"))?.1);
            let ffn_gate_up = Nvfp4Matrix::from_stacked(mf, &format!("{p}.ffn_gate"), &format!("{p}.ffn_up"), FFN, HIDDEN)?;
            let ffn_down = Nvfp4Matrix::from_tensor(mf, &format!("{p}.ffn_down"), HIDDEN, FFN, true)?;
            let post_ffw_norm = DevBuf::from_bytes(mf.tensor_bytes(&format!("{p}.post_ffw_norm.weight"))?.1);
            layers.push(LayerWeights {
                attn_norm,
                attn_qgkv,
                attn_output,
                post_attn_norm,
                ffn_norm,
                ffn_gate_up,
                ffn_down,
                post_ffw_norm,
            });
        }

        let (free_w, _) = vram_info_gb();
        println!(
            "Loaded 52 layers + embed/head in {:.2}s (weights took {:.2} GB, free VRAM: {:.2} GB)",
            t0.elapsed().as_secs_f64(),
            free0 - free_w,
            free_w
        );

        // Allocate hybrid KV caches (39 sliding rings + 13 global caches)
        let sliding_cap = sliding_ring_capacity(max_m);
        let mut kv_layers = Vec::with_capacity(N_LAYERS);
        let elem_bytes = if kv_is_int8 { 1usize } else { 2usize };
        for l in 0..N_LAYERS {
            let is_global = (l & 3) == 3;
            let cap = if is_global { max_global_ctx } else { sliding_cap };
            let cache_bytes = max_slots * cap * N_KV_HEADS * HEAD_DIM * elem_bytes;
            let k_cache = DevBuf::alloc(cache_bytes);
            let v_cache = DevBuf::alloc(cache_bytes);
            let (k_scales, v_scales) = if kv_is_int8 {
                let sc_bytes = max_slots * cap * N_KV_HEADS * 2 * 2; // 2 fp16 scales per 128-dim head
                (Some(DevBuf::alloc(sc_bytes)), Some(DevBuf::alloc(sc_bytes)))
            } else {
                (None, None)
            };
            kv_layers.push(KvLayer {
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                cap,
                is_ring: !is_global,
            });
        }

        let (free_kv, _) = vram_info_gb();
        println!(
            "Allocated hybrid KV cache (slots={}, global_ctx={}, int8={}): {:.2} GB (free VRAM: {:.2} GB)",
            max_slots,
            max_global_ctx,
            kv_is_int8,
            free_w - free_kv,
            free_kv
        );

        let mut stream: CudaStream = std::ptr::null_mut();
        cuda_check(unsafe { cudaStreamCreate(&mut stream) }, "cudaStreamCreate");
        let mut ev_taps_ready: CudaEvent = std::ptr::null_mut();
        cuda_check(unsafe { cudaEventCreate(&mut ev_taps_ready) }, "ev_taps_ready");

        let max_m_pad = ((max_m.max(64) + 127) / 128) * 128;
        let max_logits_m = 512usize;
        let max_logits_m_pad = 512usize;
        let max_decode_q = 512usize;
        let max_splits = 64usize;
        let partial_slots = 16384usize; // 16384 * 4096 * 4 = 268 MB fixed budget -> supports up to M=512 (32 DFlash agents) or 256 raw agents!
        let taps_m = max_m.min(2048);

        let engine = Self {
            token_embd,
            output_head,
            output_norm,
            layers,
            kv_layers,
            kv_is_int8,
            max_slots,
            max_global_ctx,
            output_norm_centered: true,
            max_m,
            stream,
            d_token_ids: DevBuf::alloc(max_m * 4),
            d_seq_ids: DevBuf::alloc(max_m * 4),
            d_positions: DevBuf::alloc(max_m * 4),
            d_batch_seq_ids: DevBuf::alloc(max_slots.max(64) * 4),
            d_batch_q_offs: DevBuf::alloc(max_slots.max(64) * 4),
            d_batch_q_lens: DevBuf::alloc(max_slots.max(64) * 4),
            d_batch_q_pos0: DevBuf::alloc(max_slots.max(64) * 4),
            d_h: DevBuf::alloc(max_m * HIDDEN * 2),
            d_normed: DevBuf::alloc(max_m * HIDDEN * 2),
            d_qgkv: DevBuf::alloc(max_m_pad * QGKV_DIM * 2),
            d_q_fp16: DevBuf::alloc(max_m * Q_DIM * 2),
            d_attn_out: DevBuf::alloc(max_m * Q_DIM * 2),
            d_gated: DevBuf::alloc(max_m * Q_DIM * 2),
            d_sub_out: DevBuf::alloc(max_m_pad * HIDDEN * 2),
            d_ffn_gu: DevBuf::alloc(max_m_pad * (2 * FFN) * 2),
            d_ffn_act: DevBuf::alloc(max_m * FFN * 2),
            d_logits: DevBuf::alloc(max_logits_m_pad * VOCAB_PAD * 2),
            d_out_tokens: DevBuf::alloc(max_logits_m * 4),
            d_out_max_logits: DevBuf::alloc(max_logits_m * 4),
            d_act_codes: DevBuf::alloc(max_m_pad * (FFN / 2)),
            d_act_scales: DevBuf::alloc(max_m_pad * (FFN / 16)),
            d_amax: DevBuf::alloc(16),
            d_alpha: DevBuf::alloc(16),
            max_splits,
            max_decode_q,
            d_partial_o: DevBuf::alloc(partial_slots * Q_DIM * 4),
            d_partial_m: DevBuf::alloc(partial_slots * N_HEADS * 4),
            d_partial_l: DevBuf::alloc(partial_slots * N_HEADS * 4),
            d_taps: [
                DevBuf::alloc(taps_m * HIDDEN * 2),
                DevBuf::alloc(taps_m * HIDDEN * 2),
                DevBuf::alloc(taps_m * HIDDEN * 2),
                DevBuf::alloc(taps_m * HIDDEN * 2),
                DevBuf::alloc(taps_m * HIDDEN * 2),
            ],
            ev_taps_ready,
            graph_cache: std::collections::HashMap::new(),
        };

        let (free_end, _) = vram_info_gb();
        println!("Engine ready! Remaining free VRAM: {:.2} GB", free_end);
        Ok(engine)
    }

    fn linear_nvfp4(
        &self,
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
                        self.stream,
                    ),
                    "w4a16_matmul",
                );
            } else {
                let m_pad = glimmer_nvfp4_padded_m(m as i32);
                cuda_check(
                    glimmer_quantize_bf16_to_nvfp4(
                        x_bf16,
                        self.d_act_codes.ptr,
                        self.d_act_scales.ptr,
                        m as i32,
                        m_pad,
                        mat.cols as i32,
                        mat.input_scale,
                        mat.scale,
                        self.d_amax.ptr as *mut f32,
                        self.d_alpha.ptr as *mut f32,
                        self.stream,
                    ),
                    "quantize_bf16_to_nvfp4",
                );
                if mat.input_scale > 0.0 {
                    cuda_check(
                        glimmer_nvfp4_gemm(
                            m as i32,
                            mat.rows as i32,
                            mat.cols as i32,
                            mat.codes_ptr(),
                            mat.scales_ptr(),
                            self.d_act_codes.ptr,
                            self.d_act_scales.ptr,
                            y_bf16,
                            mat.input_scale * mat.scale,
                            0.0,
                            self.stream,
                        ),
                        "nvfp4_gemm_static",
                    );
                } else {
                    cuda_check(
                        glimmer_nvfp4_gemm_dev_alpha(
                            m as i32,
                            mat.rows as i32,
                            mat.cols as i32,
                            mat.codes_ptr(),
                            mat.scales_ptr(),
                            self.d_act_codes.ptr,
                            self.d_act_scales.ptr,
                            y_bf16,
                            self.d_alpha.ptr as *const f32,
                            self.stream,
                        ),
                        "nvfp4_gemm_dev_alpha",
                    );
                }
            }
        }
    }

    pub fn forward_layers_ex(
        &self,
        m: usize,
        is_prefill_single: bool,
        seq_single: usize,
        pos0_single: usize,
        batch_size: usize,
        splits_global: usize,
        splits_sliding: usize,
        prec: PrecisionMode,
        capture_taps: bool,
    ) {
        self.forward_range(m, is_prefill_single, seq_single, pos0_single, batch_size,
                           splits_global, splits_sliding, prec, capture_taps, 0..N_LAYERS);
    }

    fn forward_range(
        &self,
        m: usize,
        is_prefill_single: bool,
        seq_single: usize,
        pos0_single: usize,
        batch_size: usize,
        splits_global: usize,
        splits_sliding: usize,
        prec: PrecisionMode,
        capture_taps: bool,
        layers: std::ops::Range<usize>,
    ) {
        let project = if is_prefill_single { glimmer_nvfp4_prefill } else { glimmer_nvfp4_gemm };
        let use_attn_w4a4 = prec == PrecisionMode::FullW4A4;
        let use_mlp_w4a4 = prec == PrecisionMode::FullW4A4 || prec == PrecisionMode::HybridMlpFp4;
        let kv_int8 = if self.kv_is_int8 { 1 } else { 0 };
        const ATTN_ACT_SCALE: f32 = 0.02;
        let m_pad = unsafe {
            if is_prefill_single { glimmer_prefill_padded_m(m as i32) }
            else { glimmer_nvfp4_padded_m(m as i32) }
        };

        // Later ranges resume with the packed input from the preceding fused norm.
        if layers.start == 0 {
            unsafe {
                glimmer_rmsnorm_bf16(
                    self.d_h.ptr,
                    self.layers[0].attn_norm.ptr,
                    self.d_normed.ptr,
                    m as i32,
                    HIDDEN as i32,
                    RMS_EPS,
                    1,
                    self.stream,
                );
                if use_attn_w4a4 {
                    glimmer_quantize_bf16_to_nvfp4(
                        self.d_normed.ptr,
                        self.d_act_codes.ptr,
                        self.d_act_scales.ptr,
                        m as i32,
                        m_pad,
                        HIDDEN as i32,
                        ATTN_ACT_SCALE,
                        self.layers[0].attn_qgkv.scale,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        self.stream,
                    );
                }
            }
        }

        for l in layers {
            let lw = &self.layers[l];
            let kv = &self.kv_layers[l];
            let is_global = (l & 3) == 3;
            let use_rope = if is_global { 0 } else { 1 };
            let window = if is_global { 0 } else { SLIDING_WINDOW as i32 };
            let is_ring = if kv.is_ring { 1 } else { 0 };

            // 1. QGKV projection (for FullW4A4, d_act_codes/d_act_scales is ALREADY populated by fused previous postnorm!)
            if use_attn_w4a4 {
                unsafe {
                    cuda_check(
                        project(
                            m as i32,
                            QGKV_DIM as i32,
                            HIDDEN as i32,
                            lw.attn_qgkv.codes_ptr(),
                            lw.attn_qgkv.scales_ptr(),
                            self.d_act_codes.ptr,
                            self.d_act_scales.ptr,
                            self.d_qgkv.ptr,
                            ATTN_ACT_SCALE * lw.attn_qgkv.scale,
                            0.0,
                            self.stream,
                        ),
                        "qgkv_w4a4_fused",
                    );
                }
            } else {
                self.linear_nvfp4(&lw.attn_qgkv, self.d_normed.ptr, self.d_qgkv.ptr, m, false);
            }

            // 2. QGKV prep + QK-norm + q_scale + RoPE + KV write
            let ks_ptr = kv.k_scales.as_ref().map_or(std::ptr::null_mut(), |b| b.ptr);
            let vs_ptr = kv.v_scales.as_ref().map_or(std::ptr::null_mut(), |b| b.ptr);
            unsafe {
                glimmer_qgkv_prep_kv_write(
                    self.d_qgkv.ptr,
                    self.d_q_fp16.ptr,
                    kv.k_cache.ptr,
                    kv.v_cache.ptr,
                    ks_ptr,
                    vs_ptr,
                    self.d_seq_ids.ptr as *const i32,
                    self.d_positions.ptr as *const i32,
                    m as i32,
                    kv.cap as i32,
                    use_rope,
                    is_ring,
                    kv_int8,
                    Q_SCALE,
                    ROPE_THETA,
                    RMS_EPS,
                    self.stream,
                );
            }

            // 3 & 4 & 5. Attention + FUSED Merge-AttnGate-NVFP4 + O projection!
            let mut merged_gate_nvfp4 = false;
            unsafe {
                if is_prefill_single {
                    glimmer_gqa_prefill_flash(
                        self.d_q_fp16.ptr,
                        kv.k_cache.ptr,
                        kv.v_cache.ptr,
                        ks_ptr,
                        vs_ptr,
                        self.d_attn_out.ptr,
                        seq_single as i32,
                        m as i32,
                        pos0_single as i32,
                        kv.cap as i32,
                        window,
                        is_ring,
                        kv_int8,
                        self.stream,
                    );
                } else {
                    let splits = if is_global { splits_global } else { splits_sliding };
                    if use_attn_w4a4 && splits > 1 {
                        glimmer_gqa_decode_flash_ex(
                            self.d_q_fp16.ptr,
                            kv.k_cache.ptr,
                            kv.v_cache.ptr,
                            ks_ptr,
                            vs_ptr,
                            self.d_batch_seq_ids.ptr as *const i32,
                            self.d_batch_q_offs.ptr as *const i32,
                            self.d_batch_q_lens.ptr as *const i32,
                            self.d_batch_q_pos0.ptr as *const i32,
                            batch_size as i32,
                            m as i32,
                            self.d_partial_o.ptr as *mut f32,
                            self.d_partial_m.ptr as *mut f32,
                            self.d_partial_l.ptr as *mut f32,
                            self.d_attn_out.ptr,
                            self.d_qgkv.ptr,
                            self.d_act_codes.ptr,
                            self.d_act_scales.ptr,
                            m_pad,
                            ATTN_ACT_SCALE,
                            splits as i32,
                            kv.cap as i32,
                            window,
                            is_ring,
                            kv_int8,
                            self.stream,
                        );
                        merged_gate_nvfp4 = true;
                    } else {
                        glimmer_gqa_decode_flash(
                            self.d_q_fp16.ptr,
                            kv.k_cache.ptr,
                            kv.v_cache.ptr,
                            ks_ptr,
                            vs_ptr,
                            self.d_batch_seq_ids.ptr as *const i32,
                            self.d_batch_q_offs.ptr as *const i32,
                            self.d_batch_q_lens.ptr as *const i32,
                            self.d_batch_q_pos0.ptr as *const i32,
                            batch_size as i32,
                            m as i32,
                            self.d_partial_o.ptr as *mut f32,
                            self.d_partial_m.ptr as *mut f32,
                            self.d_partial_l.ptr as *mut f32,
                            self.d_attn_out.ptr,
                            splits as i32,
                            kv.cap as i32,
                            window,
                            is_ring,
                            kv_int8,
                            self.stream,
                        );
                    }
                }
            }

            if use_attn_w4a4 {
                unsafe {
                    if !merged_gate_nvfp4 {
                        glimmer_attn_gate_mul_to_nvfp4(
                            self.d_attn_out.ptr,
                            self.d_qgkv.ptr,
                            self.d_act_codes.ptr,
                            self.d_act_scales.ptr,
                            m as i32,
                            m_pad,
                            ATTN_ACT_SCALE,
                            self.stream,
                        );
                    }
                    cuda_check(
                        project(
                            m as i32,
                            HIDDEN as i32,
                            Q_DIM as i32,
                            lw.attn_output.codes_ptr(),
                            lw.attn_output.scales_ptr(),
                            self.d_act_codes.ptr,
                            self.d_act_scales.ptr,
                            self.d_sub_out.ptr,
                            ATTN_ACT_SCALE * lw.attn_output.scale,
                            0.0,
                            self.stream,
                        ),
                        "attn_o_w4a4_fused",
                    );
                }
            } else {
                unsafe {
                    glimmer_attn_gate_mul_bf16(
                        self.d_attn_out.ptr,
                        self.d_qgkv.ptr,
                        self.d_gated.ptr,
                        m as i32,
                        self.stream,
                    );
                }
                self.linear_nvfp4(&lw.attn_output, self.d_gated.ptr, self.d_sub_out.ptr, m, false);
            }

            // 6 & 7. ULTRA-FUSED Post-Attention Norm + Residual Add + Pre-FFN Norm (+ NVFP4 quant!) + Gate+Up GEMM!
            if use_mlp_w4a4 {
                unsafe {
                    glimmer_residual_postnorm_to_nvfp4(
                        self.d_h.ptr,
                        self.d_sub_out.ptr,
                        lw.post_attn_norm.ptr,
                        lw.ffn_norm.ptr,
                        self.d_act_codes.ptr,
                        self.d_act_scales.ptr,
                        std::ptr::null_mut(),
                        m as i32,
                        m_pad,
                        HIDDEN as i32,
                        POST_NORM_EPS,
                        RMS_EPS,
                        1,
                        lw.ffn_gate_up.input_scale,
                        self.stream,
                    );
                    cuda_check(
                        project(
                            m as i32,
                            (2 * FFN) as i32,
                            HIDDEN as i32,
                            lw.ffn_gate_up.codes_ptr(),
                            lw.ffn_gate_up.scales_ptr(),
                            self.d_act_codes.ptr,
                            self.d_act_scales.ptr,
                            self.d_ffn_gu.ptr,
                            lw.ffn_gate_up.input_scale * lw.ffn_gate_up.scale,
                            0.0,
                            self.stream,
                        ),
                        "ffn_gu_w4a4_fused",
                    );
                }
            } else {
                unsafe {
                    glimmer_residual_postnorm_fused(
                        self.d_h.ptr,
                        self.d_sub_out.ptr,
                        lw.post_attn_norm.ptr,
                        lw.ffn_norm.ptr,
                        self.d_normed.ptr,
                        m as i32,
                        HIDDEN as i32,
                        POST_NORM_EPS,
                        RMS_EPS,
                        1,
                        self.stream,
                    );
                }
                self.linear_nvfp4(&lw.ffn_gate_up, self.d_normed.ptr, self.d_ffn_gu.ptr, m, false);
            }

            // 8. SwiGLU + Down projection
            if use_mlp_w4a4 {
                unsafe {
                    glimmer_swiglu_to_nvfp4(
                        self.d_ffn_gu.ptr,
                        self.d_act_codes.ptr,
                        self.d_act_scales.ptr,
                        m as i32,
                        m_pad,
                        FFN as i32,
                        lw.ffn_down.input_scale,
                        self.stream,
                    );
                    cuda_check(
                        project(
                            m as i32,
                            HIDDEN as i32,
                            FFN as i32,
                            lw.ffn_down.codes_ptr(),
                            lw.ffn_down.scales_ptr(),
                            self.d_act_codes.ptr,
                            self.d_act_scales.ptr,
                            self.d_sub_out.ptr,
                            lw.ffn_down.input_scale * lw.ffn_down.scale,
                            0.0,
                            self.stream,
                        ),
                        "ffn_down_w4a4",
                    );
                }
            } else {
                unsafe {
                    glimmer_swiglu_bf16(self.d_ffn_gu.ptr, self.d_ffn_act.ptr, m as i32, FFN as i32, self.stream);
                }
                self.linear_nvfp4(&lw.ffn_down, self.d_ffn_act.ptr, self.d_sub_out.ptr, m, false);
            }

            // 9 & 10. ULTRA-FUSED Post-FFN Norm + Residual Add + Inline Tap Write + Next Layer Pre-Attn/Head Norm (directly to NVFP4!)
            let tap_ptr = if capture_taps {
                TAP_LAYERS
                    .iter()
                    .position(|&tl| tl == l)
                    .map_or(std::ptr::null_mut(), |ti| self.d_taps[ti].ptr)
            } else {
                std::ptr::null_mut()
            };
            unsafe {
                if l + 1 < N_LAYERS {
                    if use_attn_w4a4 {
                        glimmer_residual_postnorm_to_nvfp4(
                            self.d_h.ptr,
                            self.d_sub_out.ptr,
                            lw.post_ffw_norm.ptr,
                            self.layers[l + 1].attn_norm.ptr,
                            self.d_act_codes.ptr,
                            self.d_act_scales.ptr,
                            tap_ptr,
                            m as i32,
                            m_pad,
                            HIDDEN as i32,
                            POST_NORM_EPS,
                            RMS_EPS,
                            1,
                            ATTN_ACT_SCALE,
                            self.stream,
                        );
                    } else {
                        glimmer_residual_postnorm_fused(
                            self.d_h.ptr,
                            self.d_sub_out.ptr,
                            lw.post_ffw_norm.ptr,
                            self.layers[l + 1].attn_norm.ptr,
                            self.d_normed.ptr,
                            m as i32,
                            HIDDEN as i32,
                            POST_NORM_EPS,
                            RMS_EPS,
                            1,
                            self.stream,
                        );
                        if !tap_ptr.is_null() {
                            cudaMemcpyAsync(tap_ptr, self.d_h.ptr, m * HIDDEN * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream);
                        }
                    }
                } else if !is_prefill_single && use_attn_w4a4 && m >= 8 {
                    // Fuse Layer 51 output_norm directly to NVFP4 -> eliminates d_normed write, cudaMemset, compute_amax & quantize!
                    glimmer_residual_postnorm_to_nvfp4(
                        self.d_h.ptr,
                        self.d_sub_out.ptr,
                        lw.post_ffw_norm.ptr,
                        self.output_norm.ptr,
                        self.d_act_codes.ptr,
                        self.d_act_scales.ptr,
                        std::ptr::null_mut(),
                        m as i32,
                        m_pad,
                        HIDDEN as i32,
                        POST_NORM_EPS,
                        RMS_EPS,
                        if self.output_norm_centered { 1 } else { 0 },
                        ATTN_ACT_SCALE,
                        self.stream,
                    );
                } else {
                    glimmer_residual_postnorm_fused(
                        self.d_h.ptr,
                        self.d_sub_out.ptr,
                        lw.post_ffw_norm.ptr,
                        self.output_norm.ptr,
                        self.d_normed.ptr,
                        m as i32,
                        HIDDEN as i32,
                        POST_NORM_EPS,
                        RMS_EPS,
                        if self.output_norm_centered { 1 } else { 0 },
                        self.stream,
                    );
                }
            }
            // If capturing taps, signal ev_taps_ready right after Layer 49 so stream_aux can overlap
            // fc[0..4] + hidden_norm + ingest_kv_all with target Layers 50-51 + lm_head + argmax!
            if capture_taps && l == 49 {
                unsafe {
                    cudaEventRecord(self.ev_taps_ready, self.stream);
                }
            }
        }
    }

    pub fn choose_splits(&self, batch_size: usize, total_q: usize, eff_kv: usize) -> usize {
        if total_q > self.max_decode_q || eff_kv < 256 {
            return 1;
        }
        let base_blocks = if total_q == batch_size { batch_size * 2 } else { batch_size * 4 };
        let target_blocks = 340usize;
        let min_k_per_split = if total_q == batch_size { 128usize } else { 64usize };
        let max_s = (16384 / total_q.max(1)).min(self.max_splits).max(1);
        let raw = ((target_blocks + base_blocks - 1) / base_blocks)
            .min(eff_kv / min_k_per_split)
            .min(max_s)
            .max(1);
        if raw >= 64 { 64 } else if raw >= 32 { 32 } else if raw >= 16 { 16 } else if raw >= 8 { 8 } else if raw >= 4 { 4 } else if raw >= 2 { 2 } else { 1 }
    }

    fn forward_layers(
        &self,
        m: usize,
        is_prefill_single: bool,
        seq_single: usize,
        pos0_single: usize,
        batch_size: usize,
        max_kv_len: usize,
        prec: PrecisionMode,
    ) {
        let sg = self.choose_splits(batch_size, m, max_kv_len);
        let ss = self.choose_splits(batch_size, m, max_kv_len.min(SLIDING_WINDOW));
        self.forward_layers_ex(m, is_prefill_single, seq_single, pos0_single, batch_size, sg, ss, prec, false);
    }

    /// Launch or capture+launch a CUDA Graph for decode / verify / batched decode!
    pub fn run_decode_graphed(
        &mut self,
        total_m: usize,
        batch_size: usize,
        max_kv_len: usize,
        prec: PrecisionMode,
        capture_taps: bool,
    ) {
        let sg = self.choose_splits(batch_size, total_m, max_kv_len);
        let ss = self.choose_splits(batch_size, total_m, max_kv_len.min(SLIDING_WINDOW));
        let prec_id = (match prec {
            PrecisionMode::W4A16 => 0u8,
            PrecisionMode::HybridMlpFp4 => 1u8,
            PrecisionMode::FullW4A4 => 2u8,
        }) | (if capture_taps { 8u8 } else { 0u8 });
        let key = (total_m, batch_size, sg, ss, prec_id);

        if let Some(&exec) = self.graph_cache.get(&key) {
            cuda_check(unsafe { cudaGraphLaunch(exec, self.stream) }, "cudaGraphLaunch");
            return;
        }

        // Warmup once outside capture so cublasLt autotunes & lazy buffers allocate!
        self.run_decode_body(total_m, batch_size, sg, ss, prec, capture_taps);
        cuda_check(unsafe { cudaStreamSynchronize(self.stream) }, "pre-capture sync");

        // Capture CUDA Graph!
        unsafe {
            cuda_check(cudaStreamBeginCapture(self.stream, 0), "cudaStreamBeginCapture");
            self.run_decode_body(total_m, batch_size, sg, ss, prec, capture_taps);
            let mut graph: CudaGraph = std::ptr::null_mut();
            cuda_check(cudaStreamEndCapture(self.stream, &mut graph), "cudaStreamEndCapture");
            let mut exec: CudaGraphExec = std::ptr::null_mut();
            cuda_check(cudaGraphInstantiateWithFlags(&mut exec, graph, 0), "cudaGraphInstantiate");
            cudaGraphDestroy(graph);
            self.graph_cache.insert(key, exec);
        }
        // Note: warmup already produced the exact result for this call!
    }

    pub fn run_decode_body(
        &self,
        total_m: usize,
        batch_size: usize,
        sg: usize,
        ss: usize,
        prec: PrecisionMode,
        capture_taps: bool,
    ) {
        self.decode_range(total_m, batch_size, sg, ss, prec, capture_taps, 0..N_LAYERS);
    }

    pub fn decode_range(
        &self,
        total_m: usize,
        batch_size: usize,
        sg: usize,
        ss: usize,
        prec: PrecisionMode,
        capture_taps: bool,
        layers: std::ops::Range<usize>,
    ) {
        if layers.start == 0 {
            unsafe {
                glimmer_embed_lookup_rmsnorm(
                    self.d_token_ids.ptr as *const i32,
                    self.token_embd.codes_ptr(),
                    self.token_embd.scales_ptr(),
                    self.d_h.ptr,
                    total_m as i32,
                    HIDDEN as i32,
                    self.token_embd.scale,
                    RMS_EPS,
                    self.stream,
                );
            }
        }
        let finish = layers.end == N_LAYERS;
        self.forward_range(total_m, false, 0, 0, batch_size, sg, ss, prec, capture_taps, layers);
        if !finish { return; }
        let use_head_w4a4 = prec == PrecisionMode::FullW4A4 && total_m >= 8;
        if use_head_w4a4 {
            const HEAD_ACT_SCALE: f32 = 0.02;
            unsafe {
                cuda_check(
                    glimmer_nvfp4_gemm(
                        total_m as i32,
                        VOCAB_PAD as i32,
                        HIDDEN as i32,
                        self.output_head.codes_ptr(),
                        self.output_head.scales_ptr(),
                        self.d_act_codes.ptr,
                        self.d_act_scales.ptr,
                        self.d_logits.ptr,
                        HEAD_ACT_SCALE * self.output_head.scale,
                        0.0,
                        self.stream,
                    ),
                    "lm_head_w4a4_fused",
                );
            }
        } else {
            self.linear_nvfp4(&self.output_head, self.d_normed.ptr, self.d_logits.ptr, total_m, false);
        }
        unsafe {
            glimmer_logits_softcap_argmax(
                self.d_logits.ptr,
                self.d_out_tokens.ptr as *mut i32,
                self.d_out_max_logits.ptr as *mut f32,
                total_m as i32,
                VOCAB as i32,
                VOCAB_PAD as i32,
                OUTPUT_MULT,
                SOFTCAP,
                self.stream,
            );
        }
    }

    /// Profile exact GPU time (ms) per op across 1 layer (x52) + LM head for given M and precision!
    pub fn profile_step(&mut self, m: usize, kv_len: usize, prec: PrecisionMode) {
        let use_attn_w4a4 = prec == PrecisionMode::FullW4A4;
        let use_mlp_w4a4 = prec == PrecisionMode::FullW4A4 || prec == PrecisionMode::HybridMlpFp4;
        let kv_int8 = if self.kv_is_int8 { 1 } else { 0 };

        let b = m; // 1 token per seq
        let sids: Vec<i32> = (0..b as i32).collect();
        let poss = vec![kv_len as i32; b];
        let qoffs: Vec<i32> = (0..b as i32).collect();
        let qlens = vec![1i32; b];
        let toks = vec![100i32; b];
        self.d_token_ids.copy_from_slice_async(&toks, self.stream);
        self.d_seq_ids.copy_from_slice_async(&sids, self.stream);
        self.d_positions.copy_from_slice_async(&poss, self.stream);
        self.d_batch_seq_ids.copy_from_slice_async(&sids, self.stream);
        self.d_batch_q_offs.copy_from_slice_async(&qoffs, self.stream);
        self.d_batch_q_lens.copy_from_slice_async(&qlens, self.stream);
        self.d_batch_q_pos0.copy_from_slice_async(&poss, self.stream);

        let mut ev0: CudaEvent = std::ptr::null_mut();
        let mut ev1: CudaEvent = std::ptr::null_mut();
        unsafe {
            cudaEventCreate(&mut ev0);
            cudaEventCreate(&mut ev1);
        }
        let measure = |f: &dyn Fn()| -> f32 {
            // warmup
            f();
            unsafe {
                cudaStreamSynchronize(self.stream);
                cudaEventRecord(ev0, self.stream);
                for _ in 0..10 {
                    f();
                }
                cudaEventRecord(ev1, self.stream);
                cudaEventSynchronize(ev1);
                let mut ms = 0.0f32;
                cudaEventElapsedTime(&mut ms, ev0, ev1);
                ms / 10.0
            }
        };

        let lw = &self.layers[0];
        let kv_sl = &self.kv_layers[0];
        let kv_gl = &self.kv_layers[3];
        let ks_sl = kv_sl.k_scales.as_ref().map_or(std::ptr::null_mut(), |x| x.ptr);
        let vs_sl = kv_sl.v_scales.as_ref().map_or(std::ptr::null_mut(), |x| x.ptr);
        let ks_gl = kv_gl.k_scales.as_ref().map_or(std::ptr::null_mut(), |x| x.ptr);
        let vs_gl = kv_gl.v_scales.as_ref().map_or(std::ptr::null_mut(), |x| x.ptr);
        let sg = self.choose_splits(b, m, kv_len + 1);
        let ss = self.choose_splits(b, m, (kv_len + 1).min(SLIDING_WINDOW));

        let t_qgkv = measure(&|| self.linear_nvfp4(&lw.attn_qgkv, self.d_normed.ptr, self.d_qgkv.ptr, m, use_attn_w4a4));
        let t_prep = measure(&|| unsafe {
            glimmer_qgkv_prep_kv_write(
                self.d_qgkv.ptr, self.d_q_fp16.ptr, kv_sl.k_cache.ptr, kv_sl.v_cache.ptr,
                ks_sl, vs_sl, self.d_seq_ids.ptr as *const i32, self.d_positions.ptr as *const i32,
                m as i32, kv_sl.cap as i32, 1, 1, kv_int8, Q_SCALE, ROPE_THETA, RMS_EPS, self.stream,
            );
        });
        let t_attn_sl = measure(&|| unsafe {
            glimmer_gqa_decode_flash(
                self.d_q_fp16.ptr, kv_sl.k_cache.ptr, kv_sl.v_cache.ptr, ks_sl, vs_sl,
                self.d_batch_seq_ids.ptr as *const i32, self.d_batch_q_offs.ptr as *const i32,
                self.d_batch_q_lens.ptr as *const i32, self.d_batch_q_pos0.ptr as *const i32,
                b as i32, m as i32, self.d_partial_o.ptr as *mut f32, self.d_partial_m.ptr as *mut f32,
                self.d_partial_l.ptr as *mut f32, self.d_attn_out.ptr, ss as i32, kv_sl.cap as i32,
                SLIDING_WINDOW as i32, 1, kv_int8, self.stream,
            );
        });
        let t_attn_gl = measure(&|| unsafe {
            glimmer_gqa_decode_flash(
                self.d_q_fp16.ptr, kv_gl.k_cache.ptr, kv_gl.v_cache.ptr, ks_gl, vs_gl,
                self.d_batch_seq_ids.ptr as *const i32, self.d_batch_q_offs.ptr as *const i32,
                self.d_batch_q_lens.ptr as *const i32, self.d_batch_q_pos0.ptr as *const i32,
                b as i32, m as i32, self.d_partial_o.ptr as *mut f32, self.d_partial_m.ptr as *mut f32,
                self.d_partial_l.ptr as *mut f32, self.d_attn_out.ptr, sg as i32, kv_gl.cap as i32,
                0, 0, kv_int8, self.stream,
            );
        });
        let t_gate = measure(&|| unsafe {
            glimmer_attn_gate_mul_bf16(self.d_attn_out.ptr, self.d_qgkv.ptr, self.d_gated.ptr, m as i32, self.stream);
        });
        let t_o = measure(&|| self.linear_nvfp4(&lw.attn_output, self.d_gated.ptr, self.d_sub_out.ptr, m, use_attn_w4a4));
        let t_rn1 = measure(&|| unsafe {
            glimmer_residual_postnorm_fused(
                self.d_h.ptr, self.d_sub_out.ptr, lw.post_attn_norm.ptr, lw.ffn_norm.ptr,
                self.d_normed.ptr, m as i32, HIDDEN as i32, POST_NORM_EPS, RMS_EPS, 1, self.stream,
            );
        });
        let t_gu = measure(&|| self.linear_nvfp4(&lw.ffn_gate_up, self.d_normed.ptr, self.d_ffn_gu.ptr, m, use_mlp_w4a4));
        let t_swiglu_down = measure(&|| {
            if use_mlp_w4a4 {
                unsafe {
                    let mp = glimmer_nvfp4_padded_m(m as i32);
                    glimmer_swiglu_to_nvfp4(self.d_ffn_gu.ptr, self.d_act_codes.ptr, self.d_act_scales.ptr, m as i32, mp, FFN as i32, lw.ffn_down.input_scale, self.stream);
                    glimmer_nvfp4_gemm(m as i32, HIDDEN as i32, FFN as i32, lw.ffn_down.codes_ptr(), lw.ffn_down.scales_ptr(), self.d_act_codes.ptr, self.d_act_scales.ptr, self.d_sub_out.ptr, lw.ffn_down.input_scale * lw.ffn_down.scale, 0.0, self.stream);
                }
            } else {
                unsafe { glimmer_swiglu_bf16(self.d_ffn_gu.ptr, self.d_ffn_act.ptr, m as i32, FFN as i32, self.stream); }
                self.linear_nvfp4(&lw.ffn_down, self.d_ffn_act.ptr, self.d_sub_out.ptr, m, false);
            }
        });
        let use_head_w4a4 = prec == PrecisionMode::FullW4A4 && m >= 8;
        let t_head = measure(&|| self.linear_nvfp4(&self.output_head, self.d_normed.ptr, self.d_logits.ptr, m, use_head_w4a4));

        let sum52 = 52.0 * (t_qgkv + t_prep + t_gate + t_o + 2.0 * t_rn1 + t_gu + t_swiglu_down)
            + 39.0 * t_attn_sl + 13.0 * t_attn_gl + t_head;
        println!(
            "\n=== PROFILE M={} kv_len={} prec={:?} (splits sl={} gl={}) ===",
            m, kv_len, prec, ss, sg
        );
        println!("  qgkv         : {:6.3} ms x52 = {:6.2} ms", t_qgkv, t_qgkv * 52.0);
        println!("  qgkv_prep    : {:6.3} ms x52 = {:6.2} ms", t_prep, t_prep * 52.0);
        println!("  attn_sliding : {:6.3} ms x39 = {:6.2} ms", t_attn_sl, t_attn_sl * 39.0);
        println!("  attn_global  : {:6.3} ms x13 = {:6.2} ms", t_attn_gl, t_attn_gl * 13.0);
        println!("  attn_gate    : {:6.3} ms x52 = {:6.2} ms", t_gate, t_gate * 52.0);
        println!("  attn_o       : {:6.3} ms x52 = {:6.2} ms", t_o, t_o * 52.0);
        println!("  res_norm (x2): {:6.3} ms x104= {:6.2} ms", t_rn1, t_rn1 * 104.0);
        println!("  ffn_gate_up  : {:6.3} ms x52 = {:6.2} ms", t_gu, t_gu * 52.0);
        println!("  swiglu+down  : {:6.3} ms x52 = {:6.2} ms", t_swiglu_down, t_swiglu_down * 52.0);
        println!("  lm_head      : {:6.3} ms x1  = {:6.2} ms", t_head, t_head);
        println!("  TOTAL (L2-hot est): {:6.2} ms ({:.1} tok/s)", sum52, (m as f32) * 1000.0 / sum52);
        unsafe {
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }
    }

    /// Prefill a sequence of tokens into `seq` starting at `start_pos`. Returns greedy next token!
    pub fn prefill(
        &self,
        seq: usize,
        tokens: &[i32],
        start_pos: usize,
        prec: PrecisionMode,
    ) -> i32 {
        assert!(!tokens.is_empty());
        let chunk_size = self.max_m;
        let mut off = 0;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(chunk_size);
            let pos0 = start_pos + off;
            let seq_ids = vec![seq as i32; chunk];
            let positions: Vec<i32> = (0..chunk).map(|i| (pos0 + i) as i32).collect();
            self.d_token_ids.copy_from_slice_async(&tokens[off..off + chunk], self.stream);
            self.d_seq_ids.copy_from_slice_async(&seq_ids, self.stream);
            self.d_positions.copy_from_slice_async(&positions, self.stream);

            unsafe {
                glimmer_embed_lookup_rmsnorm(
                    self.d_token_ids.ptr as *const i32,
                    self.token_embd.codes_ptr(),
                    self.token_embd.scales_ptr(),
                    self.d_h.ptr,
                    chunk as i32,
                    HIDDEN as i32,
                    self.token_embd.scale,
                    RMS_EPS,
                    self.stream,
                );
            }

            let is_last_chunk = off + chunk == tokens.len();
            // For tiny chunks <= 16, decode flash kernel also works; prefill flash handles any chunk >= 1!
            self.forward_layers(chunk, true, seq, pos0, 1, pos0 + chunk, prec);

            if is_last_chunk {
                // Compute LM head for ONLY the final token row (chunk - 1)!
                let last_norm_ptr = self.d_normed.ptr_at((chunk - 1) * HIDDEN * 2);
                self.linear_nvfp4(
                    &self.output_head,
                    last_norm_ptr,
                    self.d_logits.ptr,
                    1,
                    false, // M=1 head is fastest & exact in W4A16 GEMV
                );
                unsafe {
                    glimmer_logits_softcap_argmax(
                        self.d_logits.ptr,
                        self.d_out_tokens.ptr as *mut i32,
                        self.d_out_max_logits.ptr as *mut f32,
                        1,
                        VOCAB as i32,
                        VOCAB_PAD as i32,
                        OUTPUT_MULT,
                        SOFTCAP,
                        self.stream,
                    );
                }
            }
            off += chunk;
        }
        cuda_check(unsafe { cudaStreamSynchronize(self.stream) }, "prefill sync");
        let mut tok = [0i32; 1];
        self.d_out_tokens.copy_to_slice(&mut tok);
        tok[0]
    }

    /// Single-sequence 1-token decode step (CUDA Graph accelerated!)
    pub fn decode_one(&mut self, seq: usize, pos: usize, token_id: i32, prec: PrecisionMode) -> i32 {
        let tids = [token_id];
        let sids = [seq as i32];
        let poss = [pos as i32];
        let qoffs = [0i32];
        let qlens = [1i32];
        self.d_token_ids.copy_from_slice_async(&tids, self.stream);
        self.d_seq_ids.copy_from_slice_async(&sids, self.stream);
        self.d_positions.copy_from_slice_async(&poss, self.stream);
        self.d_batch_seq_ids.copy_from_slice_async(&sids, self.stream);
        self.d_batch_q_offs.copy_from_slice_async(&qoffs, self.stream);
        self.d_batch_q_lens.copy_from_slice_async(&qlens, self.stream);
        self.d_batch_q_pos0.copy_from_slice_async(&poss, self.stream);

        self.run_decode_graphed(1, 1, pos + 1, prec, false);
        cuda_check(unsafe { cudaStreamSynchronize(self.stream) }, "decode_one sync");
        let mut tok = [0i32; 1];
        self.d_out_tokens.copy_to_slice(&mut tok);
        tok[0]
    }

    /// Batched decode step across B concurrent sequences (1 token per sequence, CUDA Graph accelerated!)
    pub fn decode_batch(
        &mut self,
        seq_ids: &[i32],
        positions: &[i32],
        token_ids: &[i32],
        prec: PrecisionMode,
    ) -> Vec<i32> {
        let b = seq_ids.len();
        assert_eq!(positions.len(), b);
        assert_eq!(token_ids.len(), b);
        let q_offs: Vec<i32> = (0..b as i32).collect();
        let q_lens = vec![1i32; b];
        let max_kv_len = positions.iter().copied().max().unwrap_or(0) as usize + 1;

        self.d_token_ids.copy_from_slice_async(token_ids, self.stream);
        self.d_seq_ids.copy_from_slice_async(seq_ids, self.stream);
        self.d_positions.copy_from_slice_async(positions, self.stream);
        self.d_batch_seq_ids.copy_from_slice_async(seq_ids, self.stream);
        self.d_batch_q_offs.copy_from_slice_async(&q_offs, self.stream);
        self.d_batch_q_lens.copy_from_slice_async(&q_lens, self.stream);
        self.d_batch_q_pos0.copy_from_slice_async(positions, self.stream);

        self.run_decode_graphed(b, b, max_kv_len, prec, false);
        cuda_check(unsafe { cudaStreamSynchronize(self.stream) }, "decode_batch sync");
        let mut out = vec![0i32; b];
        self.d_out_tokens.copy_to_slice(&mut out);
        out
    }
}
