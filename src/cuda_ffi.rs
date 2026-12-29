#![allow(dead_code)]
use std::ffi::c_void;

pub type CudaStream = *mut c_void;
pub type CudaEvent = *mut c_void;
pub type CudaGraph = *mut c_void;
pub type CudaGraphExec = *mut c_void;

pub const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

#[link(name = "cudart")]
unsafe extern "C" {
    pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
    pub fn cudaFree(dev_ptr: *mut c_void) -> i32;
    pub fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> i32;
    pub fn cudaFreeHost(ptr: *mut c_void) -> i32;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
    pub fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: i32,
        stream: CudaStream,
    ) -> i32;
    pub fn cudaMemset(dev_ptr: *mut c_void, value: i32, count: usize) -> i32;
    pub fn cudaMemsetAsync(
        dev_ptr: *mut c_void,
        value: i32,
        count: usize,
        stream: CudaStream,
    ) -> i32;
    pub fn cudaDeviceSynchronize() -> i32;
    pub fn cudaStreamCreate(stream: *mut CudaStream) -> i32;
    pub fn cudaStreamDestroy(stream: CudaStream) -> i32;
    pub fn cudaStreamSynchronize(stream: CudaStream) -> i32;
    pub fn cudaEventCreate(event: *mut CudaEvent) -> i32;
    pub fn cudaEventDestroy(event: CudaEvent) -> i32;
    pub fn cudaEventRecord(event: CudaEvent, stream: CudaStream) -> i32;
    pub fn cudaStreamWaitEvent(stream: CudaStream, event: CudaEvent, flags: u32) -> i32;
    pub fn cudaEventSynchronize(event: CudaEvent) -> i32;
    pub fn cudaEventElapsedTime(ms: *mut f32, start: CudaEvent, end: CudaEvent) -> i32;
    pub fn cudaStreamBeginCapture(stream: CudaStream, mode: i32) -> i32;
    pub fn cudaStreamEndCapture(stream: CudaStream, graph: *mut CudaGraph) -> i32;
    pub fn cudaGraphInstantiateWithFlags(
        exec: *mut CudaGraphExec,
        graph: CudaGraph,
        flags: u64,
    ) -> i32;
    pub fn cudaGraphLaunch(exec: CudaGraphExec, stream: CudaStream) -> i32;
    pub fn cudaGraphExecDestroy(exec: CudaGraphExec) -> i32;
    pub fn cudaGraphDestroy(graph: CudaGraph) -> i32;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    pub fn cudaGetLastError() -> i32;
}

#[link(name = "glimmer_kernels", kind = "static")]
unsafe extern "C" {
    pub fn glimmer_hw_bench() -> i32;
    pub fn glimmer_cublas_init() -> i32;
    pub fn glimmer_nvfp4_padded_m(m: i32) -> i32;

    pub fn glimmer_nvfp4_m16_tc_gemm_ex(
        m: i32,
        n: i32,
        k: i32,
        w_codes: *const c_void,
        w_scales: *const c_void,
        a_codes: *const c_void,
        a_scales: *const c_void,
        y_bf16: *mut c_void,
        alpha: f32,
        d_alpha: *const f32,
        beta: f32,
        bn: i32,
        split_k: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_nvfp4_gemm(
        m: i32,
        n: i32,
        k: i32,
        w_codes: *const c_void,
        w_scales: *const c_void,
        x_codes: *const c_void,
        x_scales: *const c_void,
        y_bf16: *mut c_void,
        alpha: f32,
        beta: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_prefill_padded_m(m: i32) -> i32;
    pub fn glimmer_nvfp4_prefill(
        m: i32,
        n: i32,
        k: i32,
        w_codes: *const c_void,
        w_scales: *const c_void,
        x_codes: *const c_void,
        x_scales: *const c_void,
        y_bf16: *mut c_void,
        alpha: f32,
        beta: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_prefill_taps(
        m: i32,
        n: i32,
        k: i32,
        w_codes: *const c_void,
        w_scales: *const c_void,
        x_codes: *const c_void,
        x_scales: *const c_void,
        y_bf16: *mut c_void,
        alpha: f32,
        beta: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_nvfp4_gemm_dev_alpha(
        m: i32,
        n: i32,
        k: i32,
        w_codes: *const c_void,
        w_scales: *const c_void,
        x_codes: *const c_void,
        x_scales: *const c_void,
        y_bf16: *mut c_void,
        d_alpha: *const f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_bf16_gemm(
        m: i32,
        n: i32,
        k: i32,
        w_bf16: *const c_void,
        x_bf16: *const c_void,
        y_bf16: *mut c_void,
        alpha: f32,
        beta: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_nvfp4_w4a16_matmul(
        m: i32,
        n: i32,
        k: i32,
        w_codes: *const c_void,
        w_scales: *const c_void,
        x_bf16: *const c_void,
        y_bf16: *mut c_void,
        tensor_scale: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_embed_lookup_rmsnorm(
        token_ids: *const i32,
        emb_codes: *const c_void,
        emb_scales: *const c_void,
        out_bf16: *mut c_void,
        m: i32,
        h: i32,
        emb_scale: f32,
        eps: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_draft_embed(
        token_ids: *const i32,
        emb_codes: *const c_void,
        emb_scales: *const c_void,
        out_bf16: *mut c_void,
        m: i32,
        h: i32,
        emb_scale: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_rmsnorm_bf16(
        x: *const c_void,
        w: *const c_void,
        y: *mut c_void,
        m: i32,
        h: i32,
        eps: f32,
        centered: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_residual_postnorm_fused(
        h: *mut c_void,
        sub_out: *const c_void,
        w_post: *const c_void,
        w_next: *const c_void,
        y_next: *mut c_void,
        m: i32,
        dim: i32,
        eps_post: f32,
        eps_next: f32,
        next_centered: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_residual_postnorm_to_nvfp4(
        h: *mut c_void,
        sub_out: *const c_void,
        w_post: *const c_void,
        w_next: *const c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        tap_out: *mut c_void,
        m: i32,
        m_pad: i32,
        dim: i32,
        eps_post: f32,
        eps_next: f32,
        next_centered: i32,
        act_scale: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_attn_gate_mul_to_nvfp4(
        attn_out: *const c_void,
        qgkv: *const c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        m: i32,
        m_pad: i32,
        act_scale: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_quantize_bf16_to_nvfp4(
        x_bf16: *const c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        m: i32,
        m_pad: i32,
        k: i32,
        static_scale: f32,
        w_tensor_scale: f32,
        d_amax_scratch: *mut f32,
        d_out_alpha: *mut f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_swiglu_bf16(
        gate_up: *const c_void,
        out: *mut c_void,
        m: i32,
        ff: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_swiglu_to_nvfp4(
        gate_up: *const c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        m: i32,
        m_pad: i32,
        ff: i32,
        static_scale: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_attn_gate_mul_bf16(
        attn_out: *const c_void,
        qgkv: *const c_void,
        out: *mut c_void,
        m: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_logits_softcap_argmax(
        logits_bf16: *const c_void,
        out_tokens: *mut i32,
        out_max_logits: *mut f32,
        m: i32,
        vocab: i32,
        vocab_stride: i32,
        output_mult: f32,
        softcap: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_qgkv_prep_kv_write(
        qgkv_bf16: *const c_void,
        q_fp16: *mut c_void,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        k_scales: *mut c_void,
        v_scales: *mut c_void,
        seq_ids: *const i32,
        positions: *const i32,
        m: i32,
        kv_cap: i32,
        use_rope: i32,
        is_ring: i32,
        kv_is_int8: i32,
        q_scale: f32,
        rope_theta: f32,
        eps: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_gqa_decode_flash_ex(
        q_fp16: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        k_scales: *const c_void,
        v_scales: *const c_void,
        seq_ids: *const i32,
        q_offsets: *const i32,
        q_lens: *const i32,
        q_pos0: *const i32,
        batch_size: i32,
        total_q_rows: i32,
        partial_o: *mut f32,
        partial_m: *mut f32,
        partial_l: *mut f32,
        final_out_bf16: *mut c_void,
        qgkv_bf16: *const c_void,
        act_codes: *mut c_void,
        act_scales: *mut c_void,
        m_pad: i32,
        act_scale: f32,
        num_splits: i32,
        kv_cap: i32,
        window_size: i32,
        is_ring: i32,
        kv_is_int8: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_gqa_decode_flash(
        q_fp16: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        k_scales: *const c_void,
        v_scales: *const c_void,
        seq_ids: *const i32,
        q_offsets: *const i32,
        q_lens: *const i32,
        q_pos0: *const i32,
        batch_size: i32,
        total_q_rows: i32,
        partial_o: *mut f32,
        partial_m: *mut f32,
        partial_l: *mut f32,
        final_out_bf16: *mut c_void,
        num_splits: i32,
        kv_cap: i32,
        window_size: i32,
        is_ring: i32,
        kv_is_int8: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_gqa_prefill_flash(
        q_fp16: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        k_scales: *const c_void,
        v_scales: *const c_void,
        out_bf16: *mut c_void,
        seq: i32,
        q_len: i32,
        pos0: i32,
        kv_cap: i32,
        window_size: i32,
        is_ring: i32,
        kv_is_int8: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_bf16_add_inplace(
        dst: *mut c_void,
        src: *const c_void,
        n: usize,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_dflash_grouped_conv(
        x: *const c_void,
        proj: *const c_void,
        base: *const c_void,
        residual: *const c_void,
        out: *mut c_void,
        b: i32,
        side: i32,
        add_residual: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_dflash_grouped_conv_to_nvfp4(
        x: *const c_void,
        proj: *const c_void,
        base: *const c_void,
        codes: *mut c_void,
        scales: *mut c_void,
        b: i32,
        m_pad: i32,
        act_scale: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_dflash_qk_norm_rope_strided(
        in_bf16: *const c_void,
        norm_w: *const c_void,
        out_fp16: *mut c_void,
        seq_ids: *const i32,
        positions: *const i32,
        m: i32,
        n_heads: i32,
        row_stride: i32,
        col_offset: i32,
        ring_cap: i32,
        rope_theta: f32,
        eps: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_dflash_v_write_strided(
        v_bf16: *const c_void,
        v_out: *mut c_void,
        seq_ids: *const i32,
        positions: *const i32,
        m: i32,
        n_kv_heads: i32,
        row_stride: i32,
        col_offset: i32,
        scale_mult: f32,
        ring_cap: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_dflash_qk_norm_rope(
        in_bf16: *const c_void,
        norm_w: *const c_void,
        out_fp16: *mut c_void,
        seq_ids: *const i32,
        positions: *const i32,
        m: i32,
        n_heads: i32,
        ring_cap: i32,
        rope_theta: f32,
        eps: f32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_dflash_v_write(
        v_bf16: *const c_void,
        v_out: *mut c_void,
        seq_ids: *const i32,
        positions: *const i32,
        m: i32,
        n_kv_heads: i32,
        ring_cap: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_dflash_block_attn(
        q_block: *const c_void,
        k_block: *const c_void,
        v_block: *const c_void,
        k_ctx_ring: *const c_void,
        v_ctx_ring: *const c_void,
        seq_ids: *const i32,
        ctx_lens: *const i32,
        partial_o: *mut f32,
        partial_m: *mut f32,
        partial_l: *mut f32,
        out_bf16: *mut c_void,
        b: i32,
        num_splits: i32,
        ring_cap: i32,
        window_size: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_draft_select(
        logits_bf16: *const c_void,
        out_ids: *mut i32,
        out_scores: *mut f32,
        m: i32,
        vocab: i32,
        vocab_stride: i32,
        scratch: *mut c_void,
        bytes: usize,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_dflash_topk16(
        logits_bf16: *const c_void,
        out_ids: *mut i32,
        out_scores: *mut f32,
        m: i32,
        vocab: i32,
        vocab_stride: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_dflash_mega_prep(
        seq_ids_b: *const i32,
        anchors_b: *const i32,
        ctx_lens_b: *const i32,
        block_tokens: *mut i32,
        block_pos: *mut i32,
        eng_seq_ids: *mut i32,
        eng_positions: *mut i32,
        eng_batch_seq_ids: *mut i32,
        eng_batch_q_offs: *mut i32,
        eng_batch_q_lens: *mut i32,
        eng_batch_q_pos0: *mut i32,
        b: i32,
        tree: i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_dflash_mega_accept(
        draft_tokens: *const i32,
        target_preds: *const i32,
        anchors_b: *mut i32,
        ctx_lens_b: *mut i32,
        eng_positions: *mut i32,
        commit_counts: *mut i32,
        commit_tokens: *mut i32,
        b: i32,
        layers: *const c_void,
        n_layers: i32,
        seq: *const i32,
        lengths: *const i32,
        candidates: *const i32,
        stream: CudaStream,
    ) -> i32;

    pub fn glimmer_dflash_candidate_select(
        anchor_tokens: *const i32,
        cand_ids: *const i32,
        cand_scores: *const f32,
        h_proj: *const c_void,
        pred_cb: *const c_void,
        succ_cb: *const c_void,
        out_draft: *mut i32,
        b: i32,
        tree: i32,
        positions: *mut i32,
        lengths: *mut i32,
        stream: CudaStream,
    ) -> i32;
}

pub fn cuda_check(code: i32, ctx: &str) {
    if code != 0 {
        panic!("CUDA error {code} in {ctx}");
    }
}

pub fn vram_info_gb() -> (f64, f64) {
    let mut free: usize = 0;
    let mut total: usize = 0;
    cuda_check(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo");
    (free as f64 / 1e9, total as f64 / 1e9)
}

pub struct DevBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    pub fn alloc(bytes: usize) -> Self {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let alloc_bytes = bytes.max(16);
        cuda_check(unsafe { cudaMalloc(&mut ptr, alloc_bytes) }, "cudaMalloc");
        Self { ptr, bytes }
    }

    pub fn alloc_zeroed(bytes: usize) -> Self {
        let b = Self::alloc(bytes);
        cuda_check(unsafe { cudaMemset(b.ptr, 0, bytes.max(16)) }, "cudaMemset");
        b
    }

    pub fn from_bytes(data: &[u8]) -> Self {
        let b = Self::alloc(data.len());
        cuda_check(
            unsafe {
                cudaMemcpy(
                    b.ptr,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "cudaMemcpy H2D",
        );
        b
    }

    pub fn from_many_nvfp4_stacked(slices: &[(&[u8], usize)], cols: usize) -> (Self, usize) {
        let mut total_code = 0usize;
        let mut total_scale = 0usize;
        for &(data, rows) in slices {
            assert_eq!(rows % 128, 0, "stacked NVFP4 rows must be multiple of 128");
            let cb = rows * cols / 2;
            let sb = rows * cols / 16;
            assert_eq!(data.len(), cb + sb);
            total_code += cb;
            total_scale += sb;
        }
        let b = Self::alloc(total_code + total_scale);
        unsafe {
            let base = b.ptr as *mut u8;
            let mut c_off = 0usize;
            let mut s_off = total_code;
            for &(data, rows) in slices {
                let cb = rows * cols / 2;
                let sb = rows * cols / 16;
                cuda_check(
                    cudaMemcpy(base.add(c_off) as *mut c_void, data.as_ptr() as *const c_void, cb, CUDA_MEMCPY_HOST_TO_DEVICE),
                    "stack many codes",
                );
                cuda_check(
                    cudaMemcpy(base.add(s_off) as *mut c_void, data.as_ptr().add(cb) as *const c_void, sb, CUDA_MEMCPY_HOST_TO_DEVICE),
                    "stack many scales",
                );
                c_off += cb;
                s_off += sb;
            }
        }
        (b, total_code)
    }

    pub fn from_two_nvfp4_stacked(
        g_bytes: &[u8],
        u_bytes: &[u8],
        rows_each: usize,
        cols: usize,
    ) -> Self {
        // Stack two NVFP4_PLANES matrices vertically:
        // codes: [g_codes (rows_each * cols / 2), u_codes (rows_each * cols / 2)]
        // scales: [g_scales (rows_each * cols / 16), u_scales (rows_each * cols / 16)]
        // Valid because rows_each (19968) is an exact multiple of 128!
        let code_bytes = rows_each * cols / 2;
        let scale_bytes = rows_each * cols / 16;
        assert_eq!(g_bytes.len(), code_bytes + scale_bytes);
        assert_eq!(u_bytes.len(), code_bytes + scale_bytes);
        let b = Self::alloc(2 * (code_bytes + scale_bytes));
        unsafe {
            let base = b.ptr as *mut u8;
            cuda_check(
                cudaMemcpy(base as *mut c_void, g_bytes.as_ptr() as *const c_void, code_bytes, CUDA_MEMCPY_HOST_TO_DEVICE),
                "stack g_codes",
            );
            cuda_check(
                cudaMemcpy(base.add(code_bytes) as *mut c_void, u_bytes.as_ptr() as *const c_void, code_bytes, CUDA_MEMCPY_HOST_TO_DEVICE),
                "stack u_codes",
            );
            cuda_check(
                cudaMemcpy(base.add(2 * code_bytes) as *mut c_void, g_bytes.as_ptr().add(code_bytes) as *const c_void, scale_bytes, CUDA_MEMCPY_HOST_TO_DEVICE),
                "stack g_scales",
            );
            cuda_check(
                cudaMemcpy(base.add(2 * code_bytes + scale_bytes) as *mut c_void, u_bytes.as_ptr().add(code_bytes) as *const c_void, scale_bytes, CUDA_MEMCPY_HOST_TO_DEVICE),
                "stack u_scales",
            );
        }
        b
    }

    pub fn copy_from_slice_async<T>(&self, data: &[T], stream: CudaStream) {
        let nbytes = std::mem::size_of_val(data);
        assert!(nbytes <= self.bytes);
        cuda_check(
            unsafe {
                cudaMemcpyAsync(
                    self.ptr,
                    data.as_ptr() as *const c_void,
                    nbytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                )
            },
            "copy_from_slice_async",
        );
    }

    pub fn copy_to_slice<T>(&self, dst: &mut [T]) {
        let nbytes = std::mem::size_of_val(dst);
        assert!(nbytes <= self.bytes);
        cuda_check(
            unsafe {
                cudaMemcpy(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    nbytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "copy_to_slice",
        );
    }

    pub fn ptr_at(&self, byte_off: usize) -> *const c_void {
        unsafe { (self.ptr as *const u8).add(byte_off) as *const c_void }
    }

    pub fn ptr_mut_at(&self, byte_off: usize) -> *mut c_void {
        unsafe { (self.ptr as *mut u8).add(byte_off) as *mut c_void }
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }
}

unsafe extern "C" {
    pub fn glimmer_sampling_bytes(stride: i32) -> usize;
    pub fn glimmer_sample(
        logits: *const c_void, out: *mut i32, rows: i32, vocab: i32, stride: i32,
        mult: f32, cap: f32, params: *const c_void, positions: *const i32,
        per_seq: i32, use_tile64: i32, scratch: *mut c_void, bytes: usize, stream: CudaStream,
    ) -> i32;
}
