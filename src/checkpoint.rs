//! Bounded, exact memoization of the early layers of tree verification.
//! No logits or accepted continuations. DFlash proposes a fresh tree on
//! every pass, and the remaining target layers and output head always run.
use crate::cuda_ffi::*;
use crate::dflash::TREE_ROWS;
use crate::engine::{GlimmerEngine, HIDDEN, SLIDING_WINDOW};
use std::ffi::c_void;

const TAPS: usize = 4;
pub const LAYERS: usize = crate::engine::TAP_LAYERS[TAPS - 1] + 1;
pub const WINDOWS: usize = 64;
const KV_ROW: usize = LAYERS * 528; // CheckpointCell in dflash2.cu
const H: usize = TREE_ROWS * HIDDEN * 2;
const CODES: usize = TREE_ROWS * HIDDEN / 2;
const SCALES: usize = 128 * HIDDEN / 16; // NVFP4 scale tiles pad to 128 rows.
const BYTES: usize = KV_ROW * TREE_ROWS + TAPS * H + CODES + SCALES;
const PREFIX: usize = KV_ROW * SLIDING_WINDOW;

unsafe extern "C" {
    fn glimmer_checkpoint_kv(
        layers: *const c_void,
        n: i32,
        seq: i32,
        start: i32,
        rows: i32,
        cells: *mut c_void,
        restore: i32,
        mismatch: *mut i32,
        stream: CudaStream,
    ) -> i32;
}

#[derive(PartialEq, Eq)]
struct Key {
    pos: usize,
    tokens: [i32; TREE_ROWS],
    // The mask fixes ancestry and therefore the logical position of each candidate.
    masks: [i32; TREE_ROWS + 1],
}

pub struct Checkpoints {
    data: DevBuf,
    keys: Vec<Key>,
    mismatch: DevBuf,
    slot: usize,
    next: usize,
}

impl Checkpoints {
    pub fn try_new() -> Option<Self> {
        let bytes = PREFIX + WINDOWS * BYTES;
        if vram_info_gb().0 < bytes as f64 / 1e9 + 0.5 {
            return None;
        }
        let mut ptr = std::ptr::null_mut();
        let code = unsafe { cudaMalloc(&mut ptr, bytes) };
        if code == 2 {
            // cudaErrorMemoryAllocation
            unsafe {
                cudaGetLastError();
            }
            return None;
        }
        cuda_check(code, "verification checkpoints");
        Some(Self {
            data: DevBuf { ptr, bytes },
            keys: Vec::new(),
            mismatch: DevBuf::alloc(4),
            slot: usize::MAX,
            next: 0,
        })
    }

    /// The prior windows' verified prefix cannot change before ring wrap.
    /// Compare just the newly promoted cells (including any forced header).
    /// Window zero always checks the entire prefilled context.
    pub fn lookup(
        &mut self,
        eng: &GlimmerEngine,
        layers: &DevBuf,
        slot: usize,
        window: usize,
        pos: usize,
    ) -> bool {
        assert!(window < WINDOWS && pos + TREE_ROWS <= SLIDING_WINDOW);
        if self.slot != slot {
            self.keys.clear();
            self.slot = slot;
        }
        if window == 0 {
            self.next = 0;
        }
        assert_eq!(window, self.next);
        self.next += 1;
        let start = if window == 0 {
            0
        } else {
            self.keys[window - 1].pos
        };
        assert!(pos > start);
        let check = self.keys.get(window).is_some_and(|k| k.pos == pos);
        let mut key = Key {
            pos,
            tokens: [0; TREE_ROWS],
            masks: [0; TREE_ROWS + 1],
        };
        let mut changed = 0i32;
        unsafe {
            let flag = if check {
                cuda_check(
                    cudaMemsetAsync(self.mismatch.ptr, 0, 4, eng.stream),
                    "clear checkpoint mismatch",
                );
                self.mismatch.ptr.cast()
            } else {
                std::ptr::null_mut()
            };
            cuda_check(
                glimmer_checkpoint_kv(
                    layers.ptr,
                    LAYERS as i32,
                    slot as i32,
                    start as i32,
                    (pos - start) as i32,
                    self.data.ptr_mut_at(start * KV_ROW),
                    0,
                    flag,
                    eng.stream,
                ),
                "checkpoint prefix",
            );
            cuda_check(cudaStreamSynchronize(eng.stream), "checkpoint inputs");
        }
        eng.d_token_ids.copy_to_slice(&mut key.tokens);
        eng.d_batch_q_lens.copy_to_slice(&mut key.masks);
        if check {
            self.mismatch
                .copy_to_slice(std::slice::from_mut(&mut changed));
        }
        if check && changed == 0 && self.keys[window] == key {
            return true;
        }
        self.keys.truncate(window);
        self.keys.push(key);
        false
    }

    /// Restore all candidate cells before acceptance compacts the winning
    /// branch. Both the residual stream and the next projection's packed
    /// input are needed, since the fused norm runs before BF16 rounding.
    pub fn transfer(&self, eng: &GlimmerEngine, layers: &DevBuf, window: usize, restore: bool) {
        let pos = self.keys[window].pos;
        let mut offset = PREFIX + window * BYTES;
        unsafe {
            cuda_check(
                glimmer_checkpoint_kv(
                    layers.ptr,
                    LAYERS as i32,
                    self.slot as i32,
                    pos as i32,
                    TREE_ROWS as i32,
                    self.data.ptr_mut_at(offset),
                    restore as i32,
                    std::ptr::null_mut(),
                    eng.stream,
                ),
                "checkpoint tree",
            );
        }
        offset += KV_ROW * TREE_ROWS;
        let mut copy = |buf: &DevBuf, bytes: usize| {
            assert!(bytes <= buf.bytes && offset + bytes <= self.data.bytes);
            let cached = self.data.ptr_mut_at(offset);
            let (dst, src) = if restore {
                (buf.ptr, cached)
            } else {
                (cached, buf.ptr)
            };
            cuda_check(
                unsafe {
                    cudaMemcpyAsync(dst, src, bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, eng.stream)
                },
                "checkpoint activations",
            );
            offset += bytes;
        };
        for tap in &eng.d_taps[..TAPS] {
            copy(tap, H);
        }
        copy(&eng.d_act_codes, CODES);
        copy(&eng.d_act_scales, SCALES);
        if restore {
            cuda_check(
                unsafe {
                    cudaMemcpyAsync(
                        eng.d_h.ptr,
                        eng.d_taps[TAPS - 1].ptr,
                        H,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        eng.stream,
                    )
                },
                "checkpoint residual",
            );
        }
    }
}
