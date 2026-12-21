#![allow(dead_code)]

use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;

const MAGIC: &[u8; 8] = b"BASALTMF";
const HEADER_BYTES: usize = 64 << 10;

#[derive(Debug, Clone)]
pub struct SectionInfo {
    pub offset: u64,
    pub size: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorMeta {
    #[serde(rename = "type")]
    pub dtype: String,
    pub type_id: u32,
    pub shape: Vec<usize>,
    pub bytes: usize,
    pub offset: usize,
}

#[derive(Debug, Deserialize)]
struct PackMeta {
    tensors: HashMap<String, TensorMeta>,
}

pub struct BasaltMmap {
    ptr: *const u8,
    len: usize,
    _file: File,
    pub sections: HashMap<String, SectionInfo>,
    pub gguf_offset: usize,
    pub tensors: HashMap<String, TensorMeta>,
}

unsafe impl Send for BasaltMmap {}
unsafe impl Sync for BasaltMmap {}

impl Drop for BasaltMmap {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

impl BasaltMmap {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref()).map_err(|e| format!("open failed: {e}"))?;
        let meta = file.metadata().map_err(|e| format!("metadata failed: {e}"))?;
        let len = meta.len() as usize;
        if len < HEADER_BYTES {
            return Err("file too small for BASALTMF header".into());
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err("mmap failed".into());
        }
        let slice = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
        if &slice[0..8] != MAGIC {
            return Err("invalid BASALTMF magic".into());
        }
        let version = u32::from_le_bytes(slice[8..12].try_into().unwrap());
        if version != 2 {
            return Err(format!("unsupported basalt version {version}"));
        }
        let n_sections = u32::from_le_bytes(slice[12..16].try_into().unwrap()) as usize;
        let mut sections = HashMap::new();
        for i in 0..n_sections {
            let base = 64 + i * 128;
            let raw_name = &slice[base..base + 64];
            let end = raw_name.iter().position(|&b| b == 0).unwrap_or(64);
            let name = std::str::from_utf8(&raw_name[..end])
                .map_err(|e| format!("bad section name: {e}"))?
                .to_string();
            let offset = u64::from_le_bytes(slice[base + 64..base + 72].try_into().unwrap());
            let size = u64::from_le_bytes(slice[base + 72..base + 80].try_into().unwrap());
            sections.insert(name, SectionInfo { offset, size });
        }

        let gguf = sections
            .get("gguf")
            .ok_or_else(|| "missing gguf section".to_string())?;
        let gguf_offset = gguf.offset as usize;

        let meta_sec = sections
            .get("meta")
            .ok_or_else(|| "missing meta section".to_string())?;
        let meta_bytes =
            &slice[meta_sec.offset as usize..(meta_sec.offset + meta_sec.size) as usize];
        let pack_meta: PackMeta =
            serde_json::from_slice(meta_bytes).map_err(|e| format!("meta json parse: {e}"))?;

        Ok(Self {
            ptr: ptr as *const u8,
            len,
            _file: file,
            sections,
            gguf_offset,
            tensors: pack_meta.tensors,
        })
    }

    pub fn section_bytes(&self, name: &str) -> Option<&[u8]> {
        let s = self.sections.get(name)?;
        unsafe {
            Some(std::slice::from_raw_parts(
                self.ptr.add(s.offset as usize),
                s.size as usize,
            ))
        }
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorMeta, &[u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        let off = self.gguf_offset + info.offset;
        if off + info.bytes > self.len {
            return Err(format!("tensor {name} out of bounds"));
        }
        let data = unsafe { std::slice::from_raw_parts(self.ptr.add(off), info.bytes) };
        Ok((info, data))
    }

    pub fn tensor_f32(&self, name: &str) -> Result<f32, String> {
        let (_, b) = self.tensor_bytes(name)?;
        if b.len() < 4 {
            return Err(format!("tensor {name} smaller than 4 bytes"));
        }
        Ok(f32::from_le_bytes(b[0..4].try_into().unwrap()))
    }
}
