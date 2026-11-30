//! Reader for KytyPS5's `<title>.sources` store (pipelineSerialization.cpp): a header, then
//! frames of {compressed_size u32, raw_size u32, xxh3 u64} + zstd record. Only Source records
//! (type 3) are decoded, up to and including the stage input info; the rest is skipped.

use std::ffi::c_void;

unsafe extern "C" {
    fn ZSTD_decompress(dst: *mut c_void, dst_cap: usize, src: *const c_void, src_size: usize) -> usize;
    fn ZSTD_isError(code: usize) -> u32;
}

pub const STAGE_COMPUTE: u32 = 3;

#[derive(Clone)]
pub struct Source {
    pub id: u64,
    pub hash: u64,
    pub stage: u32,
    pub wave_size: u32,
    pub user_data_base: u32,
    pub code: Vec<u32>,
    pub user_data: Vec<u32>,
    pub input_info: Vec<u8>,
}

impl Source {
    fn info_u32(&self, off: usize) -> u32 {
        self.input_info.get(off..off + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0)
    }
    fn info_u8(&self, off: usize) -> u8 {
        self.input_info.get(off).copied().unwrap_or(0)
    }
    // ShaderComputeInputInfo offsets (x86-64 layout of shader.h).
    pub fn threads(&self) -> [u32; 3] {
        [self.info_u32(0), self.info_u32(4), self.info_u32(8)]
    }
    pub fn lds_dwords(&self) -> u32 {
        self.info_u32(12)
    }
    pub fn scratch_dwords(&self) -> u32 {
        self.info_u32(16)
    }
    pub fn float_mode(&self) -> u8 {
        self.info_u8(29)
    }
    pub fn groups(&self) -> [u32; 3] {
        [self.info_u32(44), self.info_u32(48), self.info_u32(52)]
    }
    pub fn group_id_en(&self) -> [bool; 3] {
        [self.info_u8(64) != 0, self.info_u8(65) != 0, self.info_u8(66) != 0]
    }
    pub fn thread_ids_num(&self) -> u32 {
        self.info_u32(72)
    }
    pub fn tg_size_en(&self) -> bool {
        self.info_u8(80) != 0
    }
}

struct Rd<'a>(&'a [u8], bool);

impl Rd<'_> {
    fn take(&mut self, n: usize) -> &[u8] {
        if !self.1 || self.0.len() < n {
            self.1 = false;
            return &[];
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        a
    }
    fn u8(&mut self) -> u8 {
        self.take(1).first().copied().unwrap_or(0)
    }
    fn u32(&mut self) -> u32 {
        self.take(4).try_into().map(u32::from_le_bytes).unwrap_or(0)
    }
    fn u64(&mut self) -> u64 {
        self.take(8).try_into().map(u64::from_le_bytes).unwrap_or(0)
    }
    fn vec_u32(&mut self) -> Vec<u32> {
        let n = self.u32() as usize;
        self.take(n * 4).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn vec_u8(&mut self) -> Vec<u8> {
        let n = self.u32() as usize;
        self.take(n).to_vec()
    }
}

pub fn read(path: &str) -> Result<Vec<Source>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let header_len = 7 * 4;
    if bytes.len() < header_len || &bytes[0..4] != b"KSRC" {
        return Err("not a KSRC source store".into());
    }
    let mut pos = header_len;
    let mut out = Vec::new();
    while pos + 16 <= bytes.len() {
        let csize = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let rsize = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let start = pos + 16;
        if start + csize > bytes.len() || rsize == 0 {
            break;
        }
        let mut raw = vec![0u8; rsize];
        let r = unsafe { ZSTD_decompress(raw.as_mut_ptr().cast(), rsize, bytes[start..].as_ptr().cast(), csize) };
        pos = start + csize;
        if unsafe { ZSTD_isError(r) } != 0 || r != rsize {
            break;
        }
        let mut rd = Rd(&raw, true);
        if rd.u8() != 3 {
            continue; // pipeline keys and tessellation layouts
        }
        let id = rd.u64();
        let _key_stage = rd.u32();
        let hash = rd.u64();
        let _user_data_count = rd.u32();
        let _static_state = rd.vec_u32();
        let stage = rd.u32();
        let wave_size = rd.u32();
        let user_data_base = rd.u32();
        let code = rd.vec_u32();
        let user_data = rd.vec_u32();
        let _back_code = rd.vec_u32();
        let input_info = rd.vec_u8();
        if !rd.1 {
            break;
        }
        out.push(Source { id, hash, stage, wave_size, user_data_base, code, user_data, input_info });
    }
    Ok(out)
}

/// Kyty's SPIR-V translation of a program, from the shader store (`<title>.shaders`): the first
/// Module record (type 0) whose program key hash matches. The SPIR-V is the record's last field,
/// found by its magic number and length prefix.
pub fn spirv_for(path: &str, want_hash: u64) -> Result<Vec<Vec<u32>>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let magic = [0x28u8, 0xB5, 0x2F, 0xFD];
    let mut pos = (0..4096).find(|&o| bytes.get(o + 16..o + 20) == Some(&magic[..])).ok_or("no first frame")?;
    let mut found = Vec::new();
    while pos + 16 <= bytes.len() {
        let csize = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let rsize = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let start = pos + 16;
        if start + csize > bytes.len() || rsize == 0 {
            break;
        }
        pos = start + csize;
        // Peek at the key before paying for the whole record.
        let mut raw = vec![0u8; rsize];
        let r = unsafe { ZSTD_decompress(raw.as_mut_ptr().cast(), rsize, bytes[start..].as_ptr().cast(), csize) };
        if unsafe { ZSTD_isError(r) } != 0 {
            break;
        }
        if raw[0] != 0 || u64::from_le_bytes(raw[5..13].try_into().unwrap()) != want_hash {
            continue;
        }
        let words: Vec<u32> = raw[1..].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        // Record fields are not dword aligned; try each byte phase.
        for phase in 0..4 {
            let body = &raw[1 + phase..];
            let w: Vec<u32> = body.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            if let Some(i) = w.iter().position(|&x| x == 0x0723_0203) {
                if i > 0 && w[i - 1] as usize == w.len() - i && (body.len() - phase * 0) % 4 == 0 || i > 0 && w[i - 1] as usize == w.len() - i {
                    found.push(w[i..].to_vec());
                    break;
                }
            }
        }
        let _ = words;
    }
    Ok(found)
}
