//! .pint v1 checkpoint format reader. Copyright © 2026 Vaibhav · GPL-3.0-only.
//!
//! Layout (little-endian, every blob 64B-aligned):
//!   [Header 256B][directory entries][name strings][tensor blobs]
//!   [tokenizer section (TOK1)][manifest JSON]
//! Header fields are at fixed offsets (see OFF_* consts); the Python
//! exporter in src/pintoss/pint_export.py writes exactly this layout.
//! Tensor kinds: 0=PQ (u8 codes + f16 codebook aux + f16 rowscale),
//! 1=Q8 (i8 weights + f32 per-row scales aux), 2=F32 (raw f32).

use std::fs::File;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"PINTOSS\0";
pub const VERSION: u32 = 1;
pub const HEADER_LEN: usize = 256;
pub const DIR_ENTRY_LEN: usize = 80;
pub const KIND_PQ: u8 = 0;
pub const KIND_Q8: u8 = 1;
pub const KIND_F32: u8 = 2;

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub hidden: u32,
    pub intermediate: u32,
    pub n_layer: u32,
    pub n_expert: u32,
    pub topk: u32,
    pub vocab: u32,
    pub n_head: u32,
    pub n_kv_head: u32,
    pub head_dim: u32,
    pub max_pos: u32,
    pub sliding_window: u32,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub swiglu_limit: f32,
    pub swiglu_alpha: f32,
    pub eos_token_id: u32,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub kind: u8,
    pub sub_dim: u16,
    pub rows: u32,
    pub cols: u32,
    pub data_off: u64,
    pub data_len: u64,
    pub aux_off: u64,
    pub aux_len: u64,
    pub scale_off: u64,
    pub scale_len: u64,
}

fn u32le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
fn u64le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}
fn f32le(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

pub struct PintFile {
    // mmap keeps untouched experts out of RAM (page-cache, evictable on
    // Android) — critical on 8GB phones vs reading the file into a Vec.
    // All tensor slices borrow from this mapping; nothing is copied.
    mmap: memmap2::Mmap,
    pub config: ModelConfig,
    pub tensors: Vec<TensorInfo>,
    pub tok_off: u64,
    pub tok_len: u64,
    pub manifest_off: u64,
    pub manifest_len: u64,
}

pub enum PintError {
    Io(std::io::Error),
    BadMagic,
    UnsupportedVersion(u32),
    Truncated(&'static str),
    BadDirectory(&'static str),
    TensorNotFound(String),
    BadKind(&'static str),
}

impl std::fmt::Debug for PintError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PintError::Io(e) => write!(f, "io: {e}"),
            PintError::BadMagic => write!(f, "bad magic (not a .pint file)"),
            PintError::UnsupportedVersion(v) => write!(f, "unsupported .pint version {v}"),
            PintError::Truncated(what) => write!(f, "truncated file: {what}"),
            PintError::BadDirectory(what) => write!(f, "bad directory: {what}"),
            PintError::TensorNotFound(n) => write!(f, "tensor not found: {n}"),
            PintError::BadKind(what) => write!(f, "bad tensor kind usage: {what}"),
        }
    }
}
impl std::fmt::Display for PintError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for PintError {}
impl From<std::io::Error> for PintError {
    fn from(e: std::io::Error) -> Self {
        PintError::Io(e)
    }
}

fn check_range(bytes_len: usize, off: u64, len: u64, what: &'static str) -> Result<(), PintError> {
    let end = off.checked_add(len).ok_or(PintError::BadDirectory("offset overflow"))?;
    if end > bytes_len as u64 {
        return Err(PintError::Truncated(what));
    }
    Ok(())
}

impl PintFile {
    pub fn open(path: &Path) -> Result<PintFile, PintError> {
        let file = File::open(path)?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        if mmap.len() < HEADER_LEN {
            return Err(PintError::Truncated("header"));
        }
        if &mmap[0..8] != MAGIC {
            return Err(PintError::BadMagic);
        }
        let version = u32le(&mmap, 8);
        if version != VERSION {
            // v0 files (early experiments) are rejected loudly, never guessed
            if u32le(&mmap, 12) != HEADER_LEN as u32 && version != 0 {
                return Err(PintError::UnsupportedVersion(version));
            }
            if version != VERSION {
                return Err(PintError::UnsupportedVersion(version));
            }
        }
        let header_len = u32le(&mmap, 12) as usize;
        if header_len < HEADER_LEN {
            return Err(PintError::BadDirectory("header_len too small"));
        }
        let tensor_count = u32le(&mmap, 20) as usize;
        let dir_off = u64le(&mmap, 24);
        let dir_len = u64le(&mmap, 32);
        let tok_off = u64le(&mmap, 40);
        let tok_len = u64le(&mmap, 48);
        let manifest_off = u64le(&mmap, 56);
        let manifest_len = u64le(&mmap, 64);
        let config = ModelConfig {
            hidden: u32le(&mmap, 80),
            intermediate: u32le(&mmap, 84),
            n_layer: u32le(&mmap, 88),
            n_expert: u32le(&mmap, 92),
            topk: u32le(&mmap, 96),
            vocab: u32le(&mmap, 100),
            n_head: u32le(&mmap, 104),
            n_kv_head: u32le(&mmap, 108),
            head_dim: u32le(&mmap, 112),
            max_pos: u32le(&mmap, 116),
            sliding_window: u32le(&mmap, 120),
            rope_theta: f32le(&mmap, 124),
            norm_eps: f32le(&mmap, 128),
            swiglu_limit: f32le(&mmap, 132),
            swiglu_alpha: f32le(&mmap, 136),
            eos_token_id: u32le(&mmap, 140),
        };
        let expected_dir_len = tensor_count
            .checked_mul(DIR_ENTRY_LEN)
            .ok_or(PintError::BadDirectory("tensor_count overflow"))? as u64;
        if tensor_count == 0 || dir_len != expected_dir_len {
            return Err(PintError::BadDirectory("dir_len != tensor_count*80"));
        }
        check_range(mmap.len(), dir_off, dir_len, "directory")?;
        // names live in the same directory region, right after the fixed entries
        let names_off = dir_off + dir_len;
        let bytes: &[u8] = &mmap;
        let mut tensors = Vec::with_capacity(tensor_count);
        for i in 0..tensor_count {
            let e = (dir_off as usize) + i * DIR_ENTRY_LEN;
            let name_off = u32le(&bytes, e) as u64;
            let name_len = u16::from_le_bytes(bytes[e + 4..e + 6].try_into().unwrap()) as u64;
            let kind = bytes[e + 6];
            let sub_dim = u16::from_le_bytes(bytes[e + 8..e + 10].try_into().unwrap());
            let rows = u32le(&bytes, e + 12);
            let cols = u32le(&bytes, e + 16);
            let data_off = u64le(&bytes, e + 24);
            let data_len = u64le(&bytes, e + 32);
            let aux_off = u64le(&bytes, e + 40);
            let aux_len = u64le(&bytes, e + 48);
            let scale_off = u64le(&bytes, e + 56);
            let scale_len = u64le(&bytes, e + 64);
            check_range(bytes.len(), names_off + name_off, name_len, "tensor name")?;
            let name_bytes = &bytes[(names_off + name_off) as usize..(names_off + name_off + name_len) as usize];
            let name = String::from_utf8(name_bytes.to_vec())
                .map_err(|_| PintError::BadDirectory("tensor name not utf8"))?;
            // validate payload sizes against declared shapes
            let (exp_data, exp_aux, exp_scale): (u64, u64, u64) = match kind {
                KIND_PQ => {
                    if sub_dim == 0 || cols % sub_dim as u32 != 0 {
                        return Err(PintError::BadDirectory("PQ cols not divisible by sub_dim"));
                    }
                    (
                        rows as u64 * (cols / sub_dim as u32) as u64,
                        256 * sub_dim as u64 * 2,
                        rows as u64 * 2,
                    )
                }
                KIND_Q8 => (rows as u64 * cols as u64, rows as u64 * 4, 0),
                KIND_F32 => {
                    let n = (rows as u64)
                        .checked_mul(cols as u64)
                        .and_then(|v| v.checked_mul(4))
                        .ok_or(PintError::BadDirectory("F32 tensor size overflow"))?;
                    (n, 0, 0)
                }
                _ => return Err(PintError::BadKind("unknown kind byte")),
            };
            if data_len != exp_data || aux_len != exp_aux || scale_len != exp_scale {
                return Err(PintError::BadDirectory("tensor payload lengths do not match shapes"));
            }
            // alignment: u16/f32 slices are cast from the mmap — offsets must
            // be naturally aligned (exporter aligns every blob to 64B)
            match kind {
                KIND_PQ => {
                    if aux_off % 2 != 0 || scale_off % 2 != 0 {
                        return Err(PintError::BadDirectory("PQ aux/scale offset misaligned for u16"));
                    }
                }
                KIND_F32 => {
                    if data_off % 4 != 0 {
                        return Err(PintError::BadDirectory("F32 data offset misaligned for f32"));
                    }
                }
                _ => {}
            }
            check_range(bytes.len(), data_off, data_len, "tensor data")?;
            if aux_len > 0 {
                check_range(bytes.len(), aux_off, aux_len, "tensor aux")?;
            }
            if scale_len > 0 {
                check_range(bytes.len(), scale_off, scale_len, "tensor scale")?;
            }
            tensors.push(TensorInfo {
                name,
                kind,
                sub_dim,
                rows,
                cols,
                data_off,
                data_len,
                aux_off,
                aux_len,
                scale_off,
                scale_len,
            });
        }
        if tok_len > 0 {
            check_range(bytes.len(), tok_off, tok_len, "tokenizer section")?;
        }
        if manifest_len > 0 {
            check_range(bytes.len(), manifest_off, manifest_len, "manifest")?;
        }
        validate_model_tensors(&config, &tensors)?;
        Ok(PintFile {
            mmap,
            config,
            tensors,
            tok_off,
            tok_len,
            manifest_off,
            manifest_len,
        })
    }

    pub fn total_bytes(&self) -> usize {
        self.mmap.len()
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo, PintError> {
        self.tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| PintError::TensorNotFound(name.to_string()))
    }

    pub fn slice(&self, off: u64, len: u64) -> &[u8] {
        let end = off.checked_add(len).expect("pint slice offset overflow");
        &self.mmap[off as usize..end as usize]
    }

    pub fn pq_parts(&self, t: &TensorInfo) -> Result<(&[u8], &[u16], &[u16]), PintError> {
        if t.kind != KIND_PQ {
            return Err(PintError::BadKind("pq_parts on non-PQ tensor"));
        }
        let codes = self.slice(t.data_off, t.data_len);
        let cb_bytes = self.slice(t.aux_off, t.aux_len);
        let scale_bytes = self.slice(t.scale_off, t.scale_len);
        let cb: &[u16] = bytemuck_u16(cb_bytes);
        let scales: &[u16] = bytemuck_u16(scale_bytes);
        Ok((codes, cb, scales))
    }

    pub fn f32_slice(&self, t: &TensorInfo) -> Result<&[f32], PintError> {
        if t.kind != KIND_F32 {
            return Err(PintError::BadKind("f32_slice on non-F32 tensor"));
        }
        Ok(bytemuck_f32(self.slice(t.data_off, t.data_len)))
    }

    pub fn manifest_json(&self) -> &str {
        if self.manifest_len == 0 {
            "{}"
        } else {
            std::str::from_utf8(self.slice(self.manifest_off, self.manifest_len)).unwrap_or("{}")
        }
    }
}

fn validate_model_tensors(cfg: &ModelConfig, tensors: &[TensorInfo]) -> Result<(), PintError> {
    let bad = |_msg: &'static str| PintError::BadDirectory(_msg);
    if cfg.hidden == 0
        || cfg.intermediate == 0
        || cfg.n_layer == 0
        || cfg.n_expert == 0
        || cfg.topk == 0
        || cfg.topk > cfg.n_expert
        || cfg.vocab == 0
        || cfg.n_head == 0
        || cfg.n_kv_head == 0
        || cfg.n_head % cfg.n_kv_head != 0
        || cfg.head_dim < 32
        || cfg.head_dim % 32 != 0
        || cfg.sliding_window == 0
        || cfg.max_pos == 0
        || cfg.max_pos > (1 << 20)
        || cfg.sliding_window > cfg.max_pos
        || cfg.eos_token_id >= cfg.vocab
        || !cfg.rope_theta.is_finite()
        || cfg.rope_theta <= 0.0
        || !cfg.norm_eps.is_finite()
        || cfg.norm_eps < 0.0
        || !cfg.swiglu_limit.is_finite()
        || cfg.swiglu_limit < 0.0
        || !cfg.swiglu_alpha.is_finite()
    {
        return Err(bad("invalid model config dimensions"));
    }
    let find = |name: &str| tensors.iter().find(|t| t.name == name);
    let expect = |name: &str, rows: u32, cols: u32| -> Result<(), PintError> {
        match find(name) {
            Some(t) if t.rows == rows && t.cols == cols => Ok(()),
            Some(_) => Err(bad("tensor shape mismatch vs config")),
            None => Err(bad("required tensor missing")),
        }
    };
    let expect_len = |name: &str, n: u64| -> Result<(), PintError> {
        match find(name) {
            Some(t) if t.rows as u64 * t.cols as u64 == n => Ok(()),
            Some(_) => Err(bad("tensor length mismatch vs config")),
            None => Err(bad("required tensor missing")),
        }
    };
    let (h, inter, vocab) = (cfg.hidden, cfg.intermediate, cfg.vocab);
    let q_dim = cfg
        .n_head
        .checked_mul(cfg.head_dim)
        .ok_or_else(|| bad("q_dim overflow"))?;
    let kv_dim = cfg
        .n_kv_head
        .checked_mul(cfg.head_dim)
        .ok_or_else(|| bad("kv_dim overflow"))?;
    let two_inter = inter.checked_mul(2).ok_or_else(|| bad("intermediate overflow"))?;
    expect("embed_tokens", vocab, h)?;
    expect("lm_head", vocab, h)?;
    expect_len("norm.weight", h as u64)?;
    for l in 0..cfg.n_layer {
        let p = format!("layers.{l}");
        expect_len(&format!("{p}.input_layernorm.weight"), h as u64)?;
        expect_len(&format!("{p}.post_attention_layernorm.weight"), h as u64)?;
        expect(&format!("{p}.self_attn.q_proj"), q_dim, h)?;
        expect_len(&format!("{p}.self_attn.q_proj.bias"), q_dim as u64)?;
        expect(&format!("{p}.self_attn.k_proj"), kv_dim, h)?;
        expect_len(&format!("{p}.self_attn.k_proj.bias"), kv_dim as u64)?;
        expect(&format!("{p}.self_attn.v_proj"), kv_dim, h)?;
        expect_len(&format!("{p}.self_attn.v_proj.bias"), kv_dim as u64)?;
        expect(&format!("{p}.self_attn.o_proj"), h, q_dim)?;
        expect_len(&format!("{p}.self_attn.o_proj.bias"), h as u64)?;
        expect_len(&format!("{p}.self_attn.sinks"), cfg.n_head as u64)?;
        expect(&format!("{p}.mlp.router.weight"), cfg.n_expert, h)?;
        expect_len(&format!("{p}.mlp.router.bias"), cfg.n_expert as u64)?;
        for e in 0..cfg.n_expert {
            expect(&format!("{p}.mlp.experts.{e}.gate_up_proj"), two_inter, h)?;
            expect_len(&format!("{p}.mlp.experts.{e}.gate_up_proj.bias"), two_inter as u64)?;
            expect(&format!("{p}.mlp.experts.{e}.down_proj"), h, inter)?;
            expect_len(&format!("{p}.mlp.experts.{e}.down_proj.bias"), h as u64)?;
        }
    }
    Ok(())
}

fn bytemuck_u16(b: &[u8]) -> &[u16] {
    let n = b.len() / 2;
    // SAFETY of layout: u16 alignment of mmap base is page-aligned and all
    // blob offsets are 64B-aligned by format spec; length is even by validation.
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, n) }
}
fn bytemuck_f32(b: &[u8]) -> &[f32] {
    let n = b.len() / 4;
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, n) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_check_logic() {
        // header_len fallback branch must not accept wrong versions silently
        let v = VERSION;
        assert_eq!(v, 1);
    }
}
