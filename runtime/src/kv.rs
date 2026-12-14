//! Quantized KV cache for 32k context on 8GB phones.
//! Copyright © 2026 Vaibhav · GPL-3.0-only.
//!
//! GPT-OSS layout: 24 layers alternating sliding-window(128) / full.
//! Per token per layer: K and V each [8 kv_heads x 64 dim] = 512 values.
//! Quantization is per (head, 32-dim block): one fp16 scale + symmetric
//! integers (q8: int8, q4: int4 nibbles). K is RoPE-rotated BEFORE storage.
//! Sliding layers use a fixed 128-slot ring; full layers use lazily-grown
//! 1024-token blocks. At 32k: fp16 KV = 771MiB, q8 = 410MiB, q4 = 217MiB.

use crate::kernels::{f16_to_f32, f32_to_f16};

pub const BLOCK_TOKENS: usize = 1024;
pub const SLIDING_WINDOW: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KvQuant {
    Fp16,
    Q8,
    Q4,
}

impl KvQuant {
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "fp16" | "f16" => Some(KvQuant::Fp16),
            "q8" | "q8_0" => Some(KvQuant::Q8),
            "q4" | "q4_0" => Some(KvQuant::Q4),
            _ => None,
        }
    }
    /// Bytes per token per layer (K+V, 8 heads x 64 dim x 2).
    pub fn bytes_per_token(self) -> usize {
        token_bytes(self)
    }
}

// Per token layout: [K: 8 heads x (2 blocks x (scale + data))] then V same.
// Blocks per K (or V): 8 heads * 2 half-blocks = 16 blocks.
// q8 block = 2 + 32 = 34B -> K=544B, token=1088B. q4 block=2+16=18B -> token=576B.
fn block_bytes(q: KvQuant) -> usize {
    match q {
        KvQuant::Fp16 => 64, // no scale header, raw halves per 32-dim half-block (32*2B)
        KvQuant::Q8 => 2 + 32,
        KvQuant::Q4 => 2 + 16,
    }
}

pub fn token_bytes(q: KvQuant) -> usize {
    token_bytes_for(q, 8, 64)
}

/// Bytes per token/layer for arbitrary KV geometry (blocks of 32 dims).
pub fn token_bytes_for(q: KvQuant, kv_heads: usize, head_dim: usize) -> usize {
    debug_assert!(head_dim % 32 == 0);
    let blocks_per_side = kv_heads * (head_dim / 32);
    2 * blocks_per_side * block_bytes(q)
}

fn encode_block(out: &mut [u8], vals: &[f32], q: KvQuant) {
    match q {
        KvQuant::Fp16 => {
            for (i, v) in vals.iter().enumerate() {
                let h = f32_to_f16(*v);
                out[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        KvQuant::Q8 | KvQuant::Q4 => {
            let max_abs = vals.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let levels = if q == KvQuant::Q8 { 127.0 } else { 7.0 };
            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / levels };
            out[0..2].copy_from_slice(&f32_to_f16(scale).to_le_bytes());
            if q == KvQuant::Q8 {
                for (i, v) in vals.iter().enumerate() {
                    let iv = (v / scale).round().clamp(-127.0, 127.0) as i8;
                    out[2 + i] = iv as u8;
                }
            } else {
                for i in 0..16 {
                    let lo = (vals[i * 2] / scale).round().clamp(-7.0, 7.0) as i8;
                    let hi = (vals[i * 2 + 1] / scale).round().clamp(-7.0, 7.0) as i8;
                    out[2 + i] = ((hi as u8) << 4) | ((lo as u8) & 0x0f);
                }
            }
        }
    }
}

fn decode_block(
    slot: &[u8],
    which: usize,
    head: usize,
    dim: usize,
    q: KvQuant,
    blocks_per_side: usize,
    blocks_per_head: usize,
) -> f32 {
    let half = dim / 32;
    let bb = block_bytes(q);
    let block_idx = head * blocks_per_head + half;
    let off = which * blocks_per_side * bb + block_idx * bb;
    let blk = &slot[off..off + bb];
    match q {
        KvQuant::Fp16 => {
            let i = dim % 32;
            f16_to_f32(u16::from_le_bytes(blk[i * 2..i * 2 + 2].try_into().unwrap()))
        }
        KvQuant::Q8 => {
            let scale = f16_to_f32(u16::from_le_bytes(blk[0..2].try_into().unwrap()));
            let i = dim % 32;
            (blk[2 + i] as i8 as f32) * scale
        }
        KvQuant::Q4 => {
            let scale = f16_to_f32(u16::from_le_bytes(blk[0..2].try_into().unwrap()));
            let i = dim % 32;
            let byte = blk[2 + i / 2];
            let nib = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            let signed = if nib & 0x08 != 0 { nib as i8 - 16 } else { nib as i8 };
            signed as f32 * scale
        }
    }
}

enum LayerKv {
    Sliding {
        buf: Vec<u8>,
        cursor: usize,
        count: usize,
    },
    Full {
        blocks: Vec<Vec<u8>>,
        count: usize,
    },
}

pub struct KvCache {
    quant: KvQuant,
    max_ctx: usize,
    layers: Vec<LayerKv>,
    pub len: usize,
    kv_heads: usize,
    head_dim: usize,
}

#[derive(Debug)]
pub struct ContextFull;

impl KvCache {
    pub fn new(
        quant: KvQuant,
        max_ctx: usize,
        n_layer: usize,
        sliding_window: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        let tb = token_bytes_for(quant, kv_heads, head_dim);
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            if l % 2 == 0 {
                // even layers are sliding in gpt-oss (config layer_types[0]=sliding)
                layers.push(LayerKv::Sliding {
                    buf: vec![0u8; sliding_window.max(1) * tb],
                    cursor: 0,
                    count: 0,
                });
            } else {
                layers.push(LayerKv::Full { blocks: Vec::new(), count: 0 });
            }
        }
        KvCache { quant, max_ctx, layers, len: 0, kv_heads, head_dim }
    }

    pub fn quant(&self) -> KvQuant {
        self.quant
    }

    /// Estimated/current KV bytes resident (allocated blocks + SWA rings).
    pub fn allocated_bytes(&self) -> usize {
        let mut total = 0usize;
        for l in &self.layers {
            match l {
                LayerKv::Sliding { buf, .. } => total += buf.len(),
                LayerKv::Full { blocks, .. } => total += blocks.iter().map(|b| b.len()).sum::<usize>(),
            }
        }
        total
    }

    pub fn reserve_for_token(&self) -> Result<(), ContextFull> {
        if self.len >= self.max_ctx {
            return Err(ContextFull);
        }
        Ok(())
    }

    fn encode_token(&self, k: &[f32], v: &[f32], out: &mut [u8]) {
        let q = self.quant;
        let bb = block_bytes(q);
        let blocks_per_head = self.head_dim / 32;
        let blocks_per_side = self.kv_heads * blocks_per_head;
        for (which, src) in [(0usize, k), (1usize, v)] {
            for head in 0..self.kv_heads {
                for half in 0..blocks_per_head {
                    let start = head * self.head_dim + half * 32;
                    let off = which * blocks_per_side * bb + (head * blocks_per_head + half) * bb;
                    encode_block(&mut out[off..off + bb], &src[start..start + 32], q);
                }
            }
        }
    }

    pub fn push(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        // k/v: [kv_heads*head_dim] values, RoPE already applied to k by caller
        let tb = token_bytes_for(self.quant, self.kv_heads, self.head_dim);
        let mut slot = vec![0u8; tb];
        self.encode_token(k, v, &mut slot);
        match &mut self.layers[layer] {
            LayerKv::Sliding { buf, cursor, count } => {
                let n_slots = buf.len() / tb;
                buf[*cursor * tb..(*cursor + 1) * tb].copy_from_slice(&slot);
                *cursor = (*cursor + 1) % n_slots.max(1);
                *count = (*count + 1).min(n_slots);
            }
            LayerKv::Full { blocks, count } => {
                let pos = *count;
                let block_idx = pos / BLOCK_TOKENS;
                if block_idx >= blocks.len() {
                    blocks.push(vec![0u8; BLOCK_TOKENS * tb]);
                }
                let within = pos % BLOCK_TOKENS;
                blocks[block_idx][within * tb..(within + 1) * tb].copy_from_slice(&slot);
                *count += 1;
            }
        }
        if layer == self.layers.len() - 1 {
            self.len += 1;
        }
    }

    /// Visit each stored token slot of a layer as (position_index, slot_bytes).
    /// For sliding layers positions are the last `window` tokens (order-free
    /// for softmax sums). Full layers visit 0..len in order.
    pub fn for_each_slot(&self, layer: usize, mut f: impl FnMut(&[u8])) {
        let tb = token_bytes_for(self.quant, self.kv_heads, self.head_dim);
        match &self.layers[layer] {
            LayerKv::Sliding { buf, count, .. } => {
                for i in 0..*count {
                    f(&buf[i * tb..(i + 1) * tb]);
                }
            }
            LayerKv::Full { blocks, count } => {
                let mut remaining = *count;
                for block in blocks.iter() {
                    let take = remaining.min(BLOCK_TOKENS);
                    if take == 0 {
                        break;
                    }
                    for i in 0..take {
                        f(&block[i * tb..(i + 1) * tb]);
                    }
                    remaining -= take;
                    if remaining == 0 {
                        break;
                    }
                }
            }
        }
    }

    /// Decode a full head vector [head_dim] in one pass: the block scale is
    /// loaded once per 32-dim block (vs once per element in decode()).
    pub fn decode_values(&self, slot: &[u8], which: usize, head: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.head_dim);
        let bb = block_bytes(self.quant);
        let bph = self.head_dim / 32;
        let bps = self.kv_heads * bph;
        let base = which * bps * bb + head * bph * bb;
        match self.quant {
            KvQuant::Fp16 => {
                for half in 0..bph {
                    let blk = &slot[base + half * bb..base + (half + 1) * bb];
                    for i in 0..32 {
                        out[half * 32 + i] =
                            f16_to_f32(u16::from_le_bytes(blk[i * 2..i * 2 + 2].try_into().unwrap()));
                    }
                }
            }
            KvQuant::Q8 => {
                for half in 0..bph {
                    let blk = &slot[base + half * bb..base + (half + 1) * bb];
                    let s = f16_to_f32(u16::from_le_bytes(blk[0..2].try_into().unwrap()));
                    for i in 0..32 {
                        out[half * 32 + i] = blk[2 + i] as i8 as f32 * s;
                    }
                }
            }
            KvQuant::Q4 => {
                for half in 0..bph {
                    let blk = &slot[base + half * bb..base + (half + 1) * bb];
                    let s = f16_to_f32(u16::from_le_bytes(blk[0..2].try_into().unwrap()));
                    for i in 0..16 {
                        let byte = blk[2 + i];
                        let lo = ((byte & 0x0f) as i32 ^ 8) - 8;
                        let hi = (((byte >> 4) & 0x0f) as i32 ^ 8) - 8;
                        out[half * 32 + 2 * i] = lo as f32 * s;
                        out[half * 32 + 2 * i + 1] = hi as f32 * s;
                    }
                }
            }
        }
    }

    pub fn decode(&self, slot: &[u8], which: usize, head: usize, dim: usize) -> f32 {
        decode_block(
            slot,
            which,
            head,
            dim,
            self.quant,
            self.kv_heads * (self.head_dim / 32),
            self.head_dim / 32,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_bytes_match_design() {
        assert_eq!(token_bytes(KvQuant::Fp16), 2048);
        assert_eq!(token_bytes(KvQuant::Q8), 1088);
        assert_eq!(token_bytes(KvQuant::Q4), 576);
    }

    #[test]
    fn quant_roundtrip_close() {
        let mut cache = KvCache::new(KvQuant::Q4, 32768, 2, 128, 8, 64);
        let k: Vec<f32> = (0..512).map(|i| (i as f32) * 0.01 - 2.5).collect();
        let v: Vec<f32> = (0..512).map(|i| (i as f32) * -0.005 + 1.0).collect();
        cache.push(1, &k, &v); // full layer (odd index)
        let mut seen = 0;
        cache.for_each_slot(1, |slot| {
            seen += 1;
            for dim in [0usize, 17, 63, 64, 200, 511] {
                let head = dim / 64;
                let d = dim % 64;
                let dk = cache.decode(slot, 0, head, d);
                assert!((dk - k[dim]).abs() < 0.35, "K dim {dim}: {dk} vs {}", k[dim]);
                let dv = cache.decode(slot, 1, head, d);
                assert!((dv - v[dim]).abs() < 0.2, "V dim {dim}: {dv} vs {}", v[dim]);
            }
        });
        assert_eq!(seen, 1);
        assert_eq!(cache.len, 1); // len advances when the LAST layer pushes (engine order)
    }
}
