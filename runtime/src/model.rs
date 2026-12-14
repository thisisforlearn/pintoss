//! GPT-OSS forward pass (decode step + token loop prefill).
//! Copyright © 2026 Vaibhav · GPL-3.0-only.
//!
//! Exact semantics (HF modeling_gpt_oss, verified in docs/PHONE_RUNTIME.md):
//! pre-norm RMSNorm; separate biased Q/K/V/O; YaRN RoPE split-half over all
//! 64 dims applied to Q/K only; GQA 64 Q heads / 8 KV heads; per-head learned
//! attention sink in the softmax denominator (denominator-only, no vector);
//! sliding layers attend to the last 128 positions incl. self; router =
//! biased linear, top-4 BEFORE softmax, softmax over the 4; experts use
//! interleaved gate/up with clamped SwiGLU: gate clamp max 7, up clamp
//! [-7,7], act = (up+1)*(gate*sigmoid(1.702*gate)); plain residuals.

use crate::format::{PintError, PintFile, KIND_F32, KIND_PQ, KIND_Q8};
use crate::kernels::{f16_to_f32, pq_matvec};
use crate::kv::{ContextFull, KvCache, KvQuant};

pub struct Engine<'m> {
    model: &'m PintFile,
    cache: KvCache,
    pos: usize,
    inv_freq: Vec<f32>, // [head_dim/2]
    rope_scale: f32,
    max_ctx: usize,
}

fn rmsnorm(x: &mut [f32], w: &[f32], eps: f32) {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean_sq + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * scale * w[i];
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl<'m> Engine<'m> {
    pub fn new(model: &'m PintFile, quant: KvQuant, max_ctx: usize) -> Self {
        let cfg = &model.config;
        let half = (cfg.head_dim / 2) as usize;
        // YaRN inverse frequencies for gpt-oss (transformers rope utils):
        // theta from config, factor=32, original 4096, beta_fast=32, beta_slow=1.
        // gpt-oss sets rope_scaling.truncate=false, so the correction range is
        // the UNfloored float range (dim64/θ150000: low=8.092779, high=17.398025
        // — computed here from config rather than hardcoded).
        let theta = cfg.rope_theta as f64;
        let dim_f = cfg.head_dim as f64;
        let low = dim_f * (4096.0f64 / (32.0 * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln());
        let high = dim_f * (4096.0f64 / (1.0 * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln());
        let factor = 32.0f64;
        let inv_freq: Vec<f32> = (0..half)
            .map(|j| {
                let pos = theta.powf(2.0 * j as f64 / cfg.head_dim as f64);
                let extrap = 1.0 / pos;
                let interp = 1.0 / (factor * pos);
                let r = ((j as f64 - low) / (high - low)).clamp(0.0, 1.0);
                (r * interp + (1.0 - r) * extrap) as f32
            })
            .collect();
        let rope_scale = (0.1 * 32f32.ln() + 1.0) as f32; // yarn attention factor
        let cache = KvCache::new(
            quant,
            max_ctx,
            cfg.n_layer as usize,
            cfg.sliding_window as usize,
            cfg.n_kv_head as usize,
            cfg.head_dim as usize,
        );
        Engine { model, cache, pos: 0, inv_freq, rope_scale, max_ctx }
    }

    pub fn model(&self) -> &PintFile {
        &self.model
    }
    pub fn cache(&self) -> &KvCache {
        &self.cache
    }
    pub fn position(&self) -> usize {
        self.pos
    }
    pub fn reset(&mut self) {
        self.cache = KvCache::new(
            self.cache.quant(),
            self.max_ctx,
            self.model.config.n_layer as usize,
            self.model.config.sliding_window as usize,
            self.model.config.n_kv_head as usize,
            self.model.config.head_dim as usize,
        );
        self.pos = 0;
    }

    fn f32_tensor(&self, name: &str) -> Result<&[f32], PintError> {
        let t = self.model.tensor(name)?;
        self.model.f32_slice(t)
    }

    /// Generic matvec for any tensor kind: out[rows] = W(out,in) @ x + bias?
    fn matvec(&self, name: &str, x: &[f32], out: &mut [f32]) -> Result<(), PintError> {
        let t = self.model.tensor(name)?;
        if t.cols as usize != x.len() || t.rows as usize != out.len() {
            return Err(PintError::BadKind("matvec shape mismatch vs config"));
        }
        match t.kind {
            KIND_PQ => {
                let (codes, cb, scales) = self.model.pq_parts(t)?;
                pq_matvec(codes, cb, scales, x, out, t.sub_dim as usize);
            }
            KIND_Q8 => {
                let data = self.model.slice(t.data_off, t.data_len);
                let aux = self.model.slice(t.aux_off, t.aux_len);
                for r in 0..out.len() {
                    let scale = f32::from_le_bytes(aux[r * 4..r * 4 + 4].try_into().unwrap());
                    let row = &data[r * x.len()..(r + 1) * x.len()];
                    let mut acc = 0.0f32;
                    for i in 0..x.len() {
                        acc += row[i] as i8 as f32 * x[i];
                    }
                    out[r] = acc * scale;
                }
            }
            KIND_F32 => {
                let w = self.model.f32_slice(t)?;
                for r in 0..out.len() {
                    let row = &w[r * x.len()..(r + 1) * x.len()];
                    out[r] = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                }
            }
            _ => return Err(PintError::BadKind("matvec unknown kind")),
        }
        Ok(())
    }

    fn matvec_bias(&self, name: &str, bias_name: &str, x: &[f32], out: &mut [f32]) -> Result<(), PintError> {
        self.matvec(name, x, out)?;
        let bias = self.f32_tensor(bias_name)?;
        for i in 0..out.len() {
            out[i] += bias[i];
        }
        Ok(())
    }

    fn rope_cos_sin(&self, pos: usize) -> (Vec<f32>, Vec<f32>) {
        let mut cos = Vec::with_capacity(self.inv_freq.len());
        let mut sin = Vec::with_capacity(self.inv_freq.len());
        for &f in &self.inv_freq {
            let a = pos as f32 * f;
            cos.push(a.cos() * self.rope_scale);
            sin.push(a.sin() * self.rope_scale);
        }
        (cos, sin)
    }

    fn apply_rope(&self, z: &mut [f32], cos: &[f32], sin: &[f32], head_dim: usize) {
        let half = head_dim / 2;
        for j in 0..half {
            let a = z[j];
            let b = z[j + half];
            z[j] = a * cos[j] - b * sin[j];
            z[j + half] = b * cos[j] + a * sin[j];
        }
    }

    /// Transactional decode step: on ANY error the KV cache/position are
    /// reset (fail-safe) so layers can never desynchronize or duplicate a
    /// partial token on retry.
    pub fn step(&mut self, token_id: u32) -> Result<Vec<f32>, PintError> {
        match self.step_inner(token_id) {
            Ok(v) => Ok(v),
            Err(e) => {
                self.reset();
                Err(e)
            }
        }
    }

    /// One decode step for `token_id` at the current position. Returns logits.
    /// Prefill = call step() per prompt token (grouped-GEMM prefill is a
    /// documented phase-2 optimization; correctness first).
    fn step_inner(&mut self, token_id: u32) -> Result<Vec<f32>, PintError> {
        let cfg = self.model.config.clone();
        self.cache.reserve_for_token().map_err(|_| PintError::BadKind("context full"))?;
        let (hidden, heads, kv_heads, head_dim) = (
            cfg.hidden as usize,
            cfg.n_head as usize,
            cfg.n_kv_head as usize,
            cfg.head_dim as usize,
        );
        let group = heads / kv_heads.max(1);
        let pos = self.pos;
        let (cos, sin) = self.rope_cos_sin(pos);

        // embed lookup
        let emb = self.model.tensor("embed_tokens")?;
        if token_id >= cfg.vocab || token_id >= emb.rows {
            return Err(PintError::BadKind("token_id out of vocab range"));
        }
        let mut x = vec![0.0f32; hidden];
        match emb.kind {
            KIND_PQ => {
                // embedding PQ: dequantize only the requested row
                let (codes, cb, scales) = self.model.pq_parts(emb)?;
                let d = emb.sub_dim as usize;
                let n_sub = hidden / d;
                let row_codes = &codes[token_id as usize * n_sub..(token_id as usize + 1) * n_sub];
                let scale = f16_to_f32(scales[token_id as usize]);
                for (j, &code) in row_codes.iter().enumerate() {
                    let row = &cb[code as usize * d..(code as usize + 1) * d];
                    for k in 0..d {
                        x[j * d + k] = f16_to_f32(row[k]) * scale;
                    }
                }
            }
            KIND_Q8 => {
                let data = self.model.slice(emb.data_off, emb.data_len);
                let aux = self.model.slice(emb.aux_off, emb.aux_len);
                let scale = f32::from_le_bytes(
                    aux[token_id as usize * 4..token_id as usize * 4 + 4].try_into().unwrap(),
                );
                let row = &data[token_id as usize * hidden..(token_id as usize + 1) * hidden];
                for i in 0..hidden {
                    x[i] = row[i] as i8 as f32 * scale;
                }
            }
            KIND_F32 => {
                let w = self.model.f32_slice(emb)?;
                x.copy_from_slice(&w[token_id as usize * hidden..(token_id as usize + 1) * hidden]);
            }
            _ => return Err(PintError::BadKind("embed kind")),
        }

        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        for layer in 0..cfg.n_layer as usize {
            // --- attention ---
            let inw: &[f32] = self.f32_tensor(&format!("layers.{layer}.input_layernorm.weight"))?;
            let mut xn = x.clone();
            rmsnorm(&mut xn, inw, cfg.norm_eps);
            let mut q = vec![0.0f32; q_dim];
            let mut k = vec![0.0f32; kv_dim];
            let mut v = vec![0.0f32; kv_dim];
            self.matvec_bias(
                &format!("layers.{layer}.self_attn.q_proj"),
                &format!("layers.{layer}.self_attn.q_proj.bias"),
                &xn,
                &mut q,
            )?;
            self.matvec_bias(
                &format!("layers.{layer}.self_attn.k_proj"),
                &format!("layers.{layer}.self_attn.k_proj.bias"),
                &xn,
                &mut k,
            )?;
            self.matvec_bias(
                &format!("layers.{layer}.self_attn.v_proj"),
                &format!("layers.{layer}.self_attn.v_proj.bias"),
                &xn,
                &mut v,
            )?;
            for h in 0..heads {
                self.apply_rope(&mut q[h * head_dim..(h + 1) * head_dim], &cos, &sin, head_dim);
            }
            for h in 0..kv_heads {
                self.apply_rope(&mut k[h * head_dim..(h + 1) * head_dim], &cos, &sin, head_dim);
            }
            self.cache.push(layer, &k, &v);

            let sinks: &[f32] = self.f32_tensor(&format!("layers.{layer}.self_attn.sinks"))?;
            let mut attn_out = vec![0.0f32; q_dim];
            // Grouped by KV head: each K/V slot is decoded ONCE and reused for
            // all `group` Q heads (8x less KV traffic than per-head loops).
            // Online softmax per head with the learned sink in the denominator:
            // acc/den where den excludes the sink term exp(sink-m) added at end.
            let attn_scale = (head_dim as f32).sqrt().recip();
            let mut kb = vec![0.0f32; head_dim];
            let mut vb = vec![0.0f32; head_dim];
            for kvh in 0..kv_heads {
                let mut ms: Vec<f32> = sinks[kvh * group..(kvh + 1) * group].to_vec();
                let mut dens = vec![0.0f32; group];
                let mut accs: Vec<Vec<f32>> = vec![vec![0.0f32; head_dim]; group];
                let mut probs = vec![0.0f32; group];
                self.cache.for_each_slot(layer, |slot| {
                    self.cache.decode_values(slot, 0, kvh, &mut kb);
                    for g in 0..group {
                        let qh = &q[(kvh * group + g) * head_dim..(kvh * group + g + 1) * head_dim];
                        let mut s = 0.0f32;
                        for d in 0..head_dim {
                            s += qh[d] * kb[d];
                        }
                        s *= attn_scale;
                        if s > ms[g] {
                            let rescale = (ms[g] - s).exp();
                            for v in accs[g].iter_mut() {
                                *v *= rescale;
                            }
                            dens[g] *= rescale;
                            ms[g] = s;
                        }
                        let p = (s - ms[g]).exp();
                        probs[g] = p;
                        dens[g] += p;
                    }
                    self.cache.decode_values(slot, 1, kvh, &mut vb);
                    for g in 0..group {
                        if probs[g] == 0.0 {
                            continue;
                        }
                        let p = probs[g];
                        for d in 0..head_dim {
                            accs[g][d] += p * vb[d];
                        }
                    }
                });
                for g in 0..group {
                    let h = kvh * group + g;
                    let denom = dens[g] + (sinks[h] - ms[g]).exp();
                    if denom > 0.0 {
                        for d in 0..head_dim {
                            attn_out[h * head_dim + d] = accs[g][d] / denom;
                        }
                    }
                }
            }
            let mut o = vec![0.0f32; hidden];
            self.matvec_bias(
                &format!("layers.{layer}.self_attn.o_proj"),
                &format!("layers.{layer}.self_attn.o_proj.bias"),
                &attn_out,
                &mut o,
            )?;
            for i in 0..hidden {
                x[i] += o[i];
            }

            // --- MoE ---
            let postw: &[f32] = self
                .f32_tensor(&format!("layers.{layer}.post_attention_layernorm.weight"))?;
            let mut xn2 = x.clone();
            rmsnorm(&mut xn2, postw, cfg.norm_eps);
            let n_exp = cfg.n_expert as usize;
            let mut router_logits = vec![0.0f32; n_exp];
            self.matvec_bias(
                &format!("layers.{layer}.mlp.router.weight"),
                &format!("layers.{layer}.mlp.router.bias"),
                &xn2,
                &mut router_logits,
            )?;
            let mut order: Vec<usize> = (0..n_exp).collect();
            order.sort_by(|&a, &b| {
                router_logits[b]
                    .partial_cmp(&router_logits[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let topk = cfg.topk as usize;
            let sel = &order[..topk.min(n_exp)];
            let mx = sel.iter().map(|&e| router_logits[e]).fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = sel
                .iter()
                .map(|&e| (router_logits[e] - mx).exp())
                .collect();
            let wsum: f32 = weights.iter().sum();
            let inter = cfg.intermediate as usize;
            let mut y = vec![0.0f32; hidden];
            for (slot, &e) in sel.iter().enumerate() {
                let w = weights[slot] / wsum;
                let mut gu = vec![0.0f32; 2 * inter];
                self.matvec_bias(
                    &format!("layers.{layer}.mlp.experts.{e}.gate_up_proj"),
                    &format!("layers.{layer}.mlp.experts.{e}.gate_up_proj.bias"),
                    &xn2,
                    &mut gu,
                )?;
                let mut act = vec![0.0f32; inter];
                for i in 0..inter {
                    let gate = gu[2 * i].min(cfg.swiglu_limit);
                    let up = gu[2 * i + 1].clamp(-cfg.swiglu_limit, cfg.swiglu_limit);
                    act[i] = (up + 1.0) * (gate * sigmoid(cfg.swiglu_alpha * gate));
                }
                let mut down = vec![0.0f32; hidden];
                self.matvec_bias(
                    &format!("layers.{layer}.mlp.experts.{e}.down_proj"),
                    &format!("layers.{layer}.mlp.experts.{e}.down_proj.bias"),
                    &act,
                    &mut down,
                )?;
                for i in 0..hidden {
                    y[i] += w * down[i];
                }
            }
            for i in 0..hidden {
                x[i] += y[i];
            }
        }

        let finalw: &[f32] = self.f32_tensor("norm.weight")?;
        rmsnorm(&mut x, finalw, cfg.norm_eps);
        let mut logits = vec![0.0f32; cfg.vocab as usize];
        self.matvec("lm_head", &x, &mut logits)?;
        self.pos += 1;
        Ok(logits)
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, PintError> {
        let mut last = Vec::new();
        for &t in tokens {
            last = self.step(t)?;
        }
        Ok(last)
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as u32
}

#[allow(dead_code)]
fn _ctx_full(_: ContextFull) {}
