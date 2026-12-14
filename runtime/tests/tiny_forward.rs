//! Tiny end-to-end forward smoke: writes a minimal .pint (all-F32) with
//! GPT-OSS-shaped dims and runs Engine::step through the real reader.
use pintoss_runtime::format::{PintFile, DIR_ENTRY_LEN, HEADER_LEN, KIND_F32};
use pintoss_runtime::kv::KvQuant;
use pintoss_runtime::model::{argmax, Engine};
use std::io::Write;
use std::path::PathBuf;

struct TensorDef {
    name: String,
    rows: u32,
    cols: u32,
    data: Vec<f32>,
}

fn f32_tensor(name: &str, rows: u32, cols: u32, seed: u32) -> TensorDef {
    let mut s = seed;
    let mut data = Vec::with_capacity((rows * cols) as usize);
    for _ in 0..rows * cols {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        data.push(((s as f32) / u32::MAX as f32 - 0.5) * 0.1);
    }
    TensorDef { name: name.to_string(), rows, cols, data }
}

fn write_pint(path: &PathBuf) {
    // dims: hidden32 inter16 layers2 heads2 kv1 dim32 vocab20 experts2 topk1
    let (hidden, inter, layers, heads, kvh, dim, vocab, experts) = (32u32, 16u32, 2u32, 2u32, 1u32, 32u32, 20u32, 2u32);
    let q_dim = heads * dim;
    let kv_dim = kvh * dim;
    let mut tensors: Vec<TensorDef> = vec![
        f32_tensor("embed_tokens", vocab, hidden, 11),
        f32_tensor("lm_head", vocab, hidden, 12),
        f32_tensor("norm.weight", hidden, 1, 13),
    ];
    for l in 0..layers {
        let b = 100 + l * 1000;
        tensors.push(f32_tensor(&format!("layers.{l}.input_layernorm.weight"), hidden, 1, b + 1));
        tensors.push(f32_tensor(&format!("layers.{l}.self_attn.q_proj"), q_dim, hidden, b + 2));
        tensors.push(f32_tensor(&format!("layers.{l}.self_attn.q_proj.bias"), q_dim, 1, b + 3));
        tensors.push(f32_tensor(&format!("layers.{l}.self_attn.k_proj"), kv_dim, hidden, b + 4));
        tensors.push(f32_tensor(&format!("layers.{l}.self_attn.k_proj.bias"), kv_dim, 1, b + 5));
        tensors.push(f32_tensor(&format!("layers.{l}.self_attn.v_proj"), kv_dim, hidden, b + 6));
        tensors.push(f32_tensor(&format!("layers.{l}.self_attn.v_proj.bias"), kv_dim, 1, b + 7));
        tensors.push(f32_tensor(&format!("layers.{l}.self_attn.o_proj"), hidden, q_dim, b + 8));
        tensors.push(f32_tensor(&format!("layers.{l}.self_attn.o_proj.bias"), hidden, 1, b + 9));
        tensors.push(f32_tensor(&format!("layers.{l}.self_attn.sinks"), heads, 1, b + 10));
        tensors.push(f32_tensor(&format!("layers.{l}.post_attention_layernorm.weight"), hidden, 1, b + 11));
        tensors.push(f32_tensor(&format!("layers.{l}.mlp.router.weight"), experts, hidden, b + 12));
        tensors.push(f32_tensor(&format!("layers.{l}.mlp.router.bias"), experts, 1, b + 13));
        for e in 0..experts {
            tensors.push(f32_tensor(&format!("layers.{l}.mlp.experts.{e}.gate_up_proj"), 2 * inter, hidden, b + 100 + e));
            tensors.push(f32_tensor(&format!("layers.{l}.mlp.experts.{e}.gate_up_proj.bias"), 2 * inter, 1, b + 200 + e));
            tensors.push(f32_tensor(&format!("layers.{l}.mlp.experts.{e}.down_proj"), hidden, inter, b + 300 + e));
            tensors.push(f32_tensor(&format!("layers.{l}.mlp.experts.{e}.down_proj.bias"), hidden, 1, b + 400 + e));
        }
    }
    // names blob
    let mut names: Vec<u8> = Vec::new();
    let mut name_off: Vec<(u32, u32)> = Vec::new();
    for t in &tensors {
        name_off.push((names.len() as u32, t.name.len() as u32));
        names.extend_from_slice(t.name.as_bytes());
    }
    let dir_off = HEADER_LEN as u64;
    let dir_len = (tensors.len() * DIR_ENTRY_LEN) as u64;
    let mut buf: Vec<u8> = vec![0u8; HEADER_LEN];
    // blobs after header+dir+names, 64B aligned — compute in second pass by
    // first assembling with placeholder offsets then patching directory.
    let mut blobs: Vec<u8> = Vec::new();
    let mut entries: Vec<(u64, u64)> = Vec::new(); // (off,len) relative to blobs start (aligned)
    for t in &tensors {
        while blobs.len() % 64 != 0 {
            blobs.push(0);
        }
        let off = blobs.len() as u64;
        for v in &t.data {
            blobs.extend_from_slice(&v.to_le_bytes());
        }
        entries.push((off, (t.data.len() * 4) as u64));
    }
    let blobs_base = HEADER_LEN as u64 + dir_len + names.len() as u64;
    let pad = (64 - blobs_base % 64) % 64;
    buf.extend_from_slice(&vec![0u8; (dir_len + names.len() as u64 + pad) as usize]);
    buf.extend_from_slice(&blobs);
    // patch header fields
    let put_u32 = |buf: &mut Vec<u8>, off: usize, v: u32| buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    let put_u64 = |buf: &mut Vec<u8>, off: usize, v: u64| buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    let put_f32 = |buf: &mut Vec<u8>, off: usize, v: f32| buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    buf[0..8].copy_from_slice(b"PINTOSS\0");
    put_u32(&mut buf, 8, 1);
    put_u32(&mut buf, 12, HEADER_LEN as u32);
    put_u32(&mut buf, 16, 0);
    put_u32(&mut buf, 20, tensors.len() as u32);
    put_u64(&mut buf, 24, dir_off);
    put_u64(&mut buf, 32, dir_len);
    put_u64(&mut buf, 72, blobs_base + pad + blobs.len() as u64);
    put_u32(&mut buf, 80, hidden);
    put_u32(&mut buf, 84, inter);
    put_u32(&mut buf, 88, layers);
    put_u32(&mut buf, 92, experts);
    put_u32(&mut buf, 96, 1);
    put_u32(&mut buf, 100, vocab);
    put_u32(&mut buf, 104, heads);
    put_u32(&mut buf, 108, kvh);
    put_u32(&mut buf, 112, dim);
    put_u32(&mut buf, 116, 1024);
    put_u32(&mut buf, 120, 4); // sliding window tiny for test
    put_f32(&mut buf, 124, 150000.0);
    put_f32(&mut buf, 128, 1e-5);
    put_f32(&mut buf, 132, 7.0);
    put_f32(&mut buf, 136, 1.702);
    // directory entries
    for (i, t) in tensors.iter().enumerate() {
        let e = dir_off as usize + i * DIR_ENTRY_LEN;
        let (noff, nlen) = name_off[i];
        put_u32(&mut buf, e, noff);
        buf[e + 4..e + 6].copy_from_slice(&(nlen as u16).to_le_bytes());
        buf[e + 6] = KIND_F32;
        put_u32(&mut buf, e + 12, t.rows);
        put_u32(&mut buf, e + 16, t.cols);
        put_u64(&mut buf, e + 24, blobs_base + pad + entries[i].0);
        put_u64(&mut buf, e + 32, entries[i].1);
    }
    // names after directory entries
    let names_at = dir_off as usize + dir_len as usize;
    buf[names_at..names_at + names.len()].copy_from_slice(&names);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&buf).unwrap();
}

#[test]
fn tiny_forward_runs_and_resets() {
    let path = std::env::temp_dir().join("pintoss-tiny-test.pint");
    write_pint(&path);
    let model = PintFile::open(&path).expect("open tiny pint");
    assert_eq!(model.config.hidden, 32);
    assert_eq!(model.config.n_layer, 2);
    let mut engine = Engine::new(&model, KvQuant::Fp16, 1024);
    let logits1 = engine.step(3).expect("step1");
    assert_eq!(logits1.len(), 20);
    assert!(logits1.iter().all(|v| v.is_finite()));
    let next = argmax(&logits1);
    assert!(next < 20);
    let logits2 = engine.step(next).expect("step2");
    assert!(logits2.iter().all(|v| v.is_finite()));
    assert_ne!(logits1, logits2);
    assert_eq!(engine.position(), 2);
    engine.reset();
    assert_eq!(engine.position(), 0);
    let logits3 = engine.step(3).expect("step after reset");
    // deterministic: same as first step after reset (fp16 KV exact loss for these magnitudes may differ slightly; compare argmax)
    assert_eq!(argmax(&logits3), argmax(&logits1));
    std::fs::remove_file(&path).ok();
}
