//! pintoss-runtime CLI. Copyright © 2026 Vaibhav · GPL-3.0-only.
//! Subcommands: version | info | bench | chat | bench-kernel
//!   info  --model M.pint
//!   bench --model M.pint --gen 200 --prefill 512 --runs 1 --kv q4
//!   chat  --model M.pint --ctx 32768 --kv q4 [--greedy] [--max-new 512]

use std::io::{BufRead, Write};
use std::path::Path;
use std::time::Instant;

use pintoss_runtime::format::{PintFile, KIND_F32, KIND_PQ, KIND_Q8};
use pintoss_runtime::kv::{token_bytes_for, KvQuant};
use pintoss_runtime::model::{argmax, Engine};
use pintoss_runtime::sampler::{sample, Sampling, SplitMix64};
use pintoss_runtime::tokenizer::Tokenizer;

#[cfg(target_arch = "x86_64")]
fn has_neon() -> bool {
    false
}
#[cfg(target_arch = "aarch64")]
fn has_neon() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn has_neon() -> bool {
    false
}
#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}
#[cfg(not(target_arch = "x86_64"))]
fn has_avx2() -> bool {
    false
}

fn print_version() {
    println!("pintoss-runtime 0.1.0");
    println!("Copyright (C) 2026 Vaibhav · GPL-3.0-only · no warranty");
    println!(
        "target={} avx2={} neon={}",
        std::env::consts::ARCH,
        has_avx2(),
        has_neon()
    );
}

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}
fn arg_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

/// Parse-or-exit(1/2): invalid numbers are user errors, never silent defaults.
fn parse_usize_arg(args: &[String], flag: &str, default: usize) -> usize {
    match arg_value(args, flag) {
        None => default,
        Some(v) => v.parse().unwrap_or_else(|_| {
            eprintln!("error: {flag} expects a non-negative integer, got {v:?}");
            std::process::exit(2);
        }),
    }
}

fn parse_kv_arg(args: &[String]) -> KvQuant {
    let raw = arg_value(args, "--kv").unwrap_or_else(|| "q4".into());
    KvQuant::from_str(&raw).unwrap_or_else(|| {
        eprintln!("error: --kv must be q4|q8|fp16, got {raw:?}");
        std::process::exit(2);
    })
}

fn open_model(args: &[String]) -> PintFile {
    let path = arg_value(args, "--model").unwrap_or_else(|| {
        eprintln!("error: --model <file.pint> required");
        std::process::exit(2);
    });
    match PintFile::open(Path::new(&path)) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error opening {path}: {e}");
            std::process::exit(1);
        }
    }
}

fn cmd_info(args: &[String]) {
    let model = open_model(args);
    let cfg = &model.config;
    println!("pintoss model info");
    println!("Copyright (C) 2026 Vaibhav · GPL-3.0-only");
    println!("file_bytes: {}", model.total_bytes());
    println!(
        "config: hidden={} inter={} layers={} experts={} topk={} vocab={} heads={} kv_heads={} head_dim={} max_pos={} sliding={} eos={}",
        cfg.hidden, cfg.intermediate, cfg.n_layer, cfg.n_expert, cfg.topk, cfg.vocab,
        cfg.n_head, cfg.n_kv_head, cfg.head_dim, cfg.max_pos, cfg.sliding_window, cfg.eos_token_id
    );
    let (mut pq, mut q8, mut f32b) = (0u64, 0u64, 0u64);
    for t in &model.tensors {
        match t.kind {
            KIND_PQ => pq += t.data_len + t.aux_len + t.scale_len,
            KIND_Q8 => q8 += t.data_len + t.aux_len,
            KIND_F32 => f32b += t.data_len,
            _ => {}
        }
    }
    println!("tensors: {} (PQ {pq} B, Q8 {q8} B, F32 {f32b} B)", model.tensors.len());
    for (label, q) in [("q4", KvQuant::Q4), ("q8", KvQuant::Q8), ("fp16", KvQuant::Fp16)] {
        let tb = token_bytes_for(q, cfg.n_kv_head as usize, cfg.head_dim as usize);
        let n_full = (cfg.n_layer as usize) / 2;
        let n_swa = cfg.n_layer as usize - n_full;
        let peak = n_swa * cfg.sliding_window as usize * tb + n_full * 32768 * tb;
        println!("kv32k[{label}]: {} bytes ({:.1} MiB) at ctx=32768", peak, peak as f64 / 1048576.0);
        println!(
            "  est_total[{label}]: weights(mmap resident worst) {:.2} GiB + KV {:.2} GiB + workspace ~0.5 GiB",
            model.total_bytes() as f64 / 1e9,
            peak as f64 / 1e9
        );
    }
    if model.tok_len > 0 {
        println!("tokenizer: embedded TOK1 ({} bytes)", model.tok_len);
    } else {
        println!("tokenizer: MISSING (chat unavailable, bench still works)");
    }
    let m = model.manifest_json();
    if m.len() > 2 {
        println!("manifest: {}", &m[..m.len().min(2000)]);
    }
}

fn cmd_bench(args: &[String]) {
    let path = arg_value(args, "--model").unwrap_or_else(|| {
        eprintln!("error: --model required");
        std::process::exit(2);
    });
    let gen: usize = parse_usize_arg(args, "--gen", 200);
    let prefill_n: usize = parse_usize_arg(args, "--prefill", 512);
    let runs: usize = parse_usize_arg(args, "--runs", 1).max(1);
    let kv = parse_kv_arg(args);
    let ctx: usize = parse_usize_arg(args, "--ctx", 32768);
    let backend = if has_avx2() {
        "avx2"
    } else if has_neon() {
        "neon"
    } else {
        "scalar"
    };
    let mut decode_rates: Vec<f64> = Vec::new();
    for run in 1..=runs {
        let model = PintFile::open(Path::new(&path)).unwrap_or_else(|e| {
            eprintln!("error opening model: {e}");
            std::process::exit(1);
        });
        let vocab = model.config.vocab.max(2);
        let mut engine = Engine::new(&model, kv, ctx);
        println!(
            "{{\"ev\":\"run_start\",\"run\":{run},\"backend\":\"{backend}\",\"prefill\":{prefill_n},\"gen\":{gen}}}"
        );
        let t0 = Instant::now();
        let mut last = Vec::new();
        for i in 0..prefill_n {
            let tok = 1 + (i as u32 % (vocab - 1));
            last = match engine.step(tok) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("error: prefill step failed at token {i} (ctx {ctx} too small?): {e}");
                    std::process::exit(1);
                }
            };
        }
        let prefill_secs = t0.elapsed().as_secs_f64();
        println!(
            "{{\"ev\":\"prefill\",\"run\":{run},\"tokens\":{prefill_n},\"secs\":{:.3},\"tok_s\":{:.2}}}",
            prefill_secs,
            prefill_n as f64 / prefill_secs.max(1e-9)
        );
        let t1 = Instant::now();
        let mut next = argmax(&last);
        for _ in 0..gen {
            let logits = match engine.step(next) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("error: decode step failed (ctx {ctx} exhausted?): {e}");
                    std::process::exit(1);
                }
            };
            next = argmax(&logits);
        }
        let decode_secs = t1.elapsed().as_secs_f64();
        let rate = gen as f64 / decode_secs.max(1e-9);
        decode_rates.push(rate);
        println!(
            "{{\"ev\":\"decode\",\"run\":{run},\"backend\":\"{backend}\",\"tokens\":{gen},\"secs\":{:.3},\"tok_s\":{:.2},\"kv_bytes\":{}}}",
            decode_secs,
            rate,
            engine.cache().allocated_bytes()
        );
    }
    decode_rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = decode_rates.get(decode_rates.len() / 2).copied().unwrap_or(0.0);
    println!(
        "{{\"ev\":\"summary\",\"median_tok_s\":{:.2},\"min_tok_s\":{:.2},\"max_tok_s\":{:.2},\"runs\":{}}}",
        median,
        decode_rates.first().copied().unwrap_or(0.0),
        decode_rates.last().copied().unwrap_or(0.0),
        runs
    );
}

/// Build prompt token ids with template specials enabled but USER/HISTORY
/// text encoded plain-only, so user text can never forge Harmony roles
/// (`<|end|><|start|>system...` in a user message stays ordinary tokens).
fn build_prompt_ids(tokenizer: &Tokenizer, history: &[(String, String)], user: &str) -> Vec<u32> {
    fn turn(ids: &mut Vec<u32>, tok: &Tokenizer, role_head: &str, body: &str) {
        ids.extend(tok.encode(role_head));
        ids.extend(tok.encode_plain(body));
        ids.extend(tok.encode("<|end|>"));
    }
    let mut ids = Vec::new();
    turn(&mut ids, tokenizer, "<|start|>system<|message|>", "You are a concise, helpful assistant.");
    turn(&mut ids, tokenizer, "<|start|>developer<|message|>", "Reasoning effort: low");
    for (u, a) in history {
        turn(&mut ids, tokenizer, "<|start|>user<|message|>", u);
        turn(&mut ids, tokenizer, "<|start|>assistant<|channel|>final<|message|>", a);
    }
    turn(&mut ids, tokenizer, "<|start|>user<|message|>", user);
    ids.extend(tokenizer.encode("<|start|>assistant"));
    ids
}

/// Emit the longest complete-UTF-8 prefix of `pending` to stdout+answer,
/// keeping any partial trailing codepoint buffered for the next token.
fn emit_complete_utf8(pending: &mut Vec<u8>, answer: &mut String) {
    loop {
        if pending.is_empty() {
            return;
        }
        match std::str::from_utf8(pending) {
            Ok(s) => {
                print!("{s}");
                answer.push_str(s);
                pending.clear();
                return;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let s = std::str::from_utf8(&pending[..valid]).unwrap().to_string();
                    print!("{s}");
                    answer.push_str(&s);
                    pending.drain(..valid);
                    continue;
                }
                match e.error_len() {
                    Some(n) => {
                        // genuinely invalid byte sequence: emit replacement, drop it
                        print!("\u{fffd}");
                        answer.push('\u{fffd}');
                        pending.drain(..n.min(pending.len()));
                        continue;
                    }
                    None => return, // incomplete trailing codepoint: wait for more bytes
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_turn(
    engine: &mut Engine,
    tokenizer: &Tokenizer,
    logits: &mut Vec<f32>,
    sampling: &Sampling,
    rng: &mut SplitMix64,
    max_new: usize,
    eos: u32,
    channel_id: Option<u32>,
    message_id: Option<u32>,
    call_id: u32,
    end_id: Option<u32>,
    return_id: Option<u32>,
) -> String {
    #[derive(PartialEq)]
    enum Mode {
        Header,
        ChannelName,
        Final,
        Hidden,
    }
    let mut mode = Mode::Header;
    let mut channel_name = String::new();
    let mut answer = String::new();
    let mut pending: Vec<u8> = Vec::new();
    for _ in 0..max_new {
        let id = match sample(logits, sampling, rng) {
            Some(v) => v,
            None => {
                eprintln!("\n[pintoss] sampling failed (non-finite logits); stopping turn");
                break;
            }
        };
        if id == eos || Some(id) == end_id || Some(id) == return_id {
            break;
        }
        if id == call_id {
            eprintln!("\n[pintoss] tool call requested (unsupported in v1; stopping)");
            break;
        }
        if Some(id) == channel_id {
            mode = Mode::ChannelName;
            channel_name.clear();
        } else if Some(id) == message_id {
            mode = if channel_name.trim().eq_ignore_ascii_case("final") {
                Mode::Final
            } else {
                Mode::Hidden
            };
        } else {
            let piece = tokenizer.decode(&[id]);
            match mode {
                Mode::ChannelName => channel_name.push_str(&String::from_utf8_lossy(&piece)),
                Mode::Final => {
                    pending.extend_from_slice(&piece);
                    emit_complete_utf8(&mut pending, &mut answer);
                    let _ = std::io::stdout().flush();
                }
                _ => {}
            }
        }
        match engine.step(id) {
            Ok(l) => *logits = l,
            Err(e) => {
                eprintln!("\n[pintoss] generation stopped: {e}");
                break;
            }
        }
    }
    if !pending.is_empty() {
        let tail = String::from_utf8_lossy(&pending).to_string();
        print!("{tail}");
        answer.push_str(&tail);
    }
    answer
}

fn cmd_ppl(args: &[String]) {
    let path = arg_value(args, "--model").unwrap_or_else(|| {
        eprintln!("error: --model required");
        std::process::exit(2);
    });
    let chunk_ctx: usize = parse_usize_arg(args, "--ctx", 1024).max(1);
    let kv = KvQuant::from_str(&arg_value(args, "--kv").unwrap_or_else(|| "fp16".into())).unwrap_or_else(|| {
        eprintln!("error: --kv must be fp16|q8|q4");
        std::process::exit(2);
    });
    let model = PintFile::open(Path::new(&path)).unwrap_or_else(|e| {
        eprintln!("error opening model: {e}");
        std::process::exit(1);
    });
    let tokens: Vec<u32> = if let Some(ids) = arg_value(args, "--token-ids") {
        ids.split(',')
            .map(|s| s.trim().parse::<u32>())
            .collect::<Result<Vec<u32>, _>>()
            .unwrap_or_else(|_| {
                eprintln!("error: --token-ids expects comma-separated u32s");
                std::process::exit(2);
            })
    } else if let Some(text_path) = arg_value(args, "--text-file") {
        if model.tok_len == 0 {
            eprintln!("error: model has no embedded tokenizer; use --token-ids");
            std::process::exit(1);
        }
        let tok_section = model.slice(model.tok_off, model.tok_len).to_vec();
        let tokenizer = Tokenizer::from_section(&tok_section).unwrap_or_else(|e| {
            eprintln!("tokenizer error: {e}");
            std::process::exit(1);
        });
        let text = std::fs::read_to_string(&text_path).unwrap_or_else(|e| {
            eprintln!("error reading text file: {e}");
            std::process::exit(1);
        });
        tokenizer.encode(&text)
    } else {
        eprintln!("error: --text-file <txt> or --token-ids <csv> required");
        std::process::exit(2);
    };
    if tokens.len() < 2 {
        eprintln!("error: need at least 2 tokens to score");
        std::process::exit(2);
    }
    let mut engine = Engine::new(&model, kv, chunk_ctx);
    let mut nll = 0.0f64;
    let mut scored = 0usize;
    let mut chunks = 0usize;
    for chunk in tokens.chunks(chunk_ctx) {
        if chunk.len() < 2 {
            continue;
        }
        chunks += 1;
        engine.reset();
        let mut prev: Option<Vec<f32>> = None;
        for &tok in chunk {
            let logits = match engine.step(tok) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("error: step failed: {e}");
                    std::process::exit(1);
                }
            };
            if let Some(prev_logits) = &prev {
                let m = prev_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = m as f64 + prev_logits.iter().map(|l| ((l - m) as f64).exp()).sum::<f64>().ln();
                nll -= prev_logits[tok as usize] as f64 - lse;
                scored += 1;
            }
            prev = Some(logits);
        }
    }
    let ppl = (nll / scored.max(1) as f64).exp();
    println!("{{\"ppl\":{ppl:.4},\"tokens_scored\":{scored},\"chunks\":{chunks},\"ctx\":{chunk_ctx}}}");
}

fn cmd_chat(args: &[String]) {
    let path = arg_value(args, "--model").unwrap_or_else(|| {
        eprintln!("error: --model required");
        std::process::exit(2);
    });
    let ctx: usize = parse_usize_arg(args, "--ctx", 32768);
    let max_new: usize = parse_usize_arg(args, "--max-new", 512);
    let kv = parse_kv_arg(args);
    let greedy = arg_flag(args, "--greedy");
    let sampling = if greedy {
        Sampling { temp: 0.0, top_p: 1.0, top_k: 1, min_p: 0.0, seed: 42 }
    } else {
        Sampling::default()
    };
    let model = PintFile::open(Path::new(&path)).unwrap_or_else(|e| {
        eprintln!("error opening model: {e}");
        std::process::exit(1);
    });
    if model.tok_len == 0 {
        eprintln!("error: model has no embedded tokenizer (TOK1); cannot chat");
        std::process::exit(1);
    }
    let tok_section = model.slice(model.tok_off, model.tok_len).to_vec();
    let tokenizer = Tokenizer::from_section(&tok_section).unwrap_or_else(|e| {
        eprintln!("tokenizer error: {e}");
        std::process::exit(1);
    });
    let eos = model.config.eos_token_id;
    let channel_id = tokenizer.special_id(b"<|channel|>");
    let message_id = tokenizer.special_id(b"<|message|>");
    let call_id = tokenizer.special_id(b"<|call|>").unwrap_or(u32::MAX);
    let end_id = tokenizer.special_id(b"<|end|>");
    let return_id = tokenizer.special_id(b"<|return|>");
    if end_id.is_none() || return_id.is_none() {
        eprintln!("[pintoss] warning: tokenizer lacks <|end|>/<|return|> stop tokens; relying on EOS only");
    }
    if channel_id.is_none() || message_id.is_none() {
        eprintln!("error: tokenizer lacks Harmony <|channel|>/<|message|> specials; cannot chat");
        std::process::exit(1);
    }
    if ctx == 0 || (model.config.max_pos > 0 && ctx > model.config.max_pos as usize) {
        eprintln!(
            "error: --ctx {ctx} out of range (1..={})",
            model.config.max_pos
        );
        std::process::exit(2);
    }
    let once_text = arg_value(args, "--once");
    if once_text.is_none() {
        println!("pintoss chat — ctx {ctx}, kv {:?}, greedy={greedy}. Type 'exit' to quit.", kv);
    }
    let stdin = std::io::stdin();
    let mut history: Vec<(String, String)> = Vec::new();
    let mut rng = SplitMix64::new(sampling.seed);
    let mut lines_iter: Box<dyn Iterator<Item = Result<String, std::io::Error>> + '_> = match &once_text {
        Some(t) => Box::new(std::iter::once(Ok(t.clone()))),
        None => Box::new(stdin.lock().lines()),
    };
    for line in &mut lines_iter {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[pintoss] stdin read error (invalid UTF-8?): {e}");
                break;
            }
        };
        let user = line.trim().to_string();
        if user.is_empty() {
            continue;
        }
        if once_text.is_none() && (user == "exit" || user == "quit") {
            break;
        }
        // rebuild + truncate oldest complete turns until it fits (never the current turn)
        let mut prompt_ids = build_prompt_ids(&tokenizer, &history, &user);
        while prompt_ids.len().saturating_add(max_new) > ctx && !history.is_empty() {
            history.remove(0);
            eprintln!("[pintoss] context budget: dropped oldest turn");
            prompt_ids = build_prompt_ids(&tokenizer, &history, &user);
        }
        if prompt_ids.len() >= ctx {
            eprintln!("[pintoss] error: user message alone exceeds ctx {ctx} ({} tokens)", prompt_ids.len());
            continue;
        }
        let effective_max_new = max_new.min(ctx - prompt_ids.len());
        let mut engine = Engine::new(&model, kv, ctx);
        let mut logits = match engine.prefill(&prompt_ids) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[pintoss] prefill failed: {e}");
                continue;
            }
        };
        let answer = generate_turn(
            &mut engine,
            &tokenizer,
            &mut logits,
            &sampling,
            &mut rng,
            effective_max_new,
            eos,
            channel_id,
            message_id,
            call_id,
            end_id,
            return_id,
        );
        println!();
        history.push((user, answer.trim().to_string()));
        if once_text.is_some() {
            break;
        }
    }
}

fn bench_kernel() {
    use pintoss_runtime::kernels::{f32_to_f16, pq_matvec, pq_matvec_scalar};
    let (rows, cols, d) = (2880usize, 2880usize, 32usize);
    let n_sub = cols / d;
    let mut seed = 0x12345678u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32) / u32::MAX as f32 - 0.5
    };
    let codes: Vec<u8> = (0..rows * n_sub).map(|i| (i % 251) as u8).collect();
    let cb: Vec<u16> = (0..256 * d).map(|_| f32_to_f16(rnd())).collect();
    let scales: Vec<u16> = (0..rows).map(|_| f32_to_f16(0.5)).collect();
    let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();
    let mut out = vec![0.0f32; rows];
    let iters = 20;
    let t = Instant::now();
    for _ in 0..iters {
        pq_matvec(&codes, &cb, &scales, &x, &mut out, d);
    }
    let secs = t.elapsed().as_secs_f64();
    let macs = rows as f64 * cols as f64 * iters as f64;
    println!(
        "pq_matvec dispatch: {:.2} GMAC/s ({:.3}s, checksum {:.4})",
        macs / secs / 1e9,
        secs,
        out.iter().sum::<f32>()
    );
    let t = Instant::now();
    for _ in 0..iters {
        pq_matvec_scalar(&codes, &cb, &scales, &x, &mut out, d);
    }
    let secs = t.elapsed().as_secs_f64();
    println!(
        "pq_matvec scalar:   {:.2} GMAC/s ({:.3}s, checksum {:.4})",
        macs / secs / 1e9,
        secs,
        out.iter().sum::<f32>()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("version") => print_version(),
        Some("info") => cmd_info(&args),
        Some("bench") => cmd_bench(&args),
        Some("chat") => cmd_chat(&args),
        Some("ppl") => cmd_ppl(&args),
        Some("bench-kernel") => bench_kernel(),
        _ => {
            eprintln!("usage: pintoss-runtime <version|info|bench|chat|ppl|bench-kernel> [options]");
            eprintln!("  chat  --model M.pint --ctx 32768 --kv q4 [--greedy] [--max-new 512] [--once \"...\"]");
            eprintln!("  ppl   --model M.pint --text-file f.txt|--token-ids 1,2,3 [--ctx 1024] [--kv fp16]");
            eprintln!("  bench --model M.pint --gen 200 --prefill 512 --runs 1 --kv q4");
            std::process::exit(2);
        }
    }
}
