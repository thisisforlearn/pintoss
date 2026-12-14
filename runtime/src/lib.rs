//! pintoss runtime library. Copyright © 2026 Vaibhav · GPL-3.0-only.
//! Custom GPT-OSS-20B inference for Android Termux / Windows / Linux:
//! .pint PQ checkpoints, NEON/AVX2 kernels, quantized 32k KV cache.

pub mod format;
pub mod kernels;
pub mod kv;
pub mod model;
pub mod sampler;
pub mod tokenizer;
#[cfg(target_arch = "x86_64")]
pub mod kernels_x86;
#[cfg(target_arch = "aarch64")]
pub mod kernels_arm;
