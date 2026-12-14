//! PQ matvec kernels. Copyright © 2026 Vaibhav · GPL-3.0-only.
//!
//! Format per matrix W[out, in] (in divisible by sub_dim d):
//!   codes:    u8 [out, in/d]        — codebook index per subvector
//!   codebook: f16 [256, d]          — centroids for row-normalized weights
//!   rowscale: f16 [out]             — per-row RMS scale
//!   y[r] = rowscale[r] * sum_j dot(codebook[codes[r,j]], x[j*d..(j+1)*d])
//!
//! Scalar semantics are the reference. AVX2 (x86_64) and NEON (aarch64)
//! fast paths must match within fp32 reassociation tolerance; both are
//! resolved at runtime (no recompilation per device).

/// Decode an IEEE half float (stored little-endian in .pint files) to f32.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as u32;
    let bits: u32 = if exp == 0 {
        // subnormal half: value = frac * 2^-24 (computed arithmetically;
        // bit-normalization here previously produced garbage exponents)
        let v = frac as f32 * (1.0 / 16_777_216.0);
        let v = if sign == 1 { -v } else { v };
        return v;
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x7fffff;
    if exp >= 31 {
        return sign | 0x7c00 | if frac != 0 { 0x200 } else { 0 };
    }
    if exp <= 0 {
        // subnormal: round-to-nearest-even multiple of 2^-24 (may round up to min normal)
        let scaled = x.abs() * 16_777_216.0;
        let floor = scaled.floor();
        let diff = scaled - floor;
        let mut units = floor;
        if diff > 0.5 || (diff == 0.5 && (floor as u64) % 2 == 1) {
            units += 1.0;
        }
        if units <= 0.0 {
            return sign;
        }
        let half = units as u16;
        return sign | half.min(0x03ff + if units >= 1024.0 { 1 } else { 0 });
    }
    // round-to-nearest-even on the truncated mantissa, with carry into exp
    let mut exp = exp;
    let mut frac = frac + 0x0fff + ((frac >> 13) & 1);
    if frac > 0x7fffff {
        frac = 0;
        exp += 1;
        if exp >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
}

/// Reference scalar PQ matvec. `codebook_f16` is [256 * d] half floats,
/// `rowscale_f16` is [out] half floats.
pub fn pq_matvec_scalar(
    codes: &[u8],
    codebook_f16: &[u16],
    rowscale_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    sub_dim: usize,
) {
    let rows = out.len();
    let n_sub = x.len() / sub_dim;
    debug_assert_eq!(codes.len(), rows * n_sub);
    debug_assert_eq!(codebook_f16.len(), 256 * sub_dim);
    for r in 0..rows {
        let mut acc = 0.0f32;
        let row_codes = &codes[r * n_sub..(r + 1) * n_sub];
        for (j, &code) in row_codes.iter().enumerate() {
            let cb = &codebook_f16[code as usize * sub_dim..(code as usize + 1) * sub_dim];
            let seg = &x[j * sub_dim..(j + 1) * sub_dim];
            let mut dot = 0.0f32;
            for k in 0..sub_dim {
                dot += f16_to_f32(cb[k]) * seg[k];
            }
            acc += dot;
        }
        out[r] = acc * f16_to_f32(rowscale_f16[r]);
    }
}

#[derive(Clone, Copy, PartialEq)]
#[allow(dead_code)] // variants are arch-gated at construction sites
enum KernelKind {
    Avx2,
    Neon,
    ScalarF32,
}

fn select_kind(sub_dim: usize) -> KernelKind {
    let _ = sub_dim; // used only on aarch64 below
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return KernelKind::Avx2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if sub_dim <= 32 && std::arch::is_aarch64_feature_detected!("neon") {
            return KernelKind::Neon;
        }
    }
    KernelKind::ScalarF32
}

fn pq_rows_scalar_f32(
    codes: &[u8],
    codebook_f32: &[f32],
    rowscale_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    sub_dim: usize,
) {
    let rows = out.len();
    let n_sub = x.len() / sub_dim;
    for r in 0..rows {
        let mut acc = 0.0f32;
        let row_codes = &codes[r * n_sub..(r + 1) * n_sub];
        for (j, &code) in row_codes.iter().enumerate() {
            let cb = &codebook_f32[code as usize * sub_dim..(code as usize + 1) * sub_dim];
            let seg = &x[j * sub_dim..(j + 1) * sub_dim];
            let mut dot = 0.0f32;
            for k in 0..sub_dim {
                dot += cb[k] * seg[k];
            }
            acc += dot;
        }
        out[r] = acc * f16_to_f32(rowscale_f16[r]);
    }
}

fn pq_rows(
    kind: KernelKind,
    codes: &[u8],
    codebook_f32: &[f32],
    rowscale_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    sub_dim: usize,
) {
    match kind {
        #[cfg(target_arch = "x86_64")]
        KernelKind::Avx2 => unsafe {
            crate::kernels_x86::pq_matvec_avx2_f32(codes, codebook_f32, rowscale_f16, x, out, sub_dim)
        },
        #[cfg(target_arch = "aarch64")]
        KernelKind::Neon => unsafe {
            crate::kernels_arm::pq_matvec_neon_f32(codes, codebook_f32, rowscale_f16, x, out, sub_dim)
        },
        _ => pq_rows_scalar_f32(codes, codebook_f32, rowscale_f16, x, out, sub_dim),
    }
}

static PARALLEL_GUARD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn thread_budget(rows: usize, macs: usize) -> usize {
    if let Ok(v) = std::env::var("PQ_THREADS") {
        if let Ok(n) = v.parse::<usize>() {
            return n.clamp(1, 16);
        }
    }
    let par = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let cap = if cfg!(target_os = "android") { 4 } else { 8 };
    par.min(cap).min((rows / 512).max(1)).min((macs / (1 << 20)).max(1))
}

/// PQ matvec with the codebook preconverted f16->f32 ONCE per call (256*d
/// conversions instead of rows*n_sub*d), SIMD kernel selection, and
/// row-parallel threading for large matrices. Accumulation order differs
/// from the scalar reference only by fp32 reassociation (tolerance-tested).
pub fn pq_matvec(
    codes: &[u8],
    codebook_f16: &[u16],
    rowscale_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    sub_dim: usize,
) {
    let cb_f32: Vec<f32> = codebook_f16.iter().map(|&h| f16_to_f32(h)).collect();
    let kind = select_kind(sub_dim);
    let rows = out.len();
    let macs = rows.saturating_mul(x.len());
    let threads = if rows >= 1024 && macs >= (1 << 21) {
        thread_budget(rows, macs)
    } else {
        1
    };
    if threads < 2 {
        return pq_rows(kind, codes, &cb_f32, rowscale_f16, x, out, sub_dim);
    }
    // anti-nesting: only the outermost parallel call spawns workers
    if PARALLEL_GUARD
        .compare_exchange(0, 1, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst)
        .is_err()
    {
        return pq_rows(kind, codes, &cb_f32, rowscale_f16, x, out, sub_dim);
    }
    let n_sub = x.len() / sub_dim;
    let chunk_rows = ((rows + threads - 1) / threads).next_multiple_of(16).max(16);
    let cb_ref: &[f32] = &cb_f32;
    std::thread::scope(|scope| {
        for ((c, o), sc) in codes
            .chunks(chunk_rows * n_sub)
            .zip(out.chunks_mut(chunk_rows))
            .zip(rowscale_f16.chunks(chunk_rows))
        {
            scope.spawn(move || pq_rows(kind, c, cb_ref, sc, x, o, sub_dim));
        }
    });
    PARALLEL_GUARD.store(0, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(v: &[f32]) -> Vec<u16> {
        v.iter().map(|&x| f32_to_f16(x)).collect()
    }

    #[test]
    fn f16_roundtrip() {
        for v in [0.0f32, 1.0, -2.5, 0.1, 100.0, -0.001] {
            let back = f16_to_f32(f32_to_f16(v));
            assert!((back - v).abs() < 0.01 * (1.0 + v.abs()), "{v} -> {back}");
        }
    }

    #[test]
    fn scalar_matvec_matches_manual() {
        // d=2, codebook[1]=[1,0], codebook[2]=[0,2], rest zero.
        let d = 2usize;
        let mut cb = vec![0.0f32; 256 * d];
        cb[1 * d] = 1.0;
        cb[2 * d + 1] = 2.0;
        let cb16 = enc(&cb);
        let codes = vec![1u8, 2u8]; // one row: [1,0] . [3,4]=3 ; [0,2] . [5,6]=12 ; sum=15
        let scales = enc(&[2.0]);
        let x = vec![3.0, 4.0, 5.0, 6.0];
        let mut out = vec![0.0f32; 1];
        pq_matvec_scalar(&codes, &cb16, &scales, &x, &mut out, d);
        assert!((out[0] - 30.0).abs() < 1e-4, "got {}", out[0]);
        // dispatched path must agree
        let mut out2 = vec![0.0f32; 1];
        pq_matvec(&codes, &cb16, &scales, &x, &mut out2, d);
        assert!((out2[0] - 30.0).abs() < 1e-3, "got {}", out2[0]);
    }
}
