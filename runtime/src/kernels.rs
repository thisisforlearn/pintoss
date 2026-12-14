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

/// Dispatch: AVX2 on x86_64, NEON on aarch64, scalar everywhere else.
/// All paths implement identical math (fp32 accumulation order may differ
/// within a subvector; documented tolerance in tests).
pub fn pq_matvec(
    codes: &[u8],
    codebook_f16: &[u16],
    rowscale_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    sub_dim: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            unsafe {
                return crate::kernels_x86::pq_matvec_avx2(
                    codes, codebook_f16, rowscale_f16, x, out, sub_dim,
                );
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if sub_dim <= 32 && std::arch::is_aarch64_feature_detected!("neon") {
            unsafe {
                return crate::kernels_arm::pq_matvec_neon(
                    codes, codebook_f16, rowscale_f16, x, out, sub_dim,
                );
            }
        }
    }
    pq_matvec_scalar(codes, codebook_f16, rowscale_f16, x, out, sub_dim)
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
