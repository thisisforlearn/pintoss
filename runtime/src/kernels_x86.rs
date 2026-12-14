//! AVX2+FMA PQ matvec (x86_64). Copyright © 2026 Vaibhav · GPL-3.0-only.
//! Requires AVX2 + FMA + F16C (checked by caller via feature detection).
#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use crate::kernels::f16_to_f32;

/// AVX2 PQ matvec. Accumulation differs from scalar only by fp32
/// reassociation inside subvectors (vector lanes sum at row end).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn pq_matvec_avx2(
    codes: &[u8],
    codebook_f16: &[u16],
    rowscale_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    sub_dim: usize,
) {
    let rows = out.len();
    let n_sub = x.len() / sub_dim;
    for r in 0..rows {
        let mut acc = _mm256_setzero_ps();
        let row_codes = &codes[r * n_sub..(r + 1) * n_sub];
        for (j, &code) in row_codes.iter().enumerate() {
            let cb_ptr = codebook_f16.as_ptr().add(code as usize * sub_dim);
            let x_seg = x.as_ptr().add(j * sub_dim);
            let mut k = 0usize;
            while k + 8 <= sub_dim {
                let cb8 = _mm256_cvtph_ps(_mm_loadu_si128(cb_ptr.add(k) as *const __m128i));
                let xv = _mm256_loadu_ps(x_seg.add(k));
                acc = _mm256_fmadd_ps(cb8, xv, acc);
                k += 8;
            }
            while k < sub_dim {
                let cbv = f16_to_f32(*cb_ptr.add(k)) * *x_seg.add(k);
                // fold scalar remainder into lane 0 of acc
                acc = _mm256_add_ps(acc, _mm256_setr_ps(cbv, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
                k += 1;
            }
        }
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehl_ps(sum128, sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_shuffle_ps(sums, sums, 1);
        let total = _mm_add_ss(sums, shuf2);
        let scale = f16_to_f32(rowscale_f16[r]);
        out[r] = _mm_cvtss_f32(total) * scale;
    }
}
