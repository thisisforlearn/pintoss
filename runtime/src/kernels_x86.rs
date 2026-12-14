//! AVX2+FMA PQ matvec (x86_64) over a PRECONVERTED fp32 codebook.
//! Copyright © 2026 Vaibhav · GPL-3.0-only.
//! Preconverting [256,d] f16->f32 once per matvec (8k conversions) replaces
//! per-code widening inside the hot loop (millions) — and drops the F16C
//! requirement. Deferred reduction: 8 accumulator lanes by subvector offset.
#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
pub unsafe fn pq_matvec_avx2_f32(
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
        let mut acc = [_mm256_setzero_ps(); 8];
        let row_codes = &codes[r * n_sub..(r + 1) * n_sub];
        let mut tail = 0.0f32;
        for (j, &code) in row_codes.iter().enumerate() {
            let cb_ptr = codebook_f32.as_ptr().add(code as usize * sub_dim);
            let x_seg = x.as_ptr().add(j * sub_dim);
            let mut k = 0usize;
            let mut lane = 0usize;
            while k + 8 <= sub_dim {
                let cv = _mm256_loadu_ps(cb_ptr.add(k));
                let xv = _mm256_loadu_ps(x_seg.add(k));
                acc[lane] = _mm256_fmadd_ps(cv, xv, acc[lane]);
                lane = (lane + 1) & 7;
                k += 8;
            }
            while k < sub_dim {
                tail += *cb_ptr.add(k) * *x_seg.add(k);
                k += 1;
            }
        }
        let mut total = tail;
        for a in acc.iter() {
            let hi = _mm256_extractf128_ps(*a, 1);
            let lo = _mm256_castps256_ps128(*a);
            let s = _mm_add_ps(lo, hi);
            let sh = _mm_movehl_ps(s, s);
            let s2 = _mm_add_ps(s, sh);
            total += _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
        }
        out[r] = total * crate::kernels::f16_to_f32(rowscale_f16[r]);
    }
}
