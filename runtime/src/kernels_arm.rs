//! NEON PQ matvec (aarch64) over a PRECONVERTED fp32 codebook.
//! Copyright © 2026 Vaibhav · GPL-3.0-only.
//! Stable-rustc path: no unstable f16 NEON intrinsics needed because the
//! caller preconverted the codebook to fp32 once per matvec. Deferred
//! reduction with eight FMA accumulator chains by subvector offset.
#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;

pub unsafe fn pq_matvec_neon_f32(
    codes: &[u8],
    codebook_f32: &[f32],
    rowscale_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    sub_dim: usize,
) {
    let rows = out.len();
    let n_sub = x.len() / sub_dim;
    debug_assert!(sub_dim <= 32);
    for r in 0..rows {
        let mut acc = [vdupq_n_f32(0.0); 8];
        let row_codes = &codes[r * n_sub..(r + 1) * n_sub];
        let mut tail = 0.0f32;
        for (j, &code) in row_codes.iter().enumerate() {
            let cb_ptr = codebook_f32.as_ptr().add(code as usize * sub_dim);
            let x_seg = x.as_ptr().add(j * sub_dim);
            let mut k = 0usize;
            let mut lane = 0usize;
            while k + 4 <= sub_dim {
                let cv = vld1q_f32(cb_ptr.add(k));
                let xv = vld1q_f32(x_seg.add(k));
                acc[lane] = vfmaq_f32(acc[lane], cv, xv);
                lane = (lane + 1) & 7;
                k += 4;
            }
            while k < sub_dim {
                tail += *cb_ptr.add(k) * *x_seg.add(k);
                k += 1;
            }
        }
        let mut total = tail;
        for a in acc.iter() {
            total += vaddvq_f32(*a);
        }
        out[r] = total * crate::kernels::f16_to_f32(rowscale_f16[r]);
    }
}
