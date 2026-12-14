//! NEON PQ matvec (aarch64). Copyright © 2026 Vaibhav · GPL-3.0-only.
//!
//! Deferred reduction: eight independent FMA accumulator chains keyed by
//! within-subvector position hide FMA latency; one horizontal sum per row.
//! NOTE: stable rustc marks the fp16 NEON intrinsics (vld1q_f16/vcvt_f32_f16)
//! unstable (`stdarch_neon_f16`), so codebook halves are widened scalarly
//! into a 4-lane stack buffer and the FMA itself runs on NEON lanes. This
//! compiles on stable Termux rustc today; revisit if/when f16 NEON stabilizes.
#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;

use crate::kernels::f16_to_f32;

pub unsafe fn pq_matvec_neon(
    codes: &[u8],
    codebook_f16: &[u16],
    rowscale_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    sub_dim: usize,
) {
    let rows = out.len();
    let n_sub = x.len() / sub_dim;
    debug_assert!(sub_dim <= 32);
    let mut cb4 = [0.0f32; 4];
    for r in 0..rows {
        let mut acc = [vdupq_n_f32(0.0); 8];
        let row_codes = &codes[r * n_sub..(r + 1) * n_sub];
        for (j, &code) in row_codes.iter().enumerate() {
            let cb_ptr = codebook_f16.as_ptr().add(code as usize * sub_dim);
            let x_seg = x.as_ptr().add(j * sub_dim);
            let mut k = 0usize;
            let mut lane = 0usize;
            while k + 4 <= sub_dim {
                for t in 0..4 {
                    cb4[t] = f16_to_f32(*cb_ptr.add(k + t));
                }
                let cv = vld1q_f32(cb4.as_ptr());
                let xv = vld1q_f32(x_seg.add(k));
                acc[lane] = vfmaq_f32(acc[lane], cv, xv);
                lane += 1;
                k += 4;
            }
            let mut tail = 0.0f32;
            while k < sub_dim {
                tail += f16_to_f32(*cb_ptr.add(k)) * *x_seg.add(k);
                k += 1;
            }
            if tail != 0.0 {
                acc[0] = vaddq_f32(acc[0], vdupq_n_f32(tail));
            }
        }
        let mut total = 0.0f32;
        for a in acc.iter() {
            total += vaddvq_f32(*a);
        }
        out[r] = total * f16_to_f32(rowscale_f16[r]);
    }
}
