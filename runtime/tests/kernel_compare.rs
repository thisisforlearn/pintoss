use pintoss_runtime::kernels::{f32_to_f16, pq_matvec, pq_matvec_scalar};

fn make_data(rows: usize, cols: usize, d: usize) -> (Vec<u8>, Vec<u16>, Vec<u16>, Vec<f32>) {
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
    (codes, cb, scales, x)
}

#[test]
fn dispatch_matches_scalar() {
    for (rows, cols, d) in [(1usize, 64usize, 16usize), (8, 256, 32), (37, 2880, 32), (64, 2880, 16)] {
        let (codes, cb, scales, x) = make_data(rows, cols, d);
        let mut a = vec![0.0f32; rows];
        let mut b = vec![0.0f32; rows];
        pq_matvec_scalar(&codes, &cb, &scales, &x, &mut a, d);
        pq_matvec(&codes, &cb, &scales, &x, &mut b, d);
        for r in 0..rows {
            let tol = 1e-3 * (1.0 + a[r].abs());
            assert!(
                (a[r] - b[r]).abs() <= tol,
                "rows={rows} cols={cols} d={d} row {r}: scalar={} dispatch={}",
                a[r], b[r]
            );
        }
    }
}
