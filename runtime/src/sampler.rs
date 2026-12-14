//! Sampling: greedy / temperature / top-k / min-p / top-p.
//! Copyright © 2026 Vaibhav · GPL-3.0-only.
//! Returns None on empty/all-non-finite logits (never fabricates token 0).

pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Sampling {
    pub temp: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temp: 0.7, top_p: 0.95, top_k: 40, min_p: 0.05, seed: 42 }
    }
}

pub fn sample(logits: &[f32], s: &Sampling, rng: &mut SplitMix64) -> Option<u32> {
    if logits.is_empty() {
        return None;
    }
    // +Inf ties: pick the first +Inf deterministically (temperature-free)
    if let Some(pos) = logits.iter().position(|l| l.is_infinite() && *l > 0.0) {
        return Some(pos as u32);
    }
    let finite_max = logits
        .iter()
        .cloned()
        .filter(|l| l.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !finite_max.is_finite() {
        return None; // all NaN / -Inf
    }
    let greedy = s.top_k == 1 || !s.temp.is_finite() || s.temp <= 0.0;
    if greedy {
        let mut best: Option<usize> = None;
        for (i, l) in logits.iter().enumerate() {
            if l.is_finite() && best.map(|b| *l > logits[b]).unwrap_or(true) {
                best = Some(i);
            }
        }
        return best.map(|b| b as u32);
    }
    let temp = s.temp.clamp(1e-4, 1e4);
    let top_p = s.top_p.clamp(0.0, 1.0);
    let min_p = s.min_p.clamp(0.0, 1.0);
    // softmax as (l - max)/temp: no overflow from scaling before subtraction
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, l)| l.is_finite())
        .map(|(i, l)| (i, ((l - finite_max) / temp).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| p).sum();
    if !(sum > 0.0 && sum.is_finite()) {
        return None;
    }
    for (_, p) in probs.iter_mut() {
        *p /= sum;
    }
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if s.top_k > 0 {
        probs.truncate(s.top_k as usize);
    }
    if min_p > 0.0 {
        if let Some(&(_, top)) = probs.first() {
            let floor = top * min_p;
            probs.retain(|(_, p)| *p >= floor);
        }
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut cut = probs.len();
        for (i, (_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cut = i + 1;
                break;
            }
        }
        probs.truncate(cut.max(1));
    }
    if probs.is_empty() {
        return None;
    }
    let total: f32 = probs.iter().map(|(_, p)| p).sum();
    let mut r = rng.next_f32() * total;
    for (idx, p) in &probs {
        r -= p;
        if r <= 0.0 {
            return Some(*idx as u32);
        }
    }
    probs.last().map(|(i, _)| *i as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_ignores_rng() {
        let s = Sampling { temp: 0.0, ..Default::default() };
        let mut rng = SplitMix64::new(1);
        assert_eq!(sample(&[0.0, 5.0, 1.0], &s, &mut rng), Some(1));
    }

    #[test]
    fn sampling_deterministic_with_seed() {
        let s = Sampling::default();
        let logits = vec![2.0, 1.0, 0.0, -1.0];
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..20 {
            assert_eq!(sample(&logits, &s, &mut a), sample(&logits, &s, &mut b));
        }
    }

    #[test]
    fn empty_and_nan_fail_closed() {
        let s = Sampling::default();
        let mut rng = SplitMix64::new(1);
        assert_eq!(sample(&[], &s, &mut rng), None);
        assert_eq!(sample(&[f32::NAN, f32::NAN], &s, &mut rng), None);
        assert_eq!(sample(&[f32::INFINITY, 0.0], &s, &mut rng), Some(0));
    }
}
