// SPDX-License-Identifier: AGPL-3.0-only
//! Physics model: min-entropy of one symbol from photon shot noise alone.
//!
//! A pixel at mean signal `S` DN above black, with conversion gain `g` DN/e⁻, collects
//! `K ~ Poisson(S / g)` photo-electrons. The ADC (after digital gain) quantizes onto a grid of
//! `step` DN. Everything else (read noise, the offset of the grid, fixed pattern) is treated as
//! known to the attacker, so the model takes the worst case over the grid offset `mu`:
//!
//! - single frame: `q = round((mu + g (K - S/g)) / step)`, distribution `p_q(mu)`;
//! - symbol: `d = q2 - q1` of the same pixel in two disjoint frames, encoded as its low `B` bits.
//!
//! The probability of the most likely symbol is the circular autocorrelation at 0 of `p` folded
//! mod `2^B`, i.e. `sum_a f_a^2` (Cauchy–Schwarz puts the maximum at 0), so
//! `h = -log2 max_mu sum_a f_a(mu)^2`. This matches the author's unpublished `cam_bound.py`
//! (exact Poisson, 64 offsets) when the fold is a no-op.

/// Offsets of the quantizer grid tried for the worst case.
pub const OFFSETS: usize = 64;

/// Min-entropy in bits of one difference symbol (see the module docs).
pub fn h_diff(signal_dn: f64, gain: f64, step: f64, symbol_bits: u32) -> f64 {
    let pmax = pmax_diff(signal_dn, gain, step, symbol_bits);
    if pmax >= 1.0 {
        0.0
    } else {
        -pmax.log2()
    }
}

fn pmax_diff(signal_dn: f64, gain: f64, step: f64, symbol_bits: u32) -> f64 {
    if !(signal_dn > 0.0 && gain > 0.0 && step > 0.0) {
        return 1.0;
    }
    let lam = signal_dn / gain;
    let spread = 12.0 * lam.sqrt() + 10.0;
    let k_lo = (lam - spread).floor().max(0.0) as u64;
    let k_hi = (lam + spread).ceil() as u64;
    // Poisson pmf over [k_lo, k_hi], started in log space (e^-lam underflows past ~745).
    let mut pmf = Vec::with_capacity((k_hi - k_lo + 1) as usize);
    let mut lp = k_lo as f64 * lam.ln() - lam - ln_gamma(k_lo as f64 + 1.0);
    for k in k_lo..=k_hi {
        if k > k_lo {
            lp += lam.ln() - (k as f64).ln();
        }
        pmf.push(lp.exp());
    }
    let modulus = 1i64 << symbol_bits.min(62);
    let mut fold: Vec<f64> = Vec::new();
    let mut worst = 0.0f64;
    for j in 0..OFFSETS {
        let mu = step * j as f64 / OFFSETS as f64;
        fold.clear();
        // q is non-decreasing in K: sum runs of equal q.
        let mut cur_q = i64::MIN;
        let mut acc = 0.0;
        let mut runs: Vec<(i64, f64)> = Vec::new();
        for (i, &p) in pmf.iter().enumerate() {
            let k = (k_lo + i as u64) as f64;
            let q = ((mu + gain * (k - lam)) / step).round() as i64;
            if q != cur_q {
                if cur_q != i64::MIN {
                    runs.push((cur_q, acc));
                }
                cur_q = q;
                acc = 0.0;
            }
            acc += p;
        }
        runs.push((cur_q, acc));
        let span = runs.last().map(|r| r.0).unwrap_or(0) - runs[0].0 + 1;
        let sum_sq = if span <= modulus {
            runs.iter().map(|r| r.1 * r.1).sum::<f64>()
        } else {
            fold.resize(modulus as usize, 0.0);
            for &(q, p) in &runs {
                fold[q.rem_euclid(modulus) as usize] += p;
            }
            fold.iter().map(|f| f * f).sum::<f64>()
        };
        worst = worst.max(sum_sq);
    }
    worst
}

/// Signal bins: bin 0 holds `S < 1` DN; bin `b >= 1` holds `S` in `[2^((b-1)/8), 2^(b/8))`.
pub(crate) const BINS_PER_OCTAVE: f64 = 8.0;
/// Enough bins for any 16-bit signal.
pub(crate) const NBINS: usize = 130;

pub(crate) fn bin_of(signal_dn: f64) -> usize {
    if signal_dn.is_nan() || signal_dn < 1.0 {
        0
    } else {
        ((BINS_PER_OCTAVE * signal_dn.log2()).floor() as usize + 1).min(NBINS - 1)
    }
}

/// Lower edge of bin `b` (0 for bin 0).
pub(crate) fn bin_lo(b: usize) -> f64 {
    if b == 0 {
        0.0
    } else {
        2f64.powf((b - 1) as f64 / BINS_PER_OCTAVE)
    }
}

/// Weighted least squares `y = intercept + slope * x` over `(x, y, weight)`. Returns
/// `(slope, intercept, slope standard error)`; the standard error holds when the weights are
/// the inverse variances of the `y`.
pub(crate) fn wls(points: &[(f64, f64, f64)]) -> Option<(f64, f64, f64)> {
    let w: f64 = points.iter().map(|p| p.2).sum();
    if points.len() < 2 || w <= 0.0 {
        return None;
    }
    let mx = points.iter().map(|p| p.2 * p.0).sum::<f64>() / w;
    let my = points.iter().map(|p| p.2 * p.1).sum::<f64>() / w;
    let sxx: f64 = points.iter().map(|p| p.2 * (p.0 - mx).powi(2)).sum();
    let sxy: f64 = points.iter().map(|p| p.2 * (p.0 - mx) * (p.1 - my)).sum();
    if sxx <= 0.0 {
        return None;
    }
    let slope = sxy / sxx;
    Some((slope, my - slope * mx, sxx.sqrt().recip()))
}

/// Lanczos ln Γ(x), x > 0.
pub(crate) fn ln_gamma(x: f64) -> f64 {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = G[0];
    let t = x + 7.5;
    for (i, g) in G.iter().enumerate().skip(1) {
        a += g / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Known answers from the author's exact-Poisson reference script (`cam_bound.py`, unpublished)
    /// (iPhone 17 red plane: g = 7.788 DN/e-, step = 14.3 DN). Dark rows use the dark current
    /// 6.287 e-/s from the exposure sweep; lit rows use lambda = S / g.
    #[test]
    fn matches_cam_bound_known_answers() {
        let (g, step) = (7.788, 14.3);
        for &(lam, want) in &[
            (0.209568, 0.055157),
            (3.143519, 1.680073),
            (6.287039, 2.166913),
        ] {
            let h = h_diff(lam * g, g, step, 16);
            assert!((h - want).abs() < 2e-4, "dark lambda {lam}: {h} vs {want}");
        }
        for &(s, want) in &[(100.0, 2.681476), (1000.0, 4.388485), (3000.0, 5.183777)] {
            let h = h_diff(s, g, step, 16);
            assert!((h - want).abs() < 2e-4, "lit S {s}: {h} vs {want}");
        }
    }

    /// The fold mod 2^B: never above B bits, and close to B once the spread is far wider.
    #[test]
    fn folding_caps_at_symbol_width() {
        let h = h_diff(60_000.0, 7.788, 1.0, 4);
        assert!(h <= 4.0 && h > 3.99, "{h}");
        assert!(h_diff(60_000.0, 7.788, 14.3, 8) < h_diff(60_000.0, 7.788, 14.3, 12));
    }
}
