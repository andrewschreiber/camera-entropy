//! Health tests and their typed failure events.
//!
//! - SP 800-90B §4.4.1 repetition count test: cutoff `C = 1 + ceil(20 / H)` (alpha = 2^-20).
//! - SP 800-90B §4.4.2 adaptive proportion test: window `W = 512`, cutoff = smallest `c` with
//!   `P[Binom(W, 2^-H) >= c] <= 2^-20`. Matches Table 2 of the standard.
//! - Photon-transfer slope, Fano factor, digital-gain comb and frame-duplicate checks are run by
//!   the generator; their failure events are defined here.

/// `-log2(alpha)` for both 90B tests.
pub const ALPHA_LOG2: f64 = 20.0;
/// 90B adaptive proportion window for non-binary samples.
pub const APT_WINDOW: usize = 512;

/// Repetition count cutoff for per-symbol min-entropy `h`.
pub fn rct_cutoff(h: f64) -> usize {
    1 + (ALPHA_LOG2 / h).ceil() as usize
}

/// Adaptive proportion cutoff for per-symbol min-entropy `h` and window `w`.
pub fn apt_cutoff(h: f64, w: usize) -> usize {
    let p = 2f64.powf(-h);
    let ln_alpha = -ALPHA_LOG2 * std::f64::consts::LN_2;
    let ln_w1 = crate::model::ln_gamma(w as f64 + 1.0);
    let lpmf = |k: usize| {
        ln_w1
            - crate::model::ln_gamma(k as f64 + 1.0)
            - crate::model::ln_gamma((w - k) as f64 + 1.0)
            + k as f64 * p.ln()
            + (w - k) as f64 * (1.0 - p).ln()
    };
    let mut tail = f64::NEG_INFINITY;
    for k in (0..=w).rev() {
        let l = lpmf(k);
        tail = if tail == f64::NEG_INFINITY {
            l
        } else {
            let m = tail.max(l);
            m + ((tail - m).exp() + (l - m).exp()).ln()
        };
        if tail > ln_alpha {
            return (k + 1).min(w);
        }
    }
    w
}

/// Longest run of identical consecutive symbols, if it reaches `cutoff`.
pub fn repetition_count<T: PartialEq>(symbols: &[T], cutoff: usize) -> Option<usize> {
    let mut run = 1usize;
    let mut worst = 0usize;
    for i in 1..symbols.len() {
        if symbols[i] == symbols[i - 1] {
            run += 1;
        } else {
            run = 1;
        }
        worst = worst.max(run);
    }
    (worst >= cutoff).then_some(worst)
}

/// Highest count of a window's first symbol over non-overlapping windows, if it reaches
/// `cutoff`. A trailing partial window is not tested.
pub fn adaptive_proportion<T: PartialEq>(symbols: &[T], w: usize, cutoff: usize) -> Option<usize> {
    let worst = symbols
        .chunks_exact(w)
        .map(|win| win.iter().filter(|&s| *s == win[0]).count())
        .max()
        .unwrap_or(0);
    (worst >= cutoff).then_some(worst)
}

/// Spacing of the digital-gain comb from sorted `(code, count)` pairs: 1.0 when occupied codes
/// are dense, the mean tooth spacing when they sit on a comb, `None` with fewer than two
/// occupied codes. Codes with a count below 1 % of the highest count are ignored.
pub fn estimate_step(hist: &[(u16, u32)]) -> Option<f64> {
    let maxc = hist.iter().map(|h| h.1).max()?;
    let thr = (maxc / 100).max(2);
    let occ: Vec<u16> = hist.iter().filter(|h| h.1 >= thr).map(|h| h.0).collect();
    if occ.len() < 2 {
        return None;
    }
    let mut gaps: Vec<u16> = occ.windows(2).map(|p| p[1] - p[0]).collect();
    gaps.sort_unstable();
    let med = gaps[gaps.len() / 2] as f64;
    if med <= 1.5 {
        return Some(1.0);
    }
    // A missing tooth shows as a double gap: count it as two steps.
    let steps: f64 = gaps
        .iter()
        .map(|&g| (g as f64 / med).round().max(1.0))
        .sum();
    Some((occ[occ.len() - 1] - occ[0]) as f64 / steps)
}

/// Sorted `(code, count)` histogram of `values` (sorts in place).
pub fn histogram(values: &mut [u16]) -> Vec<(u16, u32)> {
    values.sort_unstable();
    let mut out: Vec<(u16, u32)> = Vec::new();
    for &v in values.iter() {
        match out.last_mut() {
            Some(last) if last.0 == v => last.1 += 1,
            _ => out.push((v, 1)),
        }
    }
    out
}

/// How the photon-transfer slope of a block was measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtcMethod {
    /// Weighted least-squares fit of variance against signal across signal bins.
    Fit,
    /// The block's signal span is too narrow to fit: `(var - intercept) / signal`, with the
    /// calibrated intercept.
    Anchored,
}

/// A frame-duplicate failure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DuplicateKind {
    /// The frame's clean-plane samples hash equal to a recent frame's.
    Exact,
    /// The two frames of a pair agree on this fraction of usable pixels.
    NearIdentical { fraction: f64 },
    /// In one row band, the pair difference correlates with the previous pair's difference: the
    /// frame reuses samples of an earlier frame (stale rows, tearing).
    Correlated { band: usize, corr: f64 },
}

/// A health-test failure. Every failure drops the block it touches.
#[derive(Clone, Debug, PartialEq)]
pub enum HealthEvent {
    /// Frame geometry or capture settings differ from the calibration.
    SettingsMismatch {
        frame: u64,
        field: &'static str,
    },
    DuplicateFrame {
        frame: u64,
        kind: DuplicateKind,
    },
    /// Too many clipped (at black or white) pixels in a pair.
    Clipping {
        frame: u64,
        fraction: f64,
    },
    /// Too many pixels whose signal moved between the previous pair and this one: the scene or
    /// the camera is not still, so the per-pixel signal estimate does not hold.
    SceneChange {
        frame: u64,
        fraction: f64,
    },
    RepetitionCount {
        block: u64,
        run: usize,
        cutoff: usize,
    },
    AdaptiveProportion {
        block: u64,
        count: usize,
        cutoff: usize,
    },
    /// Photon-transfer slope outside the calibrated slope ±tolerance.
    PtcSlope {
        block: u64,
        measured: f64,
        expected: f64,
        method: PtcMethod,
    },
    /// Shot-noise variance over the Poisson prediction, `(var - intercept) / (g * S)`.
    Fano {
        block: u64,
        factor: f64,
    },
    /// One well-populated signal bin's Fano factor is out of tolerance.
    BinFano {
        block: u64,
        signal_dn: f64,
        factor: f64,
    },
    /// Bins too small for the Fano and photon-transfer checks carry too much of the credit.
    Untested {
        block: u64,
        /// Share of the block's credit in tested bins.
        fraction: f64,
    },
    /// Shot noise below read noise: the block is too dark for a lit-sensor claim.
    SignalTooLow {
        block: u64,
        signal_dn: f64,
    },
    /// The digital-gain comb changed (or vanished, e.g. under a dither).
    Comb {
        block: u64,
        measured_step: Option<f64>,
        expected_step: f64,
    },
    /// The block passed every test but `k <= 2 log2(1/eps)`.
    InsufficientEntropy {
        block: u64,
        k: f64,
        needed: f64,
    },
    /// Too many consecutive failures: the generator stops until reset.
    Halted {
        consecutive_failures: u32,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cutoffs_match_sp800_90b() {
        // SP 800-90B Table 2 (alpha = 2^-20, W = 512) and the §4.4.1 example (H = 2 -> 11).
        for &(h, c) in &[(0.5, 410), (1.0, 311), (2.0, 177), (4.0, 62), (8.0, 13)] {
            assert_eq!(apt_cutoff(h, APT_WINDOW), c, "APT H = {h}");
        }
        assert_eq!(rct_cutoff(2.0), 11);
        assert_eq!(rct_cutoff(1.0), 21);
        assert_eq!(rct_cutoff(1.5), 15);
    }

    #[test]
    fn rct_and_apt_trip_on_stuck_symbols() {
        let h = 2.0;
        let mut s: Vec<i16> = (0..4096).map(|i| ((i * 7919) % 13) as i16).collect();
        assert_eq!(repetition_count(&s, rct_cutoff(h)), None);
        assert_eq!(
            adaptive_proportion(&s, APT_WINDOW, apt_cutoff(h, APT_WINDOW)),
            None
        );
        for v in s[1000..1011].iter_mut() {
            *v = 5;
        }
        assert!(repetition_count(&s, rct_cutoff(h)).is_some_and(|r| r >= 11));
        // A biased (not stuck) window: every other symbol equal to the window's first.
        for (i, v) in s[1024..1536].iter_mut().enumerate() {
            if i % 2 == 0 {
                *v = 3;
            }
        }
        assert!(adaptive_proportion(&s, APT_WINDOW, apt_cutoff(h, APT_WINDOW)).is_some());
    }
}
