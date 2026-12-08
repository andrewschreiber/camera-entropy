//! Health tests and their typed failure events.
//!
//! - SP 800-90B §4.4.1 repetition count test: cutoff `C = 1 + ceil(20 / H)` (alpha = 2^-20).
//! - SP 800-90B §4.4.2 adaptive proportion test: window `W = 512`, cutoff = smallest `c` with
//!   `P[Binom(W, 2^-H) >= c] <= 2^-20`. Matches Table 2 of the standard.
//! - An alarm of either test drops its block. Over a session the alarms are counted against
//!   the cutoffs' own false-alarm rate ([`AlarmTally`]): a long run from an ideal source has
//!   alarms, so one alarm is not evidence against the source; a count far above the expected
//!   one is.
//!
//! The per-sample `alpha` stays at `2^-20` (800-90B allows `2^-20` to `2^-40`). A smaller alpha
//! would lengthen the cutoff (at `H` = 4.19: `C` = 6 -> 11), so each block's own test would
//! catch only grosser failures; the session count makes the false alarms harmless instead.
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

/// `ln P[Binom(n, p) >= k]`, summed in log space from the top.
fn ln_binom_upper_tail(n: usize, p: f64, k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    if k > n || p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return 0.0;
    }
    let ln_n1 = crate::model::ln_gamma(n as f64 + 1.0);
    let mut tail = f64::NEG_INFINITY;
    for j in (k..=n).rev() {
        let l = ln_n1
            - crate::model::ln_gamma(j as f64 + 1.0)
            - crate::model::ln_gamma((n - j) as f64 + 1.0)
            + j as f64 * p.ln()
            + (n - j) as f64 * (1.0 - p).ln();
        let m = tail.max(l);
        tail = m + ((tail - m).exp() + (l - m).exp()).ln();
    }
    tail
}

/// Upper bound on the chance that one sample of an IID source with min-entropy at least `h`
/// starts a run of `c` equal symbols: `P[s_{i+1} = .. = s_{i+c-1} = s_i] = sum_x p(x)^c <=
/// p_max^(c-1) <= 2^(-h (c-1))`. With `c = rct_cutoff(h)` this is at most `2^-ALPHA_LOG2`.
pub fn rct_false_alarm(h: f64, c: usize) -> f64 {
    2f64.powf(-h * c.saturating_sub(1) as f64)
}

/// Upper bound on the chance that one APT window of an IID source with min-entropy at least
/// `h` reaches `c`: the count is `1 + Binom(w - 1, p_x)` for the window's first symbol `x`,
/// and `p_x <= 2^-h`. (The standard's table uses `Binom(w, p) >= c`, which is slightly
/// smaller: at `h` = 2..4.2 this exact figure is `2^-19.6` to `2^-20.1`, not `2^-20`.)
pub fn apt_false_alarm(h: f64, w: usize, c: usize) -> f64 {
    if c == 0 || w == 0 {
        return 1.0;
    }
    ln_binom_upper_tail(w - 1, 2f64.powf(-h), c - 1).exp()
}

/// `-log2` of the session significance for the 90B alarm count (see [`AlarmTally`]).
pub const SESSION_ALPHA_LOG2: f64 = 40.0;

/// Session count of SP 800-90B alarms (repetition count and adaptive proportion), tested
/// against what the per-sample cutoffs allow.
///
/// Each 90B cutoff has a false-alarm rate of about `2^-20` per sample (RCT) or per window
/// (APT) on an ideal source, so a long session has alarms even when nothing is wrong: at most
/// about `N / 2^20` of them for `N` tested samples (`lambda` <= ~128 for 134 M samples). This is
/// an upper bound, tight only for a uniform source: the moto g sessions of 2026-12-07 had at
/// most 9 and 14 failures of any kind against a bound of 128 and 161. An alarm still drops
/// its block (and the pair's blocks); this tally only decides whether the **count** of alarms
/// is evidence against the claimed min-entropy.
///
/// Math. Under the null (IID symbols, each class at min-entropy at least its credited `h`),
/// block `j` has a 90B alarm with probability at most `p_j = sum over its classes of
/// n_c rct_false_alarm(h_c) + floor(n_c / W) apt_false_alarm(h_c)` (union bound). Blocks use
/// disjoint samples, so their alarm indicators are independent Bernoullis with mean at most
/// `lambda = sum p_j`. The Chernoff bound for such a sum gives, for `k > lambda`,
/// `P[X >= k] <= e^-lambda (e lambda / k)^k`. The count is inconsistent with the cutoffs, and
/// grade 0 is refused, when this bound is below `2^-SESSION_ALPHA_LOG2`. Thresholds:
/// `lambda` = 0.01 -> 6 alarms refuse, 1 -> 16, 10 -> 42, 128 -> 222.
///
/// The refusal is sticky (`refused`): a later run of clean blocks raises `lambda` and would
/// otherwise dilute an earlier burst of alarms until grade 0 came back. The bound can only
/// cross `2^-40` at an alarm (a higher `lambda` with the same count only raises it), so the
/// test is checked there, and an ideal source is ever refused with probability at most
/// `alarms * 2^-40`.
///
/// Power. `lambda` assumes the cutoffs' worst case (a uniform source at the credited `h`). A
/// real sensor's symbols are closer to a discretized Gaussian, whose null alarm rate is
/// several times lower, so a moderate rise in the alarm rate (for example 10x the true null
/// rate) can stay under the threshold. This count exists to stop the false alarms from
/// blocking grade 0, not to detect a slow loss: the per-block tests still drop every block
/// that alarms, and the photon-transfer, Fano and comb checks test the noise model directly.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AlarmTally {
    /// Blocks whose 90B tests ran.
    pub blocks: u64,
    /// Blocks with at least one 90B alarm.
    pub alarms: u64,
    /// `lambda`: upper bound on the expected `alarms` from an ideal source.
    pub expected: f64,
    /// The count was inconsistent at some alarm in this session; grade 0 stays refused.
    pub refused: bool,
}

impl AlarmTally {
    /// Record one tested block: its null alarm probability bound and whether it alarmed.
    pub fn record(&mut self, p_block: f64, alarmed: bool) {
        self.blocks += 1;
        self.expected += p_block.clamp(0.0, 1.0);
        self.alarms += alarmed as u64;
        if alarmed && self.tail_log2() < -SESSION_ALPHA_LOG2 {
            self.refused = true;
        }
    }

    /// `log2` of the Chernoff bound on `P[X >= alarms]` (0 when `alarms <= expected`).
    pub fn tail_log2(&self) -> f64 {
        let (lam, k) = (self.expected, self.alarms as f64);
        if k <= lam {
            0.0
        } else if lam <= 0.0 {
            f64::NEG_INFINITY
        } else {
            (-lam + k * (1.0 + lam.ln() - k.ln())) / std::f64::consts::LN_2
        }
    }

    /// The alarm count is consistent with an ideal source at significance `2^-40`, and was at
    /// every earlier alarm of the session.
    pub fn consistent(&self) -> bool {
        !self.refused && self.tail_log2() >= -SESSION_ALPHA_LOG2
    }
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

/// One signal bin of a block, as the photon-transfer and Fano checks saw it (failure evidence).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BinStat {
    /// Symbols in the bin.
    pub n: u32,
    /// Mean realized signal of the bin, DN above black.
    pub signal_dn: f64,
    /// Single-frame temporal variance (pair differences, mean removed, halved), DN².
    pub var: f64,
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
        /// Standard error of a fitted slope under the model (0 when anchored), DN/e⁻.
        se: f64,
        /// Allowed `|measured / expected - 1|`: `max(ptc_tolerance, 6 se / expected)`.
        tol: f64,
        /// The block's pooled Fano factor.
        fano: f64,
        /// The slope anchored to the calibrated intercept, `expected * fano`.
        anchored: f64,
        /// The bins that entered the check.
        bins: Vec<BinStat>,
    },
    /// Shot-noise variance over the Poisson prediction, `(var - intercept) / (g * S)`.
    Fano {
        block: u64,
        factor: f64,
        /// The bins that entered the pooled factor.
        bins: Vec<BinStat>,
    },
    /// One well-populated signal bin's Fano factor is out of tolerance.
    BinFano {
        block: u64,
        signal_dn: f64,
        factor: f64,
        /// Symbols in the bin.
        n: u32,
        /// The bin's measured variance and the model's `intercept + g * signal`, DN².
        var: f64,
        predicted: f64,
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

    /// Run blocks of IID symbols from `draw` through both 90B tests at the claimed `h`, as the
    /// generator does, and tally them.
    fn tally_blocks(h: f64, blocks: usize, mut draw: impl FnMut() -> u8) -> AlarmTally {
        const N: usize = 4096;
        let (rc, ac) = (rct_cutoff(h), apt_cutoff(h, APT_WINDOW));
        let p_block = N as f64 * rct_false_alarm(h, rc)
            + (N / APT_WINDOW) as f64 * apt_false_alarm(h, APT_WINDOW, ac);
        let mut t = AlarmTally::default();
        let mut s = vec![0u8; N];
        for _ in 0..blocks {
            s.iter_mut().for_each(|v| *v = draw());
            let alarmed = repetition_count(&s, rc).is_some()
                || adaptive_proportion(&s, APT_WINDOW, ac).is_some();
            t.record(p_block, alarmed);
        }
        t
    }

    /// Regression (first moto g run, 2026-12-07): a long run of an ideal source has 90B false
    /// alarms by design, and "any alarm costs grade 0" made grade 0 unreachable. 50 M uniform
    /// 2-bit symbols at the exact `h` = 2 (RCT cutoff 11, `2^-20` per sample) expect about 50
    /// alarms; the count must still be consistent.
    #[test]
    fn ideal_long_run_keeps_grade_zero_despite_false_alarms() {
        let mut rng = crate::synth::Rng::new(0x90B);
        let (mut word, mut left) = (0u64, 0u32);
        let t = tally_blocks(2.0, 12_288, || {
            if left == 0 {
                (word, left) = (rng.next_u64(), 32);
            }
            let v = (word & 3) as u8;
            (word, left) = (word >> 2, left - 1);
            v
        });
        assert!(t.expected > 45.0 && t.expected < 60.0, "{t:?}");
        assert!(t.alarms >= 20, "an ideal source should alarm here: {t:?}");
        assert!(t.consistent(), "{t:?} tail 2^{}", t.tail_log2());
    }

    /// A source below its claim (`p_max` = 0.35, so `h` = 1.51, credited at 2) alarms far more
    /// often than the cutoffs allow, and the session loses grade 0. A stuck source alarms on
    /// every block.
    #[test]
    fn biased_or_stuck_source_fails_the_session_count() {
        let mut rng = crate::synth::Rng::new(7);
        let t = tally_blocks(2.0, 400, || {
            let u = rng.uniform();
            if u < 0.35 {
                0
            } else {
                1 + ((u - 0.35) / 0.65 * 3.0) as u8
            }
        });
        assert!(!t.consistent(), "{t:?}");
        let t = tally_blocks(4.19, 8, || 9);
        assert_eq!(t.alarms, 8);
        assert!(!t.consistent(), "{t:?}");
    }

    /// Regression (review, 2026-12-07): a refusal must not expire. A burst of alarms early in a
    /// session, then a long clean run whose `lambda` would dilute it: grade 0 stays refused.
    #[test]
    fn a_refusal_is_not_diluted_by_later_clean_blocks() {
        let p = 0.002; // about one moto g block at h = 4.19
        let mut t = AlarmTally::default();
        for i in 0..2000 {
            t.record(p, i % 50 == 0 && i < 1500); // 30 alarms, lambda 4
        }
        assert!(!t.consistent(), "{t:?}");
        for _ in 0..30_680 {
            t.record(p, false); // lambda 66: the count alone is consistent again
        }
        assert!(t.tail_log2() >= -SESSION_ALPHA_LOG2, "{t:?}");
        assert!(t.refused && !t.consistent(), "{t:?}");
    }

    #[test]
    fn false_alarm_rates() {
        // RCT at the moto g bound: C = 6, 2^-20.95 per sample.
        let h = 4.19;
        assert_eq!(rct_cutoff(h), 6);
        assert!((rct_false_alarm(h, 6).log2() + 20.95).abs() < 1e-9);
        // APT: the exact per-window rate is within a factor 2 of 2^-20.
        for &h in &[0.5, 1.0, 2.0, 4.0, 4.19, 8.0] {
            let r = apt_false_alarm(h, APT_WINDOW, apt_cutoff(h, APT_WINDOW)).log2();
            assert!((-21.5..-19.0).contains(&r), "h {h}: 2^{r}");
        }
        // Chernoff thresholds quoted in the AlarmTally docs.
        for &(lam, refuse) in &[(0.01, 6u64), (1.0, 16), (10.0, 42), (128.0, 222)] {
            let at = |k: u64| AlarmTally {
                blocks: 1,
                alarms: k,
                expected: lam,
                refused: false,
            };
            assert!(
                at(refuse - 1).consistent() && !at(refuse).consistent(),
                "{lam}"
            );
        }
    }
}
