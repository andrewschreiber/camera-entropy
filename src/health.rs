// SPDX-License-Identifier: Apache-2.0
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
//! - The same tally ([`AlarmTally`]) counts soft photon-transfer / Fano failures against
//!   [`chi2_sum_tail`] and soft frame-reuse failures against [`corr_tail`] (two tiers, SPEC §4).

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

/// Upper bound on `P[|Y| >= y]` for `Y = sum a_i (X_i - k_i)`, `X_i ~ chi2(k_i)` independent,
/// given `terms = (a_i, k_i)` (any signs, `k_i > 0` real) and `y > 0`.
///
/// Each side is the Chernoff bound `min_t exp(-t y + ln E e^(tY))` with
/// `ln E e^(tY) = sum -(k_i / 2) ln(1 - 2 t a_i) - t a_i k_i` (`2 t a_i < 1`); the minimum of this
/// convex function is found by golden-section search. The two sides are added.
pub fn chi2_sum_tail(terms: &[(f64, f64)], y: f64) -> f64 {
    if y.is_nan() || y <= 0.0 {
        return 1.0;
    }
    let side = |sign: f64| -> f64 {
        let f = |t: f64| -> f64 {
            let mut l = -t * y;
            for &(a, k) in terms {
                let a = sign * a;
                l += -0.5 * k * (-2.0 * t * a).ln_1p() - t * a * k;
            }
            l
        };
        let amax = terms.iter().map(|t| sign * t.0).fold(0.0, f64::max);
        let hi = if amax > 0.0 {
            0.5 / amax * (1.0 - 1e-9)
        } else {
            // Y <= sum |a| k: beyond it the chance is 0; below it the minimum is finite.
            let cap: f64 = terms.iter().map(|t| (sign * t.0).abs() * t.1).sum();
            if y >= cap {
                return 0.0;
            }
            let mut t = 1.0 / cap.max(1e-300);
            for _ in 0..200 {
                if f(2.0 * t) >= f(t) {
                    break;
                }
                t *= 2.0;
            }
            2.0 * t
        };
        let (mut lo, mut up) = (0.0, hi);
        let r = 0.5 * (5f64.sqrt() - 1.0);
        let (mut x1, mut x2) = (up - r * (up - lo), lo + r * (up - lo));
        let (mut f1, mut f2) = (f(x1), f(x2));
        for _ in 0..90 {
            if f1 < f2 {
                up = x2;
                (x2, f2) = (x1, f1);
                x1 = up - r * (up - lo);
                f1 = f(x1);
            } else {
                lo = x1;
                (x1, f1) = (x2, f2);
                x2 = lo + r * (up - lo);
                f2 = f(x2);
            }
        }
        f1.min(f2).min(0.0).exp()
    };
    (side(1.0) + side(-1.0)).min(1.0)
}

/// Upper bound on `P[|r| >= thr]` for the sample correlation `r` of `n` pairs from two
/// independent Gaussian samples (`r^2 ~ Beta(1/2, (n - 2) / 2)`):
/// `P[r^2 >= u] <= u^(-1/2) (1 - u)^(m/2) / ((m/2) B(1/2, m/2))`, `m = n - 2`.
pub fn corr_tail(n: f64, thr: f64) -> f64 {
    let m = n - 2.0;
    let u = thr * thr;
    if m < 1.0 || u.is_nan() || u <= 0.0 {
        return 1.0;
    }
    if u >= 1.0 {
        return 0.0;
    }
    let ln_c = crate::model::ln_gamma((m + 1.0) / 2.0)
        - crate::model::ln_gamma(0.5)
        - crate::model::ln_gamma(m / 2.0);
    (ln_c - 0.5 * u.ln() + 0.5 * m * (-u).ln_1p() - (m / 2.0).ln())
        .exp()
        .min(1.0)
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

/// Shortest and longest comb period [`estimate_step`] looks for, DN.
pub const COMB_MIN_PERIOD: f64 = 2.0;
pub const COMB_MAX_PERIOD: f64 = 64.0;
/// Ratio between neighbouring candidate periods (the peak is refined between them).
const COMB_GRID_RATIO: f64 = 1.02;
/// A peak must stand this far above the spectrum's running minimum ...
const COMB_MIN_EXCESS: f64 = 0.08;
/// ... and this many times `1 / sqrt(n)` (the sd of one spectrum value is at most `1/sqrt(2n)`).
const COMB_EXCESS_SE: f64 = 8.0;
/// The fundamental is the longest period whose peak reaches this share of the highest peak.
const COMB_FUNDAMENTAL_SHARE: f64 = 0.5;

/// Fewest differences [`estimate_step`] tests: below it the noise floor `COMB_EXCESS_SE / sqrt(n)`
/// would rise above `COMB_MIN_EXCESS` and a weak comb could pass unseen, so the pair is
/// untestable instead.
pub const COMB_MIN_DIFFS: u64 = 10_000;

/// Histogram of signed same-pixel pair differences `d = v1 - v0`, the input of
/// [`estimate_step`]. Differences with `|d| > MAX_ABS` are not counted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffHistogram {
    /// `counts[d + MAX_ABS]`.
    pub counts: Vec<u64>,
}

impl DiffHistogram {
    /// `|d|` up to 4096 DN: far beyond the noise of any lit pixel the generator credits.
    pub const MAX_ABS: usize = 4096;

    pub fn new() -> DiffHistogram {
        DiffHistogram {
            counts: vec![0; 2 * Self::MAX_ABS + 1],
        }
    }

    #[inline]
    pub fn add(&mut self, d: i32) {
        if d.unsigned_abs() as usize <= Self::MAX_ABS {
            self.counts[(d + Self::MAX_ABS as i32) as usize] += 1;
        }
    }

    pub fn total(&self) -> u64 {
        self.counts.iter().sum()
    }

    pub fn clear(&mut self) {
        self.counts.fill(0);
    }
}

impl Default for DiffHistogram {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of [`estimate_step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepEstimate {
    /// The comb period, DN (1.0 when there is none).
    Step(f64),
    /// Fewer than two distinct differences: a stuck or constant sensor.
    Stuck,
    /// Fewer than [`COMB_MIN_DIFFS`] differences: too few to test.
    TooFew,
}

impl StepEstimate {
    pub fn step(self) -> Option<f64> {
        match self {
            StepEstimate::Step(s) => Some(s),
            _ => None,
        }
    }
}

/// Spacing of the digital-gain comb, from the pair-difference histogram: the period `P` (in
/// `COMB_MIN_PERIOD..=COMB_MAX_PERIOD`) of the lattice the differences sit on, 1.0 when there is
/// none. [`StepEstimate::Stuck`] with fewer than two distinct differences,
/// [`StepEstimate::TooFew`] with fewer than [`COMB_MIN_DIFFS`].
///
/// Why differences (changed 2026-12-08). The old estimator counted every raw code holding at
/// least 1 % of the busiest code's count and took the median gap. On the iPhone 13 mini the red
/// codes sit on a grid about 14.27 DN apart (`(16383 - 2112) / 1000`; 51.6 % of values on grid
/// codes, e.g. code 2832 has 41,672 counts and 2833 has 553), but spatial smear puts more than
/// 1 % on every code, so it reported 1. A diagonal band of that sensor also has the grid
/// shifted, which fills a raw-code histogram further. The difference of the same pixel in two
/// frames keeps the pixel's grid offset out (`d` sits near a multiple of `P` whatever the
/// offset).
///
/// Method. `C(P) = |mean exp(2 pi i d / P)|` over the signed differences, on a geometric grid of
/// `P`. The modulus does not change when every `d` shifts by the same amount (a brightness
/// change between the two frames, or a lattice not through 0); the real part alone, or `|d|`,
/// turned a pure offset of 4, 8 or 15 DN into a false comb (fixed 2026-12-08). A smooth
/// difference distribution (a mixture of Gaussian-like pixel noises) has a characteristic
/// function whose modulus falls as the frequency `1/P` rises, so `C` rises with `P` and never
/// stands above its value at any longer period. A lattice of period `P` puts a peak in `C` at
/// `P` (and at `P/2`, `P/3`, ... ) that stands above the running minimum of `C` over longer
/// periods by about the share of differences on the lattice (0.28 on the iPhone, 0.94 on the
/// synthetic sensor). The step is the longest period with a local peak of at least
/// `max(COMB_MIN_EXCESS, COMB_EXCESS_SE / sqrt(n), 0.5 x highest)` excess, refined by a
/// parabola; 1.0 when no peak reaches the floor. Pure Gaussian noise of sd 1 to 30 DN in 4096
/// samples gives an excess below 0.08. The modulus has a positive bias of about
/// `sqrt(pi / (4 n))` where the true value is near 0; that is far below the floor.
///
/// Limits: it cannot see a period below 2 or above 64 DN, or one longer than about the noise
/// sd of the differences (then the lattice has too few teeth inside the noise); a difference
/// distribution made of two separated clusters (half the pixels shifted by `+a`, half by `-a`)
/// would show a false comb at `2a / k`; and when read noise is far below one electron, the
/// electron lattice itself (period = conversion gain) would show as a comb.
pub fn estimate_step(hist: &DiffHistogram) -> StepEstimate {
    estimate_step_pooled(std::slice::from_ref(hist))
}

/// [`estimate_step`] over several pairs that may each carry their own offset (calibration's
/// levels and flicker): `C(P)` is the count-weighted mean of each histogram's modulus, so a
/// different shift per histogram cannot cancel or fake a peak. Stuck when no histogram holds two
/// distinct differences; too few when all of them together hold fewer than [`COMB_MIN_DIFFS`].
pub fn estimate_step_pooled(hists: &[DiffHistogram]) -> StepEstimate {
    let spans: Vec<(&DiffHistogram, usize, usize, u64)> = hists
        .iter()
        .filter_map(|h| {
            let lo = h.counts.iter().position(|&c| c > 0)?;
            let hi = h.counts.iter().rposition(|&c| c > 0)?;
            Some((h, lo, hi, h.total()))
        })
        .collect();
    if spans.iter().all(|&(_, lo, hi, _)| lo == hi) {
        return StepEstimate::Stuck;
    }
    let n: u64 = spans.iter().map(|s| s.3).sum();
    if n < COMB_MIN_DIFFS {
        return StepEstimate::TooFew;
    }
    let steps = ((COMB_MAX_PERIOD / COMB_MIN_PERIOD).ln() / COMB_GRID_RATIO.ln()).ceil() as usize;
    let period = |i: f64| COMB_MIN_PERIOD * COMB_GRID_RATIO.powf(i);
    let c: Vec<f64> = (0..=steps)
        .map(|i| {
            let w = 2.0 * std::f64::consts::PI / period(i as f64);
            let (cw, sw) = (w.cos(), w.sin());
            let mut total = 0.0;
            for &(h, lo, hi, _) in &spans {
                // exp(2 pi i d / P) by a rotation recurrence over d = lo, lo + 1, ... (at most
                // 8193 steps). The modulus is the same whatever the starting phase, so start at 1.
                let (mut re, mut im, mut sr, mut si) = (1.0f64, 0.0f64, 0.0f64, 0.0f64);
                for &k in &h.counts[lo..=hi] {
                    sr += k as f64 * re;
                    si += k as f64 * im;
                    (re, im) = (re * cw - im * sw, re * sw + im * cw);
                }
                total += sr.hypot(si);
            }
            total / n as f64
        })
        .collect();
    // Excess of each value over the lowest value at any longer period.
    let mut excess = vec![0.0; c.len()];
    let mut low = f64::INFINITY;
    for i in (0..c.len()).rev() {
        low = low.min(c[i]);
        excess[i] = c[i] - low;
    }
    let floor = COMB_MIN_EXCESS.max(COMB_EXCESS_SE / (n as f64).sqrt());
    let top = excess.iter().copied().fold(0.0, f64::max);
    if top < floor {
        return StepEstimate::Step(1.0);
    }
    let cut = floor.max(COMB_FUNDAMENTAL_SHARE * top);
    let last = c.len() - 1;
    let Some(i) = (0..=last).rev().find(|&i| {
        excess[i] >= cut
            && (i == 0 || excess[i] >= excess[i - 1])
            && (i == last || excess[i] >= excess[i + 1])
    }) else {
        return StepEstimate::Step(1.0);
    };
    let off = if i > 0 && i < last {
        let (y0, y1, y2) = (c[i - 1], c[i], c[i + 1]);
        let den = y0 - 2.0 * y1 + y2;
        if den < 0.0 {
            (0.5 * (y0 - y2) / den).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    StepEstimate::Step(period(i as f64 + off))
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
    /// `gross`: `|corr|` reached the hard limit (a reuse of most of the band); otherwise the
    /// pair is dropped and counted.
    Correlated { band: usize, corr: f64, gross: bool },
    /// The frame's ledger digest is in the frame ledger: it was fed before, in this session or
    /// an earlier one on this device (review doc 12, D1; [`crate::ledger`]). Hard.
    Replayed,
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
        /// Outside `[0.5, 2] x expected` and beyond what the model gives with chance 2^-40: a
        /// hard failure. Otherwise soft: the pair is dropped and the block counted.
        gross: bool,
        /// Upper bound on the chance that a block from the calibrated model fails this check.
        p_null: f64,
        /// The bins that entered the check.
        bins: Vec<BinStat>,
    },
    /// Shot-noise variance over the Poisson prediction, `(var - intercept) / (g * S)`.
    Fano {
        block: u64,
        factor: f64,
        /// Outside `[0.5, 2]` and beyond what the model gives with chance 2^-40 (hard).
        gross: bool,
        /// Upper bound on the chance that a block from the calibrated model fails this check.
        p_null: f64,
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
    /// The digital-gain comb of a pair's differences changed (or vanished, e.g. under a
    /// dither). Checked per frame pair: one block's 4096 differences are too few to measure a
    /// partial comb reliably (iPhone 13 mini, 1200 sampled blocks: the peak fell to 0.13
    /// against a floor of 0.125, and some blocks reported twice the step). `measured_step` is
    /// `None` for a stuck pair (fewer than two distinct differences) or a pair with too few
    /// differences to test (a backstop: `Generator::new` refuses a frame that could give one).
    Comb {
        frame: u64,
        measured_step: Option<f64>,
        expected_step: f64,
    },
    /// The block passed every test but `k <= toeplitz::overhead_bits(eps_log2)` (190 bits at
    /// `eps = 2^-64`), so it would give no output.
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

/// Pearson correlation from the sums `[n, sum a, sum b, sum ab, sum aa, sum bb]`; 0 when
/// `n < 2` or either variance is not positive.
pub(crate) fn pearson(s: &[f64; 6]) -> f64 {
    let [n, sa, sb, sab, saa, sbb] = *s;
    if n < 2.0 {
        return 0.0;
    }
    let cov = sab - sa * sb / n;
    let va = saa - sa * sa / n;
    let vb = sbb - sb * sb / n;
    if va <= 0.0 || vb <= 0.0 {
        return 0.0;
    }
    cov / (va * vb).sqrt()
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

    /// The chi2 Chernoff bound is an upper bound and not loose by orders of magnitude: one
    /// chi2(10) (exact `P[X >= 29.588]` = 1e-3, bound 0.0127), and a mixed-sign sum checked by Monte Carlo.
    #[test]
    fn chi2_sum_tail_bounds() {
        let p = chi2_sum_tail(&[(1.0, 10.0)], 29.588 - 10.0);
        // Chernoff is loose by a factor of about sqrt(k) here: e^(-(k/2)(r - 1 - ln r)).
        assert!((1e-3..2e-2).contains(&p), "{p}");
        let terms = [(0.02, 40.0), (-0.015, 60.0), (0.01, 120.0), (-0.03, 31.0)];
        let mut rng = crate::synth::Rng::new(0xC41);
        let trials = 200_000;
        let y = 1.6; // about 3 sd
        let mut hits = 0;
        for _ in 0..trials {
            let s: f64 = terms
                .iter()
                .map(|&(a, k)| {
                    let x: f64 = (0..k as usize).map(|_| rng.normal().powi(2)).sum();
                    a * (x - k)
                })
                .sum();
            hits += (s.abs() >= y) as u32;
        }
        let emp = hits as f64 / trials as f64;
        let bound = chi2_sum_tail(&terms, y);
        assert!(
            emp <= bound && bound < 20.0 * emp,
            "empirical {emp}, bound {bound}"
        );
    }

    /// The correlation tail bound holds (Monte Carlo at n = 64) and gives the quoted per-band
    /// rate at the default reuse threshold.
    #[test]
    fn corr_tail_bounds() {
        let mut rng = crate::synth::Rng::new(0xC0);
        let (n, thr, trials) = (64usize, 0.33, 100_000);
        let mut hits = 0;
        for _ in 0..trials {
            let mut acc = [0f64; 5];
            for _ in 0..n {
                let (x, y) = (rng.normal(), rng.normal());
                acc = [
                    acc[0] + x,
                    acc[1] + y,
                    acc[2] + x * y,
                    acc[3] + x * x,
                    acc[4] + y * y,
                ];
            }
            let nf = n as f64;
            let cov = acc[2] - acc[0] * acc[1] / nf;
            let r =
                cov / ((acc[3] - acc[0] * acc[0] / nf) * (acc[4] - acc[1] * acc[1] / nf)).sqrt();
            hits += (r.abs() >= thr) as u32;
        }
        let emp = hits as f64 / trials as f64;
        let bound = corr_tail(n as f64, thr);
        assert!(
            emp <= bound && bound < 3.0 * emp,
            "empirical {emp}, bound {bound}"
        );
        let p = corr_tail(1024.0, 6.0 / 32.0);
        assert!((1.0e-9..2.0e-9).contains(&p), "{p}");
    }

    fn diff_hist(ds: impl IntoIterator<Item = i32>) -> DiffHistogram {
        let mut h = DiffHistogram::new();
        ds.into_iter().for_each(|d| h.add(d));
        h
    }

    fn fixture() -> DiffHistogram {
        let mut h = DiffHistogram::new();
        for line in include_str!("../testdata/iphone13mini-red-pairdiff.txt").lines() {
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let mut it = line.split(' ').map(|t| t.parse::<i64>().unwrap());
            let (d, c) = (it.next().unwrap(), it.next().unwrap());
            h.counts[(d + DiffHistogram::MAX_ABS as i64) as usize] = c as u64;
        }
        h
    }

    /// Regression (iPhone 13 mini review, 2026-12-08): the red codes sit on a grid about
    /// 14.27 DN apart, `(16383 - 2112) / 1000`, but smear fills every raw code above 1 % of
    /// the peak, so the old raw-code estimator reported a step of 1. The pair-difference
    /// histogram of one real pair (fixture: `testdata/iphone13mini-red-pairdiff.txt`, 589,824
    /// red pixels) must give the grid, also with every difference shifted.
    #[test]
    fn comb_step_on_iphone_13_mini_pair_differences() {
        let h = fixture();
        assert_eq!(h.total(), 589_824);
        let step = estimate_step(&h).step().unwrap();
        assert!((step / 14.271 - 1.0).abs() < 0.01, "step {step}");
        for shift in [-15i64, 4, 7, 8, 15, 100] {
            let mut s = DiffHistogram::new();
            for (i, &c) in h.counts.iter().enumerate() {
                let j = i as i64 + shift;
                if (0..s.counts.len() as i64).contains(&j) {
                    s.counts[j as usize] += c;
                }
            }
            let st = estimate_step(&s).step().unwrap();
            assert!((st / 14.271 - 1.0).abs() < 0.01, "shift {shift}: {st}");
        }
    }

    /// No lattice: Gaussian differences (a step-1 sensor such as the moto g, whose pair
    /// differences span about 21 codes, up to a wide lit one) give 1, also when every
    /// difference carries the same offset (a brightness change between the two frames). A
    /// lattice of any period in range, with the noise wider than the period, gives that period,
    /// with or without an offset. A stuck pixel set gives `Stuck`, too few differences `TooFew`.
    #[test]
    fn comb_step_estimator() {
        let mut rng = crate::synth::Rng::new(0xC0B);
        let n = COMB_MIN_DIFFS as usize;
        for sd in [0.7, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0, 120.0] {
            for offset in [0.0, 4.0, 8.0, 15.0, -6.5] {
                for _ in 0..5 {
                    let h = diff_hist((0..n).map(|_| (offset + sd * rng.normal()).round() as i32));
                    assert_eq!(
                        estimate_step(&h),
                        StepEstimate::Step(1.0),
                        "sd {sd} offset {offset}"
                    );
                }
            }
        }
        for p in [2.0, 3.0, 4.0, 7.5, 14.27, 20.0, 40.0] {
            for offset in [0.0, 4.0, 8.0, 15.0] {
                // Pixels on a lattice with a per-pixel offset, as values `round(p k + off)`, plus
                // the same shift of every difference.
                let h = diff_hist((0..n).map(|_| {
                    let off = rng.uniform() * p;
                    let k0 = (60.0 / p * rng.normal()).round();
                    let k1 = (60.0 / p * rng.normal()).round();
                    ((p * k1 + off).round() - (p * k0 + off).round() + offset) as i32
                }));
                let est = estimate_step(&h).step().unwrap();
                assert!(
                    (est / p - 1.0).abs() < 0.01,
                    "period {p} offset {offset}: {est}"
                );
            }
        }
        // Pooled pairs with different offsets each (calibration): a step-1 sensor still gives
        // 1, a 14.27 grid still 14.27.
        let pooled = |p: f64, rng: &mut crate::synth::Rng| -> Vec<DiffHistogram> {
            [-9.0, 0.0, 4.0, 8.0, 15.0, 31.0]
                .iter()
                .map(|&offset| {
                    diff_hist((0..n / 2).map(|_| {
                        if p == 1.0 {
                            return (offset + 3.0 * rng.normal()).round() as i32;
                        }
                        let off = rng.uniform() * p;
                        let k0 = (60.0 / p * rng.normal()).round();
                        let k1 = (60.0 / p * rng.normal()).round();
                        ((p * k1 + off).round() - (p * k0 + off).round() + offset) as i32
                    }))
                })
                .collect()
        };
        assert_eq!(
            estimate_step_pooled(&pooled(1.0, &mut rng)),
            StepEstimate::Step(1.0)
        );
        let est = estimate_step_pooled(&pooled(14.27, &mut rng))
            .step()
            .unwrap();
        assert!((est / 14.27 - 1.0).abs() < 0.01, "pooled: {est}");
        assert_eq!(
            estimate_step(&diff_hist(vec![0; 20_000])),
            StepEstimate::Stuck
        );
        assert_eq!(
            estimate_step(&diff_hist(vec![7; 20_000])),
            StepEstimate::Stuck
        );
        assert_eq!(estimate_step(&DiffHistogram::new()), StepEstimate::Stuck);
        assert_eq!(estimate_step(&diff_hist(vec![3, -3])), StepEstimate::TooFew);
        assert_eq!(
            estimate_step(&diff_hist((0..n - 1).map(|i| (i % 9) as i32))),
            StepEstimate::TooFew
        );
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
