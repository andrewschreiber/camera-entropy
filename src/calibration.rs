// SPDX-License-Identifier: Apache-2.0
//! Per-device calibration from a burst of frames at several brightness levels.
//!
//! The routine (all on disjoint frame pairs, so fixed-pattern noise cancels):
//! 1. **Clean planes:** per Bayer phase, the correlation of pair differences with same-plane
//!    neighbours (and, for green, the diagonal other-green neighbours). A spatially filtered
//!    plane correlates (iPhone 17: blue +0.17, green +0.215); a clean one does not (red ≤ 0.008).
//! 2. **Gain step:** the period of the digital-gain comb in the clean planes' pair differences
//!    (`health::estimate_step`; 1.0 = no comb).
//! 3. **Photon transfer:** per pixel, mean signal `S` above black and temporal variance
//!    `sum(r^2) / 2P`, where `r` is `d` less its signal bin's mean in that pair (flicker is not
//!    noise); binned by `S` and fitted `var = intercept + slope * S` (slope = conversion gain in
//!    DN/e⁻; iPhone 17 red: 194.3 + 7.788 S).
//! 4. **Pixel mask:** pixels whose pooled variance is far below (or above) the fit's prediction.
//! 5. **Assessed bound:** the model's `h` at the brightest calibrated signal bin, so live
//!    accounting never extrapolates the fit upward; optionally capped by an external assessment.

use crate::frame::{self, Cfa, FrameError, Plane, RawFrame};
use crate::health;
use crate::model;

/// Smallest photon-transfer slope (conversion gain) accepted, DN/e⁻: 100 electrons per DN.
/// Real sensors are well above it (iPhone 17 red: 7.8; a 14-bit sensor with a 100,000 e⁻ full
/// well: 0.16). The model's cost grows as `sqrt(S / slope)`, so a near-zero slope from a
/// corrupted calibration, or a fit over frames with no shot noise, would stall
/// [`crate::Generator::new`] for minutes.
pub const MIN_PTC_SLOPE: f64 = 0.01;

/// Pixels excluded from symbol extraction (1 bit per frame pixel, raster order).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PixelMask {
    bits: Vec<u64>,
    len: usize,
}

impl PixelMask {
    pub fn new(len: usize) -> PixelMask {
        PixelMask {
            bits: vec![0; len.div_ceil(64)],
            len,
        }
    }

    #[inline]
    pub fn is_masked(&self, idx: usize) -> bool {
        (self.bits[idx / 64] >> (idx % 64)) & 1 == 1
    }

    pub fn set(&mut self, idx: usize) {
        self.bits[idx / 64] |= 1 << (idx % 64);
    }

    pub fn count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// What a device's calibration establishes. Valid only for the recorded geometry and capture
/// settings; the generator refuses frames that differ.
#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    pub device: String,
    pub width: u32,
    pub height: u32,
    pub cfa: Cfa,
    pub black_level: u16,
    pub white_level: u16,
    pub iso: u32,
    pub exposure_ns: u64,
    /// Clean planes by phase index (`2 * (y % 2) + x % 2`).
    pub clean: [bool; 4],
    /// Worst same-plane correlation of pair differences, by phase index.
    pub plane_corr: [f64; 4],
    /// Digital-gain step in DN (1.0 = no comb).
    pub gain_step: f64,
    /// Photon-transfer slope (conversion gain), DN/e⁻.
    pub ptc_slope: f64,
    /// Photon-transfer intercept (read noise + quantization variance), DN².
    pub ptc_intercept: f64,
    /// Read noise in e⁻ (intercept minus `step^2 / 12`).
    pub read_noise_e: f64,
    /// Signal range (DN above black) covered by the fit.
    pub signal_min: f64,
    pub signal_max: f64,
    /// Assessed upper bound on credited min-entropy per symbol, bits.
    pub h_bound: f64,
    pub mask: PixelMask,
}

#[derive(Clone, Debug)]
pub struct CalConfig {
    pub device: String,
    /// A plane is clean when its worst neighbour correlation is at most this.
    pub max_plane_corr: f64,
    /// Restrict the clean planes to these (e.g. `[Plane::R]` on iPhone).
    pub only_planes: Option<Vec<Plane>>,
    /// Mask a pixel whose pooled variance / predicted variance is below `mask_low` ...
    pub mask_low: f64,
    /// ... or above `mask_high` (defects, random telegraph noise).
    pub mask_high: f64,
    /// Signal bins with fewer pixels are left out of the fit.
    pub min_bin_count: usize,
    /// The fit needs `signal_max / signal_min` at least this.
    pub min_signal_span: f64,
    /// External assessed bound (e.g. from an SP 800-90B run); the smaller bound wins.
    pub assessed_bound: Option<f64>,
    /// The brightest level's mean clean-plane signal must be at least this times the dimmest
    /// level's. Both capture modes change the light between levels (lit scene: the user;
    /// face-down: the screen at 15 % to 100 %), so levels that agree mean the light did not
    /// reach the sensor as intended (2026-12-07: face-down mode run face up under a ceiling
    /// light calibrated from the room's own contrast).
    pub min_level_ratio: f64,
}

impl Default for CalConfig {
    fn default() -> Self {
        CalConfig {
            device: String::new(),
            max_plane_corr: 0.03,
            only_planes: None,
            mask_low: 0.5,
            mask_high: 3.0,
            min_bin_count: 50,
            min_signal_span: 2.0,
            assessed_bound: None,
            min_level_ratio: 2.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum CalError {
    NoFrames,
    Frame(FrameError),
    /// Frames disagree on this setting.
    Inconsistent(&'static str),
    /// A level has fewer than 4 frames (2 disjoint pairs).
    TooFewFrames {
        level: usize,
    },
    NoCleanPlane {
        corr: [f64; 4],
    },
    /// The comb could not be measured: fewer than two distinct pair differences (a stuck or
    /// empty sensor) or fewer than `health::COMB_MIN_DIFFS` of them.
    NoComb,
    PtcFit(&'static str),
    Decode(&'static str),
    /// The calibration's values break a rule of [`Calibration::validate`].
    Invalid(&'static str),
    /// A stored calibration from an older estimator (`found` is its format version, `current`
    /// this build's). Its numbers were measured by code that no longer runs (`VCAL1` recorded
    /// the comb step from raw codes, which gave 1 on the iPhone 13 mini's 14.27 DN grid):
    /// recalibrate.
    Stale {
        found: u32,
        current: u32,
    },
    /// The levels' mean signals (DN above black, clean planes) span less than
    /// `CalConfig::min_level_ratio`.
    LevelsTooClose {
        dimmest: f64,
        brightest: f64,
        needed: f64,
    },
}

impl std::fmt::Display for CalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CalError::LevelsTooClose {
                dimmest,
                brightest,
                needed,
            } => write!(
                f,
                "the light did not change between calibration levels (mean signal {dimmest:.1} \
                 to {brightest:.1} DN, needs {needed}x): in face-down mode lay the phone face \
                 down on white paper; in lit-scene mode change the light between levels"
            ),
            CalError::Stale { found, current } => write!(
                f,
                "the stored calibration is format {found}, from an older estimator; this build \
                 needs format {current}: recalibrate"
            ),
            _ => write!(f, "{self:?}"),
        }
    }
}

impl std::error::Error for CalError {}

/// Worst |correlation| of pair differences with same-plane neighbours, per phase.
fn plane_correlations(levels: &[Vec<RawFrame>]) -> [f64; 4] {
    let f0 = &levels[0][0];
    let (w, h) = (f0.width as usize, f0.height as usize);
    let planes = f0.cfa.planes();
    let mut worst = [0f64; 4];
    let mut d = vec![0f64; w * h];
    for level in levels {
        for p in 0..(level.len() / 2).min(2) {
            let (a, b) = (&level[2 * p], &level[2 * p + 1]);
            for (o, (x0, x1)) in d.iter_mut().zip(a.samples.iter().zip(&b.samples)) {
                *o = *x1 as f64 - *x0 as f64;
            }
            for (ph, wst) in worst.iter_mut().enumerate() {
                let (py, px) = (ph / 2, ph % 2);
                let green = matches!(planes[ph], Plane::Gr | Plane::Gb);
                let mut offs: Vec<(isize, isize)> = vec![(0, 2), (2, 0), (2, 2), (2, -2)];
                if green {
                    offs.extend([(1, 1), (1, -1)]);
                }
                for (dy, dx) in offs {
                    let mut acc = [0f64; 6];
                    for y in (py..h.saturating_sub(2)).step_by(2) {
                        for x in ((px + 2)..w.saturating_sub(2)).step_by(2) {
                            let (yy, xx) = ((y as isize + dy) as usize, (x as isize + dx) as usize);
                            let (va, vb) = (d[y * w + x], d[yy * w + xx]);
                            acc[0] += 1.0;
                            acc[1] += va;
                            acc[2] += vb;
                            acc[3] += va * vb;
                            acc[4] += va * va;
                            acc[5] += vb * vb;
                        }
                    }
                    *wst = wst.max(health::pearson(&acc).abs());
                }
            }
        }
    }
    worst
}

/// Calibrate from `levels`: each level is a burst (at least 4 frames) at one constant
/// illumination; all frames share geometry and capture settings.
///
/// # Known limit: the black level is trusted
///
/// The frames' reported `black_level` is not measured. Every signal `S` is taken as DN above it,
/// in the fit and in the live credit. If the reported value is below the true black level by
/// `Δ` DN, every `S` is `Δ` too high. The photon-transfer intercept is a free parameter, so it
/// absorbs the error (`var = (o − slope·Δ) + slope·S`), and the fit, the pixel mask and the
/// live noise-model checks still agree with the frames. The credit, which grows with `S`, is
/// then too high, and no [`crate::HealthEvent`] is raised. Pass a black level that you trust.
/// The fix (measure the black level and the read noise from dark frames) is future work.
pub fn calibrate(levels: &[Vec<RawFrame>], cfg: &CalConfig) -> Result<Calibration, CalError> {
    let f0 = levels
        .first()
        .and_then(|l| l.first())
        .ok_or(CalError::NoFrames)?;
    for (li, level) in levels.iter().enumerate() {
        if level.len() < 4 {
            return Err(CalError::TooFewFrames { level: li });
        }
        for f in level {
            f.validate().map_err(CalError::Frame)?;
            if let Some(field) = f0.settings().mismatch(&f.settings()) {
                return Err(CalError::Inconsistent(field));
            }
        }
    }
    let (w, h) = (f0.width as usize, f0.height as usize);
    let (black, white) = (f0.black_level, f0.white_level);

    // 1. Clean planes.
    let plane_corr = plane_correlations(levels);
    let planes = f0.cfa.planes();
    let mut clean = [false; 4];
    for ph in 0..4 {
        let allowed = cfg
            .only_planes
            .as_ref()
            .is_none_or(|ps| ps.contains(&planes[ph]));
        clean[ph] = allowed && plane_corr[ph] <= cfg.max_plane_corr;
    }
    if !clean.iter().any(|&c| c) {
        return Err(CalError::NoCleanPlane { corr: plane_corr });
    }
    let idxs: Vec<u32> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (y, x)))
        .filter(|&(y, x)| clean[2 * (y % 2) + x % 2])
        .map(|(y, x)| (y * w + x) as u32)
        .collect();

    // 1b. The light must change between levels (CalConfig::min_level_ratio).
    let means: Vec<f64> = levels
        .iter()
        .map(|level| {
            let sum: f64 = level
                .iter()
                .flat_map(|f| idxs.iter().map(move |&i| f.samples[i as usize]))
                .map(|v| v as f64 - black as f64)
                .sum();
            sum / (level.len() * idxs.len()).max(1) as f64
        })
        .collect();
    let dimmest = means.iter().copied().fold(f64::INFINITY, f64::min);
    let brightest = means.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !(brightest > 0.0 && brightest >= cfg.min_level_ratio * dimmest.max(0.0)) {
        return Err(CalError::LevelsTooClose {
            dimmest,
            brightest,
            needed: cfg.min_level_ratio,
        });
    }

    // 2. Gain step from the clean planes' pair differences (unclipped), which keep each pixel's
    //    grid offset out, one histogram per pair so a brightness change between the two frames
    //    of a pair cannot fake or hide a comb (see `health::estimate_step_pooled`).
    let mut pair_diffs = Vec::new();
    for level in levels {
        for p in level.chunks_exact(2) {
            let (a, b) = (&p[0].samples, &p[1].samples);
            let mut diffs = health::DiffHistogram::new();
            for &i in &idxs {
                let (va, vb) = (a[i as usize], b[i as usize]);
                if va != 0 && vb != 0 && va < white && vb < white {
                    diffs.add(vb as i32 - va as i32);
                }
            }
            pair_diffs.push(diffs);
        }
    }
    let gain_step = health::estimate_step_pooled(&pair_diffs)
        .step()
        .ok_or(CalError::NoComb)?;

    // 3. Per-level per-pixel statistics, binned for the fit.
    let nc = idxs.len();
    let mut bins = vec![(0usize, 0f64, 0f64); model::NBINS];
    let mut st = LevelStats::new(nc);
    for level in levels {
        st.compute(level, &idxs, black, white);
        for k in 0..nc {
            if let Some((s, var)) = st.pixel(k) {
                let b = model::bin_of(s);
                if b > 0 {
                    bins[b].0 += 1;
                    bins[b].1 += s;
                    bins[b].2 += var;
                }
            }
        }
    }
    let pts: Vec<(f64, f64, f64)> = bins
        .iter()
        .filter(|b| b.0 >= cfg.min_bin_count)
        .map(|b| (b.1 / b.0 as f64, b.2 / b.0 as f64, b.0 as f64))
        .collect();
    if pts.len() < 3 {
        return Err(CalError::PtcFit("fewer than 3 populated signal bins"));
    }
    let signal_min = pts.iter().map(|p| p.0).fold(f64::MAX, f64::min);
    let signal_max = pts.iter().map(|p| p.0).fold(0.0, f64::max);
    if signal_max < cfg.min_signal_span * signal_min {
        return Err(CalError::PtcFit(
            "signal span too narrow: add brighter or darker levels",
        ));
    }
    // Weights n / var^2: the sampling variance of a variance estimate is about 2 var^2 / n.
    let wpts: Vec<(f64, f64, f64)> = pts
        .iter()
        .map(|p| (p.0, p.1, p.2 / (p.1 * p.1).max(1e-9)))
        .collect();
    let (ptc_slope, ptc_intercept, _) =
        model::wls(&wpts).ok_or(CalError::PtcFit("degenerate fit"))?;
    if ptc_slope <= 0.0 {
        return Err(CalError::PtcFit("variance does not grow with signal"));
    }
    if ptc_slope < MIN_PTC_SLOPE {
        return Err(CalError::PtcFit(
            "slope below MIN_PTC_SLOPE: no measurable shot noise",
        ));
    }
    // A frame's variance is at least the quantization's `step^2 / 12`, but the fitted intercept
    // can fall below it, even below 0, when read noise is small next to the fit's noise
    // (review 2026-12-08: a synthetic sensor with no read noise, whose electron lattice reads
    // as a 7.8 DN step and so has a floor near 5.1, gave -9.9 to 15.8 DN^2 over 12 seeds, 5 of
    // them <= 0). An intercept near 0 made the model weights `1 / (o + g S)^2` blow up at low
    // signal. Raise it to the floor. The credit does not use it (`model::h_diff` takes the
    // slope and the step). A larger intercept lowers the signal lower bound, widens the
    // saturation margin, and raises the variance the noise-model checks and the pixel mask
    // expect: all toward refusing. It also widens the scene-change threshold, by at most
    // `step / sqrt(12)` in sd, which is lenient but small.
    let ptc_intercept = ptc_intercept.max(gain_step * gain_step / 12.0);
    let read_noise_e = (ptc_intercept - gain_step * gain_step / 12.0)
        .max(0.0)
        .sqrt()
        / ptc_slope;

    // 4. Pixel mask: mean over levels of observed / predicted variance (a second pass, so each
    //    level counts equally and the test has 2P degrees of freedom per level).
    let mut ratio_sum = vec![0f32; nc];
    let mut ratio_n = vec![0u32; nc];
    for level in levels {
        st.compute(level, &idxs, black, white);
        for k in 0..nc {
            if let Some((s, var)) = st.pixel(k) {
                let pred = (ptc_intercept + ptc_slope * s.max(0.0)).max(1e-9);
                ratio_sum[k] += (var / pred) as f32;
                ratio_n[k] += 1;
            }
        }
    }
    let mut mask = PixelMask::new(w * h);
    for k in 0..nc {
        let ratio = ratio_sum[k] as f64 / ratio_n[k].max(1) as f64;
        if ratio_n[k] == 0 || ratio < cfg.mask_low || ratio > cfg.mask_high {
            mask.set(idxs[k] as usize);
        }
    }

    // 5. Assessed bound at the brightest populated bin's lower edge.
    let top = bins
        .iter()
        .rposition(|b| b.0 >= cfg.min_bin_count)
        .unwrap_or(0);
    let mut h_bound = model::h_diff(model::bin_lo(top), ptc_slope, gain_step, 16);
    if let Some(ext) = cfg.assessed_bound {
        h_bound = h_bound.min(ext);
    }

    let cal = Calibration {
        device: cfg.device.clone(),
        width: f0.width,
        height: f0.height,
        cfa: f0.cfa,
        black_level: black,
        white_level: white,
        iso: f0.iso,
        exposure_ns: f0.exposure_ns,
        clean,
        plane_corr,
        gain_step,
        ptc_slope,
        ptc_intercept,
        read_noise_e,
        signal_min,
        signal_max,
        h_bound,
        mask,
    };
    cal.validate()?;
    Ok(cal)
}

/// Per-pixel sums over one level's disjoint pairs.
struct LevelStats {
    sum_v: Vec<u64>,
    /// Sum over pairs of `(d - mean d of the pixel's signal bin in that pair)^2`.
    sum_r2: Vec<f64>,
    clipped: Vec<bool>,
    bin_d: Vec<(i64, u32)>,
    np: usize,
    black: f64,
}

impl LevelStats {
    fn new(nc: usize) -> LevelStats {
        LevelStats {
            sum_v: vec![0; nc],
            sum_r2: vec![0.0; nc],
            clipped: vec![false; nc],
            bin_d: vec![(0, 0); model::NBINS],
            np: 0,
            black: 0.0,
        }
    }

    fn compute(&mut self, level: &[RawFrame], idxs: &[u32], black: u16, white: u16) {
        self.sum_v.fill(0);
        self.sum_r2.fill(0.0);
        self.clipped.fill(false);
        self.np = level.len() / 2;
        self.black = black as f64;
        let clip = |v: u16| v == 0 || v >= white;
        let bin = |va: u16, vb: u16| model::bin_of((va as f64 + vb as f64) / 2.0 - black as f64);
        for p in 0..self.np {
            let (a, b) = (&level[2 * p].samples, &level[2 * p + 1].samples);
            // A frame-to-frame illumination change (flicker) shifts d in proportion to the
            // signal. It is not noise: remove each signal bin's mean d in this pair, as the
            // live path does per block.
            self.bin_d.fill((0, 0));
            for &i in idxs {
                let (va, vb) = (a[i as usize], b[i as usize]);
                if !clip(va) && !clip(vb) {
                    let e = &mut self.bin_d[bin(va, vb)];
                    e.0 += vb as i64 - va as i64;
                    e.1 += 1;
                }
            }
            for (k, &i) in idxs.iter().enumerate() {
                let (va, vb) = (a[i as usize], b[i as usize]);
                self.sum_v[k] += va as u64 + vb as u64;
                self.clipped[k] |= clip(va) || clip(vb);
                let (sd, n) = self.bin_d[bin(va, vb)];
                let r = (vb as i64 - va as i64) as f64 - sd as f64 / n.max(1) as f64;
                self.sum_r2[k] += r * r;
            }
        }
    }

    /// `(signal above black, temporal variance)` of pixel `k`, unless clipped.
    fn pixel(&self, k: usize) -> Option<(f64, f64)> {
        if self.clipped[k] || self.np == 0 {
            return None;
        }
        let s = self.sum_v[k] as f64 / (2 * self.np) as f64 - self.black;
        Some((s, self.sum_r2[k] / (2 * self.np) as f64))
    }
}

/// Version of the stored calibration format, and of the estimators behind its numbers. Bump it
/// whenever calibration measures a stored value differently, so an old calibration is refused
/// as [`CalError::Stale`] instead of driving the live checks with stale numbers.
/// - 1: first format.
/// - 2 (2026-12-08): the comb step comes from pair differences (`health::estimate_step_pooled`);
///   version 1 took the median gap of raw codes and stored 1 on gridded sensors. The `PtcSlope`
///   fit weights changed too (model variance).
pub const CAL_FORMAT_VERSION: u32 = 2;
const MAGIC: &[u8; 8] = b"VCAL2\0\0\0";

impl Calibration {
    /// Versioned little-endian encoding, for a caller to store per device.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o = Vec::new();
        o.extend_from_slice(MAGIC);
        let dev = self.device.as_bytes();
        o.extend_from_slice(&(dev.len().min(u16::MAX as usize) as u16).to_le_bytes());
        o.extend_from_slice(&dev[..dev.len().min(u16::MAX as usize)]);
        o.extend_from_slice(&self.width.to_le_bytes());
        o.extend_from_slice(&self.height.to_le_bytes());
        o.push(self.cfa.code());
        o.extend_from_slice(&self.black_level.to_le_bytes());
        o.extend_from_slice(&self.white_level.to_le_bytes());
        o.extend_from_slice(&self.iso.to_le_bytes());
        o.extend_from_slice(&self.exposure_ns.to_le_bytes());
        o.push(
            self.clean
                .iter()
                .enumerate()
                .map(|(i, &c)| (c as u8) << i)
                .sum(),
        );
        for v in self.plane_corr.iter().chain(&[
            self.gain_step,
            self.ptc_slope,
            self.ptc_intercept,
            self.read_noise_e,
            self.signal_min,
            self.signal_max,
            self.h_bound,
        ]) {
            o.extend_from_slice(&v.to_le_bytes());
        }
        o.extend_from_slice(&(self.mask.len as u64).to_le_bytes());
        for wd in &self.mask.bits {
            o.extend_from_slice(&wd.to_le_bytes());
        }
        o
    }

    pub fn from_bytes(b: &[u8]) -> Result<Calibration, CalError> {
        let mut r = Reader { b, i: 0 };
        let magic = r.take(8)?;
        if magic != MAGIC {
            // "VCALn\0\0\0" with an older n: a known format, measured by older code.
            if magic[..4] == *b"VCAL" && magic[5..] == [0, 0, 0] && magic[4].is_ascii_digit() {
                let found = (magic[4] - b'0') as u32;
                if found < CAL_FORMAT_VERSION {
                    return Err(CalError::Stale {
                        found,
                        current: CAL_FORMAT_VERSION,
                    });
                }
            }
            return Err(CalError::Decode("bad magic"));
        }
        let dl = u16::from_le_bytes(r.arr()?) as usize;
        let device =
            String::from_utf8(r.take(dl)?.to_vec()).map_err(|_| CalError::Decode("device"))?;
        let width = u32::from_le_bytes(r.arr()?);
        let height = u32::from_le_bytes(r.arr()?);
        let cfa = Cfa::from_code(r.take(1)?[0]).ok_or(CalError::Decode("cfa"))?;
        let black_level = u16::from_le_bytes(r.arr()?);
        let white_level = u16::from_le_bytes(r.arr()?);
        let iso = u32::from_le_bytes(r.arr()?);
        let exposure_ns = u64::from_le_bytes(r.arr()?);
        let cb = r.take(1)?[0];
        let clean = [cb & 1 != 0, cb & 2 != 0, cb & 4 != 0, cb & 8 != 0];
        let mut f = [0f64; 11];
        for v in f.iter_mut() {
            *v = f64::from_le_bytes(r.arr()?);
        }
        // Check the geometry, the mask length and the bytes left before the mask is allocated:
        // a corrupted header must not be able to ask for an allocation that aborts.
        frame::check_geometry(width, height, black_level, white_level)
            .map_err(|_| CalError::Decode("geometry or levels"))?;
        let len = u64::from_le_bytes(r.arr()?);
        let len = usize::try_from(len)
            .ok()
            .filter(|&l| l == frame::pixel_count(width, height))
            .ok_or(CalError::Decode("mask length"))?;
        if b.len() - r.i != len.div_ceil(64) * 8 {
            return Err(CalError::Decode("mask bytes"));
        }
        let mut mask = PixelMask::new(len);
        for wd in mask.bits.iter_mut() {
            *wd = u64::from_le_bytes(r.arr()?);
        }
        let cal = Calibration {
            device,
            width,
            height,
            cfa,
            black_level,
            white_level,
            iso,
            exposure_ns,
            clean,
            plane_corr: [f[0], f[1], f[2], f[3]],
            gain_step: f[4],
            ptc_slope: f[5],
            ptc_intercept: f[6],
            read_noise_e: f[7],
            signal_min: f[8],
            signal_max: f[9],
            h_bound: f[10],
            mask,
        };
        cal.validate()?;
        Ok(cal)
    }

    /// Checks the rules every calibration must meet before a generator uses it: the frame
    /// geometry and level rules ([`RawFrame::validate`]), a mask of `width * height` pixels,
    /// finite numbers, `gain_step >= 1`, `ptc_slope >= MIN_PTC_SLOPE`, an intercept at least the
    /// quantization variance `gain_step^2 / 12`, and `h_bound` in `0..=16`. [`calibrate`],
    /// [`Calibration::from_bytes`] and [`crate::Generator::new`] all call it, because the fields
    /// are public.
    pub fn validate(&self) -> Result<(), CalError> {
        self.check().map_err(CalError::Invalid)
    }

    pub(crate) fn settings(&self) -> frame::Settings {
        frame::Settings {
            width: self.width,
            height: self.height,
            cfa: self.cfa,
            black_level: self.black_level,
            white_level: self.white_level,
            iso: self.iso,
            exposure_ns: self.exposure_ns,
        }
    }

    pub(crate) fn check(&self) -> Result<(), &'static str> {
        frame::check_geometry(self.width, self.height, self.black_level, self.white_level)
            .map_err(|e| match e {
                FrameError::BadLevels => "white_level must be above black_level",
                _ => "width and height must be even and in 4..=32768",
            })?;
        if self.mask.len() != frame::pixel_count(self.width, self.height) {
            return Err("mask size does not match the frame");
        }
        let scalars = [
            self.gain_step,
            self.ptc_slope,
            self.ptc_intercept,
            self.read_noise_e,
            self.signal_min,
            self.signal_max,
            self.h_bound,
        ];
        if !self
            .plane_corr
            .iter()
            .chain(&scalars)
            .all(|v| v.is_finite())
        {
            return Err("calibration values must be finite");
        }
        if !(self.gain_step >= 1.0
            && self.ptc_slope >= MIN_PTC_SLOPE
            && self.ptc_intercept >= self.gain_step * self.gain_step / 12.0
            && (0.0..=16.0).contains(&self.h_bound))
        {
            return Err("calibration values out of range");
        }
        Ok(())
    }
}

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], CalError> {
        let s = self
            .b
            .get(self.i..self.i + n)
            .ok_or(CalError::Decode("truncated"))?;
        self.i += n;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N], CalError> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Calibration recovers the synthetic sensor's red-only clean plane, comb step, photon-
    /// transfer slope and read noise, masks its noiseless pixels, and survives a round trip.
    #[test]
    fn recovers_synthetic_sensor() {
        let (sensor, cal) = crate::synth::fixture();
        let red = sensor.cfa.phase_of(Plane::R);
        for ph in 0..4 {
            assert_eq!(
                cal.clean[ph],
                ph == red,
                "phase {ph}: corr {:?}",
                cal.plane_corr
            );
        }
        assert!(
            (cal.gain_step / sensor.step - 1.0).abs() < 0.01,
            "step {}",
            cal.gain_step
        );
        assert!(
            (cal.ptc_slope / sensor.gain - 1.0).abs() < 0.05,
            "slope {}",
            cal.ptc_slope
        );
        // var = g^2 read^2 + step^2 / 12 = 213.5 DN^2 for the synthetic sensor.
        let want_o = (sensor.gain * sensor.read_e).powi(2) + sensor.step.powi(2) / 12.0;
        assert!(
            (cal.ptc_intercept / want_o - 1.0).abs() < 0.2,
            "intercept {}",
            cal.ptc_intercept
        );
        assert!(
            (cal.read_noise_e / sensor.read_e - 1.0).abs() < 0.2,
            "read {}",
            cal.read_noise_e
        );
        let (w, h) = (sensor.width as usize, sensor.height as usize);
        let red_idx: Vec<usize> = (0..w * h)
            .filter(|&i| 2 * ((i / w) % 2) + (i % w) % 2 == red)
            .collect();
        let dead = red_idx.iter().filter(|&&i| i % sensor.dead_every == 0);
        assert!(dead.clone().count() > 0 && dead.clone().all(|&i| cal.mask.is_masked(i)));
        let live_masked = red_idx
            .iter()
            .filter(|&&i| i % sensor.dead_every != 0 && cal.mask.is_masked(i));
        let lm = live_masked.count();
        assert!(
            lm * 50 < red_idx.len(),
            "too many live pixels masked: {lm} of {}",
            red_idx.len()
        );
        assert!(
            cal.h_bound > 4.0 && cal.h_bound < 6.0,
            "h_bound {}",
            cal.h_bound
        );
        assert_eq!(Calibration::from_bytes(&cal.to_bytes()), Ok(cal.clone()));
        // A calibration stored by an older estimator is refused as stale, not decoded.
        let mut old = cal.to_bytes();
        old[..8].copy_from_slice(b"VCAL1\0\0\0");
        assert_eq!(
            Calibration::from_bytes(&old),
            Err(CalError::Stale {
                found: 1,
                current: CAL_FORMAT_VERSION
            })
        );
        old[..8].copy_from_slice(b"XCAL1\0\0\0");
        assert_eq!(
            Calibration::from_bytes(&old),
            Err(CalError::Decode("bad magic"))
        );
    }

    /// A stored `VCAL2` header that ends right after the mask length.
    fn header(width: u32, height: u32, black: u16, white: u16, mask_len: u64) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&width.to_le_bytes());
        b.extend_from_slice(&height.to_le_bytes());
        b.push(0);
        b.extend_from_slice(&black.to_le_bytes());
        b.extend_from_slice(&white.to_le_bytes());
        b.extend_from_slice(&[0; 4 + 8 + 1]);
        for v in [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0, 4.0f64] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&mask_len.to_le_bytes());
        b
    }

    /// Regression (library review 2026-12-16): a 132-byte header asked for a 2.3e18-byte mask
    /// and aborted the process, which no `catch_unwind` can turn into an error. The geometry
    /// and the mask length are checked against the bytes left before anything is allocated.
    #[test]
    fn corrupted_headers_are_refused_before_allocating() {
        let huge = header(u32::MAX, u32::MAX, 0, 1023, (u32::MAX as u64).pow(2));
        assert_eq!(huge.len(), 132);
        assert!(matches!(
            Calibration::from_bytes(&huge),
            Err(CalError::Decode(_))
        ));
        // In range, but the 128 MiB mask is missing.
        let short = header(1 << 15, 1 << 15, 0, 1023, 1 << 30);
        assert_eq!(
            Calibration::from_bytes(&short),
            Err(CalError::Decode("mask bytes"))
        );
        // A 32-bit target would wrap 65536 * 65536 to 0.
        let wraps = header(1 << 16, 1 << 16, 0, 1023, 0);
        assert!(Calibration::from_bytes(&wraps).is_err());
    }

    /// Regression (library review 2026-12-16): a stored calibration with `white_level <
    /// black_level` decoded, then made `Generator::new` panic (debug) or allocate without
    /// bound (release); a near-zero slope stalled it for minutes. Decoding, `validate` and
    /// `Generator::new` refuse every such calibration.
    #[test]
    fn invalid_calibrations_are_refused() {
        let (_, cal) = crate::synth::fixture();
        assert_eq!(cal.validate(), Ok(()));
        let breaks: [fn(&mut Calibration); 7] = [
            |c| (c.black_level, c.white_level) = (3000, 1000),
            |c| c.white_level = c.black_level,
            |c| c.width += 1,
            |c| c.ptc_slope = 1e-4,
            |c| c.h_bound = f64::NAN,
            |c| c.plane_corr[0] = f64::INFINITY,
            |c| c.gain_step = 0.5,
        ];
        for (i, f) in breaks.iter().enumerate() {
            let mut bad = cal.clone();
            f(&mut bad);
            assert!(matches!(bad.validate(), Err(CalError::Invalid(_))), "{i}");
            assert!(Calibration::from_bytes(&bad.to_bytes()).is_err(), "{i}");
            assert!(
                matches!(
                    crate::Generator::new(bad, crate::Config::default()),
                    Err(crate::ConfigError::Invalid(_))
                ),
                "{i}"
            );
        }
    }

    /// Regression (library review 2026-12-16): the per-pixel level count was a `u8`. With 256
    /// levels it overflowed (a panic in debug; in release it wrapped to 0 and every pixel was
    /// masked while calibrate still returned `Ok`).
    #[test]
    fn many_levels_do_not_overflow_the_mask_count() {
        let sensor = crate::synth::Sensor::iphone17_like(128, 96);
        let mut rng = crate::synth::Rng::new(256);
        let levels: Vec<Vec<RawFrame>> = (0..256)
            .map(|i| 150.0 + 10.0 * i as f64)
            .map(|s| (0..4).map(|_| sensor.frame(s, &mut rng)).collect())
            .collect();
        // Short levels on a small frame measure the plane correlation loosely: allow more.
        let cfg = CalConfig {
            only_planes: Some(vec![Plane::R]),
            max_plane_corr: 0.2,
            ..Default::default()
        };
        let cal = calibrate(&levels, &cfg).unwrap();
        let clean = 128 * 96 / 4;
        assert!(
            cal.mask.count() * 10 < clean,
            "{} of {clean}",
            cal.mask.count()
        );
    }

    /// Regression (first moto g run, 2026-12-07): face-down mode run face up calibrated from a
    /// room scene whose light did not follow the screen. Levels with the same light, even over
    /// a scene with a wide signal span, are refused with a reason.
    #[test]
    fn refuses_levels_whose_light_did_not_change() {
        let mut sensor = crate::synth::Sensor::iphone17_like(256, 192);
        sensor.vignette = 0.9; // a 10x span inside each frame, as a lit room gives
        let mut rng = crate::synth::Rng::new(5);
        let levels: Vec<Vec<RawFrame>> = [1000.0, 1050.0, 1100.0, 1150.0]
            .iter()
            .map(|&s| (0..8).map(|_| sensor.frame(s, &mut rng)).collect())
            .collect();
        let err = calibrate(&levels, &CalConfig::default()).unwrap_err();
        assert!(matches!(err, CalError::LevelsTooClose { .. }), "{err:?}");
        assert!(err.to_string().contains("face down"), "{err}");
    }
}
