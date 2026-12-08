//! The generator: feed raw frames, pull extracted bytes, read the claim.
//!
//! Frames pair up in arrival order: `(f0, f1), (f2, f3), ...`, so no frame is used twice.
//! Each pixel's signal is estimated from the **previous** pair, never from the pair whose
//! difference it credits. For each pair, every clean, unmasked pixel whose four values are
//! unclipped, whose estimate's lower bound gives at least `min_symbol_h`, and whose signal did not
//! move yields one symbol `round((v1 - v0) / step) mod 2^B`. Symbols fill blocks of
//! `block_symbols`. Each block is health-tested, credited `k = safety * sum(h_symbol) - leak` bits
//! of min-entropy from the live shot-noise model (capped by the calibration's assessed bound), and
//! hashed by a Toeplitz matrix with a fresh seed from the [`SeedSource`] to
//! `m = k - 2 log2(1/eps)` bits. Any failure raises a [`HealthEvent`] and discards the whole
//! pair's output; a failed pair's frames never contribute to a passing block.

use std::collections::{HashMap, HashSet};

use zeroize::Zeroize;

use crate::calibration::Calibration;
use crate::frame::RawFrame;
use crate::health::{self, BinStat, DuplicateKind, HealthEvent, PtcMethod};
use crate::model;
use crate::toeplitz;

/// Source of Toeplitz seeds. Must be independent of the camera; never the pad output.
pub trait SeedSource {
    fn fill(&mut self, buf: &mut [u8]) -> Result<(), SeedError>;
}

/// The operating system CSPRNG (`getrandom`).
#[derive(Clone, Copy, Debug, Default)]
pub struct OsSeed;

impl SeedSource for OsSeed {
    fn fill(&mut self, buf: &mut [u8]) -> Result<(), SeedError> {
        getrandom::fill(buf).map_err(|_| SeedError)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeedError;

/// Pad entropy grade, as stored in the `VPAD1` header (`entropy_grade`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Grade {
    /// Physical TRNG with an assessed bound; no health test failed in the session, apart from
    /// SP 800-90B alarms at a count consistent with their design false-alarm rate.
    Trng = 0,
    /// TRNG output XORed with CSPRNG output.
    TrngXorCsprng = 1,
    /// CSPRNG only. Never labelled a one-time pad.
    CsprngOnly = 2,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Symbols per block (the extractor input is `block_symbols * symbol_bits` bits).
    pub block_symbols: usize,
    /// Bits per symbol: the low bits of the quantized difference.
    pub symbol_bits: u32,
    /// Per-block distance from uniform is `2^-eps_log2`: 64 (default) or 128 (spec §4).
    pub eps_log2: u32,
    /// Credited `k` = safety × model min-entropy (before the leak deduction).
    pub safety: f64,
    /// Photon-transfer slope must be within calibrated ± this fraction.
    pub ptc_tolerance: f64,
    /// Fano factor must be within 1 ± this (pooled, and per well-populated bin).
    pub fano_tolerance: f64,
    /// Fit the slope only when the block's signal spans at least this ratio; else anchor it.
    pub ptc_fit_min_span: f64,
    /// Signal bins with fewer symbols are left out of the slope and pooled Fano estimates.
    pub min_bin_count: usize,
    /// Bins with at least this many symbols also get their own Fano check.
    pub bin_fano_min_count: usize,
    /// Bins with at least `min_bin_count` symbols must carry this share of a block's credit.
    pub min_tested_fraction: f64,
    /// Pixels whose signal lower bound gives less than this (bits per symbol) are not used.
    pub min_symbol_h: f64,
    /// A pixel is credited at its previous-pair signal estimate minus this many standard errors.
    pub signal_z: f64,
    /// Pixels whose estimate plus 5 single-frame sd exceeds this fraction of `white - black` are
    /// not used (clipping and full-well nonlinearity).
    pub saturation_headroom: f64,
    /// A pixel whose current-pair mean differs from its estimate by more than this many sd is
    /// skipped ...
    pub motion_z: f64,
    /// ... and a pair where more than this fraction of pixels moved fails (`SceneChange`).
    pub max_motion_fraction: f64,
    pub max_clipped_fraction: f64,
    /// A pair whose frames agree on more than this fraction of usable pixels is a duplicate.
    pub near_duplicate_fraction: f64,
    /// Cross-pair reuse check (differences standardized by the model sd): row bands hold at
    /// least this many clean pixels ...
    pub reuse_band_pixels: usize,
    /// ... and fail when the pair difference correlates with the previous pair's by more than
    /// `max(reuse_min_corr, 6 / sqrt(band pixels))`.
    pub reuse_min_corr: f64,
    /// Comb step must be within calibrated ± this fraction.
    pub comb_tolerance: f64,
    /// Halt after this many consecutive failures.
    pub max_consecutive_failures: u32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            block_symbols: 4096,
            symbol_bits: 8,
            eps_log2: 64,
            safety: 0.5,
            ptc_tolerance: 0.25,
            fano_tolerance: 0.25,
            ptc_fit_min_span: 4.0,
            min_bin_count: 32,
            bin_fano_min_count: 128,
            min_tested_fraction: 0.75,
            min_symbol_h: 0.5,
            signal_z: 3.0,
            saturation_headroom: 0.9,
            motion_z: 5.0,
            max_motion_fraction: 0.01,
            max_clipped_fraction: 0.05,
            near_duplicate_fraction: 0.9,
            reuse_band_pixels: 1024,
            reuse_min_corr: 0.1,
            comb_tolerance: 0.05,
            max_consecutive_failures: 16,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConfigError {
    Invalid(&'static str),
    /// The calibration leaves no usable pixel at `min_symbol_h`.
    NoUsablePixels,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ConfigError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedError {
    /// Too many consecutive health failures; call [`Generator::reset_halt`] after fixing the
    /// capture (e.g. re-run calibration).
    Halted,
    /// The seed source failed. The pair's output is discarded; feeding may continue.
    Seed(SeedError),
}

impl std::fmt::Display for FeedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for FeedError {}

/// The claim for one output block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockClaim {
    pub block: u64,
    /// Extractor input bits.
    pub n: usize,
    /// Credited min-entropy, bits, after the deduction for what the claim itself reveals.
    pub k: f64,
    /// Output bits.
    pub m: usize,
    /// Distance from uniform is at most `2^-eps_log2`.
    pub eps_log2: u32,
}

/// Why blocks were dropped. The four counts sum to [`Report::blocks_dropped`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Drops {
    /// A full block that failed its own health tests (90B alarms included) or had too little
    /// entropy.
    pub failed: u64,
    /// Blocks that passed but were undone because a later block of the same frame pair failed.
    /// One failure in a pair costs all the pair's earlier blocks.
    pub rolled_back: u64,
    /// Partial blocks discarded by a frame-level failure or a rollback.
    pub partial: u64,
    /// Blocks whose extraction failed (seed source error).
    pub extract: u64,
}

impl Drops {
    pub fn total(&self) -> u64 {
        self.failed + self.rolled_back + self.partial + self.extract
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub frames: u64,
    pub pairs: u64,
    pub blocks_passed: u64,
    pub blocks_dropped: u64,
    pub drops: Drops,
    /// Health-test failures (frame and block level) in this session, 90B alarms included.
    pub failures: u64,
    /// Blocks with an SP 800-90B (repetition count or adaptive proportion) alarm.
    pub alarms_90b: u64,
    /// Upper bound on the `alarms_90b` an ideal source would raise over the blocks tested
    /// (see [`health::AlarmTally`]).
    pub alarms_90b_expected: f64,
    pub last: Option<BlockClaim>,
    pub min_k: f64,
    pub min_m: usize,
    pub total_k: f64,
    pub total_m: u64,
    pub eps_log2: u32,
    /// `log2` of the union bound over all output blocks (`log2(blocks) - eps_log2`).
    pub union_eps_log2: f64,
    pub bytes_out: u64,
    pub bytes_available: usize,
    /// `Some(Grade::Trng)` once bytes exist, no health test other than the SP 800-90B pair has
    /// failed in this session, the session never halted, and the count of 90B alarms was
    /// consistent with the cutoffs' false-alarm rate at every alarm of the session (spec §4; a
    /// refusal is sticky). Every output block passed every
    /// test either way: a failing block is never output. Otherwise `None`: the output is not
    /// grade 0, and the caller mixes it with a CSPRNG (grade 1) or discards it.
    pub grade: Option<Grade>,
    pub halted: bool,
}

#[derive(Clone, Copy, Default)]
struct BinAcc {
    n: u32,
    /// Sum of the current pair's `v0 + v1 - 2 black` (the realized signal, for the checks).
    sum_s2: u64,
    sum_d: i64,
    sum_d2: u64,
}

struct Block {
    symbols: Vec<u16>,
    /// Credit bin of each symbol.
    sym_bin: Vec<u8>,
    bins: Vec<BinAcc>,
}

impl Block {
    fn reset(&mut self) {
        self.symbols.zeroize();
        self.sym_bin.zeroize();
        self.bins.iter_mut().for_each(|b| *b = BinAcc::default());
    }
}

/// Output totals; snapshotted at the start of a pair and restored if the pair fails.
#[derive(Clone)]
struct Totals {
    blocks_passed: u64,
    last: Option<BlockClaim>,
    min_k: f64,
    min_m: usize,
    total_k: f64,
    total_m: u64,
    out_len: usize,
    bit_acc: u64,
    bit_n: u32,
}

const SKIP: u8 = u8::MAX;

/// Classes of per-symbol `h` (in units of 1/`H_CLASSES_PER_BIT` bit) for the RCT and APT.
const H_CLASSES_PER_BIT: f64 = 2.0;

/// Standard normal quantile for the per-bin variance check, on the Wilson-Hilferty scale
/// (one side about `1.3e-12`).
const BIN_FANO_Z: f64 = 7.0;

/// Standard errors of the fitted photon-transfer slope allowed beyond the tolerance.
const PTC_SLOPE_Z: f64 = 6.0;

/// Range of `observed / true` variance that a Gaussian sample variance with `k` degrees of
/// freedom stays inside except with probability about `2 Phi(-z)`: Wilson-Hilferty,
/// `(chi2_k / k)^(1/3) ~ N(1 - 2/(9k), 2/(9k))`.
///
/// The per-bin Fano check used to standardize by the *measured* variance (`6 sd` with
/// `sd = var sqrt(2/(n-1))`). That shrinks the allowed band when the estimate is low, so on
/// the low side it failed at `observed / predicted < 1 / (1 + 6 sqrt(2/(n-1)))` = 0.570 for
/// `n` = 128: a 4.0-sd event (about `2.6e-5` per bin test, several per long run). The
/// moto g run's `BIN_FANO` factors 0.53-0.57 sit on that edge.
fn variance_ratio_bounds(k: f64, z: f64) -> (f64, f64) {
    let v = 2.0 / (9.0 * k.max(1.0));
    let (m, s) = (1.0 - v, z * v.sqrt());
    ((m - s).max(0.0).powi(3), (m + s).powi(3))
}

pub struct Generator<S: SeedSource> {
    cal: Calibration,
    cfg: Config,
    seed: S,
    clean_idx: Vec<u32>,
    /// Start offsets into `clean_idx` of the row bands for the reuse check.
    bands: Vec<usize>,
    /// Previous pair's `v0 + v1 - 2 * black` -> credit bin, or `SKIP`.
    bin_table: Vec<u8>,
    /// Previous pair's `v0 + v1 - 2 * black` -> largest allowed `|s2_now - s2_prev|`.
    motion_thr: Vec<u32>,
    /// Previous pair's `v0 + v1 - 2 * black` -> 1 / model sd of a pair difference.
    inv_sd: Vec<f32>,
    inv_step: f64,
    sym_mask: u16,
    leak_bits: f64,
    h_cache: HashMap<(usize, u32), f64>,
    pending: Option<RawFrame>,
    /// Hash of every frame seen in this session (8 bytes per frame).
    seen: HashSet<u64>,
    /// The last pair that passed the frame checks, interleaved `(v0, v1)` per clean pixel.
    prev: Vec<u16>,
    has_prev: bool,
    /// `prev` is a valid signal estimate for the next pair (no failure since it was taken).
    est_ok: bool,
    block: Block,
    block_id: u64,
    out: Vec<u8>,
    tot: Totals,
    events: Vec<HealthEvent>,
    consecutive_failures: u32,
    halted: bool,
    frames: u64,
    pairs: u64,
    drops: Drops,
    failures: u64,
    /// Failures that cost grade 0 by themselves: every failure except a 90B-only block, and
    /// every halt.
    hard_failures: u64,
    tally: health::AlarmTally,
    /// The current pair's `|v1 - v0|` histogram, for the comb check.
    diffs: health::DiffHistogram,
}

enum BlockOutcome {
    Passed,
    Failed,
}

impl<S: SeedSource> Generator<S> {
    pub fn new(cal: Calibration, cfg: Config, seed: S) -> Result<Self, ConfigError> {
        if !(2..=16).contains(&cfg.symbol_bits) {
            return Err(ConfigError::Invalid("symbol_bits must be 2..=16"));
        }
        if cfg.block_symbols < health::APT_WINDOW {
            return Err(ConfigError::Invalid("block_symbols below the APT window"));
        }
        if cfg.eps_log2 != 64 && cfg.eps_log2 != 128 {
            return Err(ConfigError::Invalid("eps_log2 must be 64 or 128"));
        }
        if !(cfg.safety > 0.0 && cfg.safety <= 1.0) {
            return Err(ConfigError::Invalid("safety must be in (0, 1]"));
        }
        if !(cfg.signal_z >= 0.0 && cfg.motion_z > 0.0) {
            return Err(ConfigError::Invalid("signal_z and motion_z out of range"));
        }
        if !(cal.gain_step >= 1.0
            && cal.ptc_slope > 0.0
            && cal.ptc_intercept >= 0.0
            && cal.h_bound >= 0.0)
        {
            return Err(ConfigError::Invalid("calibration values out of range"));
        }
        let (w, h) = (cal.width as usize, cal.height as usize);
        if cal.mask.len() != w * h {
            return Err(ConfigError::Invalid("mask size does not match the frame"));
        }
        let clean_idx: Vec<u32> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (y, x)))
            .filter(|&(y, x)| cal.clean[2 * (y % 2) + x % 2])
            .map(|(y, x)| (y * w + x) as u32)
            .filter(|&i| !cal.mask.is_masked(i as usize))
            .collect();
        let bands = row_bands(&clean_idx, w, cfg.reuse_band_pixels.max(1));
        let range = cal.white_level as usize - cal.black_level as usize;
        let mut bin_ok = [false; model::NBINS];
        for (b, ok) in bin_ok.iter_mut().enumerate().skip(1) {
            let lo = model::bin_lo(b);
            if lo > range as f64 {
                break;
            }
            *ok = model::h_diff(lo, cal.ptc_slope, cal.gain_step, cfg.symbol_bits)
                >= cfg.min_symbol_h;
        }
        let (g, o) = (cal.ptc_slope, cal.ptc_intercept);
        let (mut bin_table, mut motion_thr, mut inv_sd) = (Vec::new(), Vec::new(), Vec::new());
        for s2 in 0..=2 * range {
            let s = s2 as f64 / 2.0;
            let var1 = o + g * s;
            // Lower bound on the true signal from the previous pair's two-frame mean.
            let s_lo = s - cfg.signal_z * (var1 / 2.0).sqrt();
            let saturated = s + 5.0 * var1.sqrt() > cfg.saturation_headroom * range as f64;
            let b = model::bin_of(s_lo);
            bin_table.push(if b > 0 && bin_ok[b] && !saturated {
                b as u8
            } else {
                SKIP
            });
            // Two two-frame means differ with sd sqrt(var1); in sum units that is 2 sqrt(var1).
            motion_thr.push((cfg.motion_z * 2.0 * var1.sqrt()).ceil() as u32);
            inv_sd.push((1.0 / (2.0 * var1).max(1e-9).sqrt()) as f32);
        }
        if clean_idx.is_empty() || bin_table.iter().all(|&b| b == SKIP) {
            return Err(ConfigError::NoUsablePixels);
        }
        let nb = cfg.block_symbols;
        let n_bits = nb * cfg.symbol_bits as usize;
        Ok(Generator {
            inv_step: 1.0 / cal.gain_step,
            sym_mask: if cfg.symbol_bits == 16 {
                u16::MAX
            } else {
                (1u16 << cfg.symbol_bits) - 1
            },
            // The claim reveals m (one of at most n + 1 values) and that the block passed.
            leak_bits: ((n_bits + 1) as f64).log2().ceil() + 1.0,
            prev: vec![0; 2 * clean_idx.len()],
            clean_idx,
            bands,
            bin_table,
            motion_thr,
            inv_sd,
            h_cache: HashMap::new(),
            pending: None,
            seen: HashSet::new(),
            has_prev: false,
            est_ok: false,
            block: Block {
                symbols: Vec::with_capacity(nb),
                sym_bin: Vec::with_capacity(nb),
                bins: vec![BinAcc::default(); model::NBINS],
            },
            block_id: 0,
            out: Vec::new(),
            tot: Totals {
                blocks_passed: 0,
                last: None,
                min_k: f64::INFINITY,
                min_m: usize::MAX,
                total_k: 0.0,
                total_m: 0,
                out_len: 0,
                bit_acc: 0,
                bit_n: 0,
            },
            events: Vec::new(),
            consecutive_failures: 0,
            halted: false,
            frames: 0,
            pairs: 0,
            drops: Drops::default(),
            failures: 0,
            hard_failures: 0,
            tally: health::AlarmTally::default(),
            diffs: health::DiffHistogram::new(),
            cal,
            cfg,
            seed,
        })
    }

    /// Feed the next frame. Returns the number of new output bytes.
    pub fn feed(&mut self, frame: RawFrame) -> Result<usize, FeedError> {
        if self.halted {
            return Err(FeedError::Halted);
        }
        let before = self.out.len();
        self.frames += 1;
        let fno = self.frames;
        if let Some(field) = self.settings_mismatch(&frame) {
            self.frame_failure(HealthEvent::SettingsMismatch { frame: fno, field });
            return Ok(0);
        }
        if !self.seen.insert(self.frame_hash(&frame)) {
            self.frame_failure(HealthEvent::DuplicateFrame {
                frame: fno,
                kind: DuplicateKind::Exact,
            });
            return Ok(0);
        }
        match self.pending.take() {
            None => self.pending = Some(frame),
            Some(first) => {
                self.pairs += 1;
                self.process_pair(&first, &frame, fno)?;
            }
        }
        Ok(self.out.len().saturating_sub(before))
    }

    /// Bytes ready to read.
    pub fn available(&self) -> usize {
        self.out.len()
    }

    /// Move up to `buf.len()` output bytes into `buf`; returns how many.
    pub fn read(&mut self, buf: &mut [u8]) -> usize {
        let n = buf.len().min(self.out.len());
        buf[..n].copy_from_slice(&self.out[..n]);
        self.out.copy_within(n.., 0);
        let keep = self.out.len() - n;
        self.out[keep..].zeroize();
        self.out.truncate(keep);
        n
    }

    /// Health events since the last call.
    pub fn drain_events(&mut self) -> Vec<HealthEvent> {
        std::mem::take(&mut self.events)
    }

    /// Clear a halt (after the user fixed the capture or re-calibrated). A halt costs grade 0
    /// for the rest of the session.
    pub fn reset_halt(&mut self) {
        self.halted = false;
        self.consecutive_failures = 0;
    }

    pub fn report(&self) -> Report {
        let t = &self.tot;
        let fin = |v: f64| if v.is_finite() { v } else { 0.0 };
        Report {
            frames: self.frames,
            pairs: self.pairs,
            blocks_passed: t.blocks_passed,
            blocks_dropped: self.drops.total(),
            drops: self.drops,
            failures: self.failures,
            alarms_90b: self.tally.alarms,
            alarms_90b_expected: self.tally.expected,
            last: t.last,
            min_k: fin(t.min_k),
            min_m: if t.min_m == usize::MAX { 0 } else { t.min_m },
            total_k: t.total_k,
            total_m: t.total_m,
            eps_log2: self.cfg.eps_log2,
            union_eps_log2: if t.blocks_passed == 0 {
                f64::NEG_INFINITY
            } else {
                (t.blocks_passed as f64).log2() - self.cfg.eps_log2 as f64
            },
            bytes_out: t.total_m / 8,
            bytes_available: self.out.len(),
            grade: (t.total_m > 0 && self.hard_failures == 0 && self.tally.consistent())
                .then_some(Grade::Trng),
            halted: self.halted,
        }
    }

    pub fn calibration(&self) -> &Calibration {
        &self.cal
    }

    fn settings_mismatch(&self, f: &RawFrame) -> Option<&'static str> {
        let c = &self.cal;
        if f.validate().is_err() || f.width != c.width || f.height != c.height {
            Some("geometry")
        } else if f.cfa != c.cfa {
            Some("cfa")
        } else if f.black_level != c.black_level || f.white_level != c.white_level {
            Some("levels")
        } else if f.iso != c.iso {
            Some("iso")
        } else if f.exposure_ns != c.exposure_ns {
            Some("exposure")
        } else {
            None
        }
    }

    fn frame_hash(&self, f: &RawFrame) -> u64 {
        // FNV-1a over the used samples, four lanes.
        let mut h = [0xcbf2_9ce4_8422_2325u64; 4];
        for (j, &i) in self.clean_idx.iter().enumerate() {
            let l = &mut h[j & 3];
            *l = (*l ^ f.samples[i as usize] as u64).wrapping_mul(0x0100_0000_01b3);
        }
        h.iter().fold(0u64, |a, &x| a.rotate_left(17) ^ x)
    }

    /// Count a failure. `hard`: it costs grade 0 by itself (anything but a 90B-only block).
    fn note_failure(&mut self, hard: bool) {
        self.failures += 1;
        self.hard_failures += hard as u64;
        self.consecutive_failures += 1;
        if self.consecutive_failures >= self.cfg.max_consecutive_failures && !self.halted {
            self.halted = true;
            self.hard_failures += 1;
            self.events.push(HealthEvent::Halted {
                consecutive_failures: self.consecutive_failures,
            });
        }
    }

    fn drop_partial_block(&mut self) {
        if !self.block.symbols.is_empty() {
            self.drops.partial += 1;
            self.block_id += 1;
        }
        self.block.reset();
    }

    /// A frame-level failure: drop the pending frame and the partial block, and take a fresh
    /// signal estimate before the next symbols.
    fn frame_failure(&mut self, ev: HealthEvent) {
        self.pending = None;
        self.est_ok = false;
        self.drop_partial_block();
        self.events.push(ev);
        self.note_failure(true);
    }

    /// Undo every block completed in the current pair and drop the partial block.
    fn rollback(&mut self, snap: Totals) {
        self.out[snap.out_len..].zeroize();
        self.out.truncate(snap.out_len);
        self.drops.rolled_back += self.tot.blocks_passed - snap.blocks_passed;
        self.tot = snap;
        self.drop_partial_block();
        self.est_ok = false;
    }

    fn store_prev(&mut self, a: &RawFrame, b: &RawFrame) {
        for (j, &i) in self.clean_idx.iter().enumerate() {
            self.prev[2 * j] = a.samples[i as usize];
            self.prev[2 * j + 1] = b.samples[i as usize];
        }
        self.has_prev = true;
    }

    fn process_pair(&mut self, a: &RawFrame, b: &RawFrame, fno: u64) -> Result<(), FeedError> {
        let (black, white) = (self.cal.black_level as i32, self.cal.white_level);
        let range2 = self.bin_table.len() as i32 - 1;
        let (sa, sb) = (&a.samples, &b.samples);
        let clip = |v: u16| v == 0 || v >= white;
        let (mut clipped, mut same, mut usable, mut moved, mut checked) = (0usize, 0, 0, 0, 0);
        // Per row band: n, sum x, sum y, sum xy, sum xx, sum yy of (previous d, this d).
        let mut corr = vec![[0f64; 6]; self.bands.len()];
        let mut band = 0;
        self.diffs.clear();
        for (j, &i) in self.clean_idx.iter().enumerate() {
            while band + 1 < self.bands.len() && j >= self.bands[band + 1] {
                band += 1;
            }
            let (va, vb) = (sa[i as usize], sb[i as usize]);
            if clip(va) || clip(vb) {
                clipped += 1;
                continue;
            }
            usable += 1;
            same += (va == vb) as usize;
            self.diffs.add(vb as i32 - va as i32);
            let (pa, pb) = (self.prev[2 * j], self.prev[2 * j + 1]);
            if !self.has_prev || clip(pa) || clip(pb) {
                continue;
            }
            let s2p = (pa as i32 + pb as i32 - 2 * black).clamp(0, range2);
            // Standardized by the model sd, so a few bright pixels do not dominate the sum.
            let z = self.inv_sd[s2p as usize] as f64;
            let (x, y) = (z * (pb as f64 - pa as f64), z * (vb as f64 - va as f64));
            let c = &mut corr[band];
            c[0] += 1.0;
            c[1] += x;
            c[2] += y;
            c[3] += x * y;
            c[4] += x * x;
            c[5] += y * y;
            if self.est_ok {
                let s2c = va as i32 + vb as i32 - 2 * black;
                checked += 1;
                moved += ((s2c - s2p).unsigned_abs() > self.motion_thr[s2p as usize]) as usize;
            }
        }
        let total = self.clean_idx.len() as f64;
        if clipped as f64 > self.cfg.max_clipped_fraction * total {
            self.frame_failure(HealthEvent::Clipping {
                frame: fno,
                fraction: clipped as f64 / total,
            });
            return Ok(());
        }
        let fraction = same as f64 / usable.max(1) as f64;
        if fraction > self.cfg.near_duplicate_fraction {
            let kind = DuplicateKind::NearIdentical { fraction };
            self.frame_failure(HealthEvent::DuplicateFrame { frame: fno, kind });
            return Ok(());
        }
        for (bi, c) in corr.iter().enumerate() {
            let r = pearson(c);
            if c[0] >= 2.0 && r.abs() > self.cfg.reuse_min_corr.max(6.0 / c[0].sqrt()) {
                let kind = DuplicateKind::Correlated { band: bi, corr: r };
                self.frame_failure(HealthEvent::DuplicateFrame { frame: fno, kind });
                return Ok(());
            }
        }
        let moved_frac = moved as f64 / checked.max(1) as f64;
        if moved_frac > self.cfg.max_motion_fraction {
            self.frame_failure(HealthEvent::SceneChange {
                frame: fno,
                fraction: moved_frac,
            });
            return Ok(());
        }
        // Digital-gain comb of the pair's differences (all usable pixels): a step that moved
        // either way from the calibrated one fails. A coarser step than calibrated means the
        // model over-credits; a finer one (or none) means something now fills the comb, such
        // as a dither after the digital gain.
        let est = health::estimate_step(&self.diffs);
        let step = self.cal.gain_step;
        if !est.is_some_and(|e| (e / step - 1.0).abs() <= self.cfg.comb_tolerance) {
            self.frame_failure(HealthEvent::Comb {
                frame: fno,
                measured_step: est,
                expected_step: step,
            });
            return Ok(());
        }
        if !self.est_ok {
            // No independent signal estimate yet: this pair only primes it.
            self.store_prev(a, b);
            self.est_ok = true;
            return Ok(());
        }

        let snap = Totals {
            out_len: self.out.len(),
            ..self.tot.clone()
        };
        let mut result = Ok(());
        let mut failed = false;
        for j in 0..self.clean_idx.len() {
            let i = self.clean_idx[j] as usize;
            let (va, vb) = (sa[i], sb[i]);
            let (pa, pb) = (self.prev[2 * j], self.prev[2 * j + 1]);
            if clip(va) || clip(vb) || clip(pa) || clip(pb) {
                continue;
            }
            let s2p = pa as i32 + pb as i32 - 2 * black;
            if s2p < 0 {
                continue;
            }
            let bin = self.bin_table[s2p as usize];
            if bin == SKIP {
                continue;
            }
            let s2c = va as i32 + vb as i32 - 2 * black;
            if (s2c - s2p).unsigned_abs() > self.motion_thr[s2p as usize] {
                continue;
            }
            let d = vb as i32 - va as i32;
            let q = (d as f64 * self.inv_step).round() as i32;
            let blk = &mut self.block;
            blk.symbols.push((q as u16) & self.sym_mask);
            blk.sym_bin.push(bin);
            let acc = &mut blk.bins[bin as usize];
            acc.n += 1;
            acc.sum_s2 += s2c.max(0) as u64;
            acc.sum_d += d as i64;
            acc.sum_d2 += (d as i64 * d as i64) as u64;
            if blk.symbols.len() == self.cfg.block_symbols {
                match self.finish_block() {
                    Ok(BlockOutcome::Passed) => {}
                    Ok(BlockOutcome::Failed) => {
                        failed = true;
                        break;
                    }
                    Err(e) => {
                        failed = true;
                        result = Err(e);
                        break;
                    }
                }
            }
        }
        if failed {
            self.rollback(snap);
        }
        self.store_prev(a, b);
        result
    }

    /// Model `h` of bin `bin` at gain `g_cal * gi / 64`.
    fn h_at(&mut self, bin: usize, gi: u32) -> f64 {
        let (cal, bits) = (&self.cal, self.cfg.symbol_bits);
        *self.h_cache.entry((bin, gi)).or_insert_with(|| {
            let g = cal.ptc_slope * gi as f64 / 64.0;
            model::h_diff(model::bin_lo(bin), g, cal.gain_step, bits)
        })
    }

    fn finish_block(&mut self) -> Result<BlockOutcome, FeedError> {
        let id = self.block_id;
        self.block_id += 1;
        let (g, o) = (self.cal.ptc_slope, self.cal.ptc_intercept);
        let mut fails = Vec::new();

        // Per-bin signal and temporal variance (pair differences, mean removed).
        let mut pts = Vec::new();
        let (mut n_all, mut s_all) = (0f64, 0f64);
        for acc in self.block.bins.iter().filter(|a| a.n > 0) {
            let n = acc.n as f64;
            let s = acc.sum_s2 as f64 / (2.0 * n);
            n_all += n;
            s_all += n * s;
            if acc.n as usize >= self.cfg.min_bin_count.max(2) {
                let sd = acc.sum_d as f64;
                let var = (acc.sum_d2 as f64 - sd * sd / n) / (2.0 * (n - 1.0));
                pts.push((s, var, n));
            }
        }
        let shot_den: f64 = pts.iter().map(|p| p.2 * g * p.0).sum();
        let read_den: f64 = pts.iter().map(|p| p.2 * o).sum();
        let mut g_measured = g;
        let evidence = || -> Vec<BinStat> {
            pts.iter()
                .map(|p| BinStat {
                    n: p.2 as u32,
                    signal_dn: p.0,
                    var: p.1,
                })
                .collect()
        };
        if pts.is_empty() || shot_den < read_den {
            fails.push(HealthEvent::SignalTooLow {
                block: id,
                signal_dn: s_all / n_all.max(1.0),
            });
        } else {
            // Fano factor: shot-noise variance over the Poisson prediction, pooled ...
            let fano = pts.iter().map(|p| p.2 * (p.1 - o)).sum::<f64>() / shot_den;
            if (fano - 1.0).abs() > self.cfg.fano_tolerance {
                fails.push(HealthEvent::Fano {
                    block: id,
                    factor: fano,
                    bins: evidence(),
                });
            }
            // ... and per bin where the bin is large enough to say: outside the tolerance, and
            // outside where the bin's variance estimate can fall by chance.
            for p in pts
                .iter()
                .filter(|p| p.2 >= self.cfg.bin_fano_min_count as f64)
            {
                let shot = g * p.0;
                let f = (p.1 - o) / shot;
                let (lo, hi) = variance_ratio_bounds(p.2 - 1.0, BIN_FANO_Z);
                let ratio = p.1 / (o + shot);
                if (f - 1.0).abs() > self.cfg.fano_tolerance && !(lo..=hi).contains(&ratio) {
                    fails.push(HealthEvent::BinFano {
                        block: id,
                        signal_dn: p.0,
                        factor: f,
                        n: p.2 as u32,
                        var: p.1,
                        predicted: o + shot,
                    });
                }
            }
            // Photon-transfer slope: fitted when the block spans enough signal, else anchored.
            let smin = pts.iter().map(|p| p.0).fold(f64::MAX, f64::min);
            let smax = pts.iter().map(|p| p.0).fold(0.0, f64::max);
            let fit = (pts.len() >= 3 && smax >= self.cfg.ptc_fit_min_span * smin)
                .then(|| ptc_fit(&pts, g, o))
                .flatten();
            // A fitted slope over a few bins scatters by several percent (6.6 % sd on the
            // synthetic sensor), so the fixed tolerance alone was a 3.4-sd test there; widen
            // it to `PTC_SLOPE_Z` standard errors. The anchored slope is `g` times the pooled
            // Fano factor, whose scatter is far inside the tolerance.
            let (slope, se, method) = match fit {
                Some((slope, _, se)) => (slope, se, PtcMethod::Fit),
                None => (g * fano, 0.0, PtcMethod::Anchored),
            };
            g_measured = slope;
            let tol = self.cfg.ptc_tolerance.max(PTC_SLOPE_Z * se / g);
            if (slope / g - 1.0).abs() > tol {
                fails.push(HealthEvent::PtcSlope {
                    block: id,
                    measured: slope,
                    expected: g,
                    method,
                    se,
                    tol,
                    fano,
                    anchored: g * fano,
                    bins: evidence(),
                });
            }
        }

        // Live min-entropy: the model at each bin's lower edge, the lowest of the values at the
        // calibrated gain and at the measured gain (on the 1/64 grid either side of it), capped
        // by the assessed bound. `h` falls with the gain when g < step and rises when g >= step,
        // so neither gain is the conservative one in general.
        let ratio = if g_measured.is_finite() {
            (g_measured / g).clamp(1.0 / 64.0, 2.0)
        } else {
            1.0
        };
        let (gi_lo, gi_hi) = ((64.0 * ratio).floor() as u32, (64.0 * ratio).ceil() as u32);
        let mut h_of = [0f64; model::NBINS];
        let (mut k_raw, mut k_tested) = (0.0, 0.0);
        let counts: Vec<u32> = self.block.bins.iter().map(|a| a.n).collect();
        for (b, (&n, h_b)) in counts.iter().zip(h_of.iter_mut()).enumerate() {
            if n == 0 {
                continue;
            }
            let h = self
                .h_at(b, 64)
                .min(self.h_at(b, gi_lo.max(1)))
                .min(self.h_at(b, gi_hi.max(1)))
                .min(self.cal.h_bound);
            *h_b = h;
            k_raw += n as f64 * h;
            if n as usize >= self.cfg.min_bin_count {
                k_tested += n as f64 * h;
            }
        }
        if k_raw > 0.0 && k_tested < self.cfg.min_tested_fraction * k_raw {
            fails.push(HealthEvent::Untested {
                block: id,
                fraction: k_tested / k_raw,
            });
        }

        // SP 800-90B tests per class of credited h (half-bit classes), each at its class's
        // lowest h, so a few dim symbols do not set the cutoff for the bright bulk.
        let class_of = |h: f64| (h * H_CLASSES_PER_BIT).floor().max(0.0) as usize;
        let nclass = class_of(16.0) + 1;
        let mut class_h = vec![f64::INFINITY; nclass];
        for (b, &h) in h_of.iter().enumerate() {
            if self.block.bins[b].n > 0 {
                let c = class_of(h).min(nclass - 1);
                class_h[c] = class_h[c].min(h);
            }
        }
        let mut seqs: Vec<Vec<u16>> = vec![Vec::new(); nclass];
        for (&s, &b) in self.block.symbols.iter().zip(&self.block.sym_bin) {
            seqs[class_of(h_of[b as usize]).min(nclass - 1)].push(s);
        }
        let n_other = fails.len();
        // Upper bound on this block's 90B false-alarm chance (health::AlarmTally).
        let mut p_alarm = 0.0;
        for (seq, &h) in seqs.iter_mut().zip(&class_h) {
            if h.is_finite() && h > 0.0 {
                let c = health::rct_cutoff(h);
                let ca = health::apt_cutoff(h, health::APT_WINDOW);
                p_alarm += seq.len() as f64 * health::rct_false_alarm(h, c)
                    + (seq.len() / health::APT_WINDOW) as f64
                        * health::apt_false_alarm(h, health::APT_WINDOW, ca);
                if let Some(run) = health::repetition_count(seq, c) {
                    fails.push(HealthEvent::RepetitionCount {
                        block: id,
                        run,
                        cutoff: c,
                    });
                }
                if let Some(count) = health::adaptive_proportion(seq, health::APT_WINDOW, ca) {
                    fails.push(HealthEvent::AdaptiveProportion {
                        block: id,
                        count,
                        cutoff: ca,
                    });
                }
            }
            seq.zeroize();
        }
        let n_90b = fails.len() - n_other;
        self.tally.record(p_alarm, n_90b > 0);

        let k = self.cfg.safety * k_raw - self.leak_bits;
        let m = toeplitz::output_len(k, self.cfg.eps_log2);
        if fails.is_empty() && m == 0 {
            let needed = 2.0 * self.cfg.eps_log2 as f64;
            fails.push(HealthEvent::InsufficientEntropy {
                block: id,
                k,
                needed,
            });
        }
        if !fails.is_empty() {
            // A block whose only failures are 90B alarms is dropped, but costs grade 0 only
            // through the session count; any other failure costs it outright.
            let hard = fails.len() > n_90b;
            self.drops.failed += 1;
            self.events.extend(fails);
            self.block.reset();
            self.note_failure(hard);
            return Ok(BlockOutcome::Failed);
        }
        let r = self.extract_block(id, k, m);
        self.block.reset();
        match r {
            Ok(()) => {
                self.consecutive_failures = 0;
                Ok(BlockOutcome::Passed)
            }
            Err(e) => {
                self.drops.extract += 1;
                Err(e)
            }
        }
    }

    fn extract_block(&mut self, id: u64, k: f64, m: usize) -> Result<(), FeedError> {
        let bits = self.cfg.symbol_bits as usize;
        let n = self.block.symbols.len() * bits;
        let sw = toeplitz::seed_bits(n, m).div_ceil(64);
        let mut seed_bytes = vec![0u8; sw * 8];
        self.seed.fill(&mut seed_bytes).map_err(FeedError::Seed)?;
        let seed: Vec<u64> = seed_bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        let mut x = vec![0u64; n.div_ceil(64) + 1];
        for (i, &s) in self.block.symbols.iter().enumerate() {
            let (w, off) = (i * bits / 64, i * bits % 64);
            x[w] |= (s as u64) << off;
            if off + bits > 64 {
                x[w + 1] |= (s as u64) >> (64 - off);
            }
        }
        let mut y = toeplitz::extract(&seed, &x, n, m);
        let t = &mut self.tot;
        for (wi, &word) in y.iter().enumerate() {
            let nb = (m - 64 * wi).min(64) as u32;
            let mut v = (t.bit_acc as u128) | ((word as u128) << t.bit_n);
            let mut total = t.bit_n + nb;
            while total >= 8 {
                self.out.push(v as u8);
                v >>= 8;
                total -= 8;
            }
            t.bit_acc = v as u64;
            t.bit_n = total;
        }
        let claim = BlockClaim {
            block: id,
            n,
            k,
            m,
            eps_log2: self.cfg.eps_log2,
        };
        t.last = Some(claim);
        t.blocks_passed += 1;
        t.min_k = t.min_k.min(k);
        t.min_m = t.min_m.min(m);
        t.total_k += k;
        t.total_m += m as u64;
        x.zeroize();
        y.zeroize();
        Ok(())
    }
}

impl<S: SeedSource> Drop for Generator<S> {
    fn drop(&mut self) {
        self.out.zeroize();
        self.tot.bit_acc.zeroize();
        self.prev.zeroize();
        self.block.reset();
    }
}

/// Start offsets into `clean_idx` of row bands holding at least `min_px` clean pixels each
/// (whole image rows; a short last band joins the one before it).
fn row_bands(clean_idx: &[u32], w: usize, min_px: usize) -> Vec<usize> {
    let mut bands = vec![0usize];
    let mut row = usize::MAX;
    for (j, &i) in clean_idx.iter().enumerate() {
        let r = i as usize / w;
        if r != row {
            row = r;
            if j - bands[bands.len() - 1] >= min_px {
                bands.push(j);
            }
        }
    }
    if bands.len() > 1 && clean_idx.len() - bands[bands.len() - 1] < min_px {
        bands.pop();
    }
    bands
}

/// Photon-transfer fit of one block's bins `(signal, variance, n)`: `(slope, intercept, slope
/// standard error)`.
///
/// The weights are the inverse sampling variances of the bin variances **under the calibrated
/// model**, `(n - 1) / (2 (o + g S)^2)`, so the standard error `1 / sqrt(sxx)` is the slope's
/// sd when the model holds. (Changed 2026-12-08.) The weights used to be each bin's *measured*
/// variance, `(n - 1) / (2 var^2)`. A bin low by chance then got more weight: it pulled the
/// slope and shrank the standard error together, so the `6 se` band narrowed exactly when the
/// slope deviated (a simulation of the iPhone 13 mini run: sd of `(slope - g) / se` 1.11,
/// about 2e-6 false failures per block; with model weights 1.01 and none in 1.9 M blocks).
/// With model weights the slope is a fixed linear combination of the bin variances.
fn ptc_fit(pts: &[(f64, f64, f64)], g: f64, o: f64) -> Option<(f64, f64, f64)> {
    let w: Vec<_> = pts
        .iter()
        .map(|p| {
            let v = (o + g * p.0).max(1e-9);
            (p.0, p.1, (p.2 - 1.0) / (2.0 * v * v))
        })
        .collect();
    model::wls(&w)
}

fn pearson(s: &[f64; 6]) -> f64 {
    let [n, sx, sy, sxy, sxx, syy] = *s;
    if n < 2.0 {
        return 0.0;
    }
    let cov = sxy - sx * sy / n;
    let (vx, vy) = (sxx - sx * sx / n, syy - sy * sy / n);
    if vx <= 0.0 || vy <= 0.0 {
        return 0.0;
    }
    cov / (vx * vy).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{fixture, Noise, Rng, TestSeed};

    fn has(events: &[HealthEvent], pred: impl Fn(&HealthEvent) -> bool) -> bool {
        events.iter().any(pred)
    }

    /// End to end on Poisson + Gaussian frames: every block passes, the claim follows
    /// m = floor(k - 2 * 64), the bytes match the claim, and the grade is 0.
    #[test]
    fn end_to_end_on_physical_frames() {
        let (mut sensor, cal) = fixture();
        sensor.vignette = 0.8; // a 5x signal span: the slope is fitted, not anchored
        let mut gen = Generator::new(cal, Config::default(), TestSeed(Rng::new(1))).unwrap();
        let mut rng = Rng::new(42);
        for _ in 0..10 {
            gen.feed(sensor.frame(1000.0, &mut rng)).unwrap();
        }
        let r = gen.report();
        let ev = gen.drain_events();
        assert!(ev.is_empty(), "{ev:?}");
        assert!(r.blocks_passed >= 4 && r.blocks_dropped == 0, "{r:?}");
        let last = r.last.unwrap();
        assert_eq!(last.n, 4096 * 8);
        assert_eq!(last.m, (last.k - 128.0).floor() as usize);
        // Shot-noise model at 200..1000 DN gives 3.4..4.4 bits; credited at half, at the signal
        // lower bound, less the 17-bit leak deduction.
        let per_symbol = last.k / 4096.0;
        assert!(
            (1.4..2.2).contains(&per_symbol),
            "k per symbol {per_symbol}"
        );
        assert_eq!(r.bytes_available as u64, r.total_m / 8);
        assert_eq!(r.grade, Some(Grade::Trng));
        let mut pad = vec![0u8; r.bytes_available];
        assert_eq!(gen.read(&mut pad), pad.len());
        assert_eq!(gen.available(), 0);
        let ones: u32 = pad.iter().map(|b| b.count_ones()).sum();
        let frac = ones as f64 / (8 * pad.len()) as f64;
        assert!((0.48..0.52).contains(&frac), "ones fraction {frac}");
    }

    /// Regression (review): pixels with no shot signal were credited from their own noisy
    /// mean. Frames whose clean plane is 75 % dark (read noise only) and 25 % lit must not be
    /// credited more than the lit pixels' model entropy.
    #[test]
    fn dark_pixels_get_no_credit() {
        let (mut sensor, cal) = fixture();
        sensor.vignette = 0.0;
        let red = sensor.cfa.phase_of(crate::frame::Plane::R);
        let (w, h) = (sensor.width as usize, sensor.height as usize);
        let lit = |x: usize| (x / 2) % 4 == 0;
        let mut gen =
            Generator::new(cal.clone(), Config::default(), TestSeed(Rng::new(3))).unwrap();
        let mut rng = Rng::new(9);
        for _ in 0..40 {
            let dark = sensor.frame(0.0, &mut rng);
            let mut f = sensor.frame(1000.0, &mut rng);
            for (i, v) in f.samples.iter_mut().enumerate() {
                if !lit(i % w) {
                    *v = dark.samples[i];
                }
            }
            gen.feed(f).unwrap();
        }
        let lit_red = (0..w * h)
            .filter(|&i| 2 * ((i / w) % 2) + (i % w) % 2 == red && lit(i % w))
            .count() as f64;
        let r = gen.report();
        let pairs = r.pairs as f64;
        let h_lit = model::h_diff(1000.0, cal.ptc_slope, cal.gain_step, 8);
        let k_model = r.total_k / Config::default().safety;
        assert!(r.blocks_passed > 0, "{r:?}");
        assert!(
            k_model <= pairs * lit_red * h_lit,
            "credited {k_model} bits from at most {} bits of lit-pixel entropy",
            pairs * lit_red * h_lit
        );
    }

    /// Each failure mode raises its typed event, produces no output, and costs grade 0.
    #[test]
    fn health_tests_trip_on_bad_input() {
        let (sensor, cal) = fixture();
        let new_gen =
            || Generator::new(cal.clone(), Config::default(), TestSeed(Rng::new(2))).unwrap();
        let mut rng = Rng::new(7);

        // Duplicated frame.
        let mut g = new_gen();
        let f = sensor.frame(1000.0, &mut rng);
        g.feed(f.clone()).unwrap();
        g.feed(f).unwrap();
        let ev = g.drain_events();
        assert!(has(&ev, |e| matches!(
            e,
            HealthEvent::DuplicateFrame {
                kind: DuplicateKind::Exact,
                ..
            }
        )));

        // Regression (review): a replay older than the old 16-frame window was credited again.
        let mut g = new_gen();
        let fs: Vec<RawFrame> = (0..18).map(|_| sensor.frame(1000.0, &mut rng)).collect();
        for f in &fs {
            g.feed(f.clone()).unwrap();
        }
        let passed = g.report().blocks_passed;
        assert!(passed > 0 && g.drain_events().is_empty());
        g.feed(fs[0].clone()).unwrap();
        g.feed(fs[1].clone()).unwrap();
        assert_eq!(g.report().blocks_passed, passed);
        assert!(has(&g.drain_events(), |e| matches!(
            e,
            HealthEvent::DuplicateFrame {
                kind: DuplicateKind::Exact,
                ..
            }
        )));
        assert_eq!(g.report().grade, None);

        // Regression (review): a frame whose top half reuses an earlier frame's samples shares
        // that frame's noise with the previous pair.
        let mut g = new_gen();
        let fs: Vec<RawFrame> = (0..4).map(|_| sensor.frame(1000.0, &mut rng)).collect();
        let mut f3 = fs[3].clone();
        let half = f3.samples.len() / 2;
        f3.samples[..half].copy_from_slice(&fs[1].samples[..half]);
        for f in [&fs[0], &fs[1], &fs[2], &f3] {
            g.feed(f.clone()).unwrap();
        }
        let ev = g.drain_events();
        assert!(
            has(&ev, |e| matches!(
                e,
                HealthEvent::DuplicateFrame {
                    kind: DuplicateKind::Correlated { .. },
                    ..
                }
            )),
            "{ev:?}"
        );

        // Stuck: the second frame is the first plus one comb step everywhere (after a pair that
        // primes the signal estimate). The pair's differences are all 14, which the comb check
        // refuses before any block (no lattice can be measured from one value).
        let mut g = new_gen();
        g.feed(sensor.frame(1000.0, &mut rng)).unwrap();
        g.feed(sensor.frame(1000.0, &mut rng)).unwrap();
        let a = sensor.frame(1000.0, &mut rng);
        let mut b = a.clone();
        b.samples.iter_mut().for_each(|v| *v += 14);
        g.feed(a).unwrap();
        g.feed(b).unwrap();
        let ev = g.drain_events();
        assert!(
            has(&ev, |e| matches!(
                e,
                HealthEvent::Comb {
                    measured_step: None,
                    ..
                }
            )),
            "{ev:?}"
        );
        // Mostly stuck (one pixel in 51 still live): the comb survives at 14, so the blocks
        // run, and the symbol tests trip.
        let mut g = new_gen();
        g.feed(sensor.frame(1000.0, &mut rng)).unwrap();
        g.feed(sensor.frame(1000.0, &mut rng)).unwrap();
        let a = sensor.frame(1000.0, &mut rng);
        let live = sensor.frame(1000.0, &mut rng);
        let mut b = a.clone();
        for (i, v) in b.samples.iter_mut().enumerate() {
            *v = if i % 51 == 0 {
                live.samples[i]
            } else {
                *v + 14
            };
        }
        g.feed(a).unwrap();
        g.feed(b).unwrap();
        let ev = g.drain_events();
        assert!(
            has(&ev, |e| matches!(e, HealthEvent::RepetitionCount { .. })),
            "{ev:?}"
        );
        assert!(has(&ev, |e| matches!(
            e,
            HealthEvent::AdaptiveProportion { .. }
        )));
        assert!(has(&ev, |e| matches!(e, HealthEvent::Fano { .. })));
        assert_eq!(g.report().total_m, 0);

        // Dither after the digital gain fills the comb.
        let mut g = new_gen();
        let mut s = sensor.clone();
        s.noise = Noise::PostGainDither;
        for _ in 0..4 {
            g.feed(s.frame(1000.0, &mut rng)).unwrap();
        }
        let ev = g.drain_events();
        assert!(has(
            &ev,
            |e| matches!(e, HealthEvent::Comb { measured_step: Some(st), .. } if *st == 1.0)
        ));

        // Noise of constant variance (matched to the photon-transfer curve at 300 DN) fed at
        // 2000 DN: the variance does not track the signal.
        let mut g = new_gen();
        let mut s = sensor.clone();
        let sigma = (cal.ptc_intercept + cal.ptc_slope * 300.0).sqrt();
        s.noise = Noise::ConstantNoise { sigma_dn: sigma };
        for _ in 0..4 {
            g.feed(s.frame(2000.0, &mut rng)).unwrap();
        }
        let ev = g.drain_events();
        assert!(
            has(&ev, |e| matches!(e, HealthEvent::Fano { .. })),
            "{ev:?}"
        );
        assert!(has(&ev, |e| matches!(
            e,
            HealthEvent::PtcSlope {
                method: PtcMethod::Anchored,
                ..
            }
        )));

        // A capture setting that differs from the calibration.
        let mut g = new_gen();
        let mut f = sensor.frame(1000.0, &mut rng);
        f.iso = 6400;
        g.feed(f).unwrap();
        assert!(has(&g.drain_events(), |e| matches!(
            e,
            HealthEvent::SettingsMismatch { field: "iso", .. }
        )));
    }

    /// Regression (first moto g run, 2026-12-07): one SP 800-90B alarm (a repetition run at
    /// the cutoff, which an ideal source raises about once per 2^20 samples) cost grade 0 for
    /// the whole session. Now it drops its pair's blocks and is counted; grade 0 goes only when
    /// the count is far above the cutoffs' false-alarm rate.
    #[test]
    fn a_90b_alarm_drops_its_block_and_only_the_count_costs_grade_zero() {
        let (sensor, cal) = fixture();
        let mut gen = Generator::new(cal, Config::default(), TestSeed(Rng::new(4))).unwrap();
        let mut rng = Rng::new(21);
        let (w, h) = (sensor.width as usize, sensor.height as usize);
        let red = sensor.cfa.phase_of(crate::frame::Plane::R);
        let y = h / 2 + (red / 2 + h / 2) % 2;
        let x0 = w / 2 + (red % 2 + w / 2) % 2;
        // A pair whose second frame repeats the first on 24 consecutive red pixels: a run of
        // equal symbols, nothing else out of line.
        let mut alarm_pair = |gen: &mut Generator<TestSeed>| {
            let a = sensor.frame(1000.0, &mut rng);
            let mut b = sensor.frame(1000.0, &mut rng);
            for k in 0..24 {
                let i = y * w + x0 + 2 * k;
                b.samples[i] = a.samples[i];
            }
            gen.feed(a).unwrap();
            gen.feed(b).unwrap();
        };
        let clean = |gen: &mut Generator<TestSeed>, rng: &mut Rng| {
            for _ in 0..4 {
                gen.feed(sensor.frame(1000.0, rng)).unwrap();
            }
        };
        let mut rng2 = Rng::new(22);
        clean(&mut gen, &mut rng2);
        alarm_pair(&mut gen);
        // The run's block may complete in the next pair.
        clean(&mut gen, &mut rng2);
        let ev = gen.drain_events();
        assert!(
            !ev.is_empty()
                && ev
                    .iter()
                    .all(|e| matches!(e, HealthEvent::RepetitionCount { .. })),
            "{ev:?}"
        );
        let r = gen.report();
        assert!(
            r.blocks_dropped > 0 && r.alarms_90b == 1 && r.failures == 1,
            "{r:?}"
        );
        assert_eq!(r.drops.failed, 1, "{r:?}");
        assert_eq!(r.drops.total(), r.blocks_dropped, "{r:?}");
        assert!(
            r.alarms_90b_expected > 0.0 && r.alarms_90b_expected < 0.01,
            "{r:?}"
        );
        assert_eq!(r.grade, Some(Grade::Trng), "{r:?}");

        // The same fault, repeated: far more alarms than the cutoffs allow.
        for _ in 0..8 {
            alarm_pair(&mut gen);
            clean(&mut gen, &mut rng2);
        }
        let r = gen.report();
        assert!(r.alarms_90b >= 6 && !r.halted, "{r:?}");
        assert_eq!(r.grade, None, "{r:?}");
        // Clean pairs after the burst do not bring grade 0 back (the refusal is sticky).
        for _ in 0..4 {
            clean(&mut gen, &mut rng2);
        }
        assert_eq!(gen.report().grade, None);
    }

    /// Calibration records the comb the sensor has, and the live check refuses a step that
    /// moved: a coarser comb than calibrated (the model would over-credit) fails every pair with
    /// the measured step. A sensor with no comb (step 1, like the moto g) calibrates to 1 and
    /// runs clean.
    #[test]
    fn comb_step_is_calibrated_and_checked_per_pair() {
        let calibrate_at = |step: f64| {
            let mut sensor = crate::synth::Sensor::iphone17_like(192, 128);
            sensor.step = step;
            let mut rng = Rng::new(0x57E9);
            let levels: Vec<Vec<RawFrame>> = [150.0, 400.0, 1000.0, 2500.0]
                .iter()
                .map(|&s| (0..16).map(|_| sensor.frame(s, &mut rng)).collect())
                .collect();
            // The 96 x 64 red plane's worst of 32 noise correlations reaches about 0.03, the
            // default limit; this test is about the comb, not the plane choice.
            let cfg = crate::CalConfig {
                max_plane_corr: 0.05,
                only_planes: Some(vec![crate::Plane::R]),
                ..Default::default()
            };
            let cal = crate::calibrate(&levels, &cfg).unwrap();
            (sensor, cal)
        };
        let (mut sensor, cal) = calibrate_at(1.0);
        assert_eq!(cal.gain_step, 1.0);
        let mut g = Generator::new(cal, Config::default(), TestSeed(Rng::new(8))).unwrap();
        let mut rng = Rng::new(81);
        for _ in 0..6 {
            g.feed(sensor.frame(1000.0, &mut rng)).unwrap();
        }
        let ev = g.drain_events();
        assert!(ev.is_empty() && g.report().blocks_passed > 0, "{ev:?}");

        let (_, cal) = calibrate_at(14.3);
        assert!(
            (cal.gain_step / 14.3 - 1.0).abs() < 0.01,
            "{}",
            cal.gain_step
        );
        sensor.step = 28.6;
        let mut g = Generator::new(cal, Config::default(), TestSeed(Rng::new(9))).unwrap();
        for _ in 0..4 {
            g.feed(sensor.frame(1000.0, &mut rng)).unwrap();
        }
        let ev = g.drain_events();
        assert_eq!(ev.len(), 2, "{ev:?}");
        assert!(ev.iter().all(|e| matches!(
            e,
            HealthEvent::Comb { measured_step: Some(st), .. } if (st / 28.6 - 1.0).abs() < 0.01
        )));
        assert_eq!(g.report().total_m, 0);
    }

    /// Regression (iPhone 13 mini run, 2026-12-08: two `PtcSlope` failures in 337,908 blocks,
    /// slope / g 0.623 and 1.398). With the bins' measured variances as fit weights, a bin low
    /// by chance pulled the slope and shrank its standard error, so `(slope - g) / se` spread
    /// wider than a unit normal and the 6-se band failed far more often than designed. Under
    /// the model (bin variances `v chi2_(n-1) / (n-1)` at the iPhone's gain and read noise, a
    /// dim block's 17 bins over a 4x span with 32 to 80 symbols each), the z-score's sd must
    /// be 1. Measured weights fail here (z mean -0.39, sd 1.15); model weights pass.
    #[test]
    fn ptc_slope_z_scores_have_unit_spread() {
        let g = 17.69;
        let o = (1.84f64 * g).powi(2) + 1.0 / 12.0;
        let layout: Vec<(f64, usize)> = (0..17)
            .map(|i| (60.0 * 2f64.powf(i as f64 / 8.0), 32 + 12 * (i % 5)))
            .collect();
        let mut rng = Rng::new(0x5107E);
        let blocks = 20_000;
        let (mut sum, mut sum2, mut beyond_4) = (0.0, 0.0, 0);
        for _ in 0..blocks {
            let pts: Vec<(f64, f64, f64)> = layout
                .iter()
                .map(|&(s, n)| {
                    let k = n - 1;
                    let chi2: f64 = (0..k).map(|_| rng.normal().powi(2)).sum();
                    (s, (o + g * s) * chi2 / k as f64, n as f64)
                })
                .collect();
            let (slope, _, se) = ptc_fit(&pts, g, o).unwrap();
            let z = (slope - g) / se;
            sum += z;
            sum2 += z * z;
            beyond_4 += (z.abs() > 4.0) as u32;
        }
        let mean = sum / blocks as f64;
        let sd = (sum2 / blocks as f64 - mean * mean).sqrt();
        assert!(
            mean.abs() < 0.05 && (0.97..1.03).contains(&sd),
            "z mean {mean} sd {sd}"
        );
        // A unit normal exceeds 4 with probability 6.3e-5 (1.3 expected here).
        assert!(beyond_4 <= 6, "{beyond_4} of {blocks} beyond 4 se");
    }

    /// Regression (review): a seed-source error left the block full, so no block ever
    /// completed again. After one failure the generator must keep producing output.
    #[test]
    fn recovers_after_a_seed_failure() {
        struct FailOnce(bool, Rng);
        impl SeedSource for FailOnce {
            fn fill(&mut self, buf: &mut [u8]) -> Result<(), SeedError> {
                if std::mem::take(&mut self.0) {
                    return Err(SeedError);
                }
                buf.iter_mut().for_each(|b| *b = self.1.next_u64() as u8);
                Ok(())
            }
        }
        let (sensor, cal) = fixture();
        let mut gen = Generator::new(cal, Config::default(), FailOnce(true, Rng::new(5))).unwrap();
        let mut rng = Rng::new(11);
        let mut seed_errors = 0;
        for _ in 0..10 {
            match gen.feed(sensor.frame(1000.0, &mut rng)) {
                Err(FeedError::Seed(_)) => seed_errors += 1,
                r => {
                    r.unwrap();
                }
            }
        }
        let r = gen.report();
        assert_eq!(seed_errors, 1);
        assert!(r.blocks_passed >= 2 && r.total_m > 0, "{r:?}");
        assert_eq!(r.failures, 0);
    }
}
