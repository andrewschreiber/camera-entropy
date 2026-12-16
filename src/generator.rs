// SPDX-License-Identifier: Apache-2.0
//! The generator: feed raw frames, pull extracted bytes, read the claim.
//!
//! Frames pair up in arrival order: `(f0, f1), (f2, f3), ...`, so no frame is used twice.
//! Each pixel's signal lower bound is the lower of two: one from the **previous** pair (at
//! `signal_z`) and one from the **current** pair's own sum (at `current_signal_z`). The second
//! stops a light that dims between the pairs from being credited at the old level (review doc
//! 12, D2); a symbol whose credit it sets loses [`COUPLING_CHARGE_BITS`], because the current sum
//! is not independent of the difference it credits (see [`Generator::credit_bin`]). For each
//! pair, every clean, unmasked pixel whose four values are unclipped, whose lower bound gives at
//! least `min_symbol_h`, and whose signal did not move yields one symbol
//! `round((v1 - v0) / step) mod 2^B`. Symbols fill blocks of
//! `block_symbols`. Each block is health-tested, credited `k = safety * sum(h_symbol) - leak` bits
//! of min-entropy from the live shot-noise model (capped by the calibration's assessed bound), and
//! hashed by a Toeplitz matrix with the fixed public seed ([`toeplitz::fixed_seed`]) to
//! `m = k - 2 log2(1/eps) - log2(1/delta) + 2` bits ([`toeplitz::output_len`]). Any failure raises a [`HealthEvent`] and discards the whole
//! pair's output; a failed pair's frames never contribute to a passing block.

use std::collections::{HashMap, HashSet};

use zeroize::Zeroize;

use crate::calibration::Calibration;
use crate::frame::RawFrame;
use crate::health::{self, BinStat, DuplicateKind, HealthEvent, PtcMethod};
use crate::ledger::{frame_digests, FrameLedger, LedgerError, MemoryLedger};
use crate::model;
use crate::toeplitz;

/// Entropy grade of the output. The codes match the `entropy_grade` byte of Vernam's `VPAD1`
/// pad header.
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
    /// A pixel is credited at its previous-pair signal estimate minus this many standard errors
    /// ...
    pub signal_z: f64,
    /// ... or, when lower, at its current-pair estimate minus this many standard errors (a
    /// symbol credited from this bound loses [`COUPLING_CHARGE_BITS`]). A larger value makes the
    /// current bound the lower one less often in a still scene, but raises the lowest usable
    /// signal: at 5 a step-1 sensor at 15 DN (the moto g's level) would give no symbol at all.
    pub current_signal_z: f64,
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
    /// Most output bytes held unread. `feed` refuses a frame with `FeedError::BufferFull` while
    /// one more pair could take the buffer past this (review doc 12, D5: iOS killed a harness
    /// holding about 1 GiB).
    pub max_buffered_bytes: usize,
    /// Publish per-bin evidence in failed-block events (`bins`, and `BinFano` / `SignalTooLow`
    /// signals and counts). Off by default: a later pair's bins come from this pair's sums, so
    /// the evidence would be an uncharged channel about credited data (review doc 12, D3; SPEC
    /// §4 "What a block publishes"). Turn it on only for diagnostic captures whose pads are not
    /// used.
    pub bin_evidence: bool,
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
            current_signal_z: 3.0,
            saturation_headroom: 0.9,
            motion_z: 5.0,
            max_motion_fraction: 0.01,
            max_clipped_fraction: 0.05,
            near_duplicate_fraction: 0.9,
            reuse_band_pixels: 1024,
            reuse_min_corr: 0.1,
            comb_tolerance: 0.05,
            max_consecutive_failures: 16,
            max_buffered_bytes: DEFAULT_MAX_BUFFERED_BYTES,
            bin_evidence: false,
        }
    }
}

impl Config {
    /// Range rules for the fields with no other check: each fraction in its unit interval, each
    /// tolerance in `(0, 1)`, each `z` finite. NaN fails every rule, so it cannot turn a check
    /// off.
    fn check(&self) -> Result<(), &'static str> {
        let open = |v: f64| v > 0.0 && v < 1.0;
        let upper = |v: f64| v > 0.0 && v <= 1.0;
        let lower = |v: f64| (0.0..1.0).contains(&v);
        let z = |v: f64| v.is_finite() && v >= 0.0;
        if !(open(self.ptc_tolerance) && open(self.fano_tolerance) && open(self.comb_tolerance)) {
            return Err("ptc_tolerance, fano_tolerance and comb_tolerance must be in (0, 1)");
        }
        if !(upper(self.min_tested_fraction)
            && upper(self.saturation_headroom)
            && upper(self.near_duplicate_fraction))
        {
            return Err(
                "min_tested_fraction, saturation_headroom and near_duplicate_fraction must be \
                 in (0, 1]",
            );
        }
        if !(lower(self.max_clipped_fraction)
            && lower(self.max_motion_fraction)
            && lower(self.reuse_min_corr))
        {
            return Err(
                "max_clipped_fraction, max_motion_fraction and reuse_min_corr must be in [0, 1)",
            );
        }
        if !(z(self.signal_z)
            && z(self.current_signal_z)
            && z(self.motion_z)
            && self.motion_z > 0.0)
        {
            return Err("signal_z, current_signal_z and motion_z out of range");
        }
        if !(self.ptc_fit_min_span.is_finite() && self.ptc_fit_min_span >= 1.0) {
            return Err("ptc_fit_min_span must be finite and at least 1");
        }
        if !(self.min_symbol_h > 0.0 && self.min_symbol_h <= self.symbol_bits as f64) {
            return Err("min_symbol_h must be in (0, symbol_bits]");
        }
        if self.min_bin_count == 0 || self.bin_fano_min_count == 0 {
            return Err("min_bin_count and bin_fano_min_count must be at least 1");
        }
        if self.max_consecutive_failures == 0 {
            return Err("max_consecutive_failures must be at least 1");
        }
        Ok(())
    }

    /// Whether a security-relevant field is looser than its default: a larger safety factor or
    /// tolerance, a smaller `z`, a laxer fraction or bin count, or `bin_evidence` on. Such a
    /// configuration still runs, but its output is never [`Grade::Trng`]
    /// ([`Report::config_weakened`]). `block_symbols`, `symbol_bits`, `eps_log2`,
    /// `max_buffered_bytes` and `max_consecutive_failures` are not looser either way; tighter
    /// values of the others are fine.
    pub fn is_weakened(&self) -> bool {
        let d = Config::default();
        self.safety > d.safety
            || self.ptc_tolerance > d.ptc_tolerance
            || self.fano_tolerance > d.fano_tolerance
            || self.comb_tolerance > d.comb_tolerance
            || self.ptc_fit_min_span != d.ptc_fit_min_span
            || self.min_bin_count < d.min_bin_count
            || self.bin_fano_min_count > d.bin_fano_min_count
            || self.min_tested_fraction < d.min_tested_fraction
            || self.min_symbol_h < d.min_symbol_h
            || self.signal_z < d.signal_z
            || self.current_signal_z < d.current_signal_z
            || self.saturation_headroom > d.saturation_headroom
            || self.motion_z > d.motion_z
            || self.max_motion_fraction > d.max_motion_fraction
            || self.max_clipped_fraction > d.max_clipped_fraction
            || self.near_duplicate_fraction > d.near_duplicate_fraction
            || self.reuse_band_pixels != d.reuse_band_pixels
            || self.reuse_min_corr > d.reuse_min_corr
            || self.bin_evidence
    }
}

/// Default [`Config::max_buffered_bytes`]: 64 MiB.
pub const DEFAULT_MAX_BUFFERED_BYTES: usize = 64 << 20;

#[derive(Clone, Debug, PartialEq)]
pub enum ConfigError {
    Invalid(&'static str),
    /// The calibration leaves no usable pixel at `min_symbol_h`.
    NoUsablePixels,
    /// The calibration leaves too few unmasked clean-plane pixels for the per-pair comb check:
    /// a pair may lose `max_clipped_fraction` of them to clipping and still needs
    /// `health::COMB_MIN_DIFFS` differences, so `needed = ceil(COMB_MIN_DIFFS / (1 -
    /// max_clipped_fraction))`. Use a larger crop.
    TooFewPixels {
        clean: usize,
        needed: usize,
    },
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ConfigError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FeedError {
    /// Too many consecutive health failures; call [`Generator::reset_halt`] after fixing the
    /// capture (e.g. re-run calibration).
    Halted,
    /// The output buffer is full: read bytes, then feed again. The frame was not used and
    /// nothing changed except that the pending first frame of a pair is dropped and the next
    /// pair only primes the signal estimate (so no pair spans the pause, and a scene that moved
    /// meanwhile does not fail the motion check). No credited byte is lost.
    BufferFull { available: usize, cap: usize },
    /// The frame ledger could not record the frame's digest. The frame was not used,
    /// the pending first frame is dropped and the next pair only primes. A file ledger refuses
    /// every later call after a failed write: open a new generator on it.
    Ledger(LedgerError),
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
    /// Credited min-entropy, bits, after the deduction for what the claim and the next pair's
    /// checks reveal. A whole number (rounded down), so that it is a function of `m`.
    pub k: f64,
    /// Output bits.
    pub m: usize,
    /// Distance from uniform is at most `2^-eps_log2` ...
    pub eps_log2: u32,
    /// ... for all but a `2^-delta_log2` share of extractor seeds (the seed is fixed and public;
    /// SPEC-v0 §4).
    pub delta_log2: u32,
    /// The fixed extractor seed the claim was made under (`toeplitz::SEED_ID`).
    pub seed_id: &'static str,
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
    /// Blocks whose extraction failed. Always 0 since the seed became fixed (2026-12-08); kept
    /// so the four counts keep their meaning in stored reports and the FFI.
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
    /// Blocks dropped for a soft `PtcSlope` or `Fano` failure: outside the tolerance but short
    /// of the gross range (`PtcSlope { gross: false }`, `Fano { gross: false }`).
    pub model_alarms: u64,
    /// Upper bound on the `model_alarms` a source that follows the calibrated model would give
    /// over the blocks tested (a chi2 tail bound per block, summed).
    pub model_alarms_expected: f64,
    /// Pairs dropped for a soft frame-reuse correlation (`DuplicateKind::Correlated { gross:
    /// false }`).
    pub reuse_alarms: u64,
    /// Upper bound on the `reuse_alarms` of independent frames over the pairs tested.
    pub reuse_alarms_expected: f64,
    pub last: Option<BlockClaim>,
    pub min_k: f64,
    pub min_m: usize,
    pub total_k: f64,
    pub total_m: u64,
    pub eps_log2: u32,
    /// `log2` of the union bound over all output blocks (`log2(blocks) - eps_log2`).
    pub union_eps_log2: f64,
    /// Both `eps_log2` and `union_eps_log2` hold for all but a `2^-delta_log2` share of
    /// extractor seeds. `delta` covers this session's blocks as one source; across `S` sessions
    /// the chance that the seed is bad for some session is at most `S 2^-delta_log2`.
    pub delta_log2: u32,
    /// The fixed extractor seed (`toeplitz::SEED_ID`).
    pub seed_id: &'static str,
    pub bytes_out: u64,
    pub bytes_available: usize,
    /// `Some(Grade::Trng)` once bytes exist, no hard health test failed in this session, the
    /// session never halted, and each count of soft failures (90B alarms, soft noise-model
    /// failures, soft reuse failures) was consistent with its false-alarm bound at every alarm
    /// of the session (spec §4; a refusal is sticky), and the config is not weakened
    /// (`config_weakened`). Every output block passed every
    /// test either way: a failing block is never output. Otherwise `None`: the output is not
    /// grade 0, and the caller mixes it with a CSPRNG (grade 1) or discards it.
    pub grade: Option<Grade>,
    pub halted: bool,
    /// The [`Config`] loosens a security-relevant default ([`Config::is_weakened`]). The
    /// output is then never [`Grade::Trng`].
    pub config_weakened: bool,
}

#[derive(Clone, Copy, Default)]
struct BinAcc {
    n: u32,
    /// Symbols of this bin whose bin came from the current-pair bound (they lose
    /// `COUPLING_CHARGE_BITS` each).
    charged: u32,
    /// Sum of the current pair's `v0 + v1 - 2 black` (the realized signal, for the checks).
    sum_s2: u64,
    sum_d: i64,
    sum_d2: u64,
}

struct Block {
    symbols: Vec<u16>,
    /// Credit bin of each symbol.
    sym_bin: Vec<u8>,
    /// Whether the symbol's bin came from the current-pair bound (charged).
    sym_chg: Vec<bool>,
    bins: Vec<BinAcc>,
}

impl Block {
    fn reset(&mut self) {
        self.symbols.zeroize();
        self.sym_bin.zeroize();
        self.sym_chg.clear();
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

/// A soft or gross reuse failure publishes its band's correlation on this grid (per unit), so
/// the event carries at most `2 * REUSE_CORR_GRID + 1` values (review doc 12, D3).
const REUSE_CORR_GRID: f64 = 100.0;

/// A `SceneChange` publishes its moved fraction on this grid (per unit).
const SCENE_FRACTION_GRID: f64 = 1000.0;

/// Bits charged to every block for what the **next** pair's checks publish about the data of
/// the pair (or pairs) the block came from (review doc 12, D3). The next pair's reuse check
/// correlates its differences with this pair's (already credited) differences, and its motion
/// check reads this pair's sums. What it publishes is one of: no such failure; a reuse failure
/// (band, correlation on the 0.01 grid, gross or soft); a scene change (fraction on the 0.001
/// grid). Each pair's data is read by one later pair only (`process_pair` stores even a failed
/// pair as the next estimate), so one such outcome per block suffices; the block's own
/// outcome is its pass/fail bit.
fn next_pair_leak_bits(bands: usize) -> f64 {
    let outcomes =
        1.0 + 2.0 * bands as f64 * (2.0 * REUSE_CORR_GRID + 1.0) + (SCENE_FRACTION_GRID + 1.0);
    outcomes.log2().ceil()
}

/// Bits charged to every block for the coupling criterion's numerical slack (review doc 12,
/// D2). The exact enumeration (`coupling_charge_covers_the_current_sum_bound`) gives a
/// per-symbol `G` up to about `1 + 3.7e-6`, not `<= 1` (2e-6 of it on the branch that is not charged
/// (true signal 2x the bound, the current sum back inside the motion window)). Pixels are
/// independent, so a block's `E[2^(k - H_min)]` is at most `G^n`; 1 bit covers it while
/// `n log2 G <= 1`, i.e. `G <= 1 + 1.7e-4` at 4096 symbols. The test checks exactly that.
pub const COUPLING_SLACK_BITS: f64 = 1.0;

/// Later blocks whose outcome (`m`, pass/fail) every block is charged for (review doc 12, D3).
/// Pair P+1's bins come from pair P's sums, so the `m` and pass/fail of a P+1 block that holds
/// pixels of a P block B depend on B's sums, and through the sum-difference coupling on B's
/// credited differences. Blocks follow raster order, so the P+1 blocks over B's pixels are the
/// one that starts in B's span and the one before it; a block that spans a pair boundary has
/// pixels in two pairs, so up to 4. More than 4 happens only when the later pair credits more
/// than a block of symbols beyond B's count in one span: not charged (SPEC §4).
pub const LATER_BLOCKS_CHARGED: f64 = 4.0;

/// Without `Config::bin_evidence`, a failed block publishes no per-bin data: `bins` empty,
/// `BinFano` and `SignalTooLow` without signal, count or variance, and at most one `BinFano`.
fn redact_bin_evidence(fails: Vec<HealthEvent>) -> Vec<HealthEvent> {
    let mut out: Vec<HealthEvent> = Vec::with_capacity(fails.len());
    for mut e in fails {
        match &mut e {
            HealthEvent::PtcSlope { bins, .. } | HealthEvent::Fano { bins, .. } => bins.clear(),
            HealthEvent::BinFano {
                signal_dn,
                factor,
                n,
                var,
                predicted,
                ..
            } => {
                if out.iter().any(|o| matches!(o, HealthEvent::BinFano { .. })) {
                    continue;
                }
                (*signal_dn, *factor, *n, *var, *predicted) = (0.0, 0.0, 0, 0.0, 0.0);
            }
            HealthEvent::SignalTooLow { signal_dn, .. } => *signal_dn = 0.0,
            _ => {}
        }
        out.push(e);
    }
    out
}

fn on_grid(x: f64, per_unit: f64) -> f64 {
    (x * per_unit).round() / per_unit
}

/// Bits of model min-entropy a symbol loses when its credit bin came from the current pair's
/// own sum (the lower of the two bounds, [`Generator::credit_bin`]).
///
/// The current sum `v0 + v1` and the credited difference `v1 - v0` are not independent. On the
/// quantizer's lattice the two have the same parity (`q0 + q1` and `q1 - q0` differ by `2 q0`),
/// so a credit bin narrow enough to pin the sum pins the low bit of the difference; given the
/// exact sum, a Gaussian lattice difference loses 1 bit. Shot noise adds a smaller term (given
/// the electron sum `N`, the difference has variance `N`). Read noise and the grid offsets are
/// given to the attacker, as in the model. Only a symbol whose bin the current bound set pays,
/// and a credit bin spans several lattice points above a few hundred DN, so less than the full
/// bit is needed: by exact enumeration (`coupling_charge_covers_the_current_sum_bound`, and a
/// wider grid in SPEC-v0 4) 0.5 bit keeps the average-case criterion `G <= 1` on every sensor
/// and signal tried, with `G` at most about 0.95 away from the dimmest bins (where most
/// outcomes give no symbol and `G` tends to 1). Without a charge `G` reached 1.085 on an
/// iPhone 13 mini-like sensor. This is a numerical bound under the model, not a proof.
pub const COUPLING_CHARGE_BITS: f64 = 0.5;

/// Classes of per-symbol `h` (in units of 1/`H_CLASSES_PER_BIT` bit) for the RCT and APT.
const H_CLASSES_PER_BIT: f64 = 2.0;

/// Standard normal quantile for the per-bin variance check, on the Wilson-Hilferty scale
/// (one side about `1.3e-12`).
const BIN_FANO_Z: f64 = 7.0;

/// Standard errors of the fitted photon-transfer slope allowed beyond the tolerance.
const PTC_SLOPE_Z: f64 = 6.0;

/// A frame-reuse correlation this large in a row band is a hard failure (when independent
/// frames give it with chance below 2^-40; with the default 1024-pixel bands, always). A frame
/// whose band reuses the samples of the previous pair's frame gives about `0.5 x` the reused
/// share: 0.35 is a reuse of about 70 % of the band (stale rows, tearing). Less is a soft
/// failure: the pair is dropped and counted; a repeat trips the count after a few (the bound is
/// about 1e-9 per band) and a persistent one halts.
const REUSE_GROSS_CORR: f64 = 0.35;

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

pub struct Generator {
    cal: Calibration,
    cfg: Config,
    /// The fixed public Toeplitz seed, long enough for this block size (`toeplitz::fixed_seed`).
    seed: Vec<u64>,
    clean_idx: Vec<u32>,
    /// Start offsets into `clean_idx` of the row bands for the reuse check.
    bands: Vec<usize>,
    /// Previous pair's `v0 + v1 - 2 * black` -> credit bin, or `SKIP`.
    bin_table: Vec<u8>,
    /// Current pair's `v0 + v1 - 2 * black` -> bin of its lower bound at `current_signal_z`, or
    /// `SKIP`.
    cur_bin_table: Vec<u8>,
    /// Previous pair's `v0 + v1 - 2 * black` -> largest allowed `|s2_now - s2_prev|`.
    motion_thr: Vec<u32>,
    /// Previous pair's `v0 + v1 - 2 * black` -> 1 / model sd of a pair difference.
    inv_sd: Vec<f32>,
    inv_step: f64,
    sym_mask: u16,
    leak_bits: f64,
    /// Most bytes one pair can add to `out` (every clean pixel a symbol, plus a partial block).
    max_pair_bytes: usize,
    h_cache: HashMap<(usize, u32), f64>,
    pending: Option<RawFrame>,
    /// Hash of every frame seen in this session (8 bytes per frame).
    seen: HashSet<u64>,
    /// Digests of every frame fed on this device ([`crate::ledger`]).
    ledger: Box<dyn FrameLedger>,
    /// The last pair whose frames were valid (passed or failed the pair checks), interleaved
    /// `(v0, v1)` per clean pixel. A signal estimate only when `est_ok`.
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
    /// Failures that cost grade 0 by themselves: every failure except a 90B alarm or a soft
    /// noise-model or reuse failure, and every halt.
    hard_failures: u64,
    tally: health::AlarmTally,
    /// Soft `PtcSlope` / `Fano` failures against the model's per-block false-alarm bound.
    model_tally: health::AlarmTally,
    /// Soft `DuplicateFrame::Correlated` failures against the per-pair false-alarm bound.
    reuse_tally: health::AlarmTally,
    /// The current pair's signed `v1 - v0` histogram, for the comb check.
    diffs: health::DiffHistogram,
}

enum BlockOutcome {
    Passed,
    Failed,
}

impl Generator {
    /// A generator whose frame ledger lives only as long as it does ([`MemoryLedger`]): it
    /// refuses a frame fed twice in this session, not one fed in an earlier session. A device
    /// uses [`Generator::with_ledger`] with a ledger that persists.
    pub fn new(cal: Calibration, cfg: Config) -> Result<Self, ConfigError> {
        Self::with_ledger(cal, cfg, Box::new(MemoryLedger::default()))
    }

    /// A generator that checks and records every frame in `ledger` (review doc 12, D1).
    pub fn with_ledger(
        cal: Calibration,
        cfg: Config,
        ledger: Box<dyn FrameLedger>,
    ) -> Result<Self, ConfigError> {
        if !(2..=16).contains(&cfg.symbol_bits) {
            return Err(ConfigError::Invalid("symbol_bits must be 2..=16"));
        }
        if cfg.block_symbols < health::APT_WINDOW {
            return Err(ConfigError::Invalid("block_symbols below the APT window"));
        }
        if cfg.block_symbols.saturating_mul(cfg.symbol_bits as usize) > toeplitz::MAX_INPUT_BITS {
            return Err(ConfigError::Invalid(
                "block_symbols * symbol_bits above toeplitz::MAX_INPUT_BITS",
            ));
        }
        if cfg.eps_log2 != 64 && cfg.eps_log2 != 128 {
            return Err(ConfigError::Invalid("eps_log2 must be 64 or 128"));
        }
        if !(cfg.safety > 0.0 && cfg.safety <= 1.0) {
            return Err(ConfigError::Invalid("safety must be in (0, 1]"));
        }
        cfg.check().map_err(ConfigError::Invalid)?;
        // The fields are public, so a caller can build a calibration that `calibrate` and
        // `from_bytes` would refuse: check it again. Among the rules, the intercept is at least
        // the quantization variance `step^2 / 12` (calibrate raises a lower fit to it): an
        // intercept near 0 would make the noise-model weights blow up.
        cal.check().map_err(ConfigError::Invalid)?;
        let (w, h) = (cal.width as usize, cal.height as usize);
        let clean_idx: Vec<u32> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (y, x)))
            .filter(|&(y, x)| cal.clean[2 * (y % 2) + x % 2])
            .map(|(y, x)| (y * w + x) as u32)
            .filter(|&i| !cal.mask.is_masked(i as usize))
            .collect();
        // Every pair that passes the clipping check must be able to test the comb.
        let needed =
            (health::COMB_MIN_DIFFS as f64 / (1.0 - cfg.max_clipped_fraction)).ceil() as usize;
        if clean_idx.len() < needed {
            return Err(ConfigError::TooFewPixels {
                clean: clean_idx.len(),
                needed,
            });
        }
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
        let (mut bin_table, mut cur_bin_table) = (Vec::new(), Vec::new());
        let (mut motion_thr, mut inv_sd) = (Vec::new(), Vec::new());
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
            // The same from the current pair's own two-frame mean, at `current_signal_z`.
            let b = model::bin_of(s - cfg.current_signal_z * (var1 / 2.0).sqrt());
            cur_bin_table.push(if b > 0 && bin_ok[b] { b as u8 } else { SKIP });
            // Two two-frame means differ with sd sqrt(var1); in sum units that is 2 sqrt(var1).
            motion_thr.push((cfg.motion_z * 2.0 * var1.sqrt()).ceil() as u32);
            inv_sd.push((1.0 / (2.0 * var1).max(1e-9).sqrt()) as f32);
        }
        if clean_idx.is_empty() || bin_table.iter().all(|&b| b == SKIP) {
            return Err(ConfigError::NoUsablePixels);
        }
        let nb = cfg.block_symbols;
        let n_bits = nb * cfg.symbol_bits as usize;
        // m < n bits per block, at most one block per symbol_bits-sized symbol: a pair adds at
        // most (clean pixels + one carried partial block) symbols' worth of bits.
        let max_pair_bytes = ((clean_idx.len() + nb) * cfg.symbol_bits as usize).div_ceil(8) + 8;
        if cfg.max_buffered_bytes < max_pair_bytes {
            return Err(ConfigError::Invalid(
                "max_buffered_bytes is below what one frame pair can add",
            ));
        }
        Ok(Generator {
            inv_step: 1.0 / cal.gain_step,
            sym_mask: if cfg.symbol_bits == 16 {
                u16::MAX
            } else {
                (1u16 << cfg.symbol_bits) - 1
            },
            // The claim reveals m (one of at most n + 1 values; the published k is a function of
            // it) and that the block passed; so do up to 4 later blocks over its pixels, whose
            // bins came from its sums (`LATER_BLOCKS_CHARGED`); the next pair's checks reveal one
            // more outcome about the block's pair (`next_pair_leak_bits`).
            max_pair_bytes,
            leak_bits: (1.0 + LATER_BLOCKS_CHARGED) * (((n_bits + 1) as f64).log2().ceil() + 1.0)
                + next_pair_leak_bits(bands.len())
                + COUPLING_SLACK_BITS,
            prev: vec![0; 2 * clean_idx.len()],
            clean_idx,
            bands,
            bin_table,
            cur_bin_table,
            motion_thr,
            inv_sd,
            h_cache: HashMap::new(),
            pending: None,
            seen: HashSet::new(),
            ledger,
            has_prev: false,
            est_ok: false,
            block: Block {
                symbols: Vec::with_capacity(nb),
                sym_bin: Vec::with_capacity(nb),
                sym_chg: Vec::with_capacity(nb),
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
            model_tally: health::AlarmTally::default(),
            reuse_tally: health::AlarmTally::default(),
            diffs: health::DiffHistogram::new(),
            cal,
            // m < n always (k <= n), so n + m - 1 <= 2n - 2 bits.
            seed: toeplitz::fixed_seed(2 * n_bits),
            cfg,
        })
    }

    /// Feed the next frame. Returns the number of new output bytes.
    pub fn feed(&mut self, frame: RawFrame) -> Result<usize, FeedError> {
        if self.halted {
            return Err(FeedError::Halted);
        }
        if self.out.len() + self.max_pair_bytes > self.cfg.max_buffered_bytes {
            self.pending = None;
            self.est_ok = false;
            return Err(FeedError::BufferFull {
                available: self.out.len(),
                cap: self.cfg.max_buffered_bytes,
            });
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
        // The frame ledger: refuse a frame fed before on this device and record this one. The
        // digests are made durable lazily, in `read`, before any byte made from them leaves.
        // Each phase has its own digest: check the clean ones, record all four, so a phase fed
        // under one calibration is refused under another whose clean phases differ.
        let digests = frame_digests(&frame);
        let clean = self.cal.clean;
        if (0..4).any(|p| clean[p] && self.ledger.contains(&digests[p])) {
            self.frame_failure(HealthEvent::DuplicateFrame {
                frame: fno,
                kind: DuplicateKind::Replayed,
            });
            return Ok(0);
        }
        if let Err(e) = digests.iter().try_for_each(|d| self.ledger.record(d)) {
            self.pending = None;
            self.est_ok = false;
            return Err(FeedError::Ledger(e));
        }
        match self.pending.take() {
            None => self.pending = Some(frame),
            Some(first) => {
                self.pairs += 1;
                self.process_pair(&first, &frame, fno);
            }
        }
        Ok(self.out.len().saturating_sub(before))
    }

    /// Bytes ready to read.
    pub fn available(&self) -> usize {
        self.out.len()
    }

    /// Move up to `buf.len()` output bytes into `buf`; returns how many.
    ///
    /// First makes every recorded frame digest durable ([`FrameLedger::sync`]): no byte leaves
    /// before the digests of the frames it came from. If that fails, no byte leaves and the
    /// error is returned (a file ledger then fails every later call).
    pub fn read(&mut self, buf: &mut [u8]) -> Result<usize, LedgerError> {
        let n = buf.len().min(self.out.len());
        if n == 0 {
            return Ok(0);
        }
        self.ledger.sync()?;
        buf[..n].copy_from_slice(&self.out[..n]);
        self.out.copy_within(n.., 0);
        let keep = self.out.len() - n;
        self.out[keep..].zeroize();
        self.out.truncate(keep);
        Ok(n)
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
        let config_weakened = self.cfg.is_weakened();
        Report {
            frames: self.frames,
            pairs: self.pairs,
            blocks_passed: t.blocks_passed,
            blocks_dropped: self.drops.total(),
            drops: self.drops,
            failures: self.failures,
            alarms_90b: self.tally.alarms,
            alarms_90b_expected: self.tally.expected,
            model_alarms: self.model_tally.alarms,
            model_alarms_expected: self.model_tally.expected,
            reuse_alarms: self.reuse_tally.alarms,
            reuse_alarms_expected: self.reuse_tally.expected,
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
            delta_log2: toeplitz::SEED_DELTA_LOG2,
            seed_id: toeplitz::SEED_ID,
            bytes_out: t.total_m / 8,
            bytes_available: self.out.len(),
            grade: (t.total_m > 0
                && self.hard_failures == 0
                && self.tally.consistent()
                && self.model_tally.consistent()
                && self.reuse_tally.consistent()
                && !config_weakened)
                .then_some(Grade::Trng),
            halted: self.halted,
            config_weakened,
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

    /// Count a failure. `hard`: it costs grade 0 by itself (anything but a block whose failures
    /// are all 90B alarms or soft noise-model failures, or a soft reuse failure).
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
        self.frame_failure_tier(ev, true);
    }

    fn frame_failure_tier(&mut self, ev: HealthEvent, hard: bool) {
        self.pending = None;
        self.est_ok = false;
        self.drop_partial_block();
        self.events.push(ev);
        self.note_failure(hard);
    }

    /// A frame check of the pair `(a, b)` failed. The pair is also stored as the next estimate
    /// (it is not credited: `frame_failure_tier` clears `est_ok`, so the next pair only primes).
    /// Then the next pair's reuse and motion checks read this pair, not the last passing one,
    /// so a pair whose blocks were output is read by one later pair only (review doc 12, D3:
    /// `next_pair_leak_bits` pays for one outcome).
    fn pair_failure(&mut self, ev: HealthEvent, hard: bool, a: &RawFrame, b: &RawFrame) {
        self.frame_failure_tier(ev, hard);
        self.store_prev(a, b);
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

    fn process_pair(&mut self, a: &RawFrame, b: &RawFrame, fno: u64) {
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
            let ev = HealthEvent::Clipping {
                frame: fno,
                fraction: clipped as f64 / total,
            };
            self.pair_failure(ev, true, a, b);
            return;
        }
        let fraction = same as f64 / usable.max(1) as f64;
        if fraction > self.cfg.near_duplicate_fraction {
            let kind = DuplicateKind::NearIdentical { fraction };
            self.pair_failure(HealthEvent::DuplicateFrame { frame: fno, kind }, true, a, b);
            return;
        }
        // Frame reuse, per row band: soft above max(reuse_min_corr, 6 / sqrt(n)), gross (hard)
        // at |r| >= REUSE_GROSS_CORR when independent frames give so large an |r| with chance
        // below 2^-40. A soft failure drops the pair and is counted against the summed
        // per-band bound (`health::corr_tail`).
        let (mut p_pair, mut worst) = (0.0, None::<(usize, f64, bool)>);
        for (bi, c) in corr.iter().enumerate() {
            if c[0] < 4.0 {
                continue;
            }
            let r = pearson(c);
            let thr = self.cfg.reuse_min_corr.max(6.0 / c[0].sqrt());
            p_pair += health::corr_tail(c[0], thr);
            if r.abs() > thr {
                let gross = r.abs() >= REUSE_GROSS_CORR
                    && health::corr_tail(c[0], r.abs()) < 2f64.powf(-health::SESSION_ALPHA_LOG2);
                if worst.is_none_or(|w| (gross, r.abs()) > (w.2, w.1.abs())) {
                    worst = Some((bi, r, gross));
                }
            }
        }
        if p_pair > 0.0 {
            self.reuse_tally
                .record(p_pair.min(1.0), worst.is_some_and(|w| !w.2));
        }
        if let Some((band, corr, gross)) = worst {
            // Published on a 0.01 grid: it is a statistic of the previous pair's credited
            // differences (`next_pair_leak_bits`).
            let corr = on_grid(corr, REUSE_CORR_GRID);
            let kind = DuplicateKind::Correlated { band, corr, gross };
            self.pair_failure(
                HealthEvent::DuplicateFrame { frame: fno, kind },
                gross,
                a,
                b,
            );
            return;
        }
        let moved_frac = moved as f64 / checked.max(1) as f64;
        if moved_frac > self.cfg.max_motion_fraction {
            let ev = HealthEvent::SceneChange {
                frame: fno,
                fraction: on_grid(moved_frac, SCENE_FRACTION_GRID),
            };
            self.pair_failure(ev, true, a, b);
            return;
        }
        // Digital-gain comb of the pair's differences (all usable pixels): a step that moved
        // either way from the calibrated one fails. A coarser step than calibrated means the
        // model over-credits; a finer one (or none) means something now fills the comb, such
        // as a dither after the digital gain. `Generator::new` refuses a configuration whose
        // pairs could hold too few differences, so `TooFew` is a backstop only (differences
        // beyond +-4096 DN are not counted): it fails like a stuck pair, hard, so an untested
        // pair is never credited and costs grade 0.
        let est = health::estimate_step(&self.diffs);
        let step = self.cal.gain_step;
        let pass = match est {
            health::StepEstimate::Step(e) => (e / step - 1.0).abs() <= self.cfg.comb_tolerance,
            health::StepEstimate::Stuck | health::StepEstimate::TooFew => false,
        };
        if !pass {
            let ev = HealthEvent::Comb {
                frame: fno,
                measured_step: est.step(),
                expected_step: step,
            };
            self.pair_failure(ev, true, a, b);
            return;
        }
        if !self.est_ok {
            // No independent signal estimate yet: this pair only primes it.
            self.store_prev(a, b);
            self.est_ok = true;
            return;
        }

        let snap = Totals {
            out_len: self.out.len(),
            ..self.tot.clone()
        };
        let mut failed = false;
        for j in 0..self.clean_idx.len() {
            let i = self.clean_idx[j] as usize;
            let (va, vb) = (sa[i], sb[i]);
            let (pa, pb) = (self.prev[2 * j], self.prev[2 * j + 1]);
            if clip(va) || clip(vb) || clip(pa) || clip(pb) {
                continue;
            }
            let s2c = va as i32 + vb as i32 - 2 * black;
            let s2p = pa as i32 + pb as i32 - 2 * black;
            let Some((bin, chg)) = self.credit_bin(s2p, s2c) else {
                continue;
            };
            let d = vb as i32 - va as i32;
            let q = (d as f64 * self.inv_step).round() as i32;
            let blk = &mut self.block;
            blk.symbols.push((q as u16) & self.sym_mask);
            blk.sym_bin.push(bin);
            blk.sym_chg.push(chg);
            let acc = &mut blk.bins[bin as usize];
            acc.n += 1;
            acc.charged += chg as u32;
            acc.sum_s2 += s2c.max(0) as u64;
            acc.sum_d += d as i64;
            acc.sum_d2 += (d as i64 * d as i64) as u64;
            if blk.symbols.len() == self.cfg.block_symbols {
                if let BlockOutcome::Failed = self.finish_block() {
                    failed = true;
                    break;
                }
            }
        }
        if failed {
            self.rollback(snap);
        }
        self.store_prev(a, b);
    }

    /// The credit bin of a pixel from the previous pair's sum `s2p` and the current pair's sum
    /// `s2c` (both `v0 + v1 - 2 black`), and whether the current-pair bound set it; `None`:
    /// the pixel gives no symbol (dim, saturated, or moved).
    ///
    /// The bin is the lower of the previous-pair bound (independent of the current pair) and
    /// the current-pair bound. The previous-pair bound alone let a light that dims between the
    /// pairs be credited at the old level: the motion check passes a drop of up to `motion_z`
    /// single-frame sd, so the current mean could sit about 3.2 sd below the old one with 0.5 %
    /// of the pixels flagged, and on the iPhone 13 mini 90 % of the pixels could drop from 200
    /// DN to 0 while credited at about 56 DN (review doc 12, D2). With the current-pair bound a
    /// pixel is credited at most at its current mean minus `current_signal_z` sd, so such a
    /// pixel is skipped.
    ///
    /// Coupling. The current-pair bound reads the same two frames as the symbol, so the credit
    /// is no longer independent of the credited difference. The current bound can only lower
    /// the bin, and a symbol whose bin it set loses [`COUPLING_CHARGE_BITS`]; when the previous
    /// bound is the lower (about half the pixels of a still scene at `current_signal_z =
    /// signal_z`) the symbol is not charged. The criterion: for a pixel whose true signal is at
    /// least the previous-pair bound, `G = P(no symbol) + sum_c max_x P(symbol = x, credit c)
    /// 2^h(c) <= 1` over the credit outcomes `c`, i.e. `E[2^(h(c) - H_min(symbol | c))] <= 1`.
    /// Pixels are independent, so `E[2^(k - H_min(X | credit pattern))] <= 1` for the block,
    /// which is what the second-moment bound in [`toeplitz`] needs (by Jensen, `E_s[Delta^2] <=
    /// E_c[2^(m(c) - H_2(X | c))] / 4` when the pattern is given to the attacker).
    /// `coupling_charge_covers_the_current_sum_bound` checks `G <= 1` by exact enumeration. A
    /// pixel whose current bound is itself wrong (true signal below it, about 0.13 % at z = 3)
    /// is the same accepted exception as for the previous-pair bound (crate README note 2).
    fn credit_bin(&self, s2p: i32, s2c: i32) -> Option<(u8, bool)> {
        if s2p < 0 || s2c < 0 {
            return None;
        }
        let bin_p = self.bin_table[s2p as usize];
        if bin_p == SKIP || (s2c - s2p).unsigned_abs() > self.motion_thr[s2p as usize] {
            return None;
        }
        let bin_c = self.cur_bin_table[(s2c as usize).min(self.cur_bin_table.len() - 1)];
        if bin_c == SKIP {
            None
        } else if bin_c < bin_p {
            Some((bin_c, true))
        } else {
            Some((bin_p, false))
        }
    }

    /// Model `h` of bin `bin` at gain `g_cal * gi / 64`.
    fn h_at(&mut self, bin: usize, gi: u32) -> f64 {
        let (cal, bits) = (&self.cal, self.cfg.symbol_bits);
        *self.h_cache.entry((bin, gi)).or_insert_with(|| {
            let g = cal.ptc_slope * gi as f64 / 64.0;
            model::h_diff(model::bin_lo(bin), g, cal.gain_step, bits)
        })
    }

    fn finish_block(&mut self) -> BlockOutcome {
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
        let mc = model_checks(id, &pts, g, o, &self.cfg, s_all / n_all.max(1.0));
        let g_measured = mc.g_measured;
        if let Some(p) = mc.p_null {
            self.model_tally.record(p, mc.soft);
        }
        fails.extend(mc.fails);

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
        // A symbol whose bin came from the current-pair bound is credited
        // `COUPLING_CHARGE_BITS` less (`credit_bin`).
        let charged_h = |h: f64| (h - COUPLING_CHARGE_BITS).max(0.0);
        let mut h_of = [0f64; model::NBINS];
        let (mut k_raw, mut k_tested) = (0.0, 0.0);
        let counts: Vec<(u32, u32)> = self.block.bins.iter().map(|a| (a.n, a.charged)).collect();
        for (b, (&(n, chg), h_b)) in counts.iter().zip(h_of.iter_mut()).enumerate() {
            if n == 0 {
                continue;
            }
            let h = self
                .h_at(b, 64)
                .min(self.h_at(b, gi_lo.max(1)))
                .min(self.h_at(b, gi_hi.max(1)))
                .min(self.cal.h_bound);
            *h_b = h;
            let credit = (n - chg) as f64 * h + chg as f64 * charged_h(h);
            k_raw += credit;
            if n as usize >= self.cfg.min_bin_count {
                k_tested += credit;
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
        let blk = &self.block;
        let sym_h = |(&b, &chg): (&u8, &bool)| {
            let h = h_of[b as usize];
            if chg {
                charged_h(h)
            } else {
                h
            }
        };
        let mut class_n = vec![0usize; nclass];
        for h in blk.sym_bin.iter().zip(&blk.sym_chg).map(sym_h) {
            class_n[class_of(h).min(nclass - 1)] += 1;
        }
        // Sized up front: a Vec grown by push frees its old buffers unzeroized.
        let mut seqs: Vec<Vec<u16>> = class_n.iter().map(|&n| Vec::with_capacity(n)).collect();
        for (&s, h) in blk
            .symbols
            .iter()
            .zip(blk.sym_bin.iter().zip(&blk.sym_chg).map(sym_h))
        {
            let c = class_of(h).min(nclass - 1);
            class_h[c] = class_h[c].min(h);
            seqs[c].push(s);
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

        // Published as an integer: then `m = k - overhead` and `k` says nothing `m` does not
        // (review doc 12, D3). The unrounded value also carried the gain grid and the bins.
        let k = (self.cfg.safety * k_raw - self.leak_bits).floor();
        let m = toeplitz::output_len(k, self.cfg.eps_log2);
        if fails.is_empty() && m == 0 {
            let needed = toeplitz::overhead_bits(self.cfg.eps_log2);
            fails.push(HealthEvent::InsufficientEntropy {
                block: id,
                k,
                needed,
            });
        }
        if !fails.is_empty() {
            // A block whose only failures are 90B alarms or soft noise-model failures is
            // dropped, but costs grade 0 only through the session counts; any other failure
            // costs it outright.
            let hard = fails.iter().any(|e| {
                !matches!(
                    e,
                    HealthEvent::RepetitionCount { .. }
                        | HealthEvent::AdaptiveProportion { .. }
                        | HealthEvent::PtcSlope { gross: false, .. }
                        | HealthEvent::Fano { gross: false, .. }
                )
            });
            self.drops.failed += 1;
            if !self.cfg.bin_evidence {
                fails = redact_bin_evidence(fails);
            }
            self.events.extend(fails);
            self.block.reset();
            self.note_failure(hard);
            return BlockOutcome::Failed;
        }
        self.extract_block(id, k, m);
        self.block.reset();
        self.consecutive_failures = 0;
        BlockOutcome::Passed
    }

    fn extract_block(&mut self, id: u64, k: f64, m: usize) {
        let bits = self.cfg.symbol_bits as usize;
        let n = self.block.symbols.len() * bits;
        let mut x = vec![0u64; n.div_ceil(64) + 1];
        for (i, &s) in self.block.symbols.iter().enumerate() {
            let (w, off) = (i * bits / 64, i * bits % 64);
            x[w] |= (s as u64) << off;
            if off + bits > 64 {
                x[w + 1] |= (s as u64) >> (64 - off);
            }
        }
        let mut y = toeplitz::extract(&self.seed, &x, n, m);
        reserve_zeroizing(
            &mut self.out,
            (self.tot.bit_n as usize + m) / 8,
            self.cfg.max_buffered_bytes,
        );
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
            delta_log2: toeplitz::SEED_DELTA_LOG2,
            seed_id: toeplitz::SEED_ID,
        };
        t.last = Some(claim);
        t.blocks_passed += 1;
        t.min_k = t.min_k.min(k);
        t.min_m = t.min_m.min(m);
        t.total_k += k;
        t.total_m += m as u64;
        x.zeroize();
        y.zeroize();
    }
}

impl Drop for Generator {
    fn drop(&mut self) {
        self.out.zeroize();
        self.tot.bit_acc.zeroize();
        self.prev.zeroize();
        self.block.reset();
    }
}

/// Makes room for `extra` more bytes in `v` so that the pushes after it do not reallocate. A
/// `Vec` that grows by itself frees its old buffer without zeroizing it, which would leave
/// output bytes on the heap; here the bytes move to a larger buffer (twice the old capacity,
/// at most `cap` unless more is needed) and the old one is zeroized.
fn reserve_zeroizing(v: &mut Vec<u8>, extra: usize, cap: usize) {
    let need = v.len() + extra;
    if need <= v.capacity() {
        return;
    }
    let mut grown = Vec::with_capacity(need.max(cap.min(2 * v.capacity())));
    grown.extend_from_slice(v);
    // Zeroize for Vec clears the elements and the spare capacity.
    std::mem::replace(v, grown).zeroize();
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
/// standard error, c)`, where the slope is `sum c_i var_i`.
///
/// The weights are the inverse sampling variances of the bin variances **under the calibrated
/// model**, `(n - 1) / (2 (o + g S)^2)`, so the standard error `1 / sqrt(sxx)` is the slope's
/// sd when the model holds. (Changed 2026-12-08.) The weights used to be each bin's *measured*
/// variance, `(n - 1) / (2 var^2)`. A bin low by chance then got more weight: it pulled the
/// slope and shrank the standard error together, so the `6 se` band narrowed exactly when the
/// slope deviated (a simulation of the iPhone 13 mini run: sd of `(slope - g) / se` 1.11,
/// about 2e-6 false failures per block; with model weights 1.01 and none in 1.9 M blocks).
/// With model weights the slope is a fixed linear combination of the bin variances, with
/// coefficients `c_i = w_i (S_i - mean S) / sxx`, and `sum c_i (o + g S_i) = g`.
fn ptc_fit(pts: &[(f64, f64, f64)], g: f64, o: f64) -> Option<(f64, f64, f64, Vec<f64>)> {
    let w: Vec<_> = pts
        .iter()
        .map(|p| {
            let v = (o + g * p.0).max(1e-9);
            (p.0, p.1, (p.2 - 1.0) / (2.0 * v * v))
        })
        .collect();
    let (slope, intercept, se) = model::wls(&w)?;
    let wsum: f64 = w.iter().map(|p| p.2).sum();
    let mx = w.iter().map(|p| p.2 * p.0).sum::<f64>() / wsum;
    let sxx = se.powi(-2);
    let c = w.iter().map(|p| p.2 * (p.0 - mx) / sxx).collect();
    Some((slope, intercept, se, c))
}

/// Outcome of a block's noise-model checks (photon-transfer slope, pooled and per-bin Fano).
struct ModelChecks {
    fails: Vec<HealthEvent>,
    /// The measured slope, for the credit (the calibrated slope when the checks did not run).
    g_measured: f64,
    /// Upper bound on the chance that a block from the calibrated model fails the slope or the
    /// pooled Fano check (`None` when the checks did not run).
    p_null: Option<f64>,
    /// A slope or pooled Fano failure short of gross (counted, not hard by itself).
    soft: bool,
}

/// `PtcSlope` and `Fano` failures are gross (hard) when the statistic is outside
/// `[MODEL_GROSS_LO, MODEL_GROSS_HI]` and the model's chance of so large a deviation is below
/// `2^-SESSION_ALPHA_LOG2`. The live credit clamps the measured gain at 2x calibrated, and a
/// noise of constant variance reads as about 0.15 of it, so these bounds hold the faults the
/// checks exist for, while a block between the tolerance and these bounds is a soft failure.
const MODEL_GROSS_LO: f64 = 0.5;
const MODEL_GROSS_HI: f64 = 2.0;

/// The noise-model checks of one block over its bins `pts = (signal, variance, n)`.
///
/// Null distribution (for the soft tally and the gross test). Under the calibrated model a
/// bin's variance is `v chi2_k / k`, `v = o + g S`, `k = n - 1`, for Gaussian pair differences.
/// Both the fitted slope (model weights) and the pooled Fano factor are then fixed linear
/// combinations `sum a_i (chi2_k_i - k_i)` of independent chi2 terms, and
/// [`health::chi2_sum_tail`] bounds their two-sided tail (Chernoff).
///
/// Direction of the error: fail-closed (changed 2026-12-08, review). Shot noise gives a pair
/// difference an excess kurtosis `kappa = S g^3 / (2 v^2)` (at most `g^2 / (8 o)`: about 0.04
/// on the iPhone 13 mini), which widens the true spread of a bin's variance by
/// `(2 + kappa) / 2`. The Gaussian chi2 above leaves it out, so it **under**states the true
/// tails on both sides: `p_null` is too small and the gross tail too small. Both err toward
/// refusing (the tally refuses grade 0 earlier, the gross test turns hard earlier): this costs
/// availability, never soundness. (Quantization pulls the other way: it adds a negative excess
/// kurtosis of about `-step^4 / (60 V^2)`, `V` the pair difference's variance. So "kurtosis only
/// widens the spread" holds when `kappa > step^4 / (60 V^2)`, i.e. shot noise dominates a
/// coarse step; on the iPhone the quantization term is below 1e-3. On a sensor whose step is
/// coarse next to its shot noise the net kurtosis can be negative and the plain chi2 can
/// overstate the tails slightly.) The first version folded `kappa` in as fewer degrees of
/// freedom, `k' = 2k / (2 + kappa)`; a Monte Carlo of Poisson pair differences (n = 50, 1e6
/// bins, kurtosis 0.02 to 0.74) showed that moment matching overstates the true lower tail
/// (true 0.45 to 0.9 x the model's at the 1e-4 point), the side where variance is low and the
/// model would over-credit, so it erred lenient there. Without it, the true tails are 1.0 to
/// 1.65 x the model's at 1e-4 for kurtosis up to 0.09 (up to 9.7 x at 0.74). The Chernoff
/// bound's own slack (about 10 x in `model_false_alarm_bound_holds`) absorbs that at the
/// iPhone's kurtosis; at a far higher kurtosis the tally would refuse a good source more often
/// than its `2^-40` design.
fn model_checks(
    id: u64,
    pts: &[(f64, f64, f64)],
    g: f64,
    o: f64,
    cfg: &Config,
    signal_mean: f64,
) -> ModelChecks {
    let mut fails = Vec::new();
    let shot_den: f64 = pts.iter().map(|p| p.2 * g * p.0).sum();
    let read_den: f64 = pts.iter().map(|p| p.2 * o).sum();
    if pts.is_empty() || shot_den < read_den {
        fails.push(HealthEvent::SignalTooLow {
            block: id,
            signal_dn: signal_mean,
        });
        return ModelChecks {
            fails,
            g_measured: g,
            p_null: None,
            soft: false,
        };
    }
    let evidence = || -> Vec<BinStat> {
        pts.iter()
            .map(|p| BinStat {
                n: p.2 as u32,
                signal_dn: p.0,
                var: p.1,
            })
            .collect()
    };
    // Per bin: predicted variance and the effective degrees of freedom of its estimate.
    let null: Vec<(f64, f64)> = pts
        .iter()
        .map(|p| {
            let v = (o + g * p.0).max(1e-9);
            (v, p.2 - 1.0)
        })
        .collect();
    // fano - 1 = sum n_i (var_i - v_i) / shot_den.
    let fano_terms: Vec<(f64, f64)> = pts
        .iter()
        .zip(&null)
        .map(|(p, &(v, k))| (p.2 / shot_den * v / k, k))
        .collect();
    let gross = |dev: f64, terms: &[(f64, f64)]| {
        let r = 1.0 + dev;
        !r.is_finite()
            || ((r <= MODEL_GROSS_LO || r >= MODEL_GROSS_HI)
                && health::chi2_sum_tail(terms, dev.abs()) < 2f64.powf(-health::SESSION_ALPHA_LOG2))
    };

    // Fano factor: shot-noise variance over the Poisson prediction, pooled ...
    let fano = pts.iter().map(|p| p.2 * (p.1 - o)).sum::<f64>() / shot_den;
    let p_fano = health::chi2_sum_tail(&fano_terms, cfg.fano_tolerance);
    if (fano - 1.0).abs() > cfg.fano_tolerance || !fano.is_finite() {
        fails.push(HealthEvent::Fano {
            block: id,
            factor: fano,
            gross: gross(fano - 1.0, &fano_terms),
            p_null: p_fano,
            bins: evidence(),
        });
    }
    // ... and per bin where the bin is large enough to say: outside the tolerance, and
    // outside where the bin's variance estimate can fall by chance (about 1.3e-12 a side).
    for p in pts.iter().filter(|p| p.2 >= cfg.bin_fano_min_count as f64) {
        let shot = g * p.0;
        let f = (p.1 - o) / shot;
        let (lo, hi) = variance_ratio_bounds(p.2 - 1.0, BIN_FANO_Z);
        let ratio = p.1 / (o + shot);
        if (f - 1.0).abs() > cfg.fano_tolerance && !(lo..=hi).contains(&ratio) {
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
    let fit = (pts.len() >= 3 && smax >= cfg.ptc_fit_min_span * smin)
        .then(|| ptc_fit(pts, g, o))
        .flatten();
    // A fitted slope over a few bins scatters by several percent (6.6 % sd on the synthetic
    // sensor), so the fixed tolerance alone was a 3.4-sd test there; widen it to
    // `PTC_SLOPE_Z` standard errors. The anchored slope is `g` times the pooled Fano factor:
    // the same statistic, so its null terms are Fano's.
    let (slope, se, method, slope_terms) = match fit {
        Some((slope, _, se, c)) => {
            let terms: Vec<(f64, f64)> = c
                .iter()
                .zip(&null)
                .map(|(&ci, &(v, k))| (ci / g * v / k, k))
                .collect();
            (slope, se, PtcMethod::Fit, terms)
        }
        None => (g * fano, 0.0, PtcMethod::Anchored, fano_terms.clone()),
    };
    let tol = cfg.ptc_tolerance.max(PTC_SLOPE_Z * se / g);
    let p_slope = health::chi2_sum_tail(&slope_terms, tol);
    if (slope / g - 1.0).abs() > tol || !slope.is_finite() {
        fails.push(HealthEvent::PtcSlope {
            block: id,
            measured: slope,
            expected: g,
            method,
            se,
            tol,
            fano,
            anchored: g * fano,
            gross: gross(slope / g - 1.0, &slope_terms),
            p_null: p_slope,
            bins: evidence(),
        });
    }
    // Chance that the block fails either check under the model: a union bound, except that
    // an anchored slope and the pooled Fano factor are one statistic.
    let p_null = match method {
        PtcMethod::Fit => p_slope + p_fano,
        PtcMethod::Anchored => {
            health::chi2_sum_tail(&fano_terms, cfg.ptc_tolerance.min(cfg.fano_tolerance))
        }
    };
    let soft = fails.iter().any(|e| {
        matches!(
            e,
            HealthEvent::PtcSlope { gross: false, .. } | HealthEvent::Fano { gross: false, .. }
        )
    });
    ModelChecks {
        fails,
        g_measured: slope,
        p_null: Some(p_null.min(1.0)),
        soft,
    }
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
    use crate::synth::{fixture, Noise, Rng};

    fn has(events: &[HealthEvent], pred: impl Fn(&HealthEvent) -> bool) -> bool {
        events.iter().any(pred)
    }

    /// End to end on Poisson + Gaussian frames: every block passes, the claim follows
    /// m = floor(k - 190) (eps = delta = 2^-64), the bytes match the claim, and the grade is 0.
    #[test]
    fn end_to_end_on_physical_frames() {
        let (mut sensor, cal) = fixture();
        sensor.vignette = 0.8; // a 5x signal span: the slope is fitted, not anchored
        let mut gen = Generator::new(cal, Config::default()).unwrap();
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
        assert_eq!(last.m, toeplitz::output_len(last.k, 64));
        // The published k is a whole number, so it is m + 190 (review doc 12, D3).
        assert_eq!(last.k.fract(), 0.0);
        assert_eq!(last.k, last.m as f64 + 190.0);
        assert_eq!((last.delta_log2, last.seed_id), (64, "v1"));
        assert_eq!((r.delta_log2, r.seed_id), (64, "v1"));
        // Shot-noise model at 200..1000 DN gives 3.4..4.4 bits; credited at half, at the signal
        // lower bound, less the leak deduction (99 bits here).
        let per_symbol = last.k / 4096.0;
        assert!(
            (1.4..2.2).contains(&per_symbol),
            "k per symbol {per_symbol}"
        );
        assert_eq!(r.bytes_available as u64, r.total_m / 8);
        assert_eq!(r.grade, Some(Grade::Trng));
        let mut pad = vec![0u8; r.bytes_available];
        assert_eq!(gen.read(&mut pad), Ok(pad.len()));
        assert_eq!(gen.available(), 0);
        let ones: u32 = pad.iter().map(|b| b.count_ones()).sum();
        let frac = ones as f64 / (8 * pad.len()) as f64;
        assert!((0.48..0.52).contains(&frac), "ones fraction {frac}");
    }

    /// Regression (library review 2026-12-16): a NaN fraction made its check's comparison
    /// always false, so the check never fired, and loose tolerances (10x) still gave grade 0.
    /// Every field is range-checked, and a config looser than the default runs but never gives
    /// grade 0.
    #[test]
    fn weakened_configs_are_refused_or_not_grade_zero() {
        let (mut sensor, cal) = fixture();
        let nan: [fn(&mut Config); 8] = [
            |c| c.near_duplicate_fraction = f64::NAN,
            |c| c.max_motion_fraction = f64::NAN,
            |c| c.min_tested_fraction = f64::NAN,
            |c| c.saturation_headroom = f64::NAN,
            |c| c.ptc_tolerance = f64::NAN,
            |c| c.fano_tolerance = 10.0,
            |c| c.signal_z = f64::INFINITY,
            |c| c.min_symbol_h = 0.0,
        ];
        for (i, f) in nan.iter().enumerate() {
            let mut cfg = Config::default();
            f(&mut cfg);
            assert!(
                matches!(
                    Generator::new(cal.clone(), cfg),
                    Err(ConfigError::Invalid(_))
                ),
                "{i}"
            );
        }
        assert!(!Config::default().is_weakened());
        sensor.vignette = 0.8;
        for (loose, weakened) in [(0.5, true), (0.25, false)] {
            let cfg = Config {
                ptc_tolerance: loose,
                fano_tolerance: loose,
                ..Config::default()
            };
            let mut gen = Generator::new(cal.clone(), cfg).unwrap();
            let mut rng = Rng::new(42);
            for _ in 0..10 {
                gen.feed(sensor.frame(1000.0, &mut rng)).unwrap();
            }
            let r = gen.report();
            assert!(r.blocks_passed >= 4, "{r:?}");
            assert_eq!(r.config_weakened, weakened);
            assert_eq!(r.grade.is_some(), !weakened, "{r:?}");
        }
        let evidence = Config {
            bin_evidence: true,
            ..Config::default()
        };
        assert!(evidence.is_weakened());
    }

    /// `reserve_zeroizing` keeps the bytes, makes room for the extra ones, and grows
    /// geometrically up to the cap.
    #[test]
    fn output_buffer_grows_by_copy() {
        let mut v = vec![7u8; 10];
        reserve_zeroizing(&mut v, 5, 1 << 20);
        assert_eq!(v, vec![7u8; 10]);
        assert!(v.capacity() >= 20);
        let cap = v.capacity();
        reserve_zeroizing(&mut v, cap - 10, 1 << 20);
        assert_eq!(v.capacity(), cap);
        reserve_zeroizing(&mut v, 1 << 21, 1 << 20);
        assert!(v.capacity() >= 10 + (1 << 21));
        assert_eq!(v, vec![7u8; 10]);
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
        let mut gen = Generator::new(cal.clone(), Config::default()).unwrap();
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
        let new_gen = || Generator::new(cal.clone(), Config::default()).unwrap();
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
        // Mostly stuck (one pixel in 51 still live, the rest moved by 14 or 28 DN in long
        // runs): the comb survives at 14, so the blocks run, and the symbol tests trip. (A
        // single shift of every pixel is no comb: that fails the comb check instead.)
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
                *v + 14 + 14 * ((i / 16384) % 2) as u16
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
        // No per-bin evidence leaves a failed block by default (review doc 12, D3).
        assert!(has(
            &ev,
            |e| matches!(e, HealthEvent::Fano { bins, .. } if bins.is_empty())
        ));
        assert!(!has(
            &ev,
            |e| matches!(e, HealthEvent::Fano { bins, .. } if !bins.is_empty())
        ));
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
        let mut gen = Generator::new(cal, Config::default()).unwrap();
        let mut rng = Rng::new(21);
        let (w, h) = (sensor.width as usize, sensor.height as usize);
        let red = sensor.cfa.phase_of(crate::frame::Plane::R);
        let y = h / 2 + (red / 2 + h / 2) % 2;
        let x0 = w / 2 + (red % 2 + w / 2) % 2;
        // A pair whose second frame repeats the first on 24 consecutive red pixels: a run of
        // equal symbols, nothing else out of line.
        let mut alarm_pair = |gen: &mut Generator| {
            let a = sensor.frame(1000.0, &mut rng);
            let mut b = sensor.frame(1000.0, &mut rng);
            for k in 0..24 {
                let i = y * w + x0 + 2 * k;
                b.samples[i] = a.samples[i];
            }
            gen.feed(a).unwrap();
            gen.feed(b).unwrap();
        };
        let clean = |gen: &mut Generator, rng: &mut Rng| {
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
            r.alarms_90b_expected > 0.0 && r.alarms_90b_expected < 0.05,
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

    /// Review 2026-12-08: with no read noise the fitted photon-transfer intercept can come out
    /// at or below 0. Calibration raises it to the quantization floor `step^2 / 12`, and
    /// `Generator::new` refuses a calibration below that floor. (With no read noise the
    /// electron lattice itself shows as a comb, so the measured step here is the conversion
    /// gain, about 7.8 DN, and the floor about 5.08 DN^2.)
    #[test]
    fn intercept_is_kept_at_the_quantization_floor() {
        let mut sensor = crate::synth::Sensor::iphone17_like(256, 192);
        sensor.read_e = 0.0;
        sensor.step = 1.0;
        let cfg = crate::CalConfig {
            max_plane_corr: 0.05,
            only_planes: Some(vec![crate::Plane::R]),
            ..Default::default()
        };
        // Over these 12 seeds the raw fit gave -9.9 to 15.8 DN^2, 5 of them <= 0.
        let cals: Vec<crate::Calibration> = (0..12)
            .map(|seed| {
                let mut rng = crate::synth::Rng::new(seed);
                let levels: Vec<Vec<RawFrame>> = [150.0, 400.0, 1000.0, 2500.0]
                    .iter()
                    .map(|&s| (0..16).map(|_| sensor.frame(s, &mut rng)).collect())
                    .collect();
                crate::calibrate(&levels, &cfg).unwrap()
            })
            .collect();
        let floor = |c: &crate::Calibration| c.gain_step * c.gain_step / 12.0;
        assert!(cals.iter().all(|c| c.ptc_intercept >= floor(c)));
        let floored = cals.iter().filter(|c| c.ptc_intercept == floor(c)).count();
        assert!(floored >= 5, "{floored}");
        let cal = cals
            .into_iter()
            .find(|c| c.ptc_intercept == floor(c))
            .unwrap();
        assert_eq!(cal.read_noise_e, 0.0);
        assert!(Generator::new(cal.clone(), Config::default()).is_ok());
        for o in [0.0, -1.0, 0.5 * floor(&cal)] {
            let mut bad = cal.clone();
            bad.ptc_intercept = o;
            assert!(matches!(
                Generator::new(bad, Config::default()),
                Err(ConfigError::Invalid(_))
            ));
        }
    }

    /// Re-check 2026-12-08: a frame whose pairs hold fewer than `health::COMB_MIN_DIFFS`
    /// differences cannot test the comb. Such a configuration is refused at `Generator::new`
    /// (it used to credit 8 untested pairs in a row, then fail one, forever).
    #[test]
    fn small_frames_are_refused_for_the_comb_check() {
        let sensor = crate::synth::Sensor::iphone17_like(128, 128);
        let mut rng = Rng::new(0x5A11);
        let levels: Vec<Vec<RawFrame>> = [150.0, 400.0, 1000.0, 2500.0]
            .iter()
            .map(|&s| (0..16).map(|_| sensor.frame(s, &mut rng)).collect())
            .collect();
        let cfg = crate::CalConfig {
            max_plane_corr: 0.05,
            only_planes: Some(vec![crate::Plane::R]),
            ..Default::default()
        };
        // Calibration pools 32 pairs (131,072 red differences), so it measures the comb.
        let cal = crate::calibrate(&levels, &cfg).unwrap();
        assert!(
            (cal.gain_step / sensor.step - 1.0).abs() < 0.01,
            "{}",
            cal.gain_step
        );
        // 4096 red pixels, a few masked; 10,000 / 0.95 rounds up to 10,527.
        match Generator::new(cal, Config::default()) {
            Err(ConfigError::TooFewPixels { clean, needed }) => {
                assert!(clean <= 4096 && clean > 4000, "{clean}");
                assert_eq!(needed, 10_527);
            }
            other => panic!("{:?}", other.map(|_| ())),
        }
    }

    /// Calibration records the comb the sensor has, and the live check refuses a step that
    /// moved: a coarser comb than calibrated (the model would over-credit) fails every pair with
    /// the measured step. A sensor with no comb (step 1, like the moto g) calibrates to 1 and
    /// runs clean.
    #[test]
    fn comb_step_is_calibrated_and_checked_per_pair() {
        let calibrate_at = |step: f64| {
            let mut sensor = crate::synth::Sensor::iphone17_like(256, 192);
            sensor.step = step;
            let mut rng = Rng::new(0x57E9);
            let levels: Vec<Vec<RawFrame>> = [150.0, 400.0, 1000.0, 2500.0]
                .iter()
                .map(|&s| (0..16).map(|_| sensor.frame(s, &mut rng)).collect())
                .collect();
            // The 128 x 96 red plane's worst of 32 noise correlations reaches about 0.03, the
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
        let mut g = Generator::new(cal, Config::default()).unwrap();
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
        let mut g = Generator::new(cal, Config::default()).unwrap();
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

    /// iPhone-like model and a dim block's bins (17 bins over a 4x span, 32 to 80 symbols, so
    /// no per-bin Fano test), with variance `o + r g S` (true gain `r` times calibrated).
    fn model_block(r: f64, rng: Option<&mut Rng>) -> (f64, f64, Vec<(f64, f64, f64)>) {
        let g = 17.69;
        let o = (1.84f64 * g).powi(2) + 1.0 / 12.0;
        let mut rng = rng;
        let pts = (0..17)
            .map(|i| {
                let (s, n) = (60.0 * 2f64.powf(i as f64 / 8.0), 32 + 12 * (i % 5));
                let v = o + r * g * s;
                let var = match rng.as_mut() {
                    Some(rng) => {
                        let chi2: f64 = (0..n - 1).map(|_| rng.normal().powi(2)).sum();
                        v * chi2 / (n - 1) as f64
                    }
                    None => v,
                };
                (s, var, n as f64)
            })
            .collect();
        (g, o, pts)
    }

    /// Two tiers: a slope or Fano factor between the tolerance and the gross range is soft; a
    /// gain off by 3x either way is gross.
    #[test]
    fn noise_model_failures_are_soft_or_gross() {
        let cfg = Config::default();
        let run = |r: f64| {
            let (g, o, pts) = model_block(r, None);
            model_checks(7, &pts, g, o, &cfg, 100.0)
        };
        let ok = run(1.0);
        assert!(ok.fails.is_empty() && !ok.soft, "{:?}", ok.fails);
        let p = ok.p_null.unwrap();
        // This block is dim (shot variance about equal to read variance) and holds 935 symbols,
        // so its pooled Fano factor scatters with sd 0.071: the fixed 25 % is 3.5 sd. A Monte
        // Carlo of it fails 5.2e-4 of blocks; the bound gives 5.4e-3.
        assert!(p > 5.2e-4 && p < 1e-2, "p_null {p}");
        let soft = run(1.8);
        assert!(soft.soft, "{:?}", soft.fails);
        assert!(soft.fails.iter().all(|e| matches!(
            e,
            HealthEvent::Fano { gross: false, .. } | HealthEvent::PtcSlope { gross: false, .. }
        )));
        for r in [0.3, 3.0] {
            let m = run(r);
            assert!(
                m.fails.iter().any(|e| matches!(
                    e,
                    HealthEvent::Fano { gross: true, .. }
                        | HealthEvent::PtcSlope { gross: true, .. }
                )),
                "gain x{r}: {:?}",
                m.fails
            );
        }
    }

    /// The per-block bound `p_null` covers the real failure rate of blocks drawn from the
    /// model. Tolerances shrunk to 6 % so that failures are common enough to count.
    #[test]
    fn model_false_alarm_bound_holds() {
        let cfg = Config {
            ptc_tolerance: 0.06,
            fano_tolerance: 0.06,
            ..Config::default()
        };
        let mut rng = Rng::new(0xB0D);
        let (blocks, mut alarms, mut expected) = (4000, 0u32, 0.0);
        for _ in 0..blocks {
            let (g, o, pts) = model_block(1.0, Some(&mut rng));
            let m = model_checks(0, &pts, g, o, &cfg, 100.0);
            alarms += m.soft as u32;
            expected += m.p_null.unwrap();
            assert!(m.fails.iter().all(|e| !matches!(
                e,
                HealthEvent::Fano { gross: true, .. } | HealthEvent::PtcSlope { gross: true, .. }
            )));
        }
        let rate = alarms as f64 / blocks as f64;
        let bound = expected / blocks as f64;
        assert!(
            rate <= bound && bound < 10.0 * rate,
            "rate {rate}, bound {bound}"
        );
    }

    /// A frame that reuses about half of some row bands of the previous pair's frame (r about
    /// 0.25, above the soft limit, below the gross 0.35) is a soft failure: the pair is
    /// dropped and counted, and grade 0 stays. Repeated, the count refuses grade 0; persistent,
    /// the generator halts.
    #[test]
    fn partial_frame_reuse_is_soft_and_counted() {
        let (sensor, cal) = fixture();
        let mut gen = Generator::new(cal, Config::default()).unwrap();
        let mut rng = Rng::new(61);
        let w = sensor.width as usize;
        // Feed (f0, f1) then (f2, f3) where f3 copies f1 on every other column of rows 40..90.
        let reuse_pair = |gen: &mut Generator, rng: &mut Rng| {
            let f0 = sensor.frame(1000.0, rng);
            let f1 = sensor.frame(1000.0, rng);
            let f2 = sensor.frame(1000.0, rng);
            let mut f3 = sensor.frame(1000.0, rng);
            for y in 40..90 {
                for x in (0..w).filter(|x| (x / 2) % 2 == 0) {
                    f3.samples[y * w + x] = f1.samples[y * w + x];
                }
            }
            for f in [f0, f1, f2, f3] {
                assert!(matches!(gen.feed(f), Ok(_) | Err(FeedError::Halted)));
            }
        };
        let clean = |gen: &mut Generator, rng: &mut Rng| {
            for _ in 0..6 {
                gen.feed(sensor.frame(1000.0, rng)).unwrap();
            }
        };
        clean(&mut gen, &mut rng);
        reuse_pair(&mut gen, &mut rng);
        clean(&mut gen, &mut rng);
        let ev = gen.drain_events();
        assert!(
            ev.len() == 1
                && matches!(
                    ev[0],
                    HealthEvent::DuplicateFrame {
                        kind: DuplicateKind::Correlated { gross: false, .. },
                        ..
                    }
                ),
            "{ev:?}"
        );
        let r = gen.report();
        assert!(
            r.reuse_alarms == 1 && r.reuse_alarms_expected > 0.0,
            "{r:?}"
        );
        assert!(r.reuse_alarms_expected < 1e-6, "{r:?}");
        assert_eq!(r.grade, Some(Grade::Trng), "{r:?}");
        for _ in 0..6 {
            reuse_pair(&mut gen, &mut rng);
            clean(&mut gen, &mut rng);
        }
        let r = gen.report();
        assert!(r.reuse_alarms >= 6 && !r.halted, "{r:?}");
        assert_eq!(r.grade, None, "{r:?}");
        // Persistent: every pair reuses, nothing passes in between, and the generator halts.
        for _ in 0..20 {
            reuse_pair(&mut gen, &mut rng);
        }
        assert!(gen.report().halted);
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
            let (slope, _, se, _) = ptc_fit(&pts, g, o).unwrap();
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

    /// Frames from `sensor` where each pixel's signal is `bright` where `lit(x)` and `dim`
    /// elsewhere (vignette off).
    fn two_level_frame(
        sensor: &crate::synth::Sensor,
        lit: impl Fn(usize) -> bool,
        bright: f64,
        dim: f64,
        rng: &mut Rng,
    ) -> RawFrame {
        let w = sensor.width as usize;
        let b = sensor.frame(bright, rng);
        let mut f = sensor.frame(dim, rng);
        for (i, v) in f.samples.iter_mut().enumerate() {
            if lit(i % w) {
                *v = b.samples[i];
            }
        }
        f
    }

    /// Regression (review doc 12, D2): a light that dims between pairs was credited at the
    /// previous pair's level. Sensor with read noise like the iPhone 13 mini's (about 31 DN, o
    /// near 1000 DN^2); 90 % of the pixels drop from 120 DN to 0 between pair 2 and pair 3,
    /// which stays under the motion check (about 0.4 % of pixels flagged). Before the fix the
    /// blocks pair 3 completed were credited 43,975 model bits against a ceiling of 33,638 (the
    /// dimmed pixels at the 27 DN bound, about 1.7 bits each, against 0 bits; checked on
    /// `304be86`). Now a dimmed pixel
    /// is skipped by the current-pair bound.
    #[test]
    fn dimming_between_pairs_is_not_over_credited() {
        let mut sensor = crate::synth::Sensor::iphone17_like(384, 256);
        sensor.read_e = 4.0;
        let mut rng = Rng::new(0xD1);
        let levels: Vec<Vec<RawFrame>> = [150.0, 400.0, 1000.0, 2500.0]
            .iter()
            .map(|&s| (0..8).map(|_| sensor.frame(s, &mut rng)).collect())
            .collect();
        let cal = crate::calibrate(&levels, &crate::CalConfig::default()).unwrap();
        sensor.vignette = 0.0;
        let lit = |x: usize| (x / 2) % 10 == 0;
        let (bright, dim) = (2500.0, 120.0);
        let mut gen = Generator::new(cal.clone(), Config::default()).unwrap();
        for _ in 0..4 {
            gen.feed(two_level_frame(&sensor, lit, bright, dim, &mut rng))
                .unwrap();
        }
        let before = gen.report();
        assert!(before.blocks_passed > 0, "{before:?}");
        for _ in 0..2 {
            gen.feed(two_level_frame(&sensor, lit, bright, 0.0, &mut rng))
                .unwrap();
        }
        let after = gen.report();
        let ev = gen.drain_events();
        assert!(
            !has(&ev, |e| matches!(e, HealthEvent::SceneChange { .. })),
            "the drop must pass the motion check: {ev:?}"
        );
        // Model bits credited by the blocks pair 3 completed (k before the safety factor and
        // the leak deduction).
        let blocks = after.blocks_passed - before.blocks_passed;
        let leak = gen.leak_bits;
        let k_model = (after.total_k - before.total_k + leak * blocks as f64) / gen.cfg.safety;
        // Those blocks hold at most 4095 symbols carried from pair 2 plus pair 3's lit pixels
        // with any entropy; the dimmed pixels carry none. None has more than the lit level's.
        let red = sensor.cfa.phase_of(crate::frame::Plane::R);
        let (w, h) = (sensor.width as usize, sensor.height as usize);
        let lit_red = (0..w * h)
            .filter(|&i| 2 * ((i / w) % 2) + (i % w) % 2 == red && lit(i % w))
            .count();
        let h_max = model::h_diff(bright, cal.ptc_slope, cal.gain_step, 8);
        let ceiling = (gen.cfg.block_symbols - 1 + lit_red) as f64 * h_max;
        assert!(
            k_model <= ceiling,
            "pair 3 credited {k_model} model bits; its blocks carry at most {ceiling}"
        );
        // The bound itself: a pixel that was at 120 DN and now reads near 0 gets no symbol.
        let s2p = (2.0 * dim) as i32;
        assert!(gen.credit_bin(s2p, 0).is_none());
        assert!(gen.credit_bin(s2p, 20).is_none());
        // A still pixel keeps the previous-pair bin, uncharged.
        let s2 = 2 * 1000;
        assert_eq!(
            gen.credit_bin(s2, s2),
            Some((gen.bin_table[s2 as usize], false))
        );
    }

    /// Distribution of `q = round((mu + g K) / step)`, `K ~ Poisson(lam)`: `(q_min, pmf)`.
    fn q_pmf(lam: f64, mu: f64, g: f64, step: f64) -> (i64, Vec<f64>) {
        let spread = 12.0 * lam.sqrt() + 12.0;
        let (k_lo, k_hi) = ((lam - spread).max(0.0) as u64, (lam + spread) as u64);
        let q_of = |k: u64| ((mu + g * k as f64) / step).round() as i64;
        let q_lo = q_of(k_lo);
        let mut pmf = vec![0.0; (q_of(k_hi) - q_lo + 1) as usize];
        for k in k_lo..=k_hi {
            let lp = k as f64 * lam.ln() - lam - model::ln_gamma(k as f64 + 1.0);
            pmf[(q_of(k) - q_lo) as usize] += lp.exp();
        }
        let total: f64 = pmf.iter().sum();
        pmf.iter_mut().for_each(|p| *p /= total);
        (q_lo, pmf)
    }

    /// The coupling charge (review doc 12, D2). By exact enumeration over a pixel's two current
    /// frames (Poisson shot noise; read noise and the grid offsets known to the attacker, as in
    /// the model), for true signals from the previous-pair bound up to 2x above it:
    /// `G = P(no symbol) + sum_c max_x P(symbol = x, credit c) 2^h(c) <= 1` over the credit
    /// outcomes of `credit_bin`, with `h(c)` the model at the bin less `COUPLING_CHARGE_BITS`
    /// when the current-pair bound set it. Sensors: the synthetic one, iPhone 13 mini-like,
    /// and two step-1 sensors; true signals 0.3x to 2x the bin's lower edge. Without the charge
    /// `G` reaches about 1.085 on the iPhone-like sensor (the parity of the sum pins the
    /// difference's low bit where bins are narrow). With it, `G` exceeds 1 by at most 3.7e-6
    /// (2e-6 on the synthetic sensor at a true signal 2x the bound, credited only when the
    /// current sum falls back into the motion window). The pass condition has no tolerance: a block of
    /// `block_symbols` such symbols needs at most `COUPLING_SLACK_BITS`, which every block pays.
    ///
    /// Slow in a debug build (60 to 90 s; 5 s in release): `cargo test --release -- --ignored
    /// coupling_charge`.
    #[test]
    #[ignore = "slow exact enumeration; run with --ignored"]
    fn coupling_charge_covers_the_current_sum_bound() {
        let (_, base) = fixture();
        let mut worst: f64 = 0.0;
        for &(g, step, o) in &[
            (7.788, 14.3, 213.0),
            (17.7, 14.27, 1060.0),
            (2.0, 1.0, 4.0),
            (4.0, 1.0, 12.0),
        ] {
            let mut cal = base.clone();
            (cal.ptc_slope, cal.gain_step, cal.ptc_intercept, cal.h_bound) = (g, step, o, 16.0);
            let mut gen = Generator::new(cal, Config::default()).unwrap();
            for &s_prev in &[40.0, 90.0, 200.0, 600.0, 1500.0] {
                let s2p = (2.0 * s_prev) as i32;
                let bp = gen.bin_table[s2p as usize];
                if bp == SKIP {
                    continue;
                }
                let s_lo = model::bin_lo(bp as usize);
                for &mult in &[0.3, 0.5, 0.7, 0.95, 1.0, 1.3, 2.0] {
                    let lam = mult * s_lo / g;
                    for ja in 0..4 {
                        for jb in 0..4 {
                            let (la, fa) = q_pmf(lam, step * ja as f64 / 4.0, g, step);
                            let (lb, fb) = q_pmf(lam, step * jb as f64 / 4.0, g, step);
                            // (bin, charged) -> P(symbol = x, outcome) for x in 0..256.
                            let mut joint: HashMap<(u8, bool), Vec<f64>> = HashMap::new();
                            let mut p_none = 0.0;
                            for (i, &pa) in fa.iter().enumerate() {
                                for (j, &pb) in fb.iter().enumerate() {
                                    let (qa, qb) = (la + i as i64, lb + j as i64);
                                    let s2c = (step * (qa + qb) as f64).round() as i32;
                                    match gen.credit_bin(s2p, s2c) {
                                        None => p_none += pa * pb,
                                        Some(c) => {
                                            let x = ((qb - qa) & 0xff) as usize;
                                            joint.entry(c).or_insert_with(|| vec![0.0; 256])[x] +=
                                                pa * pb;
                                        }
                                    }
                                }
                            }
                            let mut big_g = p_none;
                            for ((b, chg), px) in joint {
                                let h = gen.h_at(b as usize, 64).min(16.0);
                                let h = if chg {
                                    (h - COUPLING_CHARGE_BITS).max(0.0)
                                } else {
                                    h
                                };
                                big_g += px.iter().cloned().fold(0.0, f64::max) * h.exp2();
                            }
                            worst = worst.max(big_g);
                            let block_excess = gen.cfg.block_symbols as f64 * big_g.log2().max(0.0);
                            assert!(
                                block_excess <= COUPLING_SLACK_BITS,
                                "G = {big_g} ({block_excess} bits per block) at g {g}, \
                                 step {step}, o {o}, S_prev {s_prev}, \
                                 lam {lam}, offsets {ja}/4 {jb}/4"
                            );
                        }
                    }
                }
            }
        }
        eprintln!("worst G {worst}");
        assert!(
            worst > 0.5,
            "the grid must exercise credited outcomes ({worst})"
        );
    }

    /// Review doc 12, D3. The leak charge covers m, pass/fail and one outcome of the next pair's
    /// checks; after a failed pair the next pair reads the failed pair, not the last passing one
    /// (whose blocks were output), so that outcome happens once per pair.
    #[test]
    fn next_pair_checks_read_each_output_pair_once() {
        let (sensor, cal) = fixture();
        let mut gen = Generator::new(cal, Config::default()).unwrap();
        // 10 row bands on the fixture: 1 + 2 * 10 * 201 + 1001 = 5022 outcomes, 13 bits; and
        // the coupling slack.
        assert_eq!(gen.bands.len(), 10);
        assert_eq!(
            gen.leak_bits,
            5.0 * (16.0 + 1.0) + 13.0 + COUPLING_SLACK_BITS
        );
        let mut rng = Rng::new(31);
        for _ in 0..6 {
            gen.feed(sensor.frame(1000.0, &mut rng)).unwrap();
        }
        assert!(gen.report().blocks_passed > 0 && gen.est_ok);
        // A clipped pair fails its frame checks and becomes the estimate the next pair reads.
        let mut a = sensor.frame(1000.0, &mut rng);
        let b = sensor.frame(1000.0, &mut rng);
        let white = a.white_level;
        a.samples.iter_mut().step_by(3).for_each(|v| *v = white);
        gen.feed(a.clone()).unwrap();
        gen.feed(b.clone()).unwrap();
        assert!(has(&gen.drain_events(), |e| matches!(
            e,
            HealthEvent::Clipping { .. }
        )));
        assert!(!gen.est_ok);
        let first = gen.clean_idx[0] as usize;
        assert_eq!(
            (gen.prev[0], gen.prev[1]),
            (a.samples[first], b.samples[first])
        );
    }

    /// Review doc 12, D5: the output buffer has a cap. A full buffer refuses frames with
    /// `BufferFull` and loses no credited byte; after a read, feeding resumes.
    #[test]
    fn full_buffer_refuses_frames_and_loses_nothing() {
        let (sensor, cal) = fixture();
        let probe = Generator::new(cal.clone(), Config::default()).unwrap();
        let cap = 3 * probe.max_pair_bytes;
        let small = Config {
            max_buffered_bytes: probe.max_pair_bytes - 1,
            ..Config::default()
        };
        assert!(matches!(
            Generator::new(cal.clone(), small),
            Err(ConfigError::Invalid(_))
        ));
        let cfg = Config {
            max_buffered_bytes: cap,
            ..Config::default()
        };
        let mut gen = Generator::new(cal, cfg).unwrap();
        let mut rng = Rng::new(5);
        let (mut read, mut refused) = (0usize, 0);
        let mut buf = vec![0u8; cap];
        for i in 0..40 {
            match gen.feed(sensor.frame(1000.0, &mut rng)) {
                Ok(_) => {}
                Err(FeedError::BufferFull { available, cap: c }) => {
                    assert_eq!(c, cap);
                    assert!(available <= cap && available == gen.available());
                    refused += 1;
                }
                Err(e) => panic!("{e:?}"),
            }
            assert!(gen.available() <= cap);
            if i == 30 {
                read += gen.read(&mut buf).unwrap();
            }
        }
        let r = gen.report();
        assert!(refused > 0, "{r:?}");
        assert_eq!(r.failures, 0, "{:?}", gen.drain_events());
        // Every credited byte is either read or still available.
        assert_eq!((read + gen.available()) as u64, r.total_m / 8);
    }

    /// A stand-in for the device's ledger file: `durable` is what survives the generator (and
    /// a crash); records stay in `pending` until `sync`, which can be made to fail.
    #[derive(Clone, Default)]
    struct SharedLedger {
        state: std::sync::Arc<std::sync::Mutex<LedgerState>>,
        pending: Vec<crate::FrameDigest>,
    }

    #[derive(Default)]
    struct LedgerState {
        durable: HashSet<crate::FrameDigest>,
        syncs: usize,
        fail: bool,
    }

    impl FrameLedger for SharedLedger {
        fn contains(&self, d: &crate::FrameDigest) -> bool {
            self.pending.contains(d) || self.state.lock().unwrap().durable.contains(d)
        }
        fn record(&mut self, d: &crate::FrameDigest) -> Result<(), LedgerError> {
            self.pending.push(*d);
            Ok(())
        }
        fn sync(&mut self) -> Result<(), LedgerError> {
            let mut g = self.state.lock().unwrap();
            g.syncs += 1;
            if g.fail {
                return Err(LedgerError("disk full".into()));
            }
            g.durable.extend(self.pending.drain(..));
            Ok(())
        }
    }

    /// Review doc 12, D1: frames whose bytes were read are refused by a later generator on the
    /// same ledger (a hard `Replayed` failure, no bytes). The digests are synced lazily: not
    /// per pair, but before bytes leave in `read`; bytes nobody read are lost with their
    /// unsynced digests, and a failed sync lets no byte leave.
    #[test]
    fn frames_from_an_earlier_session_are_refused() {
        let (sensor, cal) = fixture();
        let ledger = SharedLedger::default();
        let mut rng = Rng::new(17);
        let frames: Vec<RawFrame> = (0..12).map(|_| sensor.frame(1000.0, &mut rng)).collect();
        let open = || {
            let l = SharedLedger {
                state: ledger.state.clone(),
                pending: Vec::new(),
            };
            Generator::with_ledger(cal.clone(), Config::default(), Box::new(l)).unwrap()
        };
        let state = || ledger.state.lock().unwrap();
        let counts = || {
            let g = state();
            (g.syncs, g.durable.len())
        };

        // Fed but never read, then dropped (a crash): nothing was durable, nothing left.
        let mut lost = open();
        for f in &frames {
            lost.feed(f.clone()).unwrap();
        }
        assert!(lost.available() > 0);
        assert_eq!(counts(), (0, 0));
        drop(lost);

        // The same frames again: accepted (their earlier bytes were never seen), then read.
        let mut first = open();
        for f in &frames {
            first.feed(f.clone()).unwrap();
        }
        let mut pad = vec![0u8; first.available()];
        assert!(!pad.is_empty());
        assert_eq!(first.read(&mut pad), Ok(pad.len()));
        assert_eq!(counts(), (1, 4 * 12));
        drop(first);

        let mut second = open();
        for f in &frames {
            assert_eq!(second.feed(f.clone()), Ok(0));
        }
        let ev = second.drain_events();
        let replays = ev
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    HealthEvent::DuplicateFrame {
                        kind: DuplicateKind::Replayed,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(replays, frames.len());
        assert_eq!((second.available(), second.report().failures), (0, 12));
        drop(second);

        // A failed sync: no byte leaves and the error says why.
        state().fail = true;
        let mut third = open();
        for _ in 0..12 {
            third.feed(sensor.frame(1000.0, &mut rng)).unwrap();
        }
        let before = third.available();
        assert!(before > 0);
        let mut buf = vec![0u8; before];
        assert!(third.read(&mut buf).is_err());
        assert_eq!(third.available(), before);
        assert!(buf.iter().all(|&b| b == 0));
    }
}
