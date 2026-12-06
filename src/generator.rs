//! The generator: feed raw frames, pull extracted bytes, read the claim.
//!
//! Frames pair up in arrival order: `(f0, f1), (f2, f3), ...`, so no frame is used twice.
//! For each pair, every clean, unmasked pixel whose two values are unclipped yields one symbol
//! `round((v1 - v0) / step) mod 2^B`. Symbols fill blocks of `block_symbols`. Each block is
//! health-tested, credited `k = safety * sum(h_symbol)` bits of min-entropy from the live shot-
//! noise model (capped by the calibration's assessed bound), and hashed by a Toeplitz matrix with a
//! fresh seed from the [`SeedSource`] to `m = k - 2 log2(1/eps)` bits. A block that fails any test
//! is dropped and raises a [`HealthEvent`].

use std::collections::{HashMap, VecDeque};

use zeroize::Zeroize;

use crate::calibration::Calibration;
use crate::frame::RawFrame;
use crate::health::{self, DuplicateKind, HealthEvent, PtcMethod};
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
    /// Physical TRNG with an assessed bound; every output block passed every health test.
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
    /// Per-block distance from uniform is `2^-eps_log2` (64 by default; 128 for root pads).
    pub eps_log2: u32,
    /// Credited `k` = safety × model min-entropy.
    pub safety: f64,
    /// Photon-transfer slope must be within calibrated ± this fraction.
    pub ptc_tolerance: f64,
    /// Fano factor must be within 1 ± this.
    pub fano_tolerance: f64,
    /// Fit the slope only when the block's signal spans at least this ratio; else anchor it.
    pub ptc_fit_min_span: f64,
    /// Signal bins with fewer symbols are left out of the slope and Fano estimates.
    pub min_bin_count: usize,
    /// Pixels whose signal gives less than this (bits per symbol) are not used.
    pub min_symbol_h: f64,
    pub max_clipped_fraction: f64,
    /// A pair whose frames agree on more than this fraction of usable pixels is a duplicate.
    pub near_duplicate_fraction: f64,
    /// Recent frame hashes kept for the exact-duplicate check.
    pub duplicate_window: usize,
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
            min_symbol_h: 0.5,
            max_clipped_fraction: 0.05,
            near_duplicate_fraction: 0.9,
            duplicate_window: 16,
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
    /// Credited min-entropy, bits.
    pub k: f64,
    /// Output bits.
    pub m: usize,
    /// Distance from uniform is at most `2^-eps_log2`.
    pub eps_log2: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub frames: u64,
    pub pairs: u64,
    pub blocks_passed: u64,
    pub blocks_dropped: u64,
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
    /// `Some(Grade::Trng)` once any byte was produced (only passing blocks produce bytes).
    pub grade: Option<Grade>,
    pub halted: bool,
}

#[derive(Clone, Copy, Default)]
struct BinAcc {
    n: u32,
    sum_s2: u64,
    sum_d: i64,
    sum_d2: u64,
}

struct Block {
    symbols: Vec<u16>,
    raw: Vec<u16>,
    bins: Vec<BinAcc>,
}

impl Block {
    fn reset(&mut self) {
        self.symbols.zeroize();
        self.raw.zeroize();
        self.bins.iter_mut().for_each(|b| *b = BinAcc::default());
    }
}

const SKIP: u8 = u8::MAX;

pub struct Generator<S: SeedSource> {
    cal: Calibration,
    cfg: Config,
    seed: S,
    clean_idx: Vec<u32>,
    /// `v0 + v1 - 2 * black` -> signal bin, or `SKIP` below `min_symbol_h`.
    bin_table: Vec<u8>,
    inv_step: f64,
    sym_mask: u16,
    h_cache: HashMap<(usize, u32), f64>,
    pending: Option<RawFrame>,
    recent: VecDeque<u64>,
    block: Block,
    block_id: u64,
    out: Vec<u8>,
    bit_acc: u64,
    bit_n: u32,
    events: Vec<HealthEvent>,
    consecutive_failures: u32,
    halted: bool,
    frames: u64,
    pairs: u64,
    blocks_passed: u64,
    blocks_dropped: u64,
    last: Option<BlockClaim>,
    min_k: f64,
    min_m: usize,
    total_k: f64,
    total_m: u64,
    bytes_out: u64,
}

impl<S: SeedSource> Generator<S> {
    pub fn new(cal: Calibration, cfg: Config, seed: S) -> Result<Self, ConfigError> {
        if !(2..=16).contains(&cfg.symbol_bits) {
            return Err(ConfigError::Invalid("symbol_bits must be 2..=16"));
        }
        if cfg.block_symbols < health::APT_WINDOW {
            return Err(ConfigError::Invalid("block_symbols below the APT window"));
        }
        if cfg.eps_log2 < 32 {
            return Err(ConfigError::Invalid("eps_log2 below 32"));
        }
        if !(cfg.safety > 0.0 && cfg.safety <= 1.0) {
            return Err(ConfigError::Invalid("safety must be in (0, 1]"));
        }
        if !(cal.gain_step >= 1.0 && cal.ptc_slope > 0.0 && cal.h_bound >= 0.0) {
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
        if clean_idx.is_empty() || !bin_ok.iter().any(|&b| b) {
            return Err(ConfigError::NoUsablePixels);
        }
        let bin_table: Vec<u8> = (0..=2 * range)
            .map(|s2| {
                let b = model::bin_of(s2 as f64 / 2.0);
                if bin_ok[b] {
                    b as u8
                } else {
                    SKIP
                }
            })
            .collect();
        let nb = cfg.block_symbols;
        Ok(Generator {
            inv_step: 1.0 / cal.gain_step,
            sym_mask: if cfg.symbol_bits == 16 {
                u16::MAX
            } else {
                (1u16 << cfg.symbol_bits) - 1
            },
            clean_idx,
            bin_table,
            h_cache: HashMap::new(),
            pending: None,
            recent: VecDeque::new(),
            block: Block {
                symbols: Vec::with_capacity(nb),
                raw: Vec::with_capacity(2 * nb),
                bins: vec![BinAcc::default(); model::NBINS],
            },
            block_id: 0,
            out: Vec::new(),
            bit_acc: 0,
            bit_n: 0,
            events: Vec::new(),
            consecutive_failures: 0,
            halted: false,
            frames: 0,
            pairs: 0,
            blocks_passed: 0,
            blocks_dropped: 0,
            last: None,
            min_k: f64::INFINITY,
            min_m: usize::MAX,
            total_k: 0.0,
            total_m: 0,
            bytes_out: 0,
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
        let hash = self.frame_hash(&frame);
        if self.recent.contains(&hash) {
            self.frame_failure(HealthEvent::DuplicateFrame {
                frame: fno,
                kind: DuplicateKind::Exact,
            });
            return Ok(0);
        }
        self.recent.push_back(hash);
        while self.recent.len() > self.cfg.duplicate_window {
            self.recent.pop_front();
        }
        match self.pending.take() {
            None => self.pending = Some(frame),
            Some(first) => {
                self.pairs += 1;
                self.process_pair(&first, &frame, fno)?;
            }
        }
        Ok(self.out.len() - before)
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

    /// Clear a halt (after the user fixed the capture or re-calibrated).
    pub fn reset_halt(&mut self) {
        self.halted = false;
        self.consecutive_failures = 0;
    }

    pub fn report(&self) -> Report {
        let fin = |v: f64| if v.is_finite() { v } else { 0.0 };
        Report {
            frames: self.frames,
            pairs: self.pairs,
            blocks_passed: self.blocks_passed,
            blocks_dropped: self.blocks_dropped,
            last: self.last,
            min_k: fin(self.min_k),
            min_m: if self.min_m == usize::MAX {
                0
            } else {
                self.min_m
            },
            total_k: self.total_k,
            total_m: self.total_m,
            eps_log2: self.cfg.eps_log2,
            union_eps_log2: if self.blocks_passed == 0 {
                f64::NEG_INFINITY
            } else {
                (self.blocks_passed as f64).log2() - self.cfg.eps_log2 as f64
            },
            bytes_out: self.bytes_out,
            bytes_available: self.out.len(),
            grade: (self.total_m > 0).then_some(Grade::Trng),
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

    fn note_failure(&mut self) {
        self.consecutive_failures += 1;
        if self.consecutive_failures >= self.cfg.max_consecutive_failures && !self.halted {
            self.halted = true;
            self.events.push(HealthEvent::Halted {
                consecutive_failures: self.consecutive_failures,
            });
        }
    }

    /// A frame-level failure: drop the pending frame and the partial block.
    fn frame_failure(&mut self, ev: HealthEvent) {
        self.pending = None;
        if !self.block.symbols.is_empty() {
            self.blocks_dropped += 1;
            self.block_id += 1;
        }
        self.block.reset();
        self.events.push(ev);
        self.note_failure();
    }

    fn process_pair(&mut self, a: &RawFrame, b: &RawFrame, fno: u64) -> Result<(), FeedError> {
        let (black, white) = (self.cal.black_level as i32, self.cal.white_level);
        let (sa, sb) = (&a.samples, &b.samples);
        let clip = |v: u16| v == 0 || v >= white;
        let (mut clipped, mut same, mut usable) = (0usize, 0usize, 0usize);
        for &i in &self.clean_idx {
            let (va, vb) = (sa[i as usize], sb[i as usize]);
            if clip(va) || clip(vb) {
                clipped += 1;
            } else {
                usable += 1;
                same += (va == vb) as usize;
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
        for j in 0..self.clean_idx.len() {
            let i = self.clean_idx[j] as usize;
            let (va, vb) = (sa[i], sb[i]);
            if clip(va) || clip(vb) {
                continue;
            }
            let s2 = va as i32 + vb as i32 - 2 * black;
            if s2 < 0 {
                continue;
            }
            let bin = self.bin_table[s2 as usize];
            if bin == SKIP {
                continue;
            }
            let d = vb as i32 - va as i32;
            let q = (d as f64 * self.inv_step).round() as i32;
            let blk = &mut self.block;
            blk.symbols.push((q as u16) & self.sym_mask);
            blk.raw.push(va);
            blk.raw.push(vb);
            let acc = &mut blk.bins[bin as usize];
            acc.n += 1;
            acc.sum_s2 += s2 as u64;
            acc.sum_d += d as i64;
            acc.sum_d2 += (d as i64 * d as i64) as u64;
            if blk.symbols.len() == self.cfg.block_symbols {
                self.finish_block()?;
                if self.halted {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    fn h_bin(&mut self, bin: usize, gidx: u32) -> f64 {
        let (cal, bits) = (&self.cal, self.cfg.symbol_bits);
        let h = *self.h_cache.entry((bin, gidx)).or_insert_with(|| {
            let g = cal.ptc_slope * (1.0 - gidx as f64 / 64.0);
            model::h_diff(model::bin_lo(bin), g, cal.gain_step, bits)
        });
        h.min(self.cal.h_bound)
    }

    fn finish_block(&mut self) -> Result<(), FeedError> {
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
        if pts.is_empty() || shot_den < read_den {
            fails.push(HealthEvent::SignalTooLow {
                block: id,
                signal_dn: s_all / n_all.max(1.0),
            });
        } else {
            // Fano factor: shot-noise variance over the Poisson prediction.
            let fano = pts.iter().map(|p| p.2 * (p.1 - o)).sum::<f64>() / shot_den;
            if (fano - 1.0).abs() > self.cfg.fano_tolerance {
                fails.push(HealthEvent::Fano {
                    block: id,
                    factor: fano,
                });
            }
            // Photon-transfer slope: fitted when the block spans enough signal, else anchored.
            let smin = pts.iter().map(|p| p.0).fold(f64::MAX, f64::min);
            let smax = pts.iter().map(|p| p.0).fold(0.0, f64::max);
            let fit = (pts.len() >= 3 && smax >= self.cfg.ptc_fit_min_span * smin)
                .then(|| {
                    let w: Vec<_> = pts
                        .iter()
                        .map(|p| (p.0, p.1, p.2 / (p.1 * p.1).max(1e-9)))
                        .collect();
                    model::wls(&w)
                })
                .flatten();
            let (slope, method) = match fit {
                Some((slope, _)) => (slope, PtcMethod::Fit),
                None => (g * fano, PtcMethod::Anchored),
            };
            g_measured = slope;
            if (slope / g - 1.0).abs() > self.cfg.ptc_tolerance {
                fails.push(HealthEvent::PtcSlope {
                    block: id,
                    measured: slope,
                    expected: g,
                    method,
                });
            }
        }

        // Digital-gain comb.
        let hist = health::histogram(&mut self.block.raw);
        let est = health::estimate_step(&hist);
        let step = self.cal.gain_step;
        if !est.is_some_and(|e| (e / step - 1.0).abs() <= self.cfg.comb_tolerance) {
            fails.push(HealthEvent::Comb {
                block: id,
                measured_step: est,
                expected_step: step,
            });
        }

        // Live min-entropy: the model at each bin's lower edge, with the lower of the calibrated
        // and measured gain (rounded down to 1/64 steps), capped by the assessed bound.
        let ratio = (g_measured / g).clamp(0.0, 1.0);
        let gidx = ((1.0 - ratio) * 64.0).ceil().min(63.0) as u32;
        let mut k_raw = 0.0;
        let mut h_test = f64::INFINITY;
        for b in 0..model::NBINS {
            let n = self.block.bins[b].n;
            if n == 0 {
                continue;
            }
            let h = self.h_bin(b, gidx);
            k_raw += n as f64 * h;
            h_test = h_test.min(h);
        }
        let k = self.cfg.safety * k_raw;

        // SP 800-90B tests at the model's (pre-safety) per-symbol bound.
        if h_test.is_finite() && h_test > 0.0 {
            let syms = &self.block.symbols;
            let c = health::rct_cutoff(h_test);
            if let Some(run) = health::repetition_count(syms, c) {
                fails.push(HealthEvent::RepetitionCount {
                    block: id,
                    run,
                    cutoff: c,
                });
            }
            let c = health::apt_cutoff(h_test, health::APT_WINDOW);
            if let Some(count) = health::adaptive_proportion(syms, health::APT_WINDOW, c) {
                fails.push(HealthEvent::AdaptiveProportion {
                    block: id,
                    count,
                    cutoff: c,
                });
            }
        }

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
            self.blocks_dropped += 1;
            self.events.extend(fails);
            self.block.reset();
            self.note_failure();
            return Ok(());
        }
        self.extract_block(id, k, m)?;
        self.block.reset();
        self.consecutive_failures = 0;
        Ok(())
    }

    fn extract_block(&mut self, id: u64, k: f64, m: usize) -> Result<(), FeedError> {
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
        let sw = toeplitz::seed_bits(n, m).div_ceil(64);
        let mut seed_bytes = vec![0u8; sw * 8];
        self.seed.fill(&mut seed_bytes).map_err(FeedError::Seed)?;
        let seed: Vec<u64> = seed_bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        let mut y = toeplitz::extract(&seed, &x, n, m);
        for (wi, &word) in y.iter().enumerate() {
            let nb = (m - 64 * wi).min(64) as u32;
            let mut v = (self.bit_acc as u128) | ((word as u128) << self.bit_n);
            let mut total = self.bit_n + nb;
            while total >= 8 {
                self.out.push(v as u8);
                v >>= 8;
                total -= 8;
            }
            self.bit_acc = v as u64;
            self.bit_n = total;
        }
        let claim = BlockClaim {
            block: id,
            n,
            k,
            m,
            eps_log2: self.cfg.eps_log2,
        };
        self.last = Some(claim);
        self.blocks_passed += 1;
        self.min_k = self.min_k.min(k);
        self.min_m = self.min_m.min(m);
        self.total_k += k;
        self.total_m += m as u64;
        self.bytes_out = self.total_m / 8;
        x.zeroize();
        y.zeroize();
        Ok(())
    }
}

impl<S: SeedSource> Drop for Generator<S> {
    fn drop(&mut self) {
        self.out.zeroize();
        self.bit_acc.zeroize();
        self.block.reset();
    }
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
        for _ in 0..8 {
            gen.feed(sensor.frame(1000.0, &mut rng)).unwrap();
        }
        let r = gen.report();
        let ev = gen.drain_events();
        assert!(ev.is_empty(), "{ev:?}");
        assert!(r.blocks_passed >= 4 && r.blocks_dropped == 0, "{r:?}");
        let last = r.last.unwrap();
        assert_eq!(last.n, 4096 * 8);
        assert_eq!(last.m, (last.k - 128.0).floor() as usize);
        // Shot-noise model at 200..1000 DN gives 3.4..4.4 bits; credited at half.
        let per_symbol = last.k / 4096.0;
        assert!(
            (1.5..2.3).contains(&per_symbol),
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

    /// Each failure mode raises its typed event and produces no output.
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

        // Stuck: the second frame is the first plus one comb step everywhere.
        let mut g = new_gen();
        let a = sensor.frame(1000.0, &mut rng);
        let mut b = a.clone();
        b.samples.iter_mut().for_each(|v| *v += 14);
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
}
