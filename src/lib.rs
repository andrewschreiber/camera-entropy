// SPDX-License-Identifier: AGPL-3.0-only
//! Camera-noise true random number generator for Vernam pads (SPEC-v0 §4).
//!
//! Pipeline: raw Bayer frames ([`RawFrame`]) → per-device [`Calibration`] (clean planes,
//! digital-gain step, photon-transfer fit, pixel mask, assessed bound) → [`Generator`]
//! (disjoint-pair difference symbols, live shot-noise min-entropy accounting with a safety
//! factor, health tests with typed [`HealthEvent`]s, Toeplitz extraction with one fixed public
//! seed, [`toeplitz::fixed_seed`]) → bytes plus a per-block claim `(k, m, eps)` in a [`Report`].
//!
//! ```no_run
//! use vernam_entropy::{calibrate, CalConfig, Config, Generator, Plane};
//! # fn frames() -> Vec<vernam_entropy::RawFrame> { vec![] }
//! let levels = vec![frames(), frames(), frames()]; // bursts at 3+ brightness levels
//! let cfg = CalConfig { only_planes: Some(vec![Plane::R]), ..Default::default() };
//! let cal = calibrate(&levels, &cfg).unwrap();
//! let mut gen = Generator::new(cal, Config::default()).unwrap();
//! for f in frames() {
//!     gen.feed(f).unwrap();
//! }
//! let mut pad = vec![0u8; gen.available()];
//! gen.read(&mut pad).unwrap(); // syncs the frame ledger first
//! let report = gen.report(); // k, m, eps per block, blocks dropped, grade
//! # let _ = report;
//! ```
//!
//! What the claim rests on: the photon shot noise of a lit sensor, with read noise, fixed
//! pattern and the quantizer offset all treated as known to the attacker; pixels independent; a
//! still scene; a device pipeline that does not inject structure. See the crate README for the limits.

pub mod calibration;
pub mod frame;
pub mod generator;
mod gf2;
pub mod health;
pub mod ledger;
pub mod model;
#[cfg(any(test, feature = "synth"))]
pub mod synth;
pub mod toeplitz;

pub use calibration::{calibrate, CalConfig, CalError, Calibration, PixelMask, CAL_FORMAT_VERSION};
pub use frame::{Cfa, FrameError, Plane, RawFrame};
pub use generator::{BlockClaim, Config, ConfigError, FeedError, Generator, Grade, Report};
pub use health::{BinStat, DuplicateKind, HealthEvent, PtcMethod};
pub use ledger::{FrameDigest, FrameLedger, LedgerError, MemoryLedger};
