// SPDX-License-Identifier: Apache-2.0
//! Camera-noise true random number generator: raw sensor frames in, extracted bytes and a
//! per-block min-entropy claim out. It was written for the Vernam one-time-pad messenger; "SPEC
//! §4" and "review doc 12" in these docs refer to that project's design spec and review notes.
//!
//! Pipeline: raw Bayer frames ([`RawFrame`]) → per-device [`Calibration`] (clean planes,
//! digital-gain step, photon-transfer fit, pixel mask, assessed bound) → [`Generator`]
//! (disjoint-pair difference symbols, live shot-noise min-entropy accounting with a safety
//! factor, health tests with typed [`HealthEvent`]s, Toeplitz extraction with one fixed public
//! seed, [`toeplitz::fixed_seed`]) → bytes plus a per-block claim `(k, m, eps)` in a [`Report`].
//!
//! ```no_run
//! use camera_entropy::{calibrate, CalConfig, Config, Generator, Plane};
//! # fn frames() -> Vec<camera_entropy::RawFrame> { vec![] }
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
//!
//! UNAUDITED: no cryptographer or entropy-source assessor has reviewed this crate.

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

// Compiles the README example.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub use calibration::{calibrate, CalConfig, CalError, Calibration, PixelMask, CAL_FORMAT_VERSION};
pub use frame::{Cfa, FrameError, Plane, RawFrame};
pub use generator::{BlockClaim, Config, ConfigError, FeedError, Generator, Grade, Report};
pub use health::{BinStat, DuplicateKind, HealthEvent, PtcMethod};
pub use ledger::{FrameDigest, FrameLedger, LedgerError, MemoryLedger};
