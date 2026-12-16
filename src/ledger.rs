// SPDX-License-Identifier: Apache-2.0
//! The cross-session frame ledger (review doc 12, D1; SPEC-v0 4 "Frame ledger").
//!
//! The extractor is a fixed public function of the frames (one public seed), so the same frames
//! fed again give the same pad bytes: a two-time pad. The session's own duplicate check forgets
//! everything when the generator is dropped. The ledger remembers four digests per frame (one
//! per CFA phase) for the life of the device, and [`crate::Generator`] refuses a frame whose
//! clean phases' digests are already in it
//! (a hard `DuplicateFrame { kind: Replayed }`).
//!
//! The core does no I/O: it computes the digests ([`frame_digests`], one per CFA phase) and
//! asks a [`FrameLedger`]. A caller may implement one on an append-only file (Vernam's FFI
//! does); [`MemoryLedger`] keeps a session's digests in memory (tests, and `Generator::new`,
//! which then protects one session only).
//!
//! Durability order: the generator records each frame's digest when it is fed and calls
//! [`FrameLedger::sync`] in [`crate::Generator::read`], **before** any byte is copied out, so
//! no byte leaves before the digests of the frames it came from are durable. A crash before
//! that sync loses the unsynced digests and the bytes made from them, which nobody saw: those
//! frames fed again give the same bytes, but no one holds the first copy. A crash after it can
//! leave digests of frames whose bytes were never read; that only refuses those frames later.

use std::collections::HashSet;

use sha2::{Digest, Sha256};
use zeroize::Zeroize;

use crate::frame::RawFrame;

/// Bytes kept per frame: SHA-256 truncated to 128 bits.
pub const DIGEST_LEN: usize = 16;

/// Domain label of the digest.
///
/// The label keeps its original "Vernam" wording on purpose: changing it would make every
/// stored ledger miss replays of frames recorded before the change.
pub const DIGEST_LABEL: &[u8] = b"Vernam frame phase digest v2";

/// One CFA phase's ledger digest ([`frame_digests`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FrameDigest(pub [u8; DIGEST_LEN]);

/// A ledger write or sync failed. The generator refuses the frame and makes no bytes from it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LedgerError(pub String);

impl std::fmt::Display for LedgerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "frame ledger: {}", self.0)
    }
}

impl std::error::Error for LedgerError {}

/// A per-device set of frame digests that outlives a session.
pub trait FrameLedger: Send {
    /// Whether `digest` was recorded before, in this session or an earlier one.
    fn contains(&self, digest: &FrameDigest) -> bool;
    /// Adds `digest`. It need not be durable until [`FrameLedger::sync`] returns.
    fn record(&mut self, digest: &FrameDigest) -> Result<(), LedgerError>;
    /// Makes every recorded digest durable (on a file: written and fsynced). After it fails
    /// once it must keep failing (and `record` too): a later success could follow a half-written
    /// record, and the generator lets bytes out on the next success.
    fn sync(&mut self) -> Result<(), LedgerError>;
}

/// A ledger that lives as long as the generator: one session's protection only.
#[derive(Default)]
pub struct MemoryLedger {
    seen: HashSet<FrameDigest>,
}

impl FrameLedger for MemoryLedger {
    fn contains(&self, digest: &FrameDigest) -> bool {
        self.seen.contains(digest)
    }

    fn record(&mut self, digest: &FrameDigest) -> Result<(), LedgerError> {
        self.seen.insert(*digest);
        Ok(())
    }

    fn sync(&mut self) -> Result<(), LedgerError> {
        Ok(())
    }
}

/// The ledger digests of a frame, one per CFA phase `p = 2 * (y % 2) + x % 2`: digest `p` is
/// the first 16 bytes of `SHA-256(DIGEST_LABEL || be32 width || be32 height || p || samples)`,
/// `samples` the phase's little-endian `u16` samples in raster order (one byte for `p`).
///
/// Why per phase: the generator credits only the calibration's clean phases, which a new
/// calibration can change. It checks the digests of its clean phases and records all four, so
/// a phase fed under one calibration is refused under any other (review follow-up to D1).
///
/// What it covers: every sample of the phase (masked pixels included, so a new mask does not
/// change the digest), and the geometry that gives the samples their positions. What it
/// leaves out, on purpose: the CFA label, the black and white levels, ISO and exposure (the
/// same samples under another label are the same noise). A replay that changes any sample of
/// a phase gets a new digest for that phase; see SPEC-v0 4 for what that leaves open.
///
/// Collisions: a fresh phase matches one of `N` stored digests by chance with probability at
/// most `N / 2^128` (about `2^-96` at four billion records); the cost is one refused frame.
///
/// Cost: one SHA-256 pass over the whole frame.
pub fn frame_digests(f: &RawFrame) -> [FrameDigest; 4] {
    let mut h: [Sha256; 4] = std::array::from_fn(|p| {
        let mut h = Sha256::new();
        h.update(DIGEST_LABEL);
        h.update(f.width.to_be_bytes());
        h.update(f.height.to_be_bytes());
        h.update([p as u8]);
        h
    });
    let w = f.width as usize;
    let mut row: [Vec<u8>; 2] = [Vec::with_capacity(w + 2), Vec::with_capacity(w + 2)];
    for (y, line) in f.samples.chunks_exact(w.max(1)).enumerate() {
        row.iter_mut().for_each(Vec::clear);
        for (x, &v) in line.iter().enumerate() {
            row[x % 2].extend_from_slice(&v.to_le_bytes());
        }
        h[2 * (y % 2)].update(&row[0]);
        h[2 * (y % 2) + 1].update(&row[1]);
    }
    row.iter_mut().for_each(|r| r.zeroize());
    h.map(|h| {
        let full = h.finalize();
        let mut d = [0u8; DIGEST_LEN];
        d.copy_from_slice(&full[..DIGEST_LEN]);
        FrameDigest(d)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::Cfa;

    /// Each phase's digest depends on that phase's samples only, and not on the CFA label or
    /// the levels: a recalibration that changes the clean phases still finds a replay.
    #[test]
    fn digests_are_per_phase() {
        let samples: Vec<u16> = (0..8 * 6).map(|i| (i * 37 % 1000) as u16).collect();
        let f = RawFrame::new(8, 6, Cfa::Rggb, 64, 4095, 100, 1_000_000, samples).unwrap();
        let d = frame_digests(&f);
        assert!((0..4).all(|i| (0..4).all(|j| i == j || d[i] != d[j])));
        let mut relabelled = f.clone();
        (relabelled.cfa, relabelled.black_level, relabelled.iso) = (Cfa::Gbrg, 0, 3200);
        assert_eq!(frame_digests(&relabelled), d);
        // Change one sample of phase 3 (odd row, odd column).
        let mut g = f.clone();
        g.samples[8 + 1] ^= 1;
        let e = frame_digests(&g);
        assert_eq!(&e[..3], &d[..3]);
        assert_ne!(e[3], d[3]);
    }
}
