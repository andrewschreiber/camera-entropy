//! The cross-session frame ledger (review doc 12, D1; SPEC-v0 4 "Frame ledger").
//!
//! The extractor is a fixed public function of the frames (one public seed), so the same frames
//! fed again give the same pad bytes: a two-time pad. The session's own duplicate check forgets
//! everything when the generator is dropped. The ledger remembers one digest per frame for the
//! life of the device, and [`crate::Generator`] refuses a frame whose digest is already in it
//! (a hard `DuplicateFrame { kind: Replayed }`).
//!
//! The core does no I/O: it computes the digest ([`frame_digest`]) and asks a [`FrameLedger`].
//! The FFI implements one on an append-only file; [`MemoryLedger`] keeps a session's digests in
//! memory (tests, and `Generator::new`, which then protects one session only).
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
pub const DIGEST_LABEL: &[u8] = b"Vernam frame digest v1";

/// A frame's ledger digest ([`frame_digest`]).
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

/// The ledger digest of a frame: the first 16 bytes of
/// `SHA-256(DIGEST_LABEL || be32 width || be32 height || cfa || clean phases || samples)`, where
/// `samples` are the little-endian `u16` samples of the clean planes (`clean`, by phase index
/// `2 * (y % 2) + x % 2`) in raster order, and `cfa` and `clean phases` are one byte each.
///
/// What it covers: every sample the generator can credit (the clean planes, masked pixels
/// included, so a new mask from a recalibration does not change the digest), and the layout
/// that gives those samples their positions. What it leaves out, on purpose: the other planes
/// (never credited), and the black and white levels, ISO and exposure (the same samples under
/// another label are the same noise). A replay that changes any clean-plane sample gets a new
/// digest; see SPEC-v0 4 for what that leaves open.
///
/// Collisions: a fresh frame matches one of `N` stored digests by chance with probability at
/// most `N / 2^128` (about `2^-98` at a billion frames); the cost is one refused frame.
pub fn frame_digest(f: &RawFrame, clean: [bool; 4]) -> FrameDigest {
    let mut h = Sha256::new();
    h.update(DIGEST_LABEL);
    h.update(f.width.to_be_bytes());
    h.update(f.height.to_be_bytes());
    h.update([f.cfa.code()]);
    h.update([clean
        .iter()
        .enumerate()
        .fold(0u8, |a, (i, &c)| a | ((c as u8) << i))]);
    let w = f.width as usize;
    let mut row = Vec::with_capacity(w);
    for (y, line) in f.samples.chunks_exact(w.max(1)).enumerate() {
        row.clear();
        for (x, &v) in line.iter().enumerate() {
            if clean[2 * (y % 2) + x % 2] {
                row.extend_from_slice(&v.to_le_bytes());
            }
        }
        h.update(&row);
    }
    row.zeroize();
    let full = h.finalize();
    let mut d = [0u8; DIGEST_LEN];
    d.copy_from_slice(&full[..DIGEST_LEN]);
    FrameDigest(d)
}
