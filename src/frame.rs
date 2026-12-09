// SPDX-License-Identifier: AGPL-3.0-only
//! Raw Bayer frames as the camera delivers them.

use zeroize::Zeroize;

/// 2x2 colour-filter-array layout, named by the top-left 2x2 tile in raster order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cfa {
    Rggb,
    Bggr,
    Grbg,
    Gbrg,
}

/// One colour plane of the Bayer mosaic. `Gr` is the green on red rows, `Gb` on blue rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plane {
    R,
    Gr,
    Gb,
    B,
}

impl Cfa {
    /// Planes at phases `(0,0), (0,1), (1,0), (1,1)` (phase index = `2 * (y % 2) + x % 2`).
    pub fn planes(self) -> [Plane; 4] {
        use Plane::*;
        match self {
            Cfa::Rggb => [R, Gr, Gb, B],
            Cfa::Bggr => [B, Gb, Gr, R],
            Cfa::Grbg => [Gr, R, B, Gb],
            Cfa::Gbrg => [Gb, B, R, Gr],
        }
    }

    /// Phase index of `plane`.
    pub fn phase_of(self, plane: Plane) -> usize {
        self.planes().iter().position(|&p| p == plane).unwrap_or(0)
    }

    pub(crate) fn code(self) -> u8 {
        match self {
            Cfa::Rggb => 0,
            Cfa::Bggr => 1,
            Cfa::Grbg => 2,
            Cfa::Gbrg => 3,
        }
    }

    pub(crate) fn from_code(c: u8) -> Option<Cfa> {
        Some(match c {
            0 => Cfa::Rggb,
            1 => Cfa::Bggr,
            2 => Cfa::Grbg,
            3 => Cfa::Gbrg,
            _ => return None,
        })
    }
}

/// A raw frame: `width * height` samples in raster order, packed (no row padding).
/// Samples are secret (they become pad material), so they are zeroized on drop.
#[derive(Clone)]
pub struct RawFrame {
    pub width: u32,
    pub height: u32,
    pub cfa: Cfa,
    /// One black level for all four planes.
    pub black_level: u16,
    /// Saturation level; samples at or above it are treated as clipped.
    pub white_level: u16,
    pub iso: u32,
    pub exposure_ns: u64,
    pub samples: Vec<u16>,
}

impl RawFrame {
    /// Checks that `samples.len() == width * height` and that both are even.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: u32,
        height: u32,
        cfa: Cfa,
        black_level: u16,
        white_level: u16,
        iso: u32,
        exposure_ns: u64,
        samples: Vec<u16>,
    ) -> Result<RawFrame, FrameError> {
        let f = RawFrame {
            width,
            height,
            cfa,
            black_level,
            white_level,
            iso,
            exposure_ns,
            samples,
        };
        f.validate()?;
        Ok(f)
    }

    pub fn validate(&self) -> Result<(), FrameError> {
        if self.width < 4 || self.height < 4 || self.width % 2 == 1 || self.height % 2 == 1 {
            return Err(FrameError::BadDimensions);
        }
        if self.samples.len() != self.width as usize * self.height as usize {
            return Err(FrameError::SampleCount);
        }
        if self.white_level <= self.black_level {
            return Err(FrameError::BadLevels);
        }
        Ok(())
    }
}

impl Drop for RawFrame {
    fn drop(&mut self) {
        self.samples.zeroize();
    }
}

impl std::fmt::Debug for RawFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawFrame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("cfa", &self.cfa)
            .field("black_level", &self.black_level)
            .field("white_level", &self.white_level)
            .field("iso", &self.iso)
            .field("exposure_ns", &self.exposure_ns)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    /// Width or height below 4 or odd.
    BadDimensions,
    /// `samples.len() != width * height`.
    SampleCount,
    /// `white_level <= black_level`.
    BadLevels,
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for FrameError {}
