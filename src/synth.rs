//! Synthetic Bayer sensor (Poisson shot noise + Gaussian read noise + digital-gain comb) for
//! tests and demos. Not a source of entropy: it is driven by a seeded PRNG.

use crate::frame::{Cfa, Plane, RawFrame};

/// xoshiro256** seeded by splitmix64. Deterministic test randomness only.
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Rng([next(), next(), next(), next()])
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let out = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }

    /// Poisson: Knuth below 30, normal approximation above.
    pub fn poisson(&mut self, lam: f64) -> f64 {
        if lam <= 0.0 {
            return 0.0;
        }
        if lam < 30.0 {
            let l = (-lam).exp();
            let (mut k, mut p) = (0.0, 1.0);
            loop {
                p *= self.uniform();
                if p <= l {
                    return k;
                }
                k += 1.0;
            }
        }
        (lam + lam.sqrt() * self.normal()).round().max(0.0)
    }
}

/// What the noise in a synthetic frame is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Noise {
    /// Shot + read noise, then the ADC and digital gain.
    Physical,
    /// Physical, then a uniform dither of ±step/2 added after the digital gain (fills the comb).
    PostGainDither,
    /// No shot noise: Gaussian noise of constant sd (DN) before the ADC, so variance does not
    /// track the signal. The comb is intact.
    ConstantNoise { sigma_dn: f64 },
}

#[derive(Clone, Debug)]
pub struct Sensor {
    pub width: u32,
    pub height: u32,
    pub cfa: Cfa,
    pub black: u16,
    pub white: u16,
    pub iso: u32,
    pub exposure_ns: u64,
    /// Conversion gain, DN/e⁻ (after digital gain).
    pub gain: f64,
    pub read_e: f64,
    /// Digital-gain comb step, DN.
    pub step: f64,
    /// Blur the green and blue planes (as the iPhone 17 ISP does).
    pub filter_non_red: bool,
    /// Every `dead_every`-th pixel has no temporal noise (0 = none).
    pub dead_every: usize,
    /// Signal falls to `1 - vignette` of centre at the corners.
    pub vignette: f64,
    pub noise: Noise,
}

impl Sensor {
    /// Numbers from the iPhone 17 red-plane measurement (ISO 8000, 1/30 s).
    pub fn iphone17_like(width: u32, height: u32) -> Sensor {
        Sensor {
            width,
            height,
            cfa: Cfa::Bggr,
            black: 2112,
            white: 65535,
            iso: 8000,
            exposure_ns: 33_333_333,
            gain: 7.788,
            read_e: 1.8,
            step: 14.3,
            filter_non_red: true,
            dead_every: 997,
            vignette: 0.4,
            noise: Noise::Physical,
        }
    }

    /// One frame at centre signal `signal` DN above black.
    pub fn frame(&self, signal: f64, rng: &mut Rng) -> RawFrame {
        let (w, h) = (self.width as usize, self.height as usize);
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        let rmax2 = cx * cx + cy * cy;
        let black = self.black as f64;
        let quant = |x: f64| -> f64 { (x / self.step).round() * self.step };
        let clamp = |v: f64| -> u16 { (black + v.round()).clamp(0.0, self.white as f64) as u16 };
        let mut s = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let r2 = ((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2)) / rmax2;
                let sig = signal * (1.0 - self.vignette * r2);
                if self.dead_every > 0 && i % self.dead_every == 0 {
                    s[i] = clamp(quant(sig));
                    continue;
                }
                let v = match self.noise {
                    Noise::Physical | Noise::PostGainDither => {
                        let e = rng.poisson(sig / self.gain) + self.read_e * rng.normal();
                        let mut v = quant(e * self.gain);
                        if self.noise == Noise::PostGainDither {
                            let half = (self.step / 2.0).floor();
                            v += (rng.uniform() * (2.0 * half + 1.0)).floor() - half;
                        }
                        v
                    }
                    Noise::ConstantNoise { sigma_dn } => quant(sig + sigma_dn * rng.normal()),
                };
                s[i] = clamp(v);
            }
        }
        if self.filter_non_red {
            let red = self.cfa.phase_of(Plane::R);
            let orig = s.clone();
            for y in 0..h {
                for x in 2..w - 2 {
                    if 2 * (y % 2) + x % 2 == red {
                        continue;
                    }
                    let i = y * w + x;
                    let avg =
                        (2.0 * orig[i] as f64 + orig[i - 2] as f64 + orig[i + 2] as f64) / 4.0;
                    s[i] = clamp(quant(avg - black));
                }
            }
        }
        RawFrame {
            width: self.width,
            height: self.height,
            cfa: self.cfa,
            black_level: self.black,
            white_level: self.white,
            iso: self.iso,
            exposure_ns: self.exposure_ns,
            samples: s,
        }
    }
}

/// Test fixture: an iPhone-17-like sensor and its calibration from four brightness levels.
#[cfg(test)]
pub(crate) fn fixture() -> (Sensor, crate::Calibration) {
    let sensor = Sensor::iphone17_like(192, 128);
    let mut rng = Rng::new(0xCA11_B8A7);
    let levels: Vec<Vec<RawFrame>> = [150.0, 400.0, 1000.0, 2500.0]
        .iter()
        .map(|&s| (0..16).map(|_| sensor.frame(s, &mut rng)).collect())
        .collect();
    let cal = crate::calibrate(&levels, &crate::CalConfig::default()).expect("calibration");
    (sensor, cal)
}

/// Deterministic seed source for tests.
#[cfg(test)]
pub(crate) struct TestSeed(pub Rng);

#[cfg(test)]
impl crate::SeedSource for TestSeed {
    fn fill(&mut self, buf: &mut [u8]) -> Result<(), crate::SeedError> {
        for b in buf.iter_mut() {
            *b = self.0.next_u64() as u8;
        }
        Ok(())
    }
}
