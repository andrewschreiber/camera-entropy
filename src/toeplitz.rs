// SPDX-License-Identifier: Apache-2.0
//! Seeded Toeplitz-hash randomness extractor over GF(2).
//!
//! For an `n`-bit input `x` and an `(n + m - 1)`-bit seed `s`, output bit `i` is
//! `y_i = XOR_{j < n} s[i + j] & x_j` for `0 <= i < m`. The matrix `T[i][j] = s[i + j]` is a
//! Hankel matrix (a Toeplitz matrix with its columns reversed); column reversal is a fixed
//! bijection of the input, so the family keeps the 2-universal property (Krawczyk 1994;
//! Mansour–Nisan–Tiwari 1990).
//!
//! Leftover hash lemma with side information (Tomamichel–Schaffner–Smith–Renner 2011): if the
//! block has `H_min(X | E) >= k`, the output is within `(1/2) 2^((m - k)/2)` of uniform **on
//! average over a uniform seed**.
//!
//! # A fixed public seed (changed 2026-12-08)
//! The seed is no longer drawn per block from the OS CSPRNG: it is one fixed public string,
//! [`fixed_seed`] (SHA-256 in counter mode over [`SEED_LABEL`]), so the claim does not rest
//! on the OS CSPRNG. For one fixed seed the lemma says nothing by itself, so the claim is
//! stated over the choice of the seed, which is modelled as uniform and independent of the
//! camera (SHA-256 of a string fixed before any frame):
//! - For 2-universal hashing, `Delta_s <= (1/2) sqrt(2^m Col(h_s(X)) - 1)` and
//!   `E_s[Col(h_s(X))] <= 2^-H_2(X) + 2^-m`, so `E_s[Delta_s^2] <= 2^(m - k) / 4` (`H_2 >=
//!   H_min`; with classical side information, average-case `H_min(X | E)`).
//! - Markov's inequality on `Delta_s^2`: `P_s[Delta_s > eps] <= 2^(m - k - 2) / eps^2`. With
//!   `eps = 2^-eps_log2` and that chance at most `delta = 2^-SEED_DELTA_LOG2`,
//!   `m = floor(k - 2 eps_log2 - SEED_DELTA_LOG2 + 2)` ([`output_len`]): 190 bits below `k` at
//!   `eps = delta = 2^-64`, 62 more than the 128 of a fresh seed. (Markov on `Delta_s`, with
//!   `E_s[Delta_s] <= sqrt(E_s[Delta_s^2]) <= 2^((m - k)/2 - 1)`, would need
//!   `m <= k - 2 eps_log2 - 2 SEED_DELTA_LOG2 + 2 = k - 254`: 64 bits more than Markov on
//!   `Delta_s^2`.)
//! - A session reuses the seed for `N` blocks. With `Delta_i` the distance of block `i` given
//!   the earlier blocks' inputs (each block has `H_min >= k_i` given them), the hybrid argument
//!   gives `Delta_total(s) <= sum_i Delta_i(s)`, so `E_s[Delta_total^2] <= N sum_i E_s[Delta_i^2]
//!   <= N^2 2^(m - k - 2)` and `P_s[Delta_total > N eps] <= delta`: the session is within
//!   `N 2^-eps_log2` of uniform (the report's `union_eps_log2`) except for a `delta` share of
//!   seeds.
//! - **The source must not depend on the seed.** A seed known in advance lets an attacker who
//!   shapes the source aim at it: for any fixed linear map there are `k`-sources (flat on a coset
//!   of a subspace inside its kernel) whose output is constant. SPEC-v0 §4 discusses what a
//!   camera attacker can and cannot shape; it is an open question for outside review.
//!
//! # Fast path
//! [`extract`] cuts the matrix into square Hankel blocks of `min(n, m)` bits and multiplies each
//! by its slice of `x` with a Karatsuba recursion over carry-less 64-bit words (the private
//! `gf2` module), so a block costs `O(n * m^0.585)` word operations instead of the `O(n * m)`
//! of the plain matrix product. The tests check it against two references:
//! word-parallel shift–XOR and a bit-by-bit product.

use sha2::{Digest, Sha256};

use crate::gf2;

/// `-log2` of the share of seeds for which the per-block bound may fail (`delta`, see the module
/// docs).
pub const SEED_DELTA_LOG2: u32 = 64;

/// The ASCII string the fixed seed is derived from.
///
/// The label keeps its original "Vernam" wording on purpose: changing it changes the seed, every
/// claim's seed id and the test vector.
pub const SEED_LABEL: &[u8] = b"Vernam Toeplitz seed v1";

/// Short name of the fixed seed, the last word of [`SEED_LABEL`]: reported with every claim so a
/// claim names the seed it was made under.
pub const SEED_ID: &str = "v1";

/// Largest extractor input, bits (`block_symbols * symbol_bits`): the fixed seed is defined
/// for any length, and [`crate::Generator`] refuses a larger block. At this input the seed is
/// `2^21 - 2` bits (`n + m - 1` with `m < n`).
pub const MAX_INPUT_BITS: usize = 1 << 20;

/// Bits a block gives up for the claim: `2 eps_log2 + SEED_DELTA_LOG2 - 2` (190 at the default
/// `eps_log2` = 64, 318 at 128).
pub fn overhead_bits(eps_log2: u32) -> f64 {
    2.0 * eps_log2 as f64 + SEED_DELTA_LOG2 as f64 - 2.0
}

/// Output length for a block with min-entropy `k_bits` at `eps = 2^-eps_log2` (per seed, but
/// for a `2^-SEED_DELTA_LOG2` share of seeds): `m = floor(k - overhead_bits(eps_log2))`, or 0
/// when that is not positive.
pub fn output_len(k_bits: f64, eps_log2: u32) -> usize {
    let m = (k_bits - overhead_bits(eps_log2)).floor();
    if m.is_finite() && m >= 1.0 {
        m as usize
    } else {
        0
    }
}

/// The first `bits` bits of the fixed public seed, as little-endian 64-bit words: the bytes
/// `SHA-256(SEED_LABEL || be64(0)) || SHA-256(SEED_LABEL || be64(1)) || ...`, bit `i` being bit
/// `i % 8` of byte `i / 8`. Every length is a prefix of one stream, so blocks of any size use
/// the same seed.
pub fn fixed_seed(bits: usize) -> Vec<u64> {
    let nbytes = words(bits) * 8;
    let mut bytes = Vec::with_capacity(nbytes.div_ceil(32) * 32);
    let mut ctr = 0u64;
    while bytes.len() < nbytes {
        let mut h = Sha256::new();
        h.update(SEED_LABEL);
        h.update(ctr.to_be_bytes());
        bytes.extend_from_slice(&h.finalize());
        ctr += 1;
    }
    bytes[..nbytes]
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

/// Seed bits needed for an `n`-bit input and `m`-bit output.
pub fn seed_bits(n: usize, m: usize) -> usize {
    n + m - 1
}

fn words(bits: usize) -> usize {
    bits.div_ceil(64)
}

fn check(seed: &[u64], x: &[u64], n: usize, m: usize) {
    assert!(n >= 1 && m >= 1, "n and m must be positive");
    assert!(
        seed.len() * 64 >= seed_bits(n, m),
        "seed shorter than n + m - 1 bits"
    );
    assert!(x.len() * 64 >= n, "input shorter than n bits");
}

fn mask_tail(v: &mut [u64], bits: usize) {
    let full = bits / 64;
    let rem = bits % 64;
    if rem != 0 {
        v[full] &= (1u64 << rem) - 1;
        for w in v.iter_mut().skip(full + 1) {
            *w = 0;
        }
    } else {
        for w in v.iter_mut().skip(full) {
            *w = 0;
        }
    }
}

/// Toeplitz extraction, fast path. `seed` holds at least `n + m - 1` bits (extra bits are
/// ignored); `x` holds at least `n` bits (bits past `n` are ignored). Returns `ceil(m / 64)`
/// words with bits past `m` cleared.
///
/// The `m x n` matrix is cut into square Hankel blocks of `r = min(n, m)` bits (rounded up to
/// whole, evenly halving words); each block is one Karatsuba product (the private `gf2`
/// module). The cost is about `(n m / r^2) * r^1.585` word operations: for `m < n`, linear in
/// `n`.
pub fn extract(seed: &[u64], x: &[u64], n: usize, m: usize) -> Vec<u64> {
    check(seed, x, n, m);
    let r = gf2::padded_len(words(n.min(m)), gf2::BASE);
    let (nw, mw, sw) = (words(n), words(m), words(seed_bits(n, m)));
    let mut xc = vec![0u64; r];
    let mut sc = vec![0u64; 2 * r];
    let mut yc = vec![0u64; r];
    let mut y = vec![0u64; mw.div_ceil(r) * r];
    let mut scratch = Vec::new();
    for c in 0..nw.div_ceil(r) {
        xc.fill(0);
        let (lo, hi) = (c * r, ((c + 1) * r).min(nw));
        xc[..hi - lo].copy_from_slice(&x[lo..hi]);
        if hi == nw && n % 64 != 0 {
            xc[hi - lo - 1] &= (1u64 << (n % 64)) - 1;
        }
        for e in 0..mw.div_ceil(r) {
            sc.fill(0);
            let so = (e + c) * r;
            if so < sw {
                let se = (so + 2 * r).min(sw);
                sc[..se - so].copy_from_slice(&seed[so..se]);
            }
            gf2::hankel_mul(&sc, &xc, &mut yc, &mut scratch, gf2::BASE);
            for (d, v) in y[e * r..(e + 1) * r].iter_mut().zip(&yc) {
                *d ^= *v;
            }
        }
    }
    y.truncate(mw);
    mask_tail(&mut y, m);
    for v in [&mut xc, &mut yc, &mut scratch] {
        zeroize::Zeroize::zeroize(v);
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Toeplitz extraction by word-parallel shift–XOR: `y ^= (s >> j)` for every set bit `j` of `x`
    /// (branch-free mask). `O(n * m / 64)`; a reference and benchmark baseline.
    fn extract_word_parallel(seed: &[u64], x: &[u64], n: usize, m: usize) -> Vec<u64> {
        check(seed, x, n, m);
        let mw = words(m);
        let mut s = seed[..words(seed_bits(n, m))].to_vec();
        s.extend_from_slice(&[0, 0]);
        let mut y = vec![0u64; mw];
        for j in 0..n {
            let mask = 0u64.wrapping_sub((x[j / 64] >> (j % 64)) & 1);
            let (q, r) = (j / 64, j % 64);
            if r == 0 {
                for (w, yw) in y.iter_mut().enumerate() {
                    *yw ^= s[q + w] & mask;
                }
            } else {
                for (w, yw) in y.iter_mut().enumerate() {
                    *yw ^= ((s[q + w] >> r) | (s[q + w + 1] << (64 - r))) & mask;
                }
            }
        }
        mask_tail(&mut y, m);
        y
    }

    /// Bit-by-bit reference.
    fn extract_naive(seed: &[u64], x: &[u64], n: usize, m: usize) -> Vec<u64> {
        check(seed, x, n, m);
        let bit = |v: &[u64], i: usize| (v[i / 64] >> (i % 64)) & 1;
        let mut y = vec![0u64; words(m)];
        for i in 0..m {
            let mut b = 0u64;
            for j in 0..n {
                b ^= bit(seed, i + j) & bit(x, j);
            }
            y[i / 64] |= b << (i % 64);
        }
        y
    }

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn rand_words(s: &mut u64, n: usize) -> Vec<u64> {
        (0..n).map(|_| xorshift(s)).collect()
    }

    #[test]
    fn fast_paths_match_naive() {
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        // Edges (1-bit), unaligned sizes, m > n, and sizes past the Karatsuba threshold.
        for &(n, m) in &[
            (1, 1),
            (1, 70),
            (64, 1),
            (65, 64),
            (100, 37),
            (130, 129),
            (1000, 333),
            (333, 1000),
            (4096, 2048),
            (5000, 4871),
            (6000, 700),
            (20000, 3000),
        ] {
            // Garbage past n / n+m-1 must be ignored.
            let seed = rand_words(&mut s, words(n + m - 1) + 1);
            let x = rand_words(&mut s, words(n) + 1);
            let want = extract_naive(&seed, &x, n, m);
            assert_eq!(extract(&seed, &x, n, m), want, "karatsuba n={n} m={m}");
            assert_eq!(
                extract_word_parallel(&seed, &x, n, m),
                want,
                "word n={n} m={m}"
            );
        }
    }

    #[test]
    fn output_len_formula() {
        assert_eq!(output_len(1000.0, 64), 810);
        assert_eq!(output_len(1000.0, 128), 682);
        assert_eq!(output_len(190.5, 64), 0);
        assert_eq!(output_len(191.0, 64), 1);
    }

    /// Test vector for the fixed seed at its largest length (`2^21` bits, 262,144 bytes),
    /// computed independently with Python `hashlib`.
    #[test]
    fn fixed_seed_vector() {
        assert!(SEED_LABEL.ends_with(format!(" {SEED_ID}").as_bytes()));
        let seed = fixed_seed(2 * MAX_INPUT_BITS);
        let bytes: Vec<u8> = seed.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(bytes.len(), 262_144);
        let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
        assert_eq!(
            hex(&bytes[..32]),
            "4814b1e97ce878b412c264bf2fe1b8cddfc9f13c7091692d77a34a73257138e8"
        );
        assert_eq!(
            hex(&bytes[bytes.len() - 32..]),
            "078f84d7a60289b4d7da17ce019445ad520a38fb3ddb71fb3fc97d9582d69b97"
        );
        assert_eq!(
            hex(&Sha256::digest(&bytes)),
            "bf7418723b83a6afd7488da7c50f997a4d83582b24bc5faaf3460be52567acd3"
        );
        // Shorter seeds are prefixes.
        assert_eq!(fixed_seed(100), seed[..2].to_vec());
    }

    /// Throughput benchmark (best of 5 trials, since a shared box is noisy). Run:
    /// `cargo test --release -- --ignored --nocapture toeplitz_throughput`.
    #[test]
    #[ignore]
    fn toeplitz_throughput() {
        use std::time::Instant;
        type Extract = fn(&[u64], &[u64], usize, usize) -> Vec<u64>;
        let mut s = 7u64;
        let fast: Extract = extract;
        let word: Extract = extract_word_parallel;
        for &(n, m, name, f) in &[
            (1usize << 15, 1usize << 13, "karatsuba", fast),
            (1 << 15, 1 << 13, "word-par", word),
            (1 << 15, 1 << 14, "karatsuba", fast),
            (1 << 16, 1 << 14, "karatsuba", fast),
            (1 << 18, 1 << 16, "karatsuba", fast),
            (1 << 20, 1 << 18, "karatsuba", fast),
        ] {
            let seed = rand_words(&mut s, words(n + m - 1));
            let x = rand_words(&mut s, words(n));
            let reps = ((1usize << 22) / n).max(2);
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = Instant::now();
                for _ in 0..reps {
                    std::hint::black_box(f(&seed, &x, n, m));
                }
                best = best.min(t.elapsed().as_secs_f64());
            }
            let in_mbs = (reps * n / 8) as f64 / best / 1e6;
            println!(
                "{name:>9} n={n:>8} m={m:>7}: {in_mbs:7.2} MB/s in, {:7.2} MB/s out",
                in_mbs * m as f64 / n as f64
            );
        }
    }
}
