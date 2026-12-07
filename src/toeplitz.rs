//! Seeded Toeplitz-hash randomness extractor over GF(2).
//!
//! For an `n`-bit input `x` and an `(n + m - 1)`-bit seed `s`, output bit `i` is
//! `y_i = XOR_{j < n} s[i + j] & x_j` for `0 <= i < m`. The matrix `T[i][j] = s[i + j]` is a
//! Hankel matrix (a Toeplitz matrix with its columns reversed); column reversal is a fixed
//! bijection of the input, so the family keeps the 2-universal property (Krawczyk 1994;
//! Mansour–Nisan–Tiwari 1990).
//!
//! Leftover hash lemma with side information (Tomamichel–Schaffner–Smith–Renner 2011): if the
//! block has `H_min(X | E) >= k`, the output is within `eps = 2^-(k - m)/2` of uniform, so
//! `m = floor(k - 2 log2(1/eps))` ([`output_len`]).
//!
//! # Fast path
//! [`extract`] cuts the matrix into square Hankel blocks of `min(n, m)` bits and multiplies each
//! by its slice of `x` with a Karatsuba recursion over carry-less 64-bit words
//! ([`crate::gf2`]), so a block costs `O(n * m^0.585)` word operations instead of the
//! `O(n * m)` of the plain matrix product. The tests check it against two references:
//! word-parallel shift–XOR and a bit-by-bit product.

use crate::gf2;

/// Output length for a block with min-entropy `k_bits` at `eps = 2^-eps_log2`:
/// `m = floor(k - 2 * eps_log2)`, or 0 when that is not positive.
pub fn output_len(k_bits: f64, eps_log2: u32) -> usize {
    let m = (k_bits - 2.0 * eps_log2 as f64).floor();
    if m.is_finite() && m >= 1.0 {
        m as usize
    } else {
        0
    }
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
/// whole, evenly halving words); each block is one Karatsuba product ([`crate::gf2`]). The cost
/// is about `(n m / r^2) * r^1.585` word operations: for `m < n`, linear in `n`.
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
        assert_eq!(output_len(1000.0, 64), 872);
        assert_eq!(output_len(1000.0, 128), 744);
        assert_eq!(output_len(100.0, 64), 0);
    }

    /// Throughput benchmark (best of 5 trials, since a shared box is noisy). Run:
    /// `cargo test -p vernam-entropy --release -- --ignored --nocapture toeplitz_throughput`.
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
