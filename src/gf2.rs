// SPDX-License-Identifier: AGPL-3.0-only
//! Hankel matrix–vector products over GF(2) on `u64` words, LSB first
//! (bit `i` is bit `i % 64` of word `i / 64`).
//!
//! For a square block of `R` words (`64R` bits), `y_i = XOR_j s[i + j] & x_j` with
//! `s` of `2R` words. Karatsuba over the block structure:
//!
//! ```text
//! H = [[H_0, H_h], [H_h, H_2h]]      (H_o = Hankel matrix of the seed shifted by o words)
//! P  = H_h (x0 ^ x1)
//! y0 = P ^ H_{0^h} x0                (seed s[t] ^ s[t + h])
//! y1 = P ^ H_{h^2h} x1               (seed s[t + h] ^ s[t + 2h])
//! ```
//!
//! three half-size products per level, so `O(R^1.585)`. The base case is a López–Dahab comb
//! (4-bit windows) that computes only the middle coefficients of `s * rev(x)`.
//!
//! The comb indexes its 16-entry table with nibbles of the **seed** (public) and builds the
//! table from the input `x` (secret): table lookups depend on public data only, and there is no
//! branch on either operand.

/// Base-case size in words. Tuned on an M1 Max (`toeplitz_throughput`).
pub(crate) const BASE: usize = 32;

/// Smallest size `>= r` of the form `b * 2^d` with `b <= base`, so the recursion halves evenly.
pub(crate) fn padded_len(r: usize, base: usize) -> usize {
    let mut d = 0;
    while r.div_ceil(1 << d) > base {
        d += 1;
    }
    r.div_ceil(1 << d) << d
}

/// `y = H(seed) x` for an `R`-word block: `seed.len() == 2R`, `x.len() == y.len() == R`,
/// with `R` from [`padded_len`].
pub(crate) fn hankel_mul(
    seed: &[u64],
    x: &[u64],
    y: &mut [u64],
    scratch: &mut Vec<u64>,
    base: usize,
) {
    let r = x.len();
    assert_eq!(seed.len(), 2 * r);
    assert_eq!(y.len(), r);
    let need = 22 * r + 18 * base + 64;
    if scratch.len() < need {
        scratch.resize(need, 0);
    }
    rec(seed, x, y, scratch, base);
}

fn rec(seed: &[u64], x: &[u64], y: &mut [u64], scratch: &mut [u64], base: usize) {
    let r = x.len();
    if r <= base || r % 2 == 1 {
        mid_comb(seed, x, y, scratch);
        return;
    }
    let h = r / 2;
    let (x0, x1) = x.split_at(h);
    let (sx, rest) = scratch.split_at_mut(h);
    let (ss, rest) = rest.split_at_mut(2 * h);
    let (p, rest) = rest.split_at_mut(h);
    // P = H_h (x0 ^ x1)
    for ((d, a), b) in sx.iter_mut().zip(x0).zip(x1) {
        *d = a ^ b;
    }
    rec(&seed[h..3 * h], sx, p, rest, base);
    let (y0, y1) = y.split_at_mut(h);
    // y0 = P ^ H_{0^h} x0
    for ((d, a), b) in ss.iter_mut().zip(&seed[..2 * h]).zip(&seed[h..3 * h]) {
        *d = a ^ b;
    }
    rec(ss, x0, y0, rest, base);
    // y1 = P ^ H_{h^2h} x1
    for ((d, a), b) in ss.iter_mut().zip(&seed[h..3 * h]).zip(&seed[2 * h..]) {
        *d = a ^ b;
    }
    rec(ss, x1, y1, rest, base);
    for (d, q) in y0.iter_mut().zip(p.iter()) {
        *d ^= *q;
    }
    for (d, q) in y1.iter_mut().zip(p.iter()) {
        *d ^= *q;
    }
}

/// Base case. With `xr = rev_{64L}(x)`, `y_i` is coefficient `64L - 1 + i` of `seed * xr`.
/// The comb accumulates only words `[L - 2, 2L + 1)` of that product: bits from below the window
/// shift up by at most 60 bits over the 15 shifts, so only the guard word `L - 2` is wrong.
fn mid_comb(seed: &[u64], x: &[u64], y: &mut [u64], scratch: &mut [u64]) {
    let l = x.len();
    let w = l + 1; // table row length
    let lo = l.saturating_sub(2);
    let hi = 2 * l + 1;
    let (xr, rest) = scratch.split_at_mut(l);
    let (table, rest) = rest.split_at_mut(16 * w);
    let acc = &mut rest[..hi - lo];
    for (d, s) in xr.iter_mut().zip(x.iter().rev()) {
        *d = s.reverse_bits();
    }
    // T[v] = xr * v for v < 16.
    table[..w].fill(0);
    table[w..w + l].copy_from_slice(xr);
    table[w + l] = 0;
    for (sh, v) in [(1u32, 2usize), (2, 4), (3, 8)] {
        let dst = &mut table[v * w..v * w + w];
        let mut carry = 0u64;
        for (d, &s) in dst.iter_mut().zip(xr.iter()) {
            *d = (s << sh) | carry;
            carry = s >> (64 - sh);
        }
        dst[l] = carry;
    }
    for v in 3..16usize {
        if v.is_power_of_two() {
            continue;
        }
        let hb = 1usize << (usize::BITS - 1 - v.leading_zeros());
        let (src, dst) = table.split_at_mut(v * w);
        let (a, b) = (
            &src[hb * w..hb * w + w],
            &src[(v - hb) * w..(v - hb) * w + w],
        );
        for ((d, p), q) in dst[..w].iter_mut().zip(a).zip(b) {
            *d = p ^ q;
        }
    }
    acc.fill(0);
    for k in (0..16u32).rev() {
        let sh = 4 * k;
        for (i, &si) in seed.iter().enumerate() {
            // Row i covers product words [i, i + w); clip to the window [lo, hi).
            let start = i.max(lo);
            let end = (i + w).min(hi);
            if start >= end {
                continue; // depends only on i and l, never on data
            }
            let v = ((si >> sh) & 15) as usize;
            let t = &table[v * w + (start - i)..v * w + (end - i)];
            for (o, q) in acc[start - lo..end - lo].iter_mut().zip(t) {
                *o ^= *q;
            }
        }
        if k != 0 {
            let mut carry = 0u64;
            for o in acc.iter_mut() {
                let nc = *o >> 60;
                *o = (*o << 4) | carry;
                carry = nc;
            }
        }
    }
    // y = product bits [64L - 1, 128L - 1) = acc words from (L - 1 - lo), shifted right by 63.
    let off = l - 1 - lo;
    for (j, d) in y.iter_mut().enumerate() {
        *d = (acc[off + j] >> 63) | (acc[off + j + 1] << 1);
    }
}
