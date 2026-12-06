# vernam-entropy

Camera-noise true random number generator for Vernam pads (`docs/SPEC-v0.md` §4). Safe Rust
(`unsafe_code = "forbid"`). Dependencies: `getrandom` (Toeplitz seeds) and `zeroize`.

## Pipeline

1. **`RawFrame`**: `u16` Bayer samples (packed, raster order), width, height, `Cfa`, black and
   white level, ISO, exposure.
2. **`calibrate(levels, &CalConfig)`** → **`Calibration`**, from bursts (at least 4 frames each)
   at several constant brightness levels:
   - **clean planes:** per Bayer phase, the mean |correlation| of pair differences with same-plane
     neighbours (green: also the diagonal other-green) must be at most 0.03;
   - **gain step:** the spacing of the digital-gain comb;
   - **photon transfer:** a weighted fit of `var = intercept + slope·S` over 1/8-octave signal bins;
   - **pixel mask:** a pixel is masked when the mean over levels of observed/predicted variance is
     outside [0.5, 3.0];
   - **`h_bound`:** the model's `h` at the brightest calibrated bin, optionally capped by an
     external assessment (`CalConfig::assessed_bound`).

   The calibration is stored with `to_bytes` / `from_bytes` (`VCAL1`).
3. **`Generator::new(cal, Config, seed_source)`**, then `feed(frame)`, `read(&mut buf)`,
   `report()`, `drain_events()`:
   - Frames pair in arrival order (disjoint pairs).
   - Each clean, unmasked, unclipped pixel gives the symbol `round((v1 − v0)/step) mod 2^8`.
   - Symbols fill blocks of 4096.
   - Each block is health-tested, credited `k`, and Toeplitz-hashed to
     `m = ⌊k − 2·log2(1/ε)⌋` bits with a fresh seed from the `SeedSource`. `OsSeed` is
     `getrandom`.
4. **`Report`** gives the last block's claim (`n, k, m, ε`), the minimum and total `k` and `m`, the
   blocks passed and dropped, the union bound, the output bytes, the grade, and the halt state.

### Live min-entropy (`model.rs`)

The model counts photon shot noise only. A pixel at `S` DN with gain `g` DN/e⁻ collects
`K ~ Poisson(S/g)` electrons, and the ADC quantizes onto the `step` grid. The attacker knows
the read noise, the fixed pattern and the grid offset, so the model takes the worst case over
64 offsets.

The symbol is `q1 − q0 mod 2^B`. Its most likely value has probability `Σ_a f_a²`, where `f` is
`p` folded mod `2^B`. This value is exact, by Cauchy–Schwarz. Two known-answer tests check the
model against `tools/otp-entropy/scripts/cam_bound.py`: 0.055 / 1.680 / 2.167 bits dark, and
2.681 / 4.388 / 5.184 bits lit at 100 / 1000 / 3000 DN.

Per block, `k = safety × Σ_bins n_b · min(h(bin lower edge, g_model), h_bound)`. In this formula:
- `safety` is 0.5;
- `g_model = min(calibrated, measured)` slope, rounded down to 1/64 of the calibrated slope.

### Health tests (every block; any failure drops the block and raises a `HealthEvent`)

| Test | Rule |
|---|---|
| SP 800-90B RCT | `C = 1 + ⌈20/H⌉`, on the 8-bit symbols |
| SP 800-90B APT | `W = 512`, binomial cutoff at α = 2⁻²⁰ (Table 2 known answers in the tests) |
| Photon transfer | slope within calibrated ±25 % (fitted if the block spans ≥ 4× in signal, else anchored) |
| Fano factor | `(var − intercept)/(g·S)` pooled over bins, within 1 ± 0.25 |
| Signal | shot-noise variance must exceed read-noise variance (lit sensor) |
| Comb | estimated comb step within calibrated ±5 % |
| Frame duplicate | exact hash match among the last 16 frames, or a pair with > 90 % equal pixels |
| Settings / clipping | geometry, CFA, levels, ISO, exposure equal to the calibration; ≤ 5 % clipped pixels |

After 16 consecutive failures, the generator halts (`HealthEvent::Halted`) until `reset_halt()`.

### Toeplitz extractor (`toeplitz.rs`, `gf2.rs`)

`y_i = ⊕_j s[i+j]·x_j`. The `m × n` matrix is cut into square Hankel blocks of `min(n, m)` bits.
Each block is multiplied with a Karatsuba recursion on the block structure
(`P = H_h(x0⊕x1)`, `y0 = P ⊕ H_{0⊕h}x0`, `y1 = P ⊕ H_{h⊕2h}x1`), so the cost is
`O(n·m^0.585)` word operations.

The base case is a López–Dahab comb with 4-bit windows that computes only the middle
coefficients. It indexes its table by seed nibbles (public data), and there is no branch on
either operand. The fast path and the word-parallel path both equal the bit-by-bit reference in
the tests.

Throughput, measured on an M1 Max under heavy load from other processes (best of 5 trials):

```
cargo test -p vernam-entropy --release -- --ignored --nocapture toeplitz_throughput
karatsuba n=   32768 m=   8192:   19.31 MB/s in,    4.83 MB/s out   (the default block size)
 word-par n=   32768 m=   8192:    3.28 MB/s in,    0.82 MB/s out
karatsuba n=   65536 m=  16384:   12.75 MB/s in,    3.19 MB/s out
karatsuba n= 1048576 m= 262144:    2.47 MB/s in,    0.62 MB/s out
```

Synthetic iPhone-17-like frames give `k ≈ 2.1` bits per symbol at 1000 DN, so `m/n ≈ 0.26`.
The phone throughput is not measured.

## Tests

`cargo test -p vernam-entropy --release` runs 9 tests and 1 doctest:
- Toeplitz equals the naive reference;
- the output-length formula;
- the 90B cutoffs;
- RCT and APT trip on stuck or biased symbols;
- the model known answers;
- the fold cap;
- calibration recovers a synthetic sensor (red-only clean plane, step, slope, intercept, read
  noise, dead pixels masked, round trip);
- an end-to-end run on Poisson + Gaussian frames;
- the health trips on duplicate, stuck, dithered, constant-variance and mismatched-setting
  frames.

The `synth` feature exposes the synthetic sensor (`synth::Sensor`, `synth::Rng`).

## Spec notes

These are choices where SPEC-v0 §4 is silent or ambiguous. SPEC-v0.md is unchanged.

1. **Symbol encoding:** the symbol is the low 8 bits (two's complement) of `round(d/step)`
   (`Config::symbol_bits`). The model accounts for the wrap exactly, so a wide spread never gets
   more credit than 8 bits.
2. **"h per symbol from the live model":**
   - Shot noise only (lit sensor), with the worst case over the grid offset.
   - Evaluated at each 1/8-octave signal bin's lower edge, with the lower of the calibrated and
     measured slopes.
3. **"Assessed bound":**
   - The model at the brightest calibrated signal bin, so live accounting never extrapolates
     the fit upward.
   - An external SP 800-90B figure can lower it (`assessed_bound`).
4. **Lit only:**
   - A block whose shot-noise variance is below the read-noise variance fails with
     `SignalTooLow`.
   - Dark (covered-lens) mode is not supported in v0. Its claim rests on read noise being
     physical (research 03 §6.3).
5. **Photon-transfer check:**
   - The slope is fitted when the block spans at least 4× in signal over at least 3 bins.
   - Otherwise it is anchored to the calibrated intercept. It then equals `g × Fano`, so the
     two checks coincide.
   - Fano is Sanguinetti's `Var(c)/(ζc)` in electrons, i.e. `(var − intercept)/(g·S)`.
6. **RCT/APT `H`:**
   - `H` is the lowest model `h` (before the safety factor) among the block's bins. That is the
     tightest cutoff whose false-alarm rate is still at most α when the model holds.
   - The tests run per block, not continuously across blocks.
7. **Comb check:**
   - A dither added after the digital gain fills the comb, so the estimated step is 1 and the
     block fails.
   - A dither before the gain keeps the comb. The photon-transfer and Fano checks catch it.
8. **Frame-duplicate check:** an exact 64-bit hash over the used samples (last 16 frames), plus
   a near-identical pair test (> 90 % equal pixels).
9. **Checks beyond the spec:**
   - settings mismatch against the calibration;
   - clipping (> 5 % of pixels at code 0 or ≥ white);
   - a halt after 16 consecutive failures.
10. **Failure scope:**
    - A frame-level failure drops the pending frame and the partial block.
    - A block-level failure drops that block only.
11. **Grade:**
    - Dropped blocks produce no bytes, so every output byte comes from a block that passed.
      `Report.grade` is `Some(Grade::Trng)` once bytes exist.
    - Mixing with a CSPRNG (grade 1) is left to the caller (`vernam-otp`). The `Grade` enum
      matches the `VPAD1` codes.
12. **Frame format:**
    - One black level for all planes. Android gives a per-channel pattern: pass its maximum, or
      add per-plane black levels in v0.1.
    - Samples must be packed with no row stride.
    - The clipping floor is code 0, not the black level, because values below black carry read
      noise.
13. **Block size:**
    - The default is 4096 symbols (`n = 32768` bits), chosen for extractor speed. ε is 2⁻⁶⁴ by
      default, with `eps_log2 = 128` as the option.
    - The report gives the union bound over blocks.
14. **Seed:**
    - `n + m − 1` bits from the `SeedSource`, fresh per block, never from pad output.
    - The extractor is strong, so the seed needs to be uniform and independent of the camera,
      not secret.
15. **Calibration storage:** `VCAL1` little-endian binary. This format is not in the spec.

## Open issues

- **I did not run this crate on real iPhone frames.** Only synthetic frames went through it. The
  next step is to calibrate it with the `tools/otp-entropy` run directories.
- **No hardware carry-less multiply.** Safe Rust cannot call `vmull_p64` / `pclmulqdq`, because
  target-feature intrinsics need an `unsafe` call at the boundary. The extractor is software
  only.
- **The fitted-slope path gives a rare false alarm.** On dim synthetic frames with a 5× vignette
  (60–300 DN), it dropped about 0.7 % of blocks. This is safe, because it only drops blocks.
- **The live path does not re-check spatial correlation per plane.** Only the calibration checks
  it.
- **No claim of quantum-proofness against a quantum-memory adversary** (research 03 §4.1, still
  unverified).
