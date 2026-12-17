# camera-entropy

A true random number generator that reads the photon shot noise of an ordinary camera sensor.
It takes raw Bayer frames, calibrates a noise model for the sensor, runs health tests on every
block, credits a conservative min-entropy `k` per block from the physical model, and compresses
each block with a Toeplitz hash to `m = k − 190` bits that are within statistical distance
ε = 2^-64 of uniform. Each output block comes with its claim `(k, m, ε, δ, seed id)`.

It was written as the entropy source of the Vernam one-time-pad messenger, but it has no
dependency on Vernam: the inputs are frames and the output is bytes plus a report.

> **UNAUDITED. No cryptographer or entropy-source assessor has reviewed the design or this
> code, and no professional review is planned before this release.** It has had internal reviews
> only (the author and AI-assisted audits). It has no NIST SP 800-90B validation. Do not rely on
> it to protect anything yet. Reports and review are welcome: see
> [Review wanted](#review-wanted) and [SECURITY.md](SECURITY.md).

License: Apache-2.0. This crate's own code is safe Rust (`unsafe_code = "forbid"` in
Cargo.toml). Its two dependencies, `sha2` and `zeroize`, use `unsafe` for CPU intrinsics (SHA-NI,
ARMv8 SHA) and volatile writes.

## Security claims and their limits

The claim, per output block: the `m` output bits are within statistical distance ε of uniform
(ε = 2^-64 by default, 2^-128 as an option), for all but a δ = 2^-64 share of extractor seeds,
**if** the block's `n` input bits had at least `k` bits of min-entropy. A session of N blocks is
within N·ε with the same δ. This is an information-theoretic statement (leftover hash lemma
with a Toeplitz family; Markov's inequality on `Δ²` for the fixed seed). It is only as good as
the credit `k`, and `k` rests on a physical model:

- the photon shot noise of a **lit** sensor (Poisson), with read noise, fixed pattern and the
  quantizer offset all treated as known to the attacker;
- pixels independent, a still scene, and a device pipeline (ISP, driver, firmware) that does not
  inject structure;
- a safety factor of 0.5 on the model's per-symbol entropy, plus explicit charges for what the
  published `m`, pass/fail outcomes and later checks reveal.

The computational parts:

- **The extractor seed** is one fixed public string, `SHA-256("Vernam Toeplitz seed v1" ‖
  be64(i))` for i = 0, 1, …. The bound models the seed as uniform and independent of the camera;
  SHA-256 is only the way the fixed seed is written down.
- **The frame ledger** remembers a 128-bit truncated SHA-256 digest of every frame phase, so a
  frame that is fed again (which would give the same output bytes: a two-time pad) fails hard.
  That check relies on SHA-256 collision resistance and on the caller keeping the ledger
  (`Generator::with_ledger`; `Generator::new` keeps it in memory for one generator only).

Limits, stated plainly:

- **An attacker who controls the light after the seed is public is not covered.** For any fixed
  linear extractor there are `k`-sources that defeat it; whether a light-controlling attacker
  can build one against a real sensor is open.
- **A compromised camera, ISP, driver or firmware is out of scope.** A fake sensor that draws its
  noise from a generator the attacker knows passes every test, and no statistical test on the
  output can catch it.
- **Health-check selection:** the bounds treat the source as unconditioned, but the generator
  drops pixels, pairs and blocks on tests of their own data; the 1-bit pass charge covers
  P(pass) ≥ ½ only.
- **Not bounded:** crosstalk and image lag between pixels; the per-pixel signal bound on the
  current pair; the 1-bit coupling charge is a numerical bound under the model, not a proof.
- **The frame ledger is per device** and is lost if the caller loses it.
- **No claim against a quantum-memory adversary** for the extractor.
- **Real-device evidence is thin:** a few runs on a moto g 2025 and one on an iPhone 13 mini
  (2026-12-07 and 2026-12-08, through the Vernam apps). No SP 800-90B assessment of real frames
  exists.

## Known limits

These are accepted for 0.1.0 (decided 2026-12-16).

- **The black level is trusted, not measured.** `calibrate` and the generator take the frames'
  reported `black_level` as correct, and every signal `S` is DN above it. If the reported value
  is below the true black level by `Δ` DN, every `S` is `Δ` too high. The photon-transfer
  intercept is a free parameter, so it absorbs the error (`var = (o − slope·Δ) + slope·S`). The
  fit, the pixel mask and the live noise-model checks then still agree with the frames. The
  credit `k` grows with `S`, so it is too high, and no `HealthEvent` is raised. Pass a black
  level that you trust (on Android, the maximum of the per-channel pattern; spec note 12). The
  fix is future work: measure the black level and the read noise from dark frames, and fix the
  intercept from them.
- **The photon-transfer slope floor, `MIN_PTC_SLOPE = 0.01` DN/e⁻** (100 electrons per DN).
  Calibration refuses a smaller fitted slope, and `Calibration::validate` refuses a stored one.
  The value is chosen from typical sensor values, not measured: iPhone 17 red is 7.8 DN/e⁻, and
  a 14-bit sensor with a 100,000 e⁻ full well is about 0.16. The floor stops a corrupted
  calibration, or a fit over frames with no shot noise, from stalling `Generator::new` (the
  model's cost grows as `sqrt(S / slope)`). It is not a security bound. A real sensor below it
  cannot be used.
- **A weakened `Config` never gets a grade.** `Config::is_weakened` is true when a
  security-relevant field is looser than its default: a larger safety factor or tolerance, a
  smaller `z`, a laxer fraction or bin count, a changed `ptc_fit_min_span` or
  `reuse_band_pixels`, or `bin_evidence` on. Such a configuration still runs and still outputs
  bytes, but `Report.config_weakened` is true and `Report.grade` is `None`. Tighter values are
  fine. `block_symbols`, `symbol_bits`, `eps_log2`, `max_buffered_bytes` and
  `max_consecutive_failures` do not count either way.

## Review wanted

These questions are from Vernam's cryptographer review packet (2026-12-10). Answers to any of
them are welcome, by email to security@vernam.chat or in a public issue.

1. **The fixed public Toeplitz seed.** Is the ε claim defensible against an attacker who sets
   each pixel's mean signal after the seed is public? Should the seed move to a per-device seed
   from the OS CSPRNG at calibration, or to a two-source construction?
2. Is the leak accounting complete (what a block publishes: `m`, pass/fail, the next pair's
   check outcomes, later blocks over the same pixels)? Is the step "average-case min-entropy
   loses at most b bits per b-bit published value" applied correctly when the published values
   depend on later blocks?
3. Is the Markov-on-`Δ²` step (`m = k − 190` for ε = δ = 2^-64) correct, and is the
   session-level hybrid argument (`union_eps_log2 = log2 N − 64`) correct with one δ per
   session?
4. Health-check selection: is the proposed repair (test only data that is not extracted, and
   halt instead of drop) enough to remove the selection gap?
5. Are the shot-noise model, the safety factor of 0.5 and the 0.5-bit coupling charge
   (`generator.rs`, spec note 2 below) conservative enough for real phone sensors?

## Usage

```rust,no_run
use camera_entropy::{calibrate, CalConfig, Config, Generator, Plane, RawFrame};

# fn frames() -> Vec<RawFrame> { vec![] }
// Calibrate once per device and settings, from bursts (4+ frames each) at 3+ brightness levels.
let levels = vec![frames(), frames(), frames()];
let cfg = CalConfig { only_planes: Some(vec![Plane::R]), ..Default::default() };
let cal = calibrate(&levels, &cfg)?;
let stored = cal.to_bytes(); // keep it; `Calibration::from_bytes` loads it

// Feed raw frames; read bytes as they become available.
let mut gen = Generator::new(cal, Config::default())?;
for f in frames() {
    gen.feed(f)?;
}
let mut out = vec![0u8; gen.available()];
gen.read(&mut out)?; // syncs the frame ledger first
let report = gen.report(); // per-block k, m, eps; blocks dropped; grade
# let _ = (stored, report);
# Ok::<(), Box<dyn std::error::Error>>(())
```

The `synth` feature exposes a synthetic sensor (`synth::Sensor`) for tests and demos.

The design follows section 4 of the Vernam specification (`docs/SPEC-v0.md` in the
[Vernam repository](https://github.com/andrewschreiber/vernam)); the sections below call it
SPEC-v0 or SPEC §4, and "research", "review doc" or "doc" numbers refer to that repository's
`docs/research/`.

## Design details

### Pipeline

1. **`RawFrame`**: `u16` Bayer samples (packed, raster order), width, height, `Cfa`, black and
   white level, ISO, exposure.
2. **`calibrate(levels, &CalConfig)`** → **`Calibration`**, from bursts (at least 4 frames each)
   at several constant brightness levels:
   - **clean planes:** per Bayer phase, the mean |correlation| of pair differences with same-plane
     neighbours (green: also the diagonal other-green) must be at most 0.03;
   - **gain step:** the spacing of the digital-gain comb;
   - **photon transfer:** a weighted fit of `var = intercept + slope·S` over 1/8-octave signal bins.
     Each pair's per-bin mean difference is removed first, so flicker does not raise the slope;
   - **pixel mask:** a pixel is masked when the mean over levels of observed/predicted variance is
     outside [0.5, 3.0];
   - **`h_bound`:** the model's `h` at the brightest calibrated bin, optionally capped by an
     external assessment (`CalConfig::assessed_bound`).

   The calibration is stored with `to_bytes` / `from_bytes` (`VCAL2`). `from_bytes` refuses an
   older format as `CalError::Stale`: recalibrate.
3. **`Generator::new(cal, Config)`**, then `feed(frame)`, `read(&mut buf)`,
   `report()`, `drain_events()`:
   - Frames pair in arrival order (disjoint pairs).
   - Each pixel's signal is estimated from the **previous** pair, never from the pair it
     credits. The first pair (and the first after any failure) only primes the estimate.
   - Each clean, unmasked pixel gives the symbol `round((v1 − v0)/step) mod 2^8` when its four
     values are unclipped, its signal lower bound is usable, and its signal did not move.
   - Symbols fill blocks of 4096.
   - Each block is health-tested, credited `k`, and Toeplitz-hashed to
     `m = ⌊k − 2·log2(1/ε) − log2(1/δ) + 2⌋` bits (`k − 190` at ε = δ = 2⁻⁶⁴) with the fixed
     public seed `toeplitz::fixed_seed`. `ε` is 2⁻⁶⁴ or 2⁻¹²⁸ (`Config::new` refuses other
     values); δ = 2⁻⁶⁴ is the share of seeds the bound may fail for.
   - Any failure discards every block the current pair completed. A failed pair's frames
     never reach the output.
4. **`Report`** gives the last block's claim (`n, k, m, ε, δ, seed`), the minimum and total `k`
   and `m`, the blocks passed and dropped, the union bound with its `delta_log2` and `seed_id`,
   the output bytes, the grade, and the halt state.

### Live min-entropy (`model.rs`)

The model counts photon shot noise only. A pixel at `S` DN with gain `g` DN/e⁻ collects
`K ~ Poisson(S/g)` electrons, and the ADC quantizes onto the `step` grid. The attacker knows
the read noise, the fixed pattern and the grid offset, so the model takes the worst case over
64 offsets.

The symbol is `q1 − q0 mod 2^B`. Its most likely value has probability `Σ_a f_a²`, where `f` is
`p` folded mod `2^B`. This value is exact, by Cauchy–Schwarz. Two known-answer tests check the
model against the author's unpublished exact-Poisson script (`cam_bound.py`): 0.055 / 1.680 / 2.167 bits dark, and
2.681 / 4.388 / 5.184 bits lit at 100 / 1000 / 3000 DN.

Per block, `k = safety × Σ_bins n_b · min(h(bin lower edge, g), h_bound) − leak`. In this formula:
- the bin is that of the pixel's signal lower bound `S_prev − 3·sqrt((o + g·S_prev)/2)`, where
  `S_prev` is the previous pair's two-frame mean (independent of the credited difference);
- `h(·, g)` is the lowest of the model at the calibrated gain and at the measured gain (the
  1/64 grid points either side). `h` falls with `g` when `g < step` and rises when `g ≥ step`;
- `safety` is 0.5;
- `leak = ⌈log2(n + 1)⌉ + 1` bits (17 at `n = 32768`) pays for what the published `m` and the
  pass/fail outcome reveal.

Pixels are not used when the estimate plus 5 single-frame sd exceeds 90 % of `white − black`
(clipping, full-well nonlinearity), or when the current pair's mean differs from the estimate by
more than 5 sd (motion).

### Health tests (every block; any failure drops the block and raises a `HealthEvent`)

| Test | Rule |
|---|---|
| SP 800-90B RCT | `C = 1 + ⌈20/H⌉`, per half-bit class of credited `h`, at the class's lowest `h` |
| SP 800-90B APT | `W = 512`, binomial cutoff at α = 2⁻²⁰, per class with ≥ 512 symbols (Table 2 known answers in the tests) |
| Photon transfer | slope within calibrated ±25 % (fitted if the block spans ≥ 4× in signal, else anchored) |
| Fano factor | `(var − intercept)/(g·S)` pooled over bins, within 1 ± 0.25; and per bin of ≥ 128 symbols, within 1 ± max(0.25, 6 sd) |
| Coverage | bins of ≥ 32 symbols (the tested ones) carry ≥ 75 % of the credit |
| Signal | shot-noise variance must exceed read-noise variance (lit sensor) |
| Comb (per frame pair) | step of the pair differences' lattice (`health::estimate_step`, all usable pixels) within calibrated ±5 % |
| Frame duplicate | exact hash match against every frame of the session, or a pair with > 90 % equal pixels |
| Frame reuse | per row band (≥ 1024 pixels), the standardized pair difference correlates with the previous pair's by at most max(0.1, 6/√n) |
| Scene change | ≤ 1 % of pixels moved (> 5 sd) since the previous pair |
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

```text
cargo test --release -- --ignored --nocapture toeplitz_throughput
karatsuba n=   32768 m=   8192:   19.31 MB/s in,    4.83 MB/s out   (the default block size)
 word-par n=   32768 m=   8192:    3.28 MB/s in,    0.82 MB/s out
karatsuba n=   65536 m=  16384:   12.75 MB/s in,    3.19 MB/s out
karatsuba n= 1048576 m= 262144:    2.47 MB/s in,    0.62 MB/s out
```

Synthetic iPhone-17-like frames give `k ≈ 2.1` bits per symbol at 1000 DN, so `m/n ≈ 0.26`.
The phone throughput is not measured.

### Tests

`cargo test --release` runs 35 unit tests (2 of them ignored benchmarks or slow checks), the crate
doctest and the README example (both compiled, not run). The first tests were:
- Toeplitz equals the naive reference;
- the output-length formula;
- the 90B cutoffs;
- RCT and APT trip on stuck or biased symbols;
- the model known answers;
- the fold cap;
- calibration recovers a synthetic sensor (red-only clean plane, step, slope, intercept, read
  noise, dead pixels masked, round trip);
- an end-to-end run on Poisson + Gaussian frames;
- the health trips on duplicate, replayed (older than 16 frames), half-reused, stuck,
  dithered, constant-variance and mismatched-setting frames, and the loss of grade 0;
- regression: frames that are 75 % dark get no more credit than their lit pixels carry;
- regression (review doc 12, D2): a light that dims between pairs is not credited at the old
  level, and the coupling charge keeps the average-case criterion `G <= 1` by exact enumeration;
- regression (review doc 12, D1): frames fed to an earlier generator on the same frame ledger
  fail hard (`Replayed`), and a pair whose digests did not sync makes no bytes;
- the fixed seed's test vector (first and last 32 bytes, SHA-256 of the 262,144-byte stream).

The `synth` feature exposes the synthetic sensor (`synth::Sensor`, `synth::Rng`).

### Spec notes

These are choices where SPEC-v0 §4 is silent or ambiguous. SPEC-v0.md is unchanged.

1. **Symbol encoding:** the symbol is the low 8 bits (two's complement) of `round(d/step)`
   (`Config::symbol_bits`). The model accounts for the wrap exactly, so a wide spread never gets
   more credit than 8 bits.
2. **"h per symbol from the live model":**
   - Shot noise only (lit sensor), with the worst case over the grid offset.
   - Evaluated at the lower edge of the 1/8-octave bin of each pixel's signal lower bound. The
     bound is the lower of the previous pair's and the current pair's own (both at z = 3;
     added 2026-12-09, review doc 12 D2: with the previous pair's alone, a light that dimmed
     between the pairs was credited at the old level). A symbol whose bin the current bound set
     loses 0.5 bit (`COUPLING_CHARGE_BITS`), because the current sum and the credited
     difference share the lattice parity; SPEC §4 "Two signal bounds" gives the criterion and
     the enumeration. The credit also depends on the credited samples through the measured
     gain (next item), which can only lower it (corrected 2026-12-09: this said the credit
     "never depends on the credited samples").
     Each pixel's true signal is below its bound with probability about 0.13 % (z = 3). Those
     few pixels are credited at most a few bins high. I count this as covered by the safety
     factor, not as a formal bound.
   - The lowest of the model at the calibrated and the measured gain.
   - `k` also loses `⌈log2(n + 1)⌉ + 1` bits for the leakage of `m` and the pass/fail outcome,
     and `L` bits for one outcome of the next pair's reuse and motion checks, which read this
     pair's credited data (13 to 18 bits; added 2026-12-09, review doc 12 D3), 4 × 17 bits for
     the `m` and pass/fail of later blocks over its pixels, and 1 bit of
     slack for the coupling criterion's numerical excess (D2). `k` is
     published rounded down, so it is a function of `m`. SPEC §4 lists what is published.
3. **"Assessed bound":**
   - The model at the brightest calibrated signal bin, so live accounting never extrapolates
     the fit upward.
   - An external SP 800-90B figure can lower it (`assessed_bound`).
   - Without `assessed_bound`, it is the same model, not an independent assessment. It cannot
     catch a pipeline that injects pseudo-noise following the photon-transfer curve; no
     statistical test on the output can.
4. **Lit only:**
   - A block whose shot-noise variance is below the read-noise variance fails with
     `SignalTooLow`.
   - Dark (covered-lens) mode is not supported in v0. Its claim rests on read noise being
     physical (research 03 §6.3).
5. **Photon-transfer check:**
   - The slope is fitted when the block spans at least 4× in signal over at least 3 bins.
   - Otherwise it is anchored to the calibrated intercept. It then equals `g × Fano`, so the
     two checks coincide. In one signal band, extra non-shot noise can hide a lower gain
     (for example 0.8·g plus extra noise reads as Fano ≈ 1). No single-level test can tell them
     apart; the over-credit is about 0.16 bit per symbol, inside the safety factor.
   - Fano is Sanguinetti's `Var(c)/(ζc)` in electrons, i.e. `(var − intercept)/(g·S)`.
   - A fitted slope fails outside `max(25 %, 6 se)`, `se` from the fit's inverse-variance
     weights. Over a few bins it scatters about 6.5 % per block (synthetic sensor), so the fixed
     25 % alone was a 3.4-sd test (changed 2026-12-07).
   - The weights are `(n − 1) / (2 (o + g·S)²)`, the model's predicted sampling variance of each
     bin's variance (changed 2026-12-08). With each bin's measured variance in their place, a
     bin low by chance pulled the slope and shrank `se` at once: `(slope − g)/se` had mean −0.39
     and sd 1.15 in `ptc_slope_z_scores_have_unit_spread`, and the iPhone 13 mini run had two
     false `PtcSlope` failures in 337,908 blocks. The event carries the bins, `se`, the
     tolerance, the pooled Fano factor and the anchored slope.
   - A per-bin Fano fails when it is outside the 25 % tolerance and the bin's variance ratio
     (observed / predicted) is outside the Wilson-Hilferty band at z = 7 (0.351 to 2.153 at
     n = 128). It used to standardize by the measured variance, which failed at a ratio below
     0.570 for n = 128: a 4.0-sd event, about 2.6e-5 per bin test (changed 2026-12-07).
6. **RCT/APT `H`:**
   - The symbols are split into half-bit classes of credited `h` (before the safety factor).
     Each class is tested as its own sequence at its lowest `h`, so a few dim symbols do not
     loosen the cutoff for the bright bulk. APT runs on classes with at least 512 symbols.
   - The tests run per block, not continuously across blocks.
7. **Comb check:**
   - The step is the period of the lattice the same-pixel pair differences sit on (a
     periodogram `C(P) = |mean exp(2πi d/P)|` of the signed differences, P = 2..64 DN, peak
     above the running minimum over longer periods; the modulus ignores a common offset in
     `d`, such as a brightness change between the two frames). Calibration records it; the
     live check runs per frame pair. `Generator::new` refuses a calibration with fewer than
     10,527 unmasked clean-plane pixels (`ConfigError::TooFewPixels`), so every pair can test
     the comb; a pair that still has too few differences fails hard. (Changed
     2026-12-08: the old estimator took the median gap between raw codes with ≥ 1 % of the
     peak count, per block. On the iPhone 13 mini, smear around a ~14.27 DN grid filled every
     code and it said 1. Differences cancel each pixel's grid offset; one block's 4096
     differences were too few for a partial grid, so the check moved to the pair.)
   - Regression fixture: `testdata/iphone13mini-red-pairdiff.txt`, the signed `d` histogram of
     one real red-plane pair (589,824 pixels), estimated at 14.24 (14.27 ± 1 %), also with
     every `d` shifted by 4 to 100 DN.
   - A measured step either side of the calibrated one by more than 5 % fails: coarser
     over-credits when the gain is below the step, finer or none means the comb was filled.
   - A calibration stored before this change on a gridded sensor recorded step 1 and now fails
     every pair: recalibrate.
   - A dither added after the digital gain fills the comb, so the estimated step is 1 and the
     pair fails.
   - A dither before the gain keeps the comb. The photon-transfer and Fano checks catch it.
8. **Frame-duplicate check:**
   - An exact 64-bit hash over the used samples, against every frame of the session (8 bytes
     per frame; a session of 10⁶ frames holds about 8 MB plus set overhead).
   - A near-identical pair test (> 90 % equal pixels).
   - A reuse test against the previous pair only (row-band correlation). A frame that reuses
     samples from two or more pairs back is not detected.
9. **Checks beyond the spec:**
   - settings mismatch against the calibration;
   - clipping (> 5 % of pixels at code 0 or ≥ white);
   - scene change (> 1 % of pixels moved since the previous pair). The claim assumes a still
     scene: a pixel that moved by less than 5 sd is still credited from its old estimate;
   - per-bin Fano and coverage (see the table);
   - a halt after 16 consecutive failures.
10. **Failure scope:**
    - A frame-level failure drops the pending frame and the partial block.
    - A block-level failure discards every block the same pair completed, and the partial
      block.
    - After any failure, the next pair only primes the signal estimate.
11. **Grade:**
    - "Grade 0 only if every block passed" is read per session, with one exception (changed
      2026-12-07 after the first moto g run). Every output block passed every test. An SP
      800-90B alarm (RCT or APT) drops its block but does not cost grade 0 by itself: the
      cutoffs alarm up to about once per 2^20 samples on an ideal source, so a 134 M-sample
      session could have up to about 128 alarms and grade 0 was unreachable. Instead `health::AlarmTally` counts
      blocks with a 90B alarm against `lambda`, an upper bound on the count an ideal source
      gives, and grade 0 goes when the Chernoff bound `e^-lambda (e lambda / k)^k` on that
      count is below 2^-40 (`lambda` 1 -> 16 alarms, 128 -> 222). The refusal is checked at
      each alarm and is sticky: later clean blocks raise `lambda` but do not bring grade 0
      back. `lambda` is a worst-case bound (a uniform source), so this count is not a
      sensitive detector of a slow loss; the per-block drops and the noise-model checks are.
    - Two tiers for the photon-transfer slope, the pooled Fano factor and frame reuse
      (changed 2026-12-08, after a false `PtcSlope` on the iPhone 13 mini cost a session grade
      0). Gross failures (slope or Fano outside [0.5, 2] × calibrated with model chance below
      2^-40; reuse |r| ≥ 0.35) are hard. Failures between the tolerance and the gross range
      drop the block or pair and are counted (`model_alarms`, `reuse_alarms`) against summed
      per-block or per-pair bounds (`health::chi2_sum_tail` on the chi2 combination the slope
      and Fano statistics are under the model; `health::corr_tail` for the correlation), with
      the 90B rule (Chernoff, 2^-40, sticky). On real iPhone block layouts the per-block bound
      is 5.4e-8; per pair, reuse is 5.9e-7. A halt still costs grade 0. SPEC §4 has the math.
    - `Report.grade` is `Some(Grade::Trng)` only when bytes exist, no hard health test failed,
      the session never halted, the 90B count is consistent, and the `Config` is not looser than
      the default (`Config::is_weakened`, `Report.config_weakened`). Otherwise it is `None`.
      `Report.failures` includes the 90B alarms; `alarms_90b` and `alarms_90b_expected` give
      the count and `lambda`. To regain grade 0,
      start a new `Generator`.
    - Mixing with a CSPRNG is left to the caller (in Vernam, `vernam-otp`, which owns the
      `VPAD1` grade codes). `Grade` has one variant, `Trng`; any other label is the caller's.
12. **Frame format:**
    - One black level for all planes. Android gives a per-channel pattern: pass its maximum, or
      add per-plane black levels in v0.1.
    - Samples must be packed with no row stride.
    - The clipping floor is code 0, not the black level, because values below black carry read
      noise.
13. **Block size:**
    - The default is 4096 symbols (`n = 32768` bits), chosen for extractor speed. ε is 2⁻⁶⁴ by
      default, with `eps_log2 = 128` as the option; no other value is accepted.
    - The report gives the union bound over blocks.
14. **Seed (changed 2026-12-08):**
    - One fixed public seed, `SHA-256("Vernam Toeplitz seed v1" ‖ be64(i))` for i = 0, 1, …,
      as little-endian words; a block uses its first `n + m − 1` bits. Before, it was fresh
      per block from the OS CSPRNG through a `SeedSource`; the claim no longer rests on it.
    - The bound holds over the choice of the seed (modelled as uniform and independent of the
      camera): Markov's inequality on `Δ²`, with `E_s[Δ²] ≤ 2^(m−k)/4`, gives Δ ≤ ε for all
      but a δ = 2⁻⁶⁴ share of seeds at `m = k − 190`, 62 bits below the fresh-seed `k − 128`. A session of N blocks
      is within N·ε with the same δ (hybrid argument), so `union_eps_log2` keeps its meaning.
    - Open: a source chosen with knowledge of the seed is not covered. SPEC §4 gives the
      analysis for a camera attacker who sets the light; it needs outside review.
15. **Calibration storage:** `VCAL2` little-endian binary. This format is not in the spec. The
    version (`CAL_FORMAT_VERSION`) moves whenever calibration measures a stored value
    differently; an older one loads as `CalError::Stale`. (2 since 2026-12-08: `VCAL1` stored
    the comb step from raw codes, which was 1 on the iPhone 13 mini, and the old PTC weights.)

### Open issues

- **Few real-device runs.** (Corrected 2026-12-16: this said the crate had not run on real
  iPhone frames.) It ran on a moto g 2025 (2026-12-07, several sessions) and once on an
  iPhone 13 mini (2026-12-08, grade 0, no failures), through the Vernam apps. One run per
  phone model is not a false-alarm rate, and no SP 800-90B assessment of real frames exists.
- **No hardware carry-less multiply.** Safe Rust cannot call `vmull_p64` / `pclmulqdq`, because
  target-feature intrinsics need an `unsafe` call at the boundary. The extractor is software
  only.
- **False alarms now cost grade 0.** On synthetic frames (512 × 256, 100 pairs each at uniform
  1000 DN, vignette 0.8 at 1000 and 300 DN, 150 DN and 2500 DN), no block failed out of about
  3,900. I did not measure the rate on real frames. A real rate of even 0.1 % per block would
  lose grade 0 in most long sessions.
- **The clean-plane check can fail on flicker.** At 1 % and 1.5 % frame-to-frame flicker, the
  synthetic red plane's correlation reached 0.032-0.033 (limit 0.03) and calibration refused.
  It fails closed. The photon-transfer fit itself is now flicker-free.
- **No independent assessed bound** unless the caller passes `assessed_bound` (spec note 3).
- **Throughput cost of the fixes:** one primer pair at the start and after each failure, and
  the signal lower bound (about 4 % of `k` at 1000 DN, more at low signal).
- **The live path does not re-check spatial correlation per plane.** Only the calibration checks
  it.
- **No claim of quantum-proofness against a quantum-memory adversary** (research 03 §4.1, still
  unverified).
