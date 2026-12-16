# Security

camera-entropy is **UNAUDITED** research software. No cryptographer or entropy-source assessor
has reviewed the design or the code, and it has no NIST SP 800-90B validation. Do not rely on it
to protect anything yet.

## Reporting a vulnerability

Email **security@vernam.chat**. Please include the affected version or commit, what you found,
and the steps to reproduce it (frames or a synthetic sensor setup, if you have them).

- Report privately first. Please do not open a public issue for an unfixed, exploitable
  vulnerability (for example, frames that pass every health test but give predictable output).
- A problem with the claims (the noise model, the leak accounting, the extractor bound, wording
  that overstates what the code does) is as welcome as a code bug. If it is not exploitable
  today, a public issue is fine.

## Supported versions

Only the latest release and the main branch get fixes. Before 1.0, a fix may change the stored
calibration format (`VCAL2`) or the output for the same frames.

## Scope

The claims and their limits are in the README, "Security claims and their limits". In short: the
per-block ε bound is information-theoretic given the credited min-entropy, the credit rests on a
physical shot-noise model, and an attacker who controls the camera's light after the seed is
public, or controls the camera pipeline, is not covered.
