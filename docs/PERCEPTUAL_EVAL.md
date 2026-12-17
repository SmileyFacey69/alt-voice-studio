# Perceptual Evaluation Infrastructure

## Overview

This module provides reproducible perceptual-test infrastructure for speech synthesis evaluation, as specified in BUILD_PLAN.md §§7.4 and 9.

It supports four panel types:

- **ABX discrimination** — three-stimulus pairwise comparison (BUILD_PLAN §9)
- **MOS ratings** — 1–5 scale subjective naturalness scoring (BUILD_PLAN §7.4)
- **Dialect ABX** — Kaaps vs Suiwer pair discrimination (BUILD_PLAN §0 gate: ≥90% correct by native listeners)
- **Objective companion metrics** — F0 RMSE, MCD, LSD, HNR delta, duration (BUILD_PLAN §9)

The ground truth for naturalness is the human panel; objective metrics are ablations.

## CLI Usage

All subcommands exit 0 on success, 1 on data/usage error.

```bash
# 1) Build ABX stimuli
python scripts/perceptual_eval.py stimuli \
    --reference reference.wav \
    --candidate candidate.wav \
    --out stimuli_dir \
    [--seed 7] [--trials 24]

# 2) Score ABX results
python scripts/perceptual_eval.py score \
    --manifest stimuli_dir/manifest.json \
    --responses responses.json

# 3) Compute objective metrics
python scripts/perceptual_eval.py objective \
    --reference reference.wav \
    --candidate candidate.wav [--json]

# 4) Full report: objective + stimuli + Markdown report
python scripts/perceptual_eval.py report \
    --reference reference.wav \
    --candidate candidate.wav \
    --out report_dir [--seed 7] [--trials 24]
```

### Stimuli subcommand

Builds an ABX design with reproducible stimuli.

- `--reference` / `--candidate`: paths to WAV files (mono, 16 kHz recommended)
- `--seed`: random seed for deterministic X assignment (e.g. `--seed 7`)
- `--trials`: number of ABX trials (default 24)

The manifest records the seed and each trial's X-is-A assignment. WAV files receive content-derived filenames (short hash) so re-running produces the same layout. All stimuli are RMS-normalized to equality so loudness does not confound the test.

### Score subcommand

Scores an ABX panel from collected responses.

- `--manifest`: path to manifest.json from the `stimuli` subcommand
- `--responses`: path to a JSON mapping trial_id → "A" or "B" (the listener's judgment of whether X was A or B)

Unknown trial ids in the responses file are silently ignored (reported on stderr). An empty response dict yields 0% correct.

Outputs `abx_result.json` alongside the manifest with fields:

- `pct_correct`: percentage correct (0–100)
- `ci_95_lo` / `ci_95_hi`: 95% Clopper-Pearson confidence interval
- `n_trials`, `n_correct`, `n_wrong`
- `per_condition`: breakdown by whether X was A or B

### Objective subcommand

Computes the full objective metric set reusing `speechscore.metrics.compare_reference`, plus an `abx_proxy` indicator.

- `--json`: output raw JSON instead of human-readable text

### Report subcommand

Runs objective metrics, builds stimuli, and writes a Markdown report (`PERCEPTUAL_EVAL_REPORT.md`) suitable for sharing with collaborators.

The report includes:

- Objective metric values (MCD, LSD, F0 RMSE Hz/cents, HNR delta)
- ABX proxy assessment (which metrics exceed approximate JND thresholds)
- Stimuli summary (seed, trial count, content-derived filenames)
- Scoring instructions
- Explicit interpretation guidance linking human panel results to objective ablations

## Stimulus Generation

### ABX design

For each trial, three stimuli are presented: **A**, **B**, and **X**. X is randomly assigned to be either A or B, using a seeded RNG so the layout is reproducible.

- A = reference audio
- B = candidate audio
- X = A or B, chosen by RNG

The manifest contains:

```json
{
  "design": "abx",
  "sr": 16000,
  "seed": 7,
  "n_trials": 24,
  "trials": [
    {
      "trial_id": "abx_000",
      "stimulus_A": "abx_ref_a1b2c3d4e5f6.wav",
      "stimulus_B": "abx_cand_f6e5d4c3b2a1.wav",
      "stimulus_X": "abx_X_A_a1b2c3d4e5f6_f6e5d4c3b2a1.wav",
      "x_is_A": true,
      "rng_state": 7
    },
    ...
  ]
}
```

WAV filenames include a 6‑character content hash (e.g. `a1b2c3`) so the layout is deterministic: re-running with the same seed and audio produces identical filenames.

### MOS design

Stimuli are selected from a set of labeled audio signals and presented in a randomized order.

- Each stimulus gets a content-derived filename and a presentation order (1 = first shown)
- Ratings are on a 1–5 scale (1 = very unnatural, 5 = very natural)
- The manifest records the presentation order so the same seed yields the same ordering

### Dialect ABX (Kaaps vs Suiwer)

For the BUILD_PLAN §0 gate (≥90% correct pair discrimination by native listeners).

- Stimuli compare Kaaps vs Suiwer audio pairs
- X is randomly assigned to be from the Kaaps or Suiwer side
- Used to test dialect fidelity

## Scoring & Statistics

### ABX scoring: `score_abx(manifest, responses)`

- Computes percent correct, a binomial 95% Clopper-Pearson CI, and per-condition breakdowns
- `k` correct out of `n` trials → `pct_correct = 100 × k/n`
- CI is computed via the beta distribution (Clopper-Pearson exact method)
- All responses unknown or missing are treated as missing (not wrong), but counted in `n_trials`

### MOS scoring: `score_mos(manifest, responses)`

- Computes mean MOS, standard deviation, standard error of the mean, and 95% CI (t-distribution, df = n−1)
- Ratings must be integers 1–5; other values are ignored
- CI is clamped to the [1, 5] scale

### Bootstrap confidence intervals: `bootstrap_ci(values, statistic, n_resamples, seed, ci)`

- Seeded numpy RNG guarantees reproducibility
- Supports `"mean"`, `"median"`, `"std"` statistics
- Returns `(lo, hi)` percentile-based CI

### Binomial CI: `binomial_ci(k, n, ci)`

- Clopper-Pearson exact method using `scipy.stats.beta.betainv`
- `k=0, n=10` → `(0.0, 0.341)` — lower bound is exactly 0
- `k=n, n=n` → `(1 - α, 1)` approximately

## Objective Companion Metrics

### `objective_report(reference_wav, candidate_wav, sr, max_seconds)`

Reuses `speechscore.metrics.compare_reference` and adds:

- `abx_proxy`: dict mapping metric name → bool (exceeds JND threshold)
- `pass_threshold`: bool — True if no metric exceeds its JND threshold

**JND thresholds** (approximate, for proxy only):

| Metric | Threshold | Interpretation |
|---|---|---|
| MCD (dB) | 6.0 | Above → likely distinguishable |
| LSD (dB) | 6.0 | Above → likely distinguishable |
| F0 RMSE (Hz) | 50.0 | Above → likely distinguishable |
| F0 RMSE (cents) | 100.0 | Above → likely distinguishable |
| HNR delta (dB) | 3.0 | Above → meaningful difference |

### `abx_proxy(reference, candidate, sr, max_seconds)`

Objective proxy for the "is this distinguish?" question. **NOT a substitute for a human panel**; it only flags when metrics cross approximate JND thresholds. Returns metric values plus an `exceeds` dict and a `proxy_description` string.

## Reproducibility & Determinism

- **Same seed → same stimuli layout and same bootstrap CIs**
- WAV filenames include short content hashes; re-running with the same audio and seed produces identical filenames
- All RNG is numpy `default_rng` with explicit seeds
- Bootstrap CIs are deterministic for fixed seed and data

## Caveats

- Objective metrics (MCD, LSD, F0 RMSE) are **not** direct substitutes for human perception. Pure-DSP synthesis typically has MCD ~120 dB and F0 RMSE ~200–300 cents vs real speech, which exceed these thresholds, but listeners may not perceive them as "different" in a naturalness judgment. The human panel is the ground truth.
- The `abx_proxy` thresholds are indicative only; they are meant to flag potentially audible differences, not to predict panel results.
- MOS ratings are subjective and vary across listener populations. A sample of native listeners is required for meaningful results.
- The perceptual test infrastructure is pure Python + numpy/scipy/soundfile — no neural nets, no TTS APIs, no new pip dependencies.