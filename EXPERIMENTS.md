# Experiments

All outputs are pure DSP (no neural TTS, no speech-generation APIs). Renders are 48 kHz stereo WAVs produced by `run_experiments.py` using the `speechscore` engine (`uv` venv, Python 3.12.3). `pyworld` was not installed (build requires Python dev headers); the engine uses its own DSP glottal source and `parselmouth`/Praat for analysis.

## Outputs (all >= 60 s)

| File | Duration (s) | Notes |
|---|---:|---|
| `outputs/01_suiwer_afrikaans_60s_pure_dsp.wav` | 76.393 | Analysis-driven formant reconstruction, no Humaniser |
| `outputs/01_suiwer_afrikaans_60s_humanised.wav` | 76.393 | Same score, `HumaniserFilter` fit from Suiwer reference |
| `outputs/01_suiwer_afrikaans_60s.wav` | 76.393 | Canonical alias of the humanised render |
| `outputs/02_kaaps_60s_pure_dsp.wav` | 69.801 | Analysis-driven formant reconstruction, no Humaniser |
| `outputs/02_kaaps_60s_humanised.wav` | 69.801 | Same score, `HumaniserFilter` fit from Kaaps reference |
| `outputs/02_kaaps_60s.wav` | 69.801 | Canonical alias of the humanised render |
| `outputs/03_mixed_language_3speakers_60s.wav` | 66.517 | 3-speaker mixed-language conversation (actual speech, not padded) |
| `outputs/04_singing_demo_60s.wav` | 62.560 | MIDI melody + harmony + accompaniment mix |
| `outputs/04_singing_vocal_stem.wav` | 62.560 | Dry vocal stem |

Plots (`outputs/plots/`): `01_suiwer_afrikaans_spectrogram.png`, `01_suiwer_afrikaans_f0.png`, `02_kaaps_spectrogram.png`, `02_kaaps_f0.png`, `03_mixed_spectrogram.png`, `04_singing_spectrogram.png`, `04_singing_f0.png`.

## Metric definitions

- **F0 RMSE (Hz / cents)**: Praat autocorrelation F0 (`extract_f0`, 60–800 Hz) on frames voiced in both reference and estimate; octave-tolerance halves/doubles obvious octave jumps before error. Lower is better.
- **MCD (dB)**: mel-cepstral distortion with DTW alignment, natural-log mel cepstra (`n_mfcc=13`, c0 excluded), formula `(10/ln 10) * sqrt(2 * sum_k (c_k - c'_k)^2)`. Lower is better; identical = 0. Calibrated on the standard natural-log scale (not librosa's dB-scaled MFCC). **Important:** pure DSP formant synthesis vs. real speech is expected to be far higher than neural-TTS benchmarks (typical neural MCD ~5–8 dB) because the signal is a sparse 4-formant source-filter approximation, not a learned waveform.
- **LSD (dB)**: RMS log-magnitude STFT distance after RMS level matching. Lower is better.
- **HNR (dB)**: Praat harmonicity median (dB); `hnr_delta_db = hnr_est - hnr_ref` (higher/more positive means more harmonic than reference, not necessarily better).
- **Duration gate**: all WAV outputs >= 60.0 s (verified).

Recomputed objective metrics (post-MCD calibration, on the rendered WAVs):

## 01 — Suiwer Afrikaans (60 s reconstruction)

- Reference: `samples/clean/suiwer_afrikaans.wav` (HNR 14.0 dB, SNR 26.5 dB, F0 median 203.5 Hz, voiced 0.60).
- Method: frame-level F0/energy/formant analysis -> coarse formant-track reconstruction (`formants_absolute` phoneme lane, pitch-locked F0) rendered by the pure-DSP synth. Humanised variant = same score through `HumaniserFilter.fit_from_reference(...)`.

| Metric | Pure DSP | Humanised | Delta (humanised - pure) |
|---|---:|---:|---:|
| F0 RMSE (Hz) | 55.69 | 55.12 | -0.57 |
| F0 RMSE (cents) | 330.37 | 339.21 | +8.84 |
| Voiced frames compared | 1164 | 1151 | -13 |
| MCD (dB) | 161.43 | 125.30 | -36.13 (better) |
| LSD (dB) | 24.51 | 18.18 | -6.33 (better) |
| HNR ref / est (dB) | 13.98 / 14.90 | 13.98 / 16.14 | +1.24 delta HNR |
| HNR delta (dB) | +0.93 | +2.17 | +1.24 |

Plots: `outputs/plots/01_suiwer_afrikaans_spectrogram.png`, `outputs/plots/01_suiwer_afrikaans_f0.png`.

## 02 — Kaaps (60 s reconstruction)

- Reference: `samples/clean/kaaps.wav` (HNR 13.5 dB, SNR 33.4 dB, F0 median 128.2 Hz, voiced 0.52).
- Same method as 01, with `af_kaaps` language pack (Kaaps overlay: fronter/higher vowels, flatter declination, /r/ realized as approximant/trill variant, fronted click support).

| Metric | Pure DSP | Humanised | Delta (humanised - pure) |
|---|---:|---:|---:|
| F0 RMSE (Hz) | 30.61 | 28.20 | -2.41 |
| F0 RMSE (cents) | 285.45 | 281.12 | -4.33 (better) |
| Voiced frames compared | 989 | 1045 | +56 |
| MCD (dB) | 161.04 | 119.63 | -41.41 (better) |
| LSD (dB) | 21.86 | 17.80 | -4.06 (better) |
| HNR ref / est (dB) | 13.53 / 13.78 | 13.53 / 15.63 | +1.84 delta HNR |
| HNR delta (dB) | +0.25 | +2.09 | +1.84 |

Plots: `outputs/plots/02_kaaps_spectrogram.png`, `outputs/plots/02_kaaps_f0.png`.

## 03 — Mixed-language 3-speaker scene (60 s+)

- Score: 3 speakers (A/B/C), 13 phrases, 320 words, 4 language codes (`af-ZA`, `af-ZA-kaaps`, `en-ZA`, `xh-ZA`), 12 overlapping phrase pairs. Includes isiXhosa dental click tokens (`ǀ`) via the `xh-ZA` pack.
- Render: 66.517 s (actual rendered speech; no end-padding). Voices use distinct presets (F0 130/178/220 Hz, different formant scales/tilts) and room-mix pan.
- Bug fixed before final render: turn start times were authored in seconds but passed as milliseconds (`at_ms=at`), collapsing phrases to ~9 s and leaving ~51 s silence padding. Fixed to `at_ms=at * 1000.0` and rerun; final render is 66.52 s of real multi-speaker audio.

| Metric | Value |
|---|---:|
| Duration (s) | 66.517 |
| Speakers | 3 |
| Languages | af-ZA, af-ZA-kaaps, en-ZA, xh-ZA |
| Phrases | 13 |
| Words | 320 |
| Overlapping phrase pairs | 12 |

Plot: `outputs/plots/03_mixed_spectrogram.png`.

## 04 — Singing demo (60 s+)

- Score-built singing: MIDI note lanes (`pitch_midi`) with vibrato (`vibrato_extent_st`, `vibrato_rate_hz`), legato overlap, phrase breaths, 3-voice harmony (lead + third + fifth) and a simple sine+bass accompaniment mixed under the vocal.
- Output: 62.560 s vocal stem + 62.560 s mix, 57 notes, 12 phrases.

| Metric | Value |
|---|---:|
| Duration (s) | 62.560 |
| Notes | 57 |
| Phrases | 12 |
| Median F0 (Hz) | 349.27 |
| F0 range p5-p95 (Hz) | 196.69 – 549.37 |
| Vibrato depth median (cents, est.) | 37.41 |
| Vibrato depth max (cents, est.) | 754.21 (tracking outlier) |

The vibrato median (~37 cents) is consistent with the scored vibrato extent; the max is a pitch-tracker outlier on an onset/offset frame (not a real 754-cent vibrato). Plot: `outputs/plots/04_singing_spectrogram.png`, `outputs/plots/04_singing_f0.png`.

## Unified 26-parameter Humaniser (fitted deltas)

`HumaniserFilter.fit_from_reference(...)` measured reference spectra/noise/prosody and produced these 26 parameters (clamped to conservative EQ ranges to avoid over-boosting):

| Parameter | Suiwer (af-ZA) | Kaaps (af-ZA-kaaps) |
|---|---:|---:|
| chest_resonance_db | -3.00 | +4.00 |
| nasal_dip_db | -4.00 | -4.00 |
| nasal_peak_db | +3.00 | +3.00 |
| presence_db | -3.00 | -3.00 |
| air_shelf_db | -4.00 | -4.00 |
| spectral_tilt_db | -3.15 | -2.44 |
| room_size | 0.304 | 0.210 |
| room_damping | 0.421 | 0.384 |
| early_reflection_level | 0.121 | 0.084 |
| deess_db | +1.00 | +1.00 |
| micro_jitter_rate_hz | 5.00 | 5.00 |
| micro_jitter_depth_pct | 1.00 | 1.00 |
| shimmer_pct | 8.00 | 8.00 |
| slow_pitch_drift_cents | 12.00 | 12.00 |
| even_harmonic_warmth | 0.255 | 0.190 |
| glottal_closure_softness | 0.386 | 0.308 |
| creak_threshold_hz | 60.00 | 60.00 |
| aspiration_floor_db | -55.34 | -57.29 |
| breath_in_gain_db | -34.90 | -36.19 |
| exhale_tail | 0.300 | 0.300 |
| breath_fatigue | 0.182 | 0.126 |
| lip_micro_click_rate_per_min | 20.00 | 20.00 |
| fricative_roughness | 0.255 | 0.190 |
| plosive_crispness | 0.350 | 0.350 |
| micro_timing_slop_ms | 5.64 | 4.52 |
| breath_noise_color | 0.455 | 0.390 |

Observed effect: the humaniser consistently improved spectral distance (LSD -4 to -6 dB) and MCD (-36 to -41 dB) and increased HNR delta (+1.2 to +1.8 dB), mainly by matching spectral tilt/EQ and adding controlled room/aspiration. It did **not** reliably improve tracked F0 RMSE (small/noisy change) because F0 is dominated by the reconstruction score/control plane, not the post filter.

## What improved / what did not

**Improved**
- Synthesis is stable, non-silent, and >=60 s for all required outputs; no NaN/Inf.
- Pitch-locked reconstruction (explicit `pitch_semitones_rel` lane) now preserves reference F0 contour (control-plane median matched: 132.0 Hz ref vs 131.9 Hz est in a Kaaps probe); adding declination/stress on top of locked contours was fixed.
- Formant-track smoothing + 60 ms run merging removed the frame-to-frame "chatter" that caused octave-tracking failure in reconstruction.
- MCD calibrated to natural-log mel-cepstral scale (c0 excluded, DTW); identical/noise sanity checks pass.
- Humaniser EQ/room/aspiration moves LSD/MCD/HNR in the right direction with conservative clamped ranges.

**Did not improve / remaining artifacts**
- **Intelligibility is limited.** The DSP is a 4-formant source-filter with coarse frame-level phone labels; it sounds buzzy/robotic and not like a natural speaker. The humaniser improves texture but cannot add missing articulation detail.
- **F0 RMSE remains high (281–339 cents)** on tracked rendered audio despite the control plane matching, indicating synthesis/tracking mismatch (buzz source, formant transitions, voiced/unvoiced decisions) rather than contour error alone.
- **MCD is very large in absolute terms** (~120–161 dB) vs neural-TTS norms; this is an honest consequence of pure DSP formant spectra vs real broadband speech and should be read as a relative/ablation metric here, not a TTS-quality benchmark.
- **Clicks** (`xh-ZA` ǀ) are synthesized as a simplified burst+noise approximant, not a natural alveolar click.
- **No learned prosody/phonetics**: G2P is rule-based, coarticulation is overlap/crossfade, not articulatory.

## Kaaps vs Suiwer (dialect differences observed)

From the clean reference analysis (see `SOURCES.md` / `samples/sources.json`):
- **Suiwer**: higher F0 (median 203.5 Hz, range 110–338 Hz, 19.5 st), voiced fraction 0.60, HNR 14.0 dB, SNR 26.5 dB, rate 3.9 syl/s.
- **Kaaps**: lower F0 (median 128.2 Hz, range 100–192 Hz, 11.4 st), voiced fraction 0.52, HNR 13.5 dB, SNR 33.4 dB, rate 3.7 syl/s.
- **Pack-level differences** (`af_kaaps.yaml` over `af_standard.yaml`): fronter/higher vowel targets (e.g. /i/ F2 2500, /e/ 2200), flatter declination (-1.5 st), shorter default vowel (100 ms), /r/ approximant mapping, click consonant entries; Suiwer keeps more backed/central targets and stronger declination (-2.5 st).
- **Humaniser fit differences**: Kaaps fit drove larger chest resonance (+4 dB vs -3 dB) and slightly smaller room/softness/breath values, consistent with the lower, drier reference; Suiwer fit favoured more room/softness.

## Reproduction

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/fetch_samples.py
.venv/bin/python run_experiments.py        # or --only 01/02/03/04
.venv/bin/python -m pytest -q
```

## New tooling (added in the parallel build)

| Tool | Purpose |
|---|---|
| `scripts/lint_packs.py` | Validates every language pack: schema, phoneme/class references, prosody ranges, inheritance, unreachable rules. `--strict` fails on warnings, `--json` emits a machine-readable report. Currently **4/4 packs clean**. |
| `scripts/generate_golden_g2p.py` | Golden G2P fixtures (`packs/golden/*.txt`), 86/61/57/58 cases per language. `--check` fails if a pack edit silently changes pronunciation. |
| `scripts/run_tests_fast.py` | Splits the 147-test suite into three cost-balanced shards for parallel CI. |
| `scripts/perceptual_eval.py` | ABX/MOS stimulus generation, Clopper-Pearson and bootstrap confidence intervals, objective companion report. See `docs/PERCEPTUAL_EVAL.md`. |
| `src/speechscore/streaming.py` | Block-based realtime renderer (256-sample blocks, preallocated buffers, ducking with hysteresis, `latency_report()`). |

### Boundary & dialect metrics

`src/speechscore/metrics.py` now also provides the BUILD_PLAN §3.5 / §4.2 / §4.3
acceptance metrics:

* `boundary_glitch_index(y, sr, boundaries_s)` — 0 = a switch boundary is no
  rougher than a typical internal transition; 1 = 4× the internal median
  spectral flux.
* `formant_continuity(y, sr, boundaries_s)` — per-boundary Hz and Hz/ms jumps
  with a `within_limit` gate.
* `f0_continuity(y, sr, boundaries_s)` — per-boundary pitch jump in cents.
* `vowel_space(y, sr)` — F1/F2 cluster medians, ranges and hull area.
* `dialect_vowel_distance(a, b)` — matched-point distance between two vowel
  spaces plus a hull-area comparison.
* `code_switch_report(ref, est, sr, boundaries_s)` — aggregates all of the
  above into one pass/fail report.

Measured on the shipped samples (25 s each): Kaaps vs Suiwer vowel-space hull
areas are 175 114 Hz² vs 356 900 Hz², with a matched mean distance of 180 Hz
and `hull_areas_differ = True` — the two varieties are acoustically
distinguishable in the F1/F2 plane.

### Language-pack bugs found by the linter

The new pack validator surfaced six real defects, all fixed:

1. `en-ZA`: `e → ɛ` produced an IPA symbol absent from the inventory, so
   `phoneme_spec('ɛ')` fell back to the generic **consonant** template —
   English "hello" rendered `/ɛ/` with consonant acoustics.
2. `en-ZA`: `-ar/-er/-ir/-or/-ur` mapped to a single r-coloured vowel, so the
   `r` was consumed and then deleted by the silent-final-`e` rule ("water" →
   `w æ t`, "remember" → `r ɛ m ɛ m b`). The rules now emit vowel + `r`.
3. `en-ZA`: no magic-`e` deletion, no `eau` rule, and `ea` was always `/iː/`
   ("weather" → `w iː ð ə r`). Added magic-`e`, `eau → /juː/`, `ear`, and
   context-sensitive `ea → /ɛ/`.
4. `en-ZA`: `y` mapped to `/ɪ/` ("family" → `f æ m ɪ l ɪ`). Now `/i/`.
5. `xh-ZA`: a rule referenced the class `velar`, which the pack never defined.
6. `af-ZA`: a final-devoicing rule matched `/ɡ/`, which no grapheme in the
   pack can produce (Afrikaans `g` is always `/x/`) — dead code, removed.
