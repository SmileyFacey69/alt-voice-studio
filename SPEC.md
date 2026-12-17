# SPEC — SpeechScore Engine & Score Specification

Version 0.1.0 · pure-DSP Speech-as-Music synthesis workbench

SpeechScore turns an explicit linguistic/musical score into audio with **no
neural TTS model and no external speech-generation API**. Every sample is
produced by deterministic signal processing: a glottal source model, formant
resonators, noise/transient generators and a post-processing humaniser.

---

## 1. Design principles

1. **Score-first, not text-first.** Text is one input; the score is the source
   of truth. Every phoneme, duration, formant, pitch point and breath is
   addressable.
2. **Continuous, not concatenative.** Phoneme transitions are interpolated
   parameter trajectories (PCHIP over formant/automation keypoints), never raw
   audio crossfades.
3. **Language is data.** Phonology, G2P and prosody live in YAML packs with
   inheritance; adding a language does not require changing the engine.
4. **One speaker model, many languages.** A `VoicePreset` describes the voice;
   language packs describe what is being said. Code-switching changes the pack,
   not the voice.
5. **Everything inspectable.** The Humaniser is exactly 26 named parameters,
   serialisable as a vector; the score is JSON/YAML.
6. **Deterministic.** A fixed seed and score always produce identical audio.

---

## 2. Architecture

```
                     ┌────────────────────────────────────────────┐
 text / IPA / MIDI → │ Language packs (G2P, phonology, prosody)     │
                     │ Dialect overlays (rewrite rules, shifts)     │
                     └───────────────────┬────────────────────────┘
                                         ▼
 reference WAV ──► VoiceAnalyzer ──► VoicePreset + AnalysisTrack
                                         │
                                         ▼
                              ┌─────────────────────┐
                              │ Score (JSON/YAML)   │  speakers, phrases,
                              │ + ScoreBuilder      │  phonemes, lanes
                              └──────────┬──────────┘
                                         ▼
                              ┌─────────────────────┐
                              │ SpeechSynthesizer   │  glottal source,
                              │ (dsp_synth.py)      │  formant bank, mixer
                              └──────────┬──────────┘
                                         ▼
                              ┌─────────────────────┐
                              │ HumaniserFilter    │  26 params, 1 FIR pass
                              │ (or Bypass)         │  + micro-texture + biology
                              └──────────┬──────────┘
                                         ▼
                                   48 kHz WAV
```

Module map (`src/speechscore/`):

| Module | Responsibility |
|---|---|
| `models.py` | Score, Phrase, Word, Phoneme, Speaker, VoicePreset, AutomationLane, ScoreBuilder |
| `languages/registry.py` | pack loading, inheritance, rule engine, G2P |
| `languages/*.yaml` | phonology inventories, grapheme rules, prosody, dialect overlays |
| `voice_analyzer.py` | clean-segment selection, VoicePreset extraction, frame AnalysisTrack |
| `dsp_synth.py` | source models, formant filters, N-speaker mixer, singing |
| `humaniser.py` | 26-parameter HumaniserParams/Filter, presets, reference fitting, Bypass |
| `metrics.py` | F0 RMSE, MCD, LSD, HNR, duration gates, spectrogram/F0 plots |

---

## 3. Score model

### 3.1 Hierarchy and timing

```
Score
 ├─ sample_rate: int (default 48000)
 ├─ speakers:  [Speaker]
 ├─ phrases:   [Phrase]        # absolute start_ms, may overlap across speakers
 ├─ lanes:     [AutomationLane]  # score-global automation
 └─ metadata:  dict

Phrase
 ├─ speaker: str   ├─ start_ms: float  ├─ articulation: ArticulationMode
 ├─ words: [Word]  ├─ lanes: [AutomationLane]
 └─ tags: dict     # {"lang": "af-ZA", "question": true, ...}

Word  → text, lang, dialect, phonemes, stress, tags
Phoneme → ipa, duration_ms, articulation, overlap_in/out_ms,
          formants_hz, bandwidths_hz, amplitude, stress, tone, tags
```

**Timing.** All times are milliseconds in the score. A word's duration is

```
word_duration = Σ phoneme_duration − Σ min(prev.overlap_out, next.overlap_in)
```

Phrases are placed at absolute `start_ms`; phrases of different speakers may
overlap freely (polyphony), while overlap inside a word is the coarticulation
window. `Score.duration_ms` is the maximum phrase end.

**Coarticulation.** In the synthesizer each phoneme contributes weighted
formant/gain targets with raised-cosine ramps over `overlap_in_ms` and
`overlap_out_ms`; accumulated targets are divided by the accumulated weight and
smoothed. The result is a continuous trajectory through the phoneme sequence.

### 3.2 Articulation modes

`modal`, `breathy`, `creaky`, `whisper`, `pressed`, `click`, `ejective`,
`plosive` (`ArticulationMode`). They change excitation balance, aspiration,
tension and transient behaviour (see §5.2).

### 3.3 Automation lanes (extIPA / VoQS / ToBI inspired)

| Lane | Unit | Default | Use |
|---|---|---|---|
| `pitch_semitones_rel` | semitones rel. to preset F0 | 0 | intonation, reconstruction |
| `pitch_midi` | MIDI note number | NaN | singing; NaN = speech mode |
| `loudness_db` | dB | 0 | stress, emotional dynamics |
| `tension` | 0–1 | 0.5 | pressed ↔ lax phonation |
| `breathiness` | 0–1 | 0.15 | aspiration / open quotient |
| `nasality` | 0–1 | 0.1 | nasal pole strength |
| `vibrato_rate_hz` | Hz | 5.5 | singing / emotional tremor |
| `vibrato_depth_cents` | cents | 0 | vibrato envelope |

Each lane is a list of `(t_ms, value)` points with `linear`, `spline` (PCHIP in
the synth, smoothstep in the model helper) or `step` interpolation. Lanes may be
global (`Score.lanes`) or phrase-local (`Phrase.lanes`); phrase-local values
override the global lane inside the phrase span. A `speaker` field limits a lane
to one speaker.

### 3.4 N-speaker polyphony

Unlimited `Speaker` tracks with `pan` (−1…+1), `distance_m`, `gain_db` and
`mute`. The mixer renders each speaker independently, optionally humanises each
track separately, applies constant-power panning, distance attenuation and a
distance-dependent early reflection, then sums with a soft limiter.

### 3.5 Language tagging

Every `Word` and `Phoneme` carries `lang` (BCP-47-like pack code, e.g.
`af-ZA`, `af-ZA-kaaps`, `en-ZA`, `xh-ZA`) and an optional `dialect`. Switching
mid-sentence is just switching the pack used for the next word's phonemes;
the speaker preset is unchanged.

### 3.6 Fluent builder

```python
score = (ScoreBuilder("demo", sample_rate=48000)
         .speaker("s1", preset=voice, pan=-0.2)
         .phrase("s1", at_ms=0, lang="af-ZA")
         .word("Hallo", phonemes="ɦ a l o")
         .word("Kaap", phonemes="k ɑː p")
         .automate("pitch_semitones_rel", [(0, 0), (800, 3), (1600, -2)])
         .build())
```

Phoneme strings accept `ipa:duration_ms` overrides (`"a:120 k:60"`). Scores
serialise losslessly to JSON and YAML (`Score.to_json/to_yaml/load`).

---

## 4. Language & dialect packs

### 4.1 Schema

```yaml
code: af-ZA                 # unique pack id
name: Afrikaans (Standaard / Suiwer)
kind: language              # language | dialect
parent: null                # dialect packs name their base language
fallback_phoneme: ə
stress_system: initial      # initial | penultimate
tonal: false
prosody:
  pitch_range_st: 11.0
  declination_st: -2.5
  rate_syllables_per_s: 4.3
  stress_duration_factor: 1.30
  stressed_pitch_lift_st: 2.5
  question_rise_st: 4.0
classes:                    # named sets for rule contexts
  vowel: [a, ɑ, ...]
  velar: [k, ɡ, ŋ, x, ɣ]
phonemes:                   # IPA -> synthesis target
  a: {type: vowel, formants: [730,1250,2500,3300,4200],
      bandwidths: [90,110,160,220,280], duration_ms: 95}
graphemes:                  # [grapheme, IPA sequence], longest match wins
  - ["aa", "ɑː"]
allophone_rules:            # context rewrite rules
  - {match: n, next_class: velar, replace: ŋ}
rewrite_rules: []           # dialect rules, applied after the parent's
vowel_shift: []             # documentation/warping pairs
```

### 4.2 Inheritance

`LanguageRegistry` loads every YAML in `languages/`, resolves `parent` chains
(cycle-checked) and deep-merges mappings (child wins). Lists are not merged
implicitly: G2P walks the chain root→leaf, collecting `graphemes` +
`graphemes_extra` (child overrides equal graphemes, longer graphemes match
first), and applies `allophone_rules` + `rewrite_rules` in that order.
`phoneme_spec()` merges `phoneme_overrides` on top of inherited values.

### 4.3 G2P

Rule-based, deterministic: lowercase text → greedy longest grapheme match →
rule rewrites (context predicates: `prev`, `next`, `prev_class`, `next_class`,
`word_initial`, `word_final`; empty replacement = deletion; replacements may
expand to several IPA tokens) → phoneme specs → stress assignment
(initial, penultimate, or prefix-aware) → `Phoneme` objects with durations,
formants, overlap windows and tone marks.

### 4.4 Shipped packs

* `af-ZA` — Suiwer/Standaardafrikaans: ~60 IPA phonemes, rounded front vowels
  `y œ ø`, diphthongs, `/x/` ⟨g⟩, `/ɦ/` ⟨h⟩, trill/tap r.
* `af-ZA-kaaps` — inherits `af-ZA`; adds affrication ⟨dj/tj⟩, unrounding
  `y→i`, `œ→ɛ`, `øː→eː`, diphthongisation `eː→iə`, `oː→uə`, coda reduction,
  trill→tap, wider pitch range (14 st).
* `en-ZA` — starter SA English inventory and orthography rules.
* `xh-ZA` — starter isiXhosa with clicks `ǀ ǁ ǃ ǂ` (and nasal/voiced variants),
  penultimate stress and simplified H/L tone.

---

## 5. Pure-DSP synthesizer

### 5.1 Control construction

For each speaker, the synth accumulates per-sample targets for F1–F5,
bandwidths, voiced/noise/breath amplitudes, tension, breathiness, nasality,
stress and tone, weighted by coarticulation ramps. Gaps are interpolated;
tracks are smoothed over ~5 ms and clipped to safe ranges. F0 is built from
the preset median, intonation lanes, phrase declination, stress/tone lifts,
MIDI override, vibrato and jitter, then smoothed.

### 5.2 Source models

* **Glottal pulse** (LF/Rosenberg-style flow): piecewise raised-cosine open and
  closing phases parameterised by open quotient `Oq` (from preset, tension and
  breathiness); the derivative of the flow is the excitation. Period doubling
  and irregular noise are added below the creak threshold.
* **Fricative noise**: white noise, high-passed, through the parallel formant
  bank.
* **Breath air noise**: low-passed/high-passed noise gated by the breath
  envelope and voicing balance.
* **Transients**: damped resonator bursts for plosives, ejectives and clicks
  (with closure silence before the burst), added post-filter.

### 5.3 Formant filtering

Two time-varying filter banks update biquad coefficients every
`block_size` samples (default 256):

* **Cascade** (voiced path): five unity-peak two-pole resonators plus a nasal
  pole whose bandwidth widens as nasality falls.
* **Parallel** (noise/breath path): three weighted resonators, because a
  narrow cascade annihilates aperiodic energy.

The two paths are RMS-equalised and mixed with a voicing-dependent balance
(aspiration is weak during phonation and dominant when unvoiced/whispered).
Lip radiation is a first-difference filter; spectral tilt is a one-pole
filter; the speaker's 8-band LTAS EQ is applied as a single FIR convolution.

### 5.4 Singing

When a `pitch_midi` lane is present (or `pitch_mode="musical_midi"`), F0 is
taken from the MIDI note track, one-pole smoothed with a 70 ms portamento,
then vibrato (rate/depth lanes) and jitter are applied. Long vowel phonemes
with small overlaps give legato; formants stay continuous across notes, so
pitch changes do not shift the vowel. Harmony is just another speaker track
with transposed MIDI points.

### 5.5 Mixer

Per speaker: optional humanisation → gain/distance → constant-power pan →
early reflection (6–10 ms, distance-scaled) → sum → soft limiter at −0.7 dBFS.

---

## 6. Voice analysis

`VoiceAnalyzer` (classical DSP only):

1. **Clean-segment selection** (`select_clean_segment`): 10 ms RMS VAD,
   spectral flatness, sliding 60 s windows scored by speech fraction/flatness/
   level; the best three windows are HNR-probed with Praat autocorrelation
   pitch + harmonicity; highest HNR wins; edges trimmed to speech while
   preserving ≥ 60 s. Rejects low-HNR, low-voicing candidates.
2. **VoicePreset extraction** (`extract_preset`): median F0 and 5–95 % range,
   HNR, jitter/shimmer (Praat point process), median F1–F4 via Burg formants,
   vocal-tract scale from F2–F4 relative to neutral male targets, open
   quotient/breathiness from HNR, spectral tilt from LTAS slope, 8-band LTAS,
   speaking rate from onset density.
3. **AnalysisTrack** (`analyze_track`): 20 ms frames of F0, intensity,
   voiced mask, F1–F4, spectral centroid, breath pauses; saved as compressed
   NPZ for reconstruction benchmarks.

---

## 7. Humaniser

`HumaniserParams` is exactly **26** named parameters; `HumaniserFilter` applies
them in three stages. `BypassHumaniser` is the zero-effect condition.

### Stage 1 — compiled 1-pass FIR linear stage (10)

| # | Parameter | Default | Effect |
|---|---|---|---|
| 1 | `chest_resonance_db` | 2.0 | low shelf @ 180 Hz |
| 2 | `nasal_dip_db` | −1.5 | notch @ 900 Hz |
| 3 | `nasal_peak_db` | 1.0 | peak @ 280 Hz |
| 4 | `presence_db` | 1.5 | peak @ 3.2 kHz |
| 5 | `air_shelf_db` | 1.0 | high shelf @ 9 kHz |
| 6 | `spectral_tilt_db` | −1.0 | tilt per octave around 1 kHz |
| 7 | `room_size` | 0.25 | early-reflection spacing |
| 8 | `room_damping` | 0.45 | reflection decay |
| 9 | `early_reflection_level` | 0.12 | reflection gain |
| 10 | `deess_db` | −2.0 | notch @ 6.5 kHz |

All ten are compiled into **one** FIR impulse response (magnitude design +
reflection taps) and applied with exactly one `fftconvolve` pass.

### Stage 2 — vocal-fold micro-texture (8)

| # | Parameter | Default | Effect |
|---|---|---|---|
| 11 | `micro_jitter_rate_hz` | 5.0 | jitter modulation rate |
| 12 | `micro_jitter_depth_pct` | 0.25 | fractional-delay jitter depth |
| 13 | `shimmer_pct` | 1.5 | amplitude modulation |
| 14 | `slow_pitch_drift_cents` | 6.0 | slow drift depth |
| 15 | `even_harmonic_warmth` | 0.2 | asymmetric saturation |
| 16 | `glottal_closure_softness` | 0.3 | low-pass blend |
| 17 | `creak_threshold_hz` | 65.0 | creak AM below this pitch |
| 18 | `aspiration_floor_db` | −52.0 | gated aspiration noise |

### Stage 3 — biological skin (8)

| # | Parameter | Default | Effect |
|---|---|---|---|
| 19 | `breath_in_gain_db` | −26.0 | inhale level at phrase starts |
| 20 | `exhale_tail` | 0.3 | exhale after phrase ends |
| 21 | `breath_fatigue` | 0.2 | breath attenuation over phrases |
| 22 | `lip_micro_click_rate_per_min` | 25.0 | micro-click density |
| 23 | `fricative_roughness` | 0.25 | HF turbulence modulation |
| 24 | `plosive_crispness` | 0.3 | transient emphasis |
| 25 | `micro_timing_slop_ms` | 6.0 | fractional-delay timing wobble |
| 26 | `breath_noise_color` | 0.5 | breath spectral centroid |

Presets: `neutral`, `intimate`, `broadcast`, `vintage_radio`, `creaky_elder`,
`bright_stage`. `HumaniserFilter.fit_from_reference(wav, sr)` estimates all 26
parameters from a reference recording with LTAS band analysis, Praat
jitter/shimmer/HNR and heuristic mappings.

---

## 8. Metrics

* **F0 RMSE** (Hz and cents) on frames where both tracks are voiced, with
  octave-jump tolerance.
* **MCD** (mel-cepstral distortion, dB) with DTW alignment.
* **LSD** (log-spectral distance, dB).
* **HNR delta** (Praat harmonicity).
* **Duration gate**: every output must be ≥ 60.0 s.
* Spectrogram and F0 comparison plots (matplotlib, Agg backend).

---

## 9. Determinism, formats, performance

* WAV: 48 kHz, PCM16, mono for 01/02, stereo for 03/04.
* Seeds are fixed; repeated renders are sample-identical (tested).
* Reference implementation speed ≈ 0.8× realtime on one CPU core for a
  single speaker at 48 kHz (Python + SciPy); the planned native core targets
  ≥ 100× realtime (see BUILD_PLAN.md).

---

## 10. Known limitations (honest)

* The text front end is rule-based and shallow; Afrikaans orthography is
  irregular and stress heuristics are crude.
* Formant targets are static per phoneme (no per-phoneme transition
  tables); coarticulation is smooth interpolation, not a measured model.
* Plosive releases are simple bursts; no proper VOT continuum.
* The Kaaps overlay is a stylised approximation, not a full phonological
  description of a dialect continuum.
* The Humaniser is a deterministic signal-processing approximation of
  human variability; it cannot add information the source lacks.
* No neural enhancement is included in this prototype (the optional tiny
  residual enhancer is specified in BUILD_PLAN.md).
