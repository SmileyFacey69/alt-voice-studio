# BUILD_PLAN — From Prototype to a Universal Speech-as-Music Engine

Status: architecture roadmap. The current tree is a working pure-DSP
prototype (score model, language packs, analyzer, formant synthesizer, 26-param
Humaniser, four 60 s experiments). This document specifies how to scale it into
a universal engine: any language, any dialect, live code-switching, N speakers,
singing and real-time streaming.

---

## 0. Product definition & success criteria

**Goal.** A deterministic, inspectable, real-time speech & singing synthesizer
whose output can be driven by an explicit score and is indistinguishable from
human recordings in blind listening tests, while remaining controllable down to
the phoneme and millisecond.

Success gates (v1.0):

| Gate | Target |
|---|---|
| Naturalness (ABX vs human, same content) | ≤ 25 % fooled-by-synth discrimination, i.e. not reliably distinguishable |
| Intelligibility (word error rate of ASR on output) | ≤ 5 % for supported languages |
| Dialect fidelity (ABX Kaaps vs Suiwer) | ≥ 90 % correct pair discrimination by native listeners |
| Languages supported | 10 fully validated + any pack that passes CI |
| Code-switching | no glitches at boundaries; MOS ≥ 3.8 across switches |
| Polyphony | 16 concurrent speakers realtime on one core |
| Latency (realtime mode) | ≤ 20 ms block latency, ≤ 60 ms end-to-end |
| Determinism | bit-identical output for identical score + seed |
| Footprint | core DSP ≤ 5 MB; optional residual enhancer ≤ 5 MB |

**Non-goals.** Voice cloning from arbitrary audio (the analyzer extracts
descriptive DSP statistics, not identity embeddings); content generation; cloud
dependence.

---

## 1. Target architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│ Authoring layer                                                          │
│  Text / IPA / MusicXML / MIDI ──► Frontend ──► Score IR (versioned)      │
│  Language ID, morphology, G2P, prosody prediction, lyric alignment        │
├──────────────────────────────────────────────────────────────────────────┤
│ Knowledge layer                                                          │
│  Language packs ─► phonology, rules, lexicons, prosody templates        │
│  Dialect overlays ─► ordered rewrite cascades, vowel-space warps         │
│  VoicePreset ─► tract, LTAS, source, jitter/shimmer, room                │
├──────────────────────────────────────────────────────────────────────────┤
│ Synthesis core (deterministic DSP)                                        │
│  Segment planner ─► control trajectories ─► source models                │
│  ─► time-varying formant banks ─► transients ─► per-voice mix            │
├──────────────────────────────────────────────────────────────────────────┤
│ Humaniser ─► 26-param deterministic chain + optional residual enhancer   │
├──────────────────────────────────────────────────────────────────────────┤
│ Output layer                                                             │
│  Realtime stream (WASM / native), offline render, stems, stems + MIDI    │
└──────────────────────────────────────────────────────────────────────────┘
```

Two implementations of the same IR and the same golden tests:

1. **Reference (Python/NumPy/SciPy)** — correctness oracle, slow.
2. **Production core (Rust with C ABI, plus WebAssembly)** — SIMD, realtime,
   lock-free scheduling.

The Python package remains the authoring/reference tool; the native core is
validated against golden audio from the reference with tolerance
`max |Δ| ≤ 1e-3` per sample (or an STFT-based tolerance).

---

## 2. Universal phonetics & any language

### 2.1 IPA + articulatory feature matrix

Replace the string-keyed phoneme dictionary with a **feature bundle**:

```python
@dataclass(frozen=True)
class Segment:
    ipa: str
    features: dict[str, str | float | bool]   # validated feature matrix
```

Feature groups (all optional, inheritance via defaults):

| Group | Features |
|---|---|
| Manner | `stop, fricative, affricate, nasal, approximant, trill, tap, flap, click, implosive, ejective` |
| Place | `bilabial, labiodental, dental, alveolar, postalveolar, retroflex, palatal, velar, uvular, pharyngeal, glottal` + `place_height` for vowels |
| Vowel | `height (close..open), backness (front..back), rounding, tenseness, rhoticity, nasalised` |
| Laryngeal | `voiced, aspirated, breathy, creaky, pressed, implosive` |
| Airstream | `pulmonic, ejective, click (lingual ingress), implosive` |
| Timing | `intrinsic_ms, vot_ms, closure_ms, geminate` |
| Tone | `tone_level (1-5), contour, register` |
| Acoustics | `formants[5], bandwidths[5], antiformants[], noise_band` |

The formant/bandwidth fields are *synthesis targets*; the articulatory features
are *phonological identity*. A pack may define a phoneme by IPA and features
only, letting the engine derive acoustic targets from a shared articulatory
acoustic model (see §2.6).

### 2.2 Phonological representation

* Segments, syllables, metrical feet, prosodic words, intonation phrases.
* Syllabification algorithm per language (maximum onset with sonority
  sequencing, language-specific exceptions).
* Tone as autosegments on tone-bearing units, with spreading rules.
* Sandhi as ordered rewrite rules over the segmental tier.

### 2.3 G2P plugin architecture

```
text ──► normaliser ──► tokeniser ──► morphology ──► G2P ──► pronunciation
             │              │             │           │        variants
        Unicode NFKC    language-     affix strip   plugin      │
        punctuation     specific      +POS guess   chain        ▼
        abbreviation    rules                      │       stress assignment
        expansion                                  │       + syllable weights
                                                   ▼
                                       [rule-based | lexicon | LTS | external]
```

Plugin interface:

```python
class G2PPlugin(Protocol):
    name: str
    priority: int
    def applies(self, word: str, lang: str) -> bool: ...
    def pronounce(self, word: str, lang: str) -> list[Pronunciation]: ...
```

`Pronunciation` carries `phonemes: list[Segment]`, `confidence: float`,
`source: str` (`lexicon`, `rules`, `lts`, `model`, `user`). The chain tries
plugins in priority order, merges alternatives, and picks by confidence with a
language-specific tie-break. OOV handling: fall back to LTS, then to a
language-specific fallback phoneme, and always emit a warning with the word.
Users can supply a user lexicon that overrides everything.

Planned plugins:

* **Lexicon** (large, per language, FST-compiled).
* **Rule-based** (current YAML rule engine, upgraded to ordered context rules).
* **Letter-to-sound** (data-driven decision tree or n-gram, still non-neural or
  a tiny deterministic model).
* **Morphology-aware** (compound splitting, prefix/suffix rules).
* **External** (optional user-provided service; never required by default).

### 2.4 Language pack schema v2

* JSON Schema, `schema_version`, semver `pack_version`, `min_engine_version`.
* Required blocks: `identity`, `phonology`, `g2p`, `prosody`, `metadata`.
* Optional: `lexicon` (external file), `tone`, `sandhi`, `syllabification`,
  `dialect_of`, `sources`, `contributors`, `license`.
* Pack files can reference shared base packs; resolution is content-addressed
  and cached.
* Validation CLI: `speechscore-validate path/to/pack.yaml --strict`.

### 2.5 Submission & validation pipeline

1. `speechscore pack lint` — schema, phoneme references, class references,
   unreachable rules, duplicate graphemes, prosody sanity ranges.
2. Golden G2P tests: `words.txt → expected IPA` shipped with the pack; CI fails
   on diff.
3. Render regression: a fixed 3-sentence score is rendered and compared
   spectrally to a committed reference (tolerance) to catch engine-visible
   changes.
4. Native-speaker review: two approvals, recorded in `metadata.reviewers`.
5. Provenance: sources for every phonological claim; license for the data.
6. Registry release: packs version independently of the engine.

### 2.6 Articulatory-to-acoustic mapping

To avoid requiring hand-written formants for every phoneme:

1. Start with a shared articulatory-acoustic model (e.g., a cascade of
   resonators whose frequencies are functions of vocal-tract length and
   constriction location/degree).
2. Fit a small deterministic mapping from articulatory features to
   F1–F5/bandwidths using measured reference data (least squares per class).
3. Allow packs to override any acoustic target explicitly.
4. Keep all mapping coefficients inspectable and versioned.

### 2.7 Prosody

* ToBI-like representation: pitch accents (`H*`, `L*`, `L+H*`), phrase accents,
  boundary tones, downstep.
* Metrical tree with stress weights; rhythm rules per language.
* Prediction from text (deterministic heuristics first; optional small model
  later) and from the score (explicit accents always win).
* Contour generation into `pitch_semitones_rel` lanes; duration into phoneme
  durations.

---

## 3. Dialect engine

### 3.1 Layered rule cascade

```
base phonology
  → allophonic rules (language)
  → dialect overlay rules (ordered, optionally context-weighted)
  → register/style rules (formal, casual, singing diction)
  → idiolect adjustments from the VoicePreset
```

Rules are declarative and serialisable:

```yaml
- id: kp_unround_y
  from: {ipa: y}
  to: [i]
  context: {prev: {}, next: {}, word: {position: any}}
  weight: 1.0          # 0..1, for optional/variable rules
  register: [casual, neutral]
  source: "citation"
```

The engine evaluates rules in order on the segmental tier, records which rules
fired (for explainability), and can produce *variants* (weighted alternatives)
for expressive variation.

### 3.2 Vowel-space warping matrices

Model a dialect's vowel space as a transform of the base space:

* Collect F1/F2 (and F3) points for each vowel from reference recordings.
* Fit a smooth 2-D warp (thin-plate spline or piecewise affine) `W: (F1,F2) →
  (F1',F2')` plus a 3-D extension for rounding (F3).
* Store the warp coefficients in the dialect pack (`vowel_warp: [[...]]`).
* Apply the warp to acoustic targets after phonological rewriting, so
  `y → i` inherits the dialect's *real* /i/ position, not the base one.
* Validate: hold out vowels, measure Hz error, and report a coverage map.

The warp is a matrix (or spline control points) and is fully inspectable and
editable; no neural encoder.

### 3.3 Prosody contour templates per dialect

* Store distributions of F0 range, declination, accent shape, final
  lengthening, question rise and speech rate per dialect.
* At score time, select a template and scale it by speaker and emotion.
* Kaaps template (from the reference sample and literature): wider excursions,
  shallower declination, stronger final lengthening, more rising terminals.
* Suiwer template: narrower range, steeper declination, more level terminals.

### 3.4 Idiolect vs dialect

`VoicePreset` = anatomy + source + LTAS + room (who you are).
`LanguagePack`/dialect overlay = phonology + prosody (how this variety is
spoken). Do not duplicate voice parameters in dialect packs; a Kaaps speaker
and a Suiwer speaker share the engine but differ in both dimensions. Tests must
verify that swapping a dialect pack changes phonology/prosody but not the
speaker identity metrics.

### 3.5 Evaluation

* ABX discrimination between dialect pairs by native listeners.
* DTW-aligned MCD/F0 RMSE against held-out reference speech.
* Vowel-space plots (F1/F2 ellipses) per dialect.
* Rule-firing coverage and per-rule ablation.

---

## 4. Seamless language mixing / code-switching

### 4.1 Word/morpheme-level language tagging

* Tokenise, then language-ID each token with a deterministic classifier
  (lexicon hit + character n-gram score + user tag). Ambiguous tokens keep
  alternatives with probabilities.
* Propagate tags into the score: every `Word` and `Phoneme` carries
  `lang`, `dialect`, `confidence`.
* Allow explicit tags in the authoring input (`{en: "let's go"}`, SSML-like).
* Embeddings (code-switching matrix language, flags) are recorded in metadata
  for explainability.

### 4.2 Cross-language coarticulation smoothing

The key to glitch-free switching is a **shared continuous parameter space**:

1. All phonemes reduce to the same feature/acoustic vector (formants,
   bandwidths, voicing, noise, duration).
2. Build the trajectory as one global PCHIP spline over all phonemes,
   regardless of language; language only changes the targets and durations.
3. At a switch boundary, insert a transition window of `max(overlap)` ms
   (language-specific minimums are respected) and, for abrupt gestures
   (glottal stop, click), an explicit closure or glottalisation event.
4. Constrain formant trajectories with language-independent continuity limits
   (max Hz/ms), so no impossible jump occurs even if targets differ wildly.
5. Clicks: schedule the click transient, then the following vowel's onset
   formants; never let the click's cavity resonance leak into the next segment.
6. Normalise excitation balance per segment type, not per language.

Acceptance: no discontinuity in F0, energy or formant derivative above
threshold at any switch; spectral flux at boundaries ≤ 95th percentile of
within-language transitions.

### 4.3 Shared speaker-identity lock

One `VoicePreset` is applied to every language: tract scale, LTAS EQ, source
parameters, jitter/shimmer and room stay constant while the language pack
changes. Validate by measuring speaker-embedding-like DSP features
(median F0, LTAS distance, formant-scale) across languages: identity drift
must stay below within-speaker variation of a bilingual reference.

### 4.4 Prosodic integration

Code-switched speech uses **one intonation phrase**, not one per language:
language-specific prosody supplies local accent shapes and durations, while
declination, boundary tones and rhythm are computed at the phrase level. The
"matrix language" chooses the phrase template; embedded languages override
local stress and vowel reduction only.

### 4.5 Streaming language ID

For realtime use, run a rolling character n-gram classifier with hysteresis;
commit a language tag after N tokens, allow mid-word correction by re-rendering
the current phoneme window before it leaves the look-ahead buffer (double
buffering).

### 4.6 Test corpus

Curated code-switched sentences per pair (af/en, af/xh, en/xh, af/kaaps) with
human recordings; metrics: boundary glitch index, intelligibility, ABX
naturalness, and a switch-count stress test (10 switches in 10 s).

---

## 5. N-speaker polyphony & real-time streaming

### 5.1 Scheduling

```
Producer (score / UI / MIDI events)
   │  lock-free SPSC ring buffer (per voice), 64-bit timestamped events
   ▼
 Audio thread (no allocation, no locks)
   ├─ voice slots[16]: each with a preallocated DSP state
   ├─ segment planner: converts events to control trajectories
   ├─ render block (64–256 frames) per active voice
   ├─ mixing + spatialisation + ducking
   └─ output ring buffer → device callback
```

* Events: `note_on`, `phoneme`, `word`, `lane_point`, `params`, `stop`.
* Sample-accurate timestamps in frames; events are applied at block
  boundaries with sample offsets.
* Voice stealing: priority (foreground > dialogue > harmony > pad), oldest
  release first, crossfade 5 ms.
* All buffers preallocated; DSP code allocation-free (enforced by tests).

### 5.2 Barge-in / ducking physics

* Compute per-voice short-term energy envelopes (attack 5 ms, release 80 ms).
* Overlap detector with hysteresis (enter at −18 dBFS, exit at −24 dBFS).
* Ducking: each voice attenuates the others by `duck_db` (default 3–6 dB) with
  a 10 ms attack / 150 ms release; the *initiating* voice is never ducked.
* Interruption: when a new phrase starts during another, shorten the
  interrupted phrase's final vowel (if marked interruptible) rather than
  clipping; fade out 30 ms.
* Optional "conversation AGC": keep the sum loudness constant.

### 5.3 Spatialisation

* Constant-power pan + inter-aural level difference.
* Distance: 1/(1+0.6 d) gain, air absorption (one-pole low-pass increasing with
  distance), early reflection taps (6–30 ms) with damping.
* Small-room reverb (feedback delay network or convolution with a synthetic
  room IR generated deterministically from size/damping).
* Per-speaker pan automation is a lane, so movement is sample-accurate.

### 5.5 Native core

* Rust (`speechscore-core`) with `cdylib` C ABI + `wasm-bindgen`.
* SIMD (AVX2 / NEON) for the resonator loops, envelope followers, mixing.
* Formant bank as biquad cascades; block size 64; per-block coefficient
  updates.
* Denormal protection (add tiny DC or flush-to-zero).
* Benchmark suite: songs/s (offline), realtime factor, memory, with targets
  (single voice ≥ 200× realtime; 16 voices ≥ 2× realtime on one core).
* WebAssembly build for the browser (AudioWorklet), same golden tests.

### 5.6 Latency budget

| Stage | Budget |
|---|---|
| Frontend (if streaming text) | 10 ms |
| Scheduling | < 1 ms |
| Synthesis block | 2–4 ms |
| Humaniser | 1–2 ms |
| Mixing/spatial | < 1 ms |
| Output buffer | 5–10 ms |
| **Total** | **≤ 20–30 ms** |

---

## 6. Music & singing extension

### 6.1 Lyric-to-score alignment

* Input: lyrics with syllable separators + MIDI/MusicXML notes, or free text +
  melody.
* Syllabify lyrics per language; align syllables to notes with a dynamic
  programming cost (vowel nucleus match, stress vs metrical weight, melisma
  preference).
* Melisma: a vowel spans several notes; the pitch lane changes while the
  phoneme persists (legato formants).
* Output: score with one word per syllable and `pitch_midi` lane points.

### 6.2 MIDI / MusicXML import

* Parse tempo map, time signatures, key, notes, lyrics, dynamics, slurs,
  ties, articulations.
* Map to score phrases; preserve absolute timing via a tempo map; support
  repeats and multiple staves (harmony/choir).
* Export: score → MIDI (pitch/duration) + WAV stems.

### 6.3 Vibrato / portamento modelling

```python
vibrato(t) = depth_env(t) · sin(2π ∫ rate(t) dt + φ)
depth_env: 0 at onset → peak after 150–350 ms → decay at release
rate: 4.5–6.5 Hz, drift ±10 %, per-note random phase
portamento: one-pole toward the target with τ 40–120 ms, duration-aware
```

Add jitter and note-transition overshoot for realism. Singing consonants are
shortened; vowels lengthen; breaths are inserted at phrase boundaries by the
Humaniser.

### 6.4 Formant-preserving pitch shifting

For a score-driven synthesizer this is native (formants are independent of
F0). For *reference-based* singing (shift an analyzed voice), provide:

* PSOLA / TD-PSOLA with pitch marks (deterministic).
* Or analysis-synthesis: F0 track + spectral envelope → resynthesize at new F0
  with envelope preserved.
* Or phase vocoder with envelope correction.
* Acceptance: F0 shift ±12 st with formant error < 3 %.

### 6.5 Harmony and accompaniment

* Harmony voices are additional speakers with transposed MIDI lanes and
  independent presets/pan/gain.
* Chord symbols → simple pad/pluck synthesis (already prototyped), or MIDI
  instrument tracks.
* Mixing: vocal bus (compression/ EQ /de-esser), accompaniment bus, sidechain
  ducking, master limiter.
* Singing diction packs: per-language vowel modifications for high notes
  (formant tuning), consonant timing.

---

## 7. Bridging the final gap to "indistinguishable"

### 7.1 Where pure DSP hits the ceiling

Measured honestly on the current prototype, the remaining gaps are:

1. **Source naturalness** — the glottal pulse is too regular; real voices have
   cycle-to-cycle shape variation, mucus/roughness, and irregular closure.
2. **Formant transitions** — interpolation is smooth but not human: real
   transitions have non-linear timing, locus effects and spectral tilt changes.
3. **Noise modulation** — fricatives have temporally modulated turbulence
   correlated with articulation; ours is stationary within a phoneme.
4. **Micro-prosody** — timing and amplitude micro-variation at syllable and
   phrase level is statistical, not periodic.
5. **Room/body coupling** — real recordings contain a diffuse field and
   body-conducted low frequencies; a single FIR is a crude approximation.
6. **Short-term spectral detail** — the harmonic amplitudes of a human vowel
   deviate from a smooth formant envelope (spectral notches, anti-formants).

### 7.2 A tiny deterministic residual enhancer

Add an **optional** stage inside the Humaniser (between micro-texture and
biological skin) that predicts a *residual* on top of the DSP output:

```
y_dsp ──► [analysis: mel-spectrogram of 60 ms context] ──► tiny model ──► residual r
                                                                        │
y_final = y_dsp + g · r  ◄──────────────────────────────────────────────┘
```

Constraints:

* **Size ≤ 5 MB** (e.g., 1–3 M parameters, int8 quantised).
* **Deterministic inference**: fixed weights, no sampling, no dropout, no
  temperature; same input → same output.
* **Causal or look-ahead ≤ 20 ms** for realtime.
* **Conditioned on score parameters** (phoneme class, F0, voicing, formant
  trajectory, language/dialect tag, singer id) so it enhances texture without
  changing phoneme identity.
* **Residual only**: bounded gain `g` (default 0.2, user 0–1), high-passed to
  avoid altering gross prosody; no F0 or duration changes.
* **Bypassable**: `BypassHumaniser` and `g=0` must reproduce the pure DSP
  output exactly.

Architecture options (all tiny):

| Option | Params | Notes |
|---|---|---|
| DDSP harmonic-plus-noise residual | 0.5–1 M | predicts harmonic amplitude residuals + noise filter; very controllable |
| Conv encoder + GRU + conv decoder | 1–3 M | 60 ms context, 1× 128 hidden |
| U-Net on mel (5 ms hop) | 1–4 M | predicts complex residual mask at 16 kHz |
| Tiny diffusion (1–2 steps, deterministic) | 1–3 M | optional; still deterministic at fixed steps/seed |

Training:

* Data: the reference recordings we already acquire (licensed, documented),
  plus open speech corpora per language.
* Teacher: the difference between human audio and the DSP render of the
  matched analysis score.
* Losses: multi-scale STFT (amplitude + phase-insensitive), mel reconstruction,
  adversarial discriminator (optional; inference stays deterministic),
  identity/consistency losses on F0 and formants, dialect classifier
  preservation.
* Validation: ABX naturalness, dialect ABX, formant/F0 error, and a "no
  hallucination" check (transcribe output and compare content).

### 7.3 Keeping full deterministic control

The enhancer never receives raw text or decisions; it only sees the DSP
trajectory and the score features. Every phoneme, duration, dialect and
millisecond remains set by the score. The enhancer is a texture layer with a
bounded residual and a global gain. Users can render with `enhancer=off` for
bit-exact reproducibility.

### 7.4 When to stop

Ship v1.0 only when ABX vs human is ≤ 25 % and no metric regresses against
v0.9. Keep the deterministic DSP core as the default engine; the enhancer is a
separate artifact with its own license and version.

---

## 8. Milestones

| Phase | Scope | Exit criteria |
|---|---|---|
| **P0 (now)** | Prototype: score, packs, analyzer, DSP synth, Humaniser, 4 experiments | tests pass; 4 outputs ≥ 60 s |
| **P1** | Feature-matrix phonetics, pack schema v2, G2P plugin chain, 3 validated languages | schema lint + golden G2P tests; en/af/xh validated |
| **P2** | Dialect engine v2 (ordered rules, vowel warp, prosody templates) | Kaaps/Suiwer ABX ≥ 90 %; warp error < 5 % |
| **P3** | Code-switching (LID, shared trajectory, identity lock) | boundary glitch metric passes; MOS ≥ 3.8 |
| **P4** | Native core (Rust + WASM), realtime, polyphony, ducking, spatialisation | 16 voices realtime; latency ≤ 20 ms; golden tests |
| **P5** | Singing (MusicXML/MIDI import, alignment, vibrato, diction) | singing ABX naturalness; pitch error < 10 cents |
| **P6** | Residual enhancer (≤ 5 MB, deterministic) | ABX ≤ 25 %; formant/F0 unchanged within 1 % |
| **P7** | Hardening: 10 languages, docs, packaging, licensing, fuzzing | release checklist |

Parallel workstreams: data governance, perceptual test infrastructure,
documentation and community packs.

---

## 9. Quality engineering

* **Unit tests** per module (current: 49 tests).
* **Golden audio tests**: fixed scores rendered and compared with STFT
  tolerance; reference vs native core cross-check.
* **Property tests**: no NaNs, durations positive, score roundtrip, humaniser
  vector roundtrip, monotonic timing.
* **Fuzz tests** on score/YAML parsing and pack rules.
* **Perceptual panels**: ABX, MOS, dialect pair discrimination, with
  reproducible stimuli and statistics (bootstrap CIs).
* **Metric dashboard**: MCD, LSD, F0 RMSE, HNR, boundary glitch index,
  duration gates per release.
* **CI matrix**: Python 3.10–3.12, Linux/macOS/Windows, Rust stable + WASM.

---

## 10. Performance targets

| Component | Prototype | v1 target |
|---|---|---|
| Synthesis (1 voice) | ~0.8× realtime | ≥ 200× realtime (native) |
| 16 voices | n/a | ≥ 2× realtime |
| Humaniser | ~5× realtime | ≥ 100× realtime |
| Enhancer | n/a | ≥ 50× realtime |
| Memory per voice | ~few MB | ≤ 1 MB |
| Startup | imports ~2 s | ≤ 50 ms native |

Optimisations: SIMD biquad loops, precomputed coefficient tables, block-based
buffers, no allocations in the audio callback, vectorised envelope followers.

---

## 11. Target repository layout

```
speechscore/
├─ src/speechscore/            # Python reference + authoring
│  ├─ models.py  score.py  io.py
│  ├─ languages/  (registry, packs, schema, validators)
│  ├─ frontend/   (tokenizer, morphology, g2p plugins, prosody)
│  ├─ analysis/   (voice_analyzer, metrics, presets)
│  ├─ synth/      (controls, source, formant_bank, transients, mixer, singing)
│  ├─ humaniser/  (params, fir, texture, biological, enhancer)
│  └─ cli.py
├─ core/                       # Rust native engine
│  ├─ src/ (scheduler, dsp, formant, mixer, wasm)
│  └─ tests/ (golden, realtime)
├─ packs/                      # versioned language packs (submodule/registry)
├─ tests/                      # pytest + property + golden
├─ benchmarks/
├─ docs/ (SPEC, BUILD_PLAN, EXPERIMENTS, language guide)
├─ samples/ (licensed references, not redistributed)
├─ outputs/
└─ pyproject.toml  requirements.txt  README.md
```

---

## 12. Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Pure DSP hits naturalness ceiling | high | bounded deterministic residual enhancer; keep DSP default |
| Dialect descriptions are contested/stereotyped | high | native review, cited sources, neutral language, versioned packs |
| Code-switching prosody feels bolted-on | medium | matrix-language phrase model + boundary metrics |
| Realtime native/Python divergence | high | golden tests shared by both implementations |
| Voice data licensing | high | documented sources, no redistribution, opt-in |
| Polyphony CPU cost | medium | SIMD, voice stealing, block size tuning |
| Enhancer breaks determinism/control | high | bounded residual, bypass, score-conditioned features, no sampling |
| Pack proliferation/quality | medium | CI validation + review gates + registry |

---

## 13. Data governance & ethics

* Only consented/licensed audio; document URL, title, license per sample.
* No voice cloning or impersonation features; presets are descriptive.
* Dialect communities review packs; contributors are credited.
* Outputs may be watermarked/provenance-tagged at export (optional).
* The enhancer is trained on licensed data and shipped with its own model card.
* Privacy: analysis artifacts are statistics, not resynthesizable identity embeddings.

---

## 14. Versioning & compatibility

* Score IR: semantic versioning; readers accept older minor versions.
* Pack schema: semver + `min_engine_version`.
* Humaniser parameter vector: versioned; adding a parameter is a major version
  because the 26-vector layout is part of the contract.
* Golden tests pin the reference engine version.

---

## 15. Immediate next steps from the prototype

1. Promote the phoneme dictionary to the feature-matrix schema (§2.1).
2. Add `speechscore pack lint` and golden G2P fixtures (§2.5).
3. Implement the ordered dialect cascade and vowel warp (§3).
4. Add boundary metrics to `metrics.py` and a code-switch test score (§4).
5. Prototype the Rust resonator kernel and cross-check against Python (§5).
6. Build the MusicXML importer and lyric aligner (§6).
7. Collect a licensed residual dataset and train a 1 M-param DDSP enhancer
   behind the `HumaniserFilter` gain (§7).
