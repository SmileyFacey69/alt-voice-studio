# Contributing a Language or Dialect Pack

SpeechScore languages are data, not code. A pack is one YAML file in
`src/speechscore/languages/` describing phonology, grapheme-to-phoneme rules,
prosody and (for dialects) the overlay on a parent language.

## 1. Choose the right kind of pack

| You are adding | `kind` | `parent` |
|---|---|---|
| A new language | `language` | `null` |
| A regional/social dialect of an existing language | `dialect` | the base pack `code` |
| A register/accent variant (e.g. singing diction) | `dialect` | the base pack `code` |

One file per pack, named `<language>_<variant>.yaml` (e.g. `af_kaaps.yaml`).
The `code` field must be unique and BCP-47-like (`af-ZA`, `af-ZA-kaaps`,
`xh-ZA`).

## 2. Minimum viable pack

```yaml
code: xx-ZZ
name: Example
kind: language
parent: null
script: Latin
fallback_phoneme: ə
stress_system: initial      # or penultimate
tonal: false

prosody:
  pitch_range_st: 10
  declination_st: -2
  rate_syllables_per_s: 4.5
  stress_duration_factor: 1.3

classes:
  vowel: [a, e, i, o, u]
  plosive: [p, t, k]

phonemes:
  a: {type: vowel, formants: [730, 1250, 2500, 3300, 4200],
      bandwidths: [90, 110, 160, 220, 280], duration_ms: 95}
  p: {type: plosive, formants: [500, 1500, 2500],
      bandwidths: [120, 160, 220], duration_ms: 75, closure_ms: 45}

graphemes:
  - ["a", "a"]
  - ["p", "p"]
```

Every phoneme listed in `graphemes` should exist in `phonemes`; unknown IPA
falls back to the `*` spec (or a generic consonant), so define `*` if your
inventory is intentionally partial.

## 3. Phoneme fields

| Field | Applies to | Meaning |
|---|---|---|
| `type` | all | `vowel`, `diphthong`, `consonant`, `plosive`, `fricative`, `affricate`, `nasal`, `approximant`, `liquid`, `trill`, `tap`, `click` |
| `formants` | all | F1–F5 targets in Hz (neutral adult male reference) |
| `bandwidths` | all | resonator bandwidths in Hz |
| `duration_ms` | all | intrinsic duration |
| `overlap_in_ms` / `overlap_out_ms` | all | optional coarticulation windows |
| `voiced` | consonants | whether the source is voiced |
| `nasal` | all | adds the nasal pole |
| `closure_ms` | plosives | closure before the burst |
| `aspiration` | fricatives | breath-like /h/ excitation |
| `click_kind` | clicks | `dental`, `lateral`, `alveolar`, `palatal` |
| `tone` | vowels | explicit `H`/`L` if you do not want automatic tone |

Formant values are scaled at synthesis time by the speaker's
`vocal_tract_scale`, so they should describe a **neutral adult male** tract;
the voice analyzer handles other speakers.

## 4. Grapheme rules

* `graphemes` is a list of `[grapheme, IPA sequence]`. The matcher is greedy
  and longest-first, so `["aa", "ɑː"]` beats `["a", "a"]` automatically.
* The IPA sequence may contain several tokens (`["x", "k s"]`).
* Dialect packs add `graphemes_extra`; child entries override equal parent
  graphemes.
* Text is lowercased and stripped of digits/punctuation before matching. Add
  accented letters explicitly if your orthography uses them.

## 5. Rewrite rules (dialect overlays)

Rules run in inheritance order (root first, then child) and are applied to the
phoneme sequence:

```yaml
rewrite_rules:
  - {match: y, replace: i, note: "unrounding"}
  - {match: eː, replace: "i ə", note: "diphthongisation (multi-token)"}
  - {match: t, word_final: true, replace: "", note: "coda deletion"}
  - {match: d, prev_class: vowel, next_class: vowel, replace: ɾ, note: "intervocalic tap"}
```

Available context predicates: `prev`, `next` (exact IPA), `prev_class`,
`next_class` (a name from `classes`), `word_initial`, `word_final`. An empty
`replace` deletes the phoneme. `phoneme_overrides` lets a dialect change formant
targets without duplicating the inventory:

```yaml
phoneme_overrides:
  r: {formants: [400, 1400, 2400, 3200], duration_ms: 70}
```

`vowel_shift` is a documentation/warping table (`[[from, to], ...]`) exposed via
`pack.warp_vowel()`; it is used by reports and the planned vowel-space warp
matrix in BUILD_PLAN.md.

## 6. Prosody

| Key | Meaning |
|---|---|
| `pitch_range_st` | expressive range used by intonation |
| `declination_st` | fall across a phrase |
| `rate_syllables_per_s` | reference rate |
| `stress_duration_factor` | lengthening of stressed vowels |
| `stressed_pitch_lift_st` | accent pitch lift |
| `final_lengthening` | phrase-final lengthening |
| `boundary_pause_ms` | default pause |
| `question_rise_st` | rise for question-tagged phrases |

## 7. Validate your pack

```bash
# run the language tests + a quick G2P dump
.venv/bin/python -m pytest tests/test_languages.py -q
PYTHONPATH=src .venv/bin/python - <<'EOF'
from speechscore.languages import LanguageRegistry
reg = LanguageRegistry()
pack = reg.get("xx-ZZ")
for w in pack.g2p("your example sentence"):
    print(w.text, [p.ipa for p in w.phonemes])
print(pack.describe())
EOF
```

Checklist before opening a PR:

- [ ] unique `code`, correct `parent`
- [ ] every grapheme output exists in `phonemes` (or a `*` fallback is defined)
- [ ] `classes` cover every class referenced by rules
- [ ] G2P demo sentence produces sensible IPA and durations > 0
- [ ] dialect packs inherit (do **not** copy the parent inventory)
- [ ] prosody values are within human ranges (`pitch_range_st` 4–24)
- [ ] a test case added to `tests/test_languages.py` (or a new test file)
- [ ] `.venv/bin/python -m pytest` passes
- [ ] sources for phonological claims are cited in the pack's `metadata`

## 8. Data, ethics and review

* Phonological descriptions should cite published sources or community
  documentation in `metadata.sources`.
* Recordings used to tune a pack must be consented, licensed and documented
  (see `SOURCES.md`); do not upload voice data you do not have rights to.
* Dialects are communities, not costumes: describe features neutrally, avoid
  caricature, and prefer review by native speakers.
* No neural model is trained on contributed data by this project.

## 9. What the engine does with your pack

`LanguageRegistry` deep-merges the inheritance chain; `g2p()` produces
`Word`/`Phoneme` objects; `SpeechSynthesizer` reads formants, bandwidths,
durations, type and flags to drive the source models and formant banks. Your
pack therefore works in speech, code-switching, polyphony and singing without
any engine changes.
