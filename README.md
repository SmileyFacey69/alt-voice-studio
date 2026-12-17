# SpeechScore / alt-voice-studio

A pure-DSP **Speech-as-Music** synthesis workbench: an explicit speech/music
score, pluggable language & dialect packs, a formant synthesizer, and a unified
26-parameter Humaniser. **No neural TTS models, no speech-generation APIs.**

## Quick start

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

# download + validate the dialect reference samples (writes SOURCES.md)
.venv/bin/python scripts/fetch_samples.py

# run the four 60 s experiments (writes outputs/ and outputs/metrics.json)
.venv/bin/python run_experiments.py

# tests
.venv/bin/python -m pytest
```

The acquisition script uses `yt-dlp` with the ffmpeg binary bundled by
`imageio-ffmpeg`, so no system ffmpeg is required.

## What is here

| Path | Contents |
|---|---|
| `src/speechscore/models.py` | unified score IR + fluent `ScoreBuilder` |
| `src/speechscore/languages/` | language/dialect packs and G2P registry |
| `src/speechscore/voice_analyzer.py` | clean-segment gate, `VoicePreset`, frame analysis |
| `src/speechscore/dsp_synth.py` | glottal/noise/breath sources, formant banks, mixer, singing |
| `src/speechscore/humaniser.py` | 26-param Humaniser, presets, reference fitting, bypass |
| `src/speechscore/metrics.py` | F0 RMSE, MCD, LSD, HNR, code-switch boundary metrics, plots |
| `src/speechscore/streaming.py` | block-based realtime renderer with ducking |
| `scripts/fetch_samples.py` | autonomous sample acquisition + quality gate |
| `scripts/lint_packs.py` | language-pack validator (`--strict`, `--json`) |
| `scripts/generate_golden_g2p.py` | regenerate / verify the golden G2P fixtures |
| `scripts/perceptual_eval.py` | ABX / MOS stimulus generation and scoring |
| `scripts/run_tests_fast.py` | split the test suite into balanced parallel shards |
| `run_experiments.py` | the four 60+ s experiments |
| `packs/golden/` | golden G2P fixtures (word → expected IPA) per language |
| `SOURCES.md` | exact source URLs, licenses and measured sample statistics |
| `SPEC.md` | engine & score specification |
| `EXPERIMENTS.md` | metrics, spectrogram comparisons, honest perceptual critique |
| `BUILD_PLAN.md` | roadmap to a universal, real-time, multi-language engine |
| `CONTRIBUTING_LANGUAGES.md` | how to submit a language or dialect pack |
| `ORCHESTRATION.md` | measured model fleet + parallel workstream plan |
| `docs/PERCEPTUAL_EVAL.md` | how to run and score the perceptual panel |

## Tooling

```bash
# validate every language pack (warnings are errors with --strict)
.venv/bin/python scripts/lint_packs.py --strict

# check the golden G2P fixtures still match the packs
.venv/bin/python scripts/generate_golden_g2p.py --check

# run the test suite in balanced parallel shards
.venv/bin/python scripts/run_tests_fast.py --list
.venv/bin/python scripts/run_tests_fast.py --shard 0 --num-shards 3

# build an objective report + ABX stimuli for a reference/candidate pair
.venv/bin/python scripts/perceptual_eval.py report \
    --reference samples/clean/kaaps.wav \
    --candidate outputs/02_kaaps_60s_humanised.wav \
    --out outputs/perceptual
```

## Example

```python
from speechscore import ScoreBuilder, get_language, synthesize

pack = get_language("af-ZA-kaaps")
score = ScoreBuilder("demo", sample_rate=48000).speaker("s1", preset=preset).phrase("s1", lang=pack.code)
for word in pack.g2p("Djy weet mos hoe ons praat."):
    score.word(word.text, word.phonemes)
audio = synthesize(score.build())   # (n, 2) float32 at 48 kHz
```

## Constraints

Pure DSP only: source-filter synthesis, formant resonators, deterministic
humanisation. The optional sub-5 MB residual texture enhancer is a *planned*
extension described in `BUILD_PLAN.md`, not part of this prototype.
