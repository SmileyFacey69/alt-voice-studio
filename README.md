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
| `src/speechscore/metrics.py` | F0 RMSE, MCD, LSD, HNR, plots |
| `scripts/fetch_samples.py` | autonomous sample acquisition + quality gate |
| `run_experiments.py` | the four 60+ s experiments |
| `SOURCES.md` | exact source URLs, licenses and measured sample statistics |
| `SPEC.md` | engine & score specification |
| `EXPERIMENTS.md` | metrics, spectrogram comparisons, honest perceptual critique |
| `BUILD_PLAN.md` | roadmap to a universal, real-time, multi-language engine |
| `CONTRIBUTING_LANGUAGES.md` | how to submit a language or dialect pack |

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
