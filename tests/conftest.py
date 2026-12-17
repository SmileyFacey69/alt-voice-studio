import numpy as np
import pytest
import soundfile as sf

from speechscore import ScoreBuilder, VoicePreset, get_language


@pytest.fixture
def registry():
    from speechscore.languages import LanguageRegistry

    return LanguageRegistry()


@pytest.fixture
def voice() -> VoicePreset:
    return VoicePreset(id="test", f0_median_hz=180.0, vocal_tract_scale=1.05, jitter_pct=0.2, shimmer_pct=1.0)


@pytest.fixture
def tiny_score(voice) -> "object":
    pack = get_language("af-ZA")
    words = pack.g2p("Hallo wêreld")
    b = (ScoreBuilder("test", sample_rate=16000)
         .speaker("s1", preset=voice)
         .phrase("s1", lang="af-ZA"))
    for w in words:
        b.word(w.text, w.phonemes)
    return b.build()


@pytest.fixture
def speech_wav(tmp_path):
    """A 4-second synthetic speech-like signal: harmonic source + formant-ish shaping."""
    sr = 16000
    t = np.arange(4 * sr) / sr
    f0 = 150 + 10 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = sum(np.sin(k * phase) / k for k in range(1, 12))
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 1.3 * t) ** 2
    sig = sig * env + 0.01 * np.random.default_rng(0).standard_normal(len(t))
    sig /= np.max(np.abs(sig)) + 1e-9
    path = tmp_path / "speech.wav"
    sf.write(str(path), sig.astype(np.float32), sr)
    return path
