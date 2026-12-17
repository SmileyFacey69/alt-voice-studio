import numpy as np
import pytest

from speechscore import (
    AutomationLane,
    AutomationPoint,
    Phoneme,
    ScoreBuilder,
    SpeechSynthesizer,
    SynthConfig,
    VoicePreset,
    synthesize,
)


def test_render_shape_and_content(tiny_score):
    audio = synthesize(tiny_score)
    assert audio.ndim == 2 and audio.shape[1] == 2
    assert audio.dtype == np.float32
    assert np.isfinite(audio).all()
    assert np.max(np.abs(audio)) > 0.05
    expected = int(tiny_score.duration_ms / 1000 * 16000) - 100
    assert len(audio) >= expected


def test_render_is_deterministic(tiny_score):
    a = synthesize(tiny_score)
    b = synthesize(tiny_score)
    assert np.allclose(a, b)


def test_speaker_pan(voice):
    score = (ScoreBuilder(sample_rate=16000)
             .speaker("l", preset=voice, pan=-0.9)
             .phrase("l", at_ms=0).word("a", [Phoneme(ipa="a", duration_ms=300)])
             .build())
    audio = synthesize(score)
    left = np.sqrt(np.mean(audio[:, 0] ** 2))
    right = np.sqrt(np.mean(audio[:, 1] ** 2))
    assert left > right * 2


def test_midi_lane_controls_pitch(voice):
    b = (ScoreBuilder(sample_rate=16000).speaker("s", preset=voice)
         .phrase("s", at_ms=0, tags={"mode": "singing"})
         .word("la", [Phoneme(ipa="a", duration_ms=800, overlap_in_ms=40, overlap_out_ms=40)]))
    b.automate("pitch_midi", [(0, 69.0), (400, 69.0), (800, 69.0)], interpolation="linear")
    score = b.build()
    audio = synthesize(score).mean(axis=1)
    seg = audio[int(0.15 * 16000): int(0.6 * 16000)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1 / 16000)
    band = (freqs > 380) & (freqs < 500)
    peak = freqs[band][np.argmax(spec[band])]
    assert 410 < peak < 470, peak


def test_vibrato_changes_pitch_track(voice):
    def build(depth):
        b = (ScoreBuilder(sample_rate=16000).speaker("s", preset=voice)
             .phrase("s", at_ms=0)
             .word("la", [Phoneme(ipa="a", duration_ms=1200, overlap_in_ms=40, overlap_out_ms=40)]))
        b.automate("vibrato_rate_hz", [(0, 5.5), (1200, 5.5)], interpolation="linear")
        b.automate("vibrato_depth_cents", [(0, depth), (1200, depth)], interpolation="linear")
        return b.build()

    straight = synthesize(build(0.0)).mean(axis=1)
    wobbly = synthesize(build(60.0)).mean(axis=1)
    assert not np.allclose(straight, wobbly)

    from speechscore.metrics import extract_f0

    def vibrato_peak(x):
        f0 = extract_f0(x, 16000)
        f0 = f0[f0 > 0]
        cents = 1200 * np.log2(f0 / np.median(f0))
        spec = np.abs(np.fft.rfft(cents - cents.mean()))
        freqs = np.fft.rfftfreq(len(cents), 0.02)
        band = (freqs > 3) & (freqs < 9)
        if not band.any():
            return 0.0, 0.0
        return float(freqs[band][np.argmax(spec[band])]), float(spec[band].max())

    f_straight, mag_straight = vibrato_peak(straight)
    f_wobbly, mag_wobbly = vibrato_peak(wobbly)
    assert 4.0 < f_wobbly < 7.0, (f_wobbly, f_straight)
    assert mag_wobbly > 2.0 * mag_straight


def test_tract_length_scaling_changes_spectrum():
    def centroid(scale):
        preset = VoicePreset(f0_median_hz=200.0, vocal_tract_scale=scale)
        b = (ScoreBuilder(sample_rate=16000).speaker("s", preset=preset)
             .phrase("s", at_ms=0)
             .word("a", [Phoneme(ipa="a", duration_ms=600, overlap_in_ms=40, overlap_out_ms=40)]))
        y = synthesize(b.build()).mean(axis=1)
        seg = y[int(0.15 * 16000): int(0.5 * 16000)]
        spec = np.abs(np.fft.rfft(seg))
        freqs = np.fft.rfftfreq(len(seg), 1 / 16000)
        return float(np.sum(freqs * spec) / np.sum(spec))

    assert centroid(1.25) > centroid(0.8)


def test_articulation_modes_render(voice):
    for mode in ("modal", "breathy", "creaky", "whisper", "pressed"):
        score = (ScoreBuilder(sample_rate=16000).speaker("s", preset=voice)
                 .phrase("s", at_ms=0)
                 .word("a", [Phoneme(ipa="a", duration_ms=200, articulation=mode)]).build())
        y = synthesize(score)
        assert np.isfinite(y).all()
        assert np.max(np.abs(y)) > 1e-4


def test_config_pitch_mode(voice):
    score = (ScoreBuilder(sample_rate=16000).speaker("s", preset=voice)
             .phrase("s", at_ms=0).word("a", [Phoneme(ipa="a", duration_ms=200)]).build())
    synth = SpeechSynthesizer(score, config=SynthConfig(sample_rate=16000, pitch_mode="musical_midi"))
    y = synth.render()
    assert y.shape[0] >= int(0.2 * 16000)
