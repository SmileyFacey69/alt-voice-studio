import numpy as np
import soundfile as sf

from speechscore.voice_analyzer import AnalysisTrack, CleanSegment, VoiceAnalyzer


def _write_speechlike(path, seconds=70.0, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    f0 = 145 + 8 * np.sin(2 * np.pi * 0.4 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = sum(np.sin(k * phase) / k for k in range(1, 10))
    # speech-like syllable envelope with pauses
    env = (0.5 + 0.5 * np.sin(2 * np.pi * 2.2 * t)) ** 2
    env *= (np.sin(2 * np.pi * 0.08 * t) > -0.4)
    sig = sig * env + 0.005 * np.random.default_rng(0).standard_normal(len(t))
    sig /= np.max(np.abs(sig)) + 1e-9
    sf.write(str(path), sig.astype(np.float32), sr)
    return path


def test_select_clean_segment(tmp_path):
    path = _write_speechlike(tmp_path / "long.wav")
    analyzer = VoiceAnalyzer()
    seg = analyzer.select_clean_segment(path, min_duration_s=60.0, min_hnr_db=0.0)
    assert isinstance(seg, CleanSegment)
    assert seg.duration_s >= 59.0
    assert seg.end_s > seg.start_s
    assert "hnr_db" in seg.stats


def test_extract_preset(tmp_path):
    path = _write_speechlike(tmp_path / "long.wav")
    analyzer = VoiceAnalyzer()
    seg = analyzer.select_clean_segment(path, min_duration_s=60.0, min_hnr_db=0.0)
    preset = analyzer.extract_preset(path, seg, speaker_id="x", lang="af-ZA", dialect="standard")
    assert 100 < preset.f0_median_hz < 200
    assert preset.f0_max_hz >= preset.f0_min_hz > 0
    assert len(preset.ltas_bands_db) == 8
    assert 0.5 < preset.vocal_tract_scale < 2.0
    assert preset.speaking_rate_sps > 0


def test_analyze_track_and_roundtrip(tmp_path):
    path = _write_speechlike(tmp_path / "long.wav")
    analyzer = VoiceAnalyzer()
    seg = CleanSegment(0.0, 20.0, 20.0)
    track = analyzer.analyze_track(path, seg, max_duration_s=20.0)
    assert isinstance(track, AnalysisTrack)
    assert len(track.f0_hz) == len(track.intensity_db) == len(track.voiced)
    assert track.formants_hz.shape[0] == 4
    assert track.formants_hz.shape[1] == len(track.f0_hz)
    saved = track.save(tmp_path / "track.npz")
    loaded = AnalysisTrack.load(saved)
    assert np.allclose(loaded.f0_hz, track.f0_hz, equal_nan=True)
    assert loaded.duration_s == track.duration_s
