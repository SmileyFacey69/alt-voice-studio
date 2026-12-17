import numpy as np
import soundfile as sf

from speechscore import metrics


def _tone(seconds=3.0, sr=16000, f0=180.0):
    t = np.arange(int(seconds * sr)) / sr
    return (0.5 * np.sin(2 * np.pi * f0 * t)).astype(np.float32), sr


def test_duration_and_verification(tmp_path):
    y, sr = _tone(2.0)
    p = tmp_path / "a.wav"
    sf.write(str(p), y, sr)
    assert metrics.audio_duration_s(p) == 2.0
    assert not metrics.verify_min_duration(p, 60.0)
    assert metrics.verify_min_duration(p, 1.0)


def test_f0_rmse_identical():
    f0 = np.array([0, 120, 130, 0, 150], dtype=float)
    r = metrics.f0_rmse(f0, f0)
    assert r["rmse_hz"] == 0
    assert r["rmse_cents"] == 0
    assert r["voiced_frames"] == 3


def test_f0_rmse_octave_tolerance():
    a = np.array([100.0, 100.0])
    b = np.array([200.0, 100.0])
    assert metrics.f0_rmse(a, b)["rmse_hz"] == 0


def test_mcd_identical_is_small():
    y, sr = _tone(2.0)
    v = metrics.mcd(y, y, sr)
    assert v < 1e-6


def test_compare_reference_self():
    import tempfile
    from pathlib import Path

    y, sr = _tone(2.0, 16000)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.wav"
        sf.write(str(p), y, sr)
        m = metrics.compare_reference(p, p, max_seconds=2.0)
    assert m["rmse_hz"] == 0
    assert m["mcd_db"] < 1e-6
    assert abs(m["hnr_delta_db"]) < 1e-6


def test_spectrogram_plot(tmp_path):
    y, sr = _tone(1.0)
    out = metrics.spectrogram_comparison({"a": y, "b": y * 0.5}, sr, tmp_path / "spec.png")
    assert out.exists() and out.stat().st_size > 1000
