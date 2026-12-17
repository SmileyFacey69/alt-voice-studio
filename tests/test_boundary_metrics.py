"""Tests for the code-switch boundary and dialect vowel-space metrics (T2).

Signals are synthetic and deterministic: a glottal harmonic source with a smooth
two-formant spectral envelope, which parselmouth's Burg formant tracker recovers
to within ~100 Hz (verified in test_formant_estimator_is_sane).
"""

import numpy as np
import pytest
import soundfile as sf

from speechscore import metrics

SR = 16000


# ---------------------------------------------------------------------------
# synthetic speech helpers
# ---------------------------------------------------------------------------

def _formant_signal(f0: float, f1, f2, n: int, sr: int = SR,
                    bw1: float = 110.0, bw2: float = 170.0, tilt: float = 0.35,
                    seed: int = 0, noise: float = 0.02, amp: float = 1.0) -> np.ndarray:
    """Harmonic glottal source whose envelope peaks at F1/F2.

    ``f1``/``f2`` may be scalars (steady vowel) or per-sample arrays (glide), so
    the source phase is continuous everywhere: this is the "perfectly smooth"
    reference material the boundary metrics are checked against.
    """
    harm = np.arange(1, int((sr / 2 - 100) / f0) + 1)
    freqs = harm * f0
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0.0, 2 * np.pi, len(harm))
    weights = (harm ** -0.3)[None, :]
    a1 = np.broadcast_to(np.asarray(f1, dtype=np.float64), (n,))
    a2 = np.broadcast_to(np.asarray(f2, dtype=np.float64), (n,))
    out = np.zeros(n, dtype=np.float64)
    block = 4096
    for s in range(0, n, block):
        e = min(s + block, n)
        t = np.arange(s, e) / sr
        env = (np.exp(-0.5 * ((freqs[None, :] - a1[s:e, None]) / bw1) ** 2)
               + 0.75 * np.exp(-0.5 * ((freqs[None, :] - a2[s:e, None]) / bw2) ** 2))
        env = env * (freqs[None, :] / 500.0) ** (-tilt) * weights
        sin = np.sin(2 * np.pi * freqs[:, None] * t[None, :] + phase[:, None]).T
        out[s:e] = np.sum(env * sin, axis=1)
    out = out + noise * rng.standard_normal(n) * float(np.max(np.abs(out)) + 1e-12)
    out = out / (np.max(np.abs(out)) + 1e-9)
    return (amp * out).astype(np.float32)


def _vowel(f0: float, f1: float, f2: float, n: int, sr: int = SR, **kw) -> np.ndarray:
    """Steady vowel: constant F1/F2 for the whole duration."""
    return _formant_signal(f0, f1, f2, n, sr, **kw)


def _glissando(f1_from: float, f2_from: float, f1_to: float, f2_to: float,
               dur: float = 1.0, sr: int = SR, f0: float = 120.0, **kw) -> np.ndarray:
    """One continuous vowel glide: formants move linearly, source never breaks."""
    n = int(dur * sr)
    a1 = np.linspace(f1_from, f1_to, n)
    a2 = np.linspace(f2_from, f2_to, n)
    return _formant_signal(f0, a1, a2, n, sr, **kw)


def _splice(f1_a: float, f2_a: float, f1_b: float, f2_b: float,
            dur_a: float = 0.6, dur_b: float = 0.6, sr: int = SR, f0: float = 120.0) -> np.ndarray:
    """Two unrelated vowels hard-spliced at the midpoint (a bad switch)."""
    a = _vowel(f0, f1_a, f2_a, int(dur_a * sr), sr, seed=1)
    b = _vowel(f0, f1_b, f2_b, int(dur_b * sr), sr, seed=2)
    fade = int(0.002 * sr)
    env_a = np.ones(len(a), dtype=np.float32)
    env_a[-fade:] = np.linspace(1.0, 0.0, fade)
    env_b = np.ones(len(b), dtype=np.float32)
    env_b[:fade] = np.linspace(0.0, 1.0, fade)
    return np.concatenate([a * env_a, b * env_b]).astype(np.float32)


def _click(y: np.ndarray, at_s: float, sr: int = SR, amp: float = 0.9) -> np.ndarray:
    """Inject a hard sample-level discontinuity at `at_s`."""
    out = y.copy()
    i = int(at_s * sr)
    out[i:i + 3] += amp
    out[i + 3] -= amp
    return out


def _steady(dur: float = 1.5, sr: int = SR, f0: float = 120.0,
            f1: float = 500.0, f2: float = 1500.0) -> np.ndarray:
    """Steady glottal buzz: no trajectory, so the internal flux stays flat."""
    return _vowel(f0, f1, f2, int(dur * sr), sr, seed=7)


# ---------------------------------------------------------------------------
# sanity of the synthetic material
# ---------------------------------------------------------------------------

def test_formant_estimator_is_sane():
    """The Burg tracker recovers the synthetic envelopes (guards the tests below)."""
    y = _vowel(120.0, 400.0, 2000.0, int(0.5 * SR))
    _, track = metrics._formant_track(y, SR, 0.1, 0.4, n_formants=2, time_step=0.01)
    f1 = float(np.nanmedian(track[0]))
    f2 = float(np.nanmedian(track[1]))
    assert abs(f1 - 400.0) < 120.0
    assert abs(f2 - 2000.0) < 250.0


# ---------------------------------------------------------------------------
# boundary glitch index
# ---------------------------------------------------------------------------

def test_boundary_glitch_index_smooth_is_low():
    y = _glissando(350.0, 900.0, 600.0, 1900.0, dur=1.5)
    value = metrics.boundary_glitch_index(y, SR, [0.5, 0.9])
    assert np.isfinite(value)
    assert value < 0.35


def test_boundary_glitch_index_steady_tone_is_low():
    y = _steady(1.5)
    value = metrics.boundary_glitch_index(y, SR, [0.4, 0.8, 1.2])
    assert np.isfinite(value)
    assert value < 0.2


def test_boundary_glitch_index_rises_with_a_click():
    smooth = _glissando(350.0, 900.0, 600.0, 1900.0, dur=1.5)
    boundary = 0.75
    glitched = _click(smooth, boundary)
    a = metrics.boundary_glitch_index(smooth, SR, [boundary])
    b = metrics.boundary_glitch_index(glitched, SR, [boundary])
    assert b > a
    assert b > 0.8
    detail = metrics._boundary_glitch_detail(glitched, SR, [boundary])
    row = detail["per_boundary"][0]
    # a hard click is far beyond the 95th percentile of internal transitions
    assert row["flux_ratio_p95"] > 2.0
    assert row["flux_ratio_baseline"] > 3.0
    assert row["flux"] > 4.0 * detail["baseline_flux"]


def test_boundary_glitch_index_is_level_invariant():
    y = _glissando(350.0, 900.0, 600.0, 1900.0, dur=1.0)
    a = metrics.boundary_glitch_index(y, SR, [0.5])
    b = metrics.boundary_glitch_index(y * 0.25, SR, [0.5])
    assert abs(a - b) < 1e-9


def test_boundary_glitch_index_deterministic():
    y = _glissando(350.0, 900.0, 600.0, 1900.0, dur=1.0)
    first = metrics.boundary_glitch_index(y, SR, [0.3, 0.6])
    second = metrics.boundary_glitch_index(y, SR, [0.3, 0.6])
    assert first == second


def test_boundary_glitch_index_edge_cases():
    y = _steady(0.5)
    assert metrics.boundary_glitch_index(y, SR, []) == 0.0
    # boundaries outside the audio -> NaN, but no crash
    assert np.isnan(metrics.boundary_glitch_index(y, SR, [5.0]))
    # very short audio must not raise
    short = metrics.boundary_glitch_index(np.zeros(64, dtype=np.float32), SR, [0.0])
    assert np.isnan(short) or short == 0.0
    assert metrics.boundary_glitch_index(np.zeros(64, dtype=np.float32), SR, []) == 0.0
    assert metrics.boundary_glitch_index(np.zeros(64, dtype=np.float32), SR, [np.nan]) == 0.0


# ---------------------------------------------------------------------------
# formant continuity
# ---------------------------------------------------------------------------

def test_formant_continuity_smooth_glide_is_small():
    y = _glissando(350.0, 900.0, 600.0, 1900.0, dur=1.5)
    r = metrics.formant_continuity(y, SR, [0.75], window_s=0.03)
    assert r["n_boundaries"] == 1
    row = r["per_boundary"][0]
    assert np.isfinite(row["max_hz_per_ms"])
    assert np.isfinite(row["f1_hz_per_ms"])
    assert np.isfinite(row["f2_hz_per_ms"])
    # a 1.5 s glide over ~1300 Hz of F2 is a couple of Hz per millisecond at most
    assert r["max_hz_per_ms"] < 10.0
    assert r["within_limit"]


def test_formant_continuity_splice_is_large():
    smooth = _glissando(350.0, 900.0, 600.0, 1900.0, dur=1.5)
    spliced = _splice(300.0, 900.0, 700.0, 2400.0, dur_a=0.75, dur_b=0.75)
    assert len(smooth) == len(spliced)
    a = metrics.formant_continuity(smooth, SR, [0.75], window_s=0.03)
    b = metrics.formant_continuity(spliced, SR, [0.75], window_s=0.03)
    assert b["max_hz_per_ms"] > 20.0 * a["max_hz_per_ms"]
    assert b["max_jump_hz"] > 200.0
    row = b["per_boundary"][0]
    # the tracked formants land near the spliced targets (300/900 -> 700/2400)
    assert abs(row["f1_before_hz"] - 300.0) < 200.0
    assert abs(row["f1_after_hz"] - 700.0) < 150.0
    assert abs(row["f2_before_hz"] - 900.0) < 250.0
    assert abs(row["f2_after_hz"] - 2400.0) < 300.0
    # over a tighter window the hard splice blows the continuity limit
    tight = metrics.formant_continuity(spliced, SR, [0.75], window_s=0.02)
    assert not tight["within_limit"]
    assert tight["max_hz_per_ms"] > metrics.FORMANT_LIMIT_HZ_PER_MS


def test_formant_continuity_reports_hz_per_ms_and_max():
    # two hard splices: at 0.6 s and at 1.2 s
    spliced = np.concatenate([
        _splice(300.0, 900.0, 500.0, 1500.0, dur_a=0.6, dur_b=0.6),
        _splice(700.0, 2400.0, 350.0, 1100.0, dur_a=0.6, dur_b=0.6),
    ])
    bounds = [0.6, 1.2]
    r = metrics.formant_continuity(spliced, SR, bounds, window_s=0.03)
    assert r["n_boundaries"] == 2
    assert "max_hz_per_ms" in r and "max_jump_hz" in r and "median_hz_per_ms" in r
    assert "limit_hz_per_ms" in r and "within_limit" in r
    for row in r["per_boundary"]:
        assert "f1_before_hz" in row and "f1_after_hz" in row
        assert "delta_f1_hz" in row and "f1_hz_per_ms" in row
        assert "f2_hz_per_ms" in row and "max_hz_per_ms" in row
        assert np.isfinite(row["max_hz_per_ms"])
    assert np.isfinite(r["max_hz_per_ms"])
    assert r["median_hz_per_ms"] <= r["max_hz_per_ms"]


def test_formant_continuity_edge_cases():
    y = _steady(0.6)
    r = metrics.formant_continuity(y, SR, [])
    assert r["n_boundaries"] == 0
    assert r["within_limit"]
    assert np.isnan(r["max_hz_per_ms"])
    # boundary without enough context is skipped, not fatal
    r2 = metrics.formant_continuity(y, SR, [0.0], context_s=0.08)
    assert r2["n_boundaries"] == 0
    r3 = metrics.formant_continuity(np.zeros(320, dtype=np.float32), SR, [0.0])
    assert r3["n_boundaries"] == 0


# ---------------------------------------------------------------------------
# F0 continuity
# ---------------------------------------------------------------------------

def test_f0_continuity_smooth_and_jump():
    t = np.arange(int(1.0 * SR)) / SR
    smooth = (0.4 * np.sin(2 * np.pi * 120.0 * t)).astype(np.float32)
    r = metrics.f0_continuity(smooth, SR, [0.5])
    assert r["n_boundaries"] == 1
    assert abs(r["per_boundary"][0]["jump_cents"]) < 25.0
    assert r["within_limit"]

    # an octave step at the boundary
    n = len(t)
    half = n // 2
    stepped = np.concatenate([
        (0.4 * np.sin(2 * np.pi * 120.0 * t[:half])).astype(np.float32),
        (0.4 * np.sin(2 * np.pi * 240.0 * t[half:])).astype(np.float32),
    ])
    r2 = metrics.f0_continuity(stepped, SR, [0.5])
    assert abs(r2["per_boundary"][0]["jump_cents"]) > 800.0
    assert not r2["within_limit"]
    # edge cases
    assert metrics.f0_continuity(smooth, SR, [])["n_boundaries"] == 0
    assert np.isnan(metrics.f0_continuity(np.zeros(200, dtype=np.float32), SR, [0.0])["max_jump_cents"])


# ---------------------------------------------------------------------------
# vowel space
# ---------------------------------------------------------------------------

DEFAULT_VOWELS = [(300.0, 2200.0), (450.0, 1900.0), (700.0, 1200.0), (350.0, 900.0)]


def _vowel_corpus(targets=DEFAULT_VOWELS, sr: int = SR, f0: float = 120.0,
                  dur: float = 0.35) -> np.ndarray:
    """Steady vowels concatenated with short fades (a mini vowel inventory)."""
    fade = int(0.01 * sr)
    chunks = []
    for i, (f1, f2) in enumerate(targets):
        seg = _vowel(f0, f1, f2, int(dur * sr), sr, seed=10 + i)
        env = np.ones(len(seg), dtype=np.float32)
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
        chunks.append(seg * env)
    return np.concatenate(chunks).astype(np.float32)


def test_vowel_space_clusters_and_hull():
    y = _vowel_corpus()
    vs = metrics.vowel_space(y, SR, k=4, max_seconds=5.0)
    assert vs["n_vowel_frames"] > 20
    assert vs["n_clusters"] == 4
    assert len(vs["points_hz"]) == 4
    assert sum(vs["sizes"]) == vs["n_vowel_frames"]
    assert np.isfinite(vs["hull_area_hz2"]) and vs["hull_area_hz2"] > 0.0
    lo1, hi1 = vs["f1_range_hz"]
    lo2, hi2 = vs["f2_range_hz"]
    assert 0 < lo1 <= hi1 < SR / 2
    assert 0 < lo2 <= hi2 < SR / 2
    # the recovered vowel points sit near the synthetic targets
    pts = np.array(vs["points_hz"])
    for f1_t, f2_t in [(300.0, 2200.0), (450.0, 1900.0), (700.0, 1200.0), (350.0, 900.0)]:
        d = np.sqrt(np.sum((pts - np.array([f1_t, f2_t])) ** 2, axis=1))
        assert d.min() < 250.0


def test_vowel_space_deterministic():
    y = _vowel_corpus()
    a = metrics.vowel_space(y, SR, k=4, max_seconds=5.0)
    b = metrics.vowel_space(y, SR, k=4, max_seconds=5.0)
    assert a["points_hz"] == b["points_hz"]
    assert a["hull_area_hz2"] == b["hull_area_hz2"]


def test_vowel_space_edge_cases():
    empty = metrics.vowel_space(np.zeros(int(0.5 * SR), dtype=np.float32), SR)
    assert empty["n_vowel_frames"] == 0
    assert empty["hull_area_hz2"] == 0.0
    assert empty["points_hz"] == []
    # silence-only and too-short inputs must not raise
    tiny = metrics.vowel_space(np.zeros(100, dtype=np.float32), SR)
    assert tiny["n_clusters"] == 0
    single = metrics.vowel_space(_steady(0.4), SR, k=3, max_seconds=1.0)
    assert np.isfinite(single["hull_area_hz2"])


def test_vowel_space_hull_grows_with_the_space():
    """A spread-out inventory must give a larger vowel space than a cramped one."""
    narrow = _vowel_corpus([(400.0, 1200.0), (430.0, 1350.0), (460.0, 1500.0)])
    wide = _vowel_corpus([(300.0, 900.0), (500.0, 1700.0), (700.0, 2500.0)])
    a = metrics.vowel_space(narrow, SR, k=3, max_seconds=3.0)
    b = metrics.vowel_space(wide, SR, k=3, max_seconds=3.0)
    assert a["n_clusters"] == 3 and b["n_clusters"] == 3
    assert a["hull_area_hz2"] > 0.0 and b["hull_area_hz2"] > 0.0
    assert b["hull_area_hz2"] > 4.0 * a["hull_area_hz2"]


# ---------------------------------------------------------------------------
# dialect vowel distance
# ---------------------------------------------------------------------------

def test_dialect_vowel_distance_identical_is_zero():
    y = _vowel_corpus()
    vs = metrics.vowel_space(y, SR, k=4, max_seconds=5.0)
    d = metrics.dialect_vowel_distance(vs, vs)
    assert d["n_matched"] == 4
    assert d["mean_hz"] == 0.0
    assert d["median_hz"] == 0.0
    assert d["max_hz"] == 0.0
    assert d["rmse_hz"] == 0.0
    assert d["mean_delta_f1_hz"] == 0.0
    assert d["mean_delta_f2_hz"] == 0.0
    assert not d["hull_areas_differ"]
    assert d["hull_area_ratio"] == 1.0


def test_dialect_vowel_distance_shifted_f2():
    # a clean 1:1 shift of the whole vowel space towards the back (higher F2)
    kaaps = {"points_hz": [[300.0, 900.0], [500.0, 1500.0], [700.0, 2300.0]],
             "hull_area_hz2": 1000.0}
    suiwer = {"points_hz": [[300.0, 1150.0], [500.0, 1750.0], [700.0, 2550.0]],
              "hull_area_hz2": 1000.0}
    d = metrics.dialect_vowel_distance(kaaps, suiwer)
    assert d["n_matched"] == 3
    assert d["mean_hz"] == pytest.approx(250.0, rel=1e-9)
    assert d["median_hz"] == pytest.approx(250.0, rel=1e-9)
    assert d["max_hz"] == pytest.approx(250.0, rel=1e-9)
    assert d["mean_delta_f1_hz"] == pytest.approx(0.0, abs=1e-9)
    assert d["mean_delta_f2_hz"] == pytest.approx(250.0, rel=1e-9)
    assert d["hull_area_diff_hz2"] == 0.0
    assert not d["hull_areas_differ"]
    # a shifted space measured from a real recording is also non-zero
    y = _vowel_corpus()
    vs = metrics.vowel_space(y, SR, k=4, max_seconds=5.0)
    shifted = {**vs, "points_hz": [[f1, f2 + 200.0] for f1, f2 in vs["points_hz"]]}
    d2 = metrics.dialect_vowel_distance(vs, shifted)
    assert d2["n_matched"] == 4
    assert d2["mean_hz"] > 0.0
    assert d2["median_hz"] > 0.0


def test_dialect_vowel_distance_area_mismatch_flagged():
    a = {"points_hz": [[300.0, 900.0], [500.0, 1500.0], [700.0, 2300.0]], "hull_area_hz2": 1000.0}
    b = {"points_hz": [[300.0, 900.0], [500.0, 1500.0], [700.0, 2300.0]], "hull_area_hz2": 2000.0}
    d = metrics.dialect_vowel_distance(a, b)
    assert d["hull_areas_differ"]
    assert d["hull_area_ratio"] == pytest.approx(2.0)
    b2 = {**b, "hull_area_hz2": 1050.0}
    assert not metrics.dialect_vowel_distance(a, b2)["hull_areas_differ"]


def test_dialect_vowel_distance_edge_cases():
    empty = {"points_hz": [], "hull_area_hz2": 0.0}
    full = {"points_hz": [[300.0, 900.0], [500.0, 1500.0]], "hull_area_hz2": 0.0}
    d = metrics.dialect_vowel_distance(empty, full)
    assert d["n_matched"] == 0
    assert np.isnan(d["mean_hz"])
    # points too far apart to match
    far = {"points_hz": [[3000.0, 6000.0]], "hull_area_hz2": 0.0}
    d2 = metrics.dialect_vowel_distance(full, far, max_match_hz=100.0)
    assert d2["n_matched"] == 0


# ---------------------------------------------------------------------------
# code-switch report
# ---------------------------------------------------------------------------

def test_code_switch_report_keys(tmp_path):
    smooth = _glissando(350.0, 900.0, 600.0, 1900.0, dur=1.5)
    glitched = _click(smooth, 0.75)
    ref_p = tmp_path / "ref.wav"
    est_p = tmp_path / "est.wav"
    sf.write(str(ref_p), smooth, SR)
    sf.write(str(est_p), glitched, SR)

    r = metrics.code_switch_report(ref_p, est_p, SR, [0.75])
    for key in ("sr", "duration_s", "n_boundaries", "boundary_glitch_index",
                "reference_boundary_glitch_index", "glitch_baseline_flux",
                "glitch_p95_internal_flux", "formant_continuity", "f0_continuity",
                "per_boundary", "glitch_pass", "formant_pass", "f0_pass",
                "acceptance_pass"):
        assert key in r, key
    assert r["sr"] == SR
    assert r["n_boundaries"] == 1
    for key in ("boundary_glitch_index", "reference_boundary_glitch_index",
                "glitch_baseline_flux", "glitch_p95_internal_flux", "duration_s"):
        assert np.isfinite(r[key]), key
    row = r["per_boundary"][0]
    for key in ("time_s", "glitch_index", "glitch_flux_ratio_p95", "glitch_flux_ratio_baseline",
                "f1_hz_per_ms", "f2_hz_per_ms", "max_hz_per_ms", "max_jump_hz",
                "f0_jump_cents", "energy_jump_db"):
        assert key in row, key
        assert np.isfinite(row[key]), key
    assert r["formant_continuity"]["n_boundaries"] == 1
    assert r["f0_continuity"]["n_boundaries"] == 1
    # the click render must fail the flux gate and score worse than the reference
    assert not r["glitch_pass"]
    assert r["boundary_glitch_index"] > r["reference_boundary_glitch_index"]
    assert not r["acceptance_pass"]


def test_code_switch_report_smooth_passes(tmp_path):
    smooth = _glissando(350.0, 900.0, 600.0, 1900.0, dur=1.5)
    p = tmp_path / "smooth.wav"
    sf.write(str(p), smooth, SR)
    r = metrics.code_switch_report(p, p, SR, [0.4, 0.75, 1.1])
    assert r["n_boundaries"] == 3
    assert len(r["per_boundary"]) == 3
    assert r["glitch_pass"]
    assert r["boundary_glitch_index"] < 0.35
    assert r["formant_pass"]
    assert all(np.isfinite(row["glitch_flux_ratio_p95"]) for row in r["per_boundary"])
    assert all(row["glitch_flux_ratio_p95"] <= 1.0 for row in r["per_boundary"])


def test_switch_stress_ten_boundaries():
    """BUILD_PLAN 4.6: a 10-switch stress clip must not break any metric."""
    y = _glissando(350.0, 900.0, 600.0, 1900.0, dur=10.0)
    bounds = list(np.linspace(0.5, 9.5, 10))
    glitch = metrics.boundary_glitch_index(y, SR, bounds)
    form = metrics.formant_continuity(y, SR, bounds)
    f0 = metrics.f0_continuity(y, SR, bounds)
    assert np.isfinite(glitch) and 0.0 <= glitch <= 1.0
    assert form["n_boundaries"] == 10 and len(form["per_boundary"]) == 10
    assert f0["n_boundaries"] == 10 and len(f0["per_boundary"]) == 10
    assert all(np.isfinite(row["max_hz_per_ms"]) for row in form["per_boundary"])


def test_code_switch_report_empty_boundaries(tmp_path):
    y = _steady(0.6)
    p = tmp_path / "a.wav"
    sf.write(str(p), y, SR)
    r = metrics.code_switch_report(p, p, SR, [])
    assert r["n_boundaries"] == 0
    assert r["per_boundary"] == []
    assert r["boundary_glitch_index"] == 0.0
    assert r["acceptance_pass"]
    assert r["formant_continuity"]["n_boundaries"] == 0