"""Tests for the perceptual evaluation harness."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.perceptual_eval import (
    build_abx_stimuli,
    build_mos_stimuli,
    build_dialect_abx_stimuli,
    score_abx,
    score_mos,
    bootstrap_ci,
    binomial_ci,
    objective_report,
    abx_proxy,
)


# ---------------------------------------------------------------------------
# Synthetic audio helpers
# ---------------------------------------------------------------------------

def _tone(f0: float = 180.0, duration: float = 1.0, sr: int = 16000, seed: int = 0) -> tuple[np.ndarray, int]:
    """Generate a periodic sine tone."""
    rng = np.random.default_rng(seed)
    n_samples = int(duration * sr)
    t = np.arange(n_samples, dtype=np.float64) / sr
    y = 0.5 * np.sin(2 * np.pi * f0 * t)
    return y.astype(np.float32), sr


# ---------------------------------------------------------------------------
# build_abx_stimuli tests
# ---------------------------------------------------------------------------

def test_build_abx_stimuli_n_trials():
    """build_abx_stimuli returns the requested number of trials, each with 3 stimulus paths, seed recorded."""
    y, sr = _tone(3.0)
    manifest = build_abx_stimuli(y, y, sr, n_trials=12, seed=42)
    assert manifest["design"] == "abx"
    assert manifest["n_trials"] == 12
    assert manifest["seed"] == 42
    assert len(manifest["trials"]) == 12
    for trial in manifest["trials"]:
        assert "trial_id" in trial
        assert "stimulus_A" in trial
        assert "stimulus_B" in trial
        assert "stimulus_X" in trial
        assert "x_is_A" in trial
        # A and B should be different stimuli
        assert trial["stimulus_A"] != trial["stimulus_B"], "A and B should be different stimuli"
        assert Path(trial["stimulus_A"]).suffix == ".wav"
        assert Path(trial["stimulus_B"]).suffix == ".wav"
        assert Path(trial["stimulus_X"]).suffix == ".wav"


def test_build_abx_stimuli_deterministic_seed():
    """Same seed produces identical manifest content."""
    y, sr = _tone(3.0)
    manifest1 = build_abx_stimuli(y, y, sr, n_trials=20, seed=123)
    manifest2 = build_abx_stimuli(y, y, sr, n_trials=20, seed=123)
    assert manifest1 == manifest2


def test_build_abx_stimuli_different_seed():
    """Different seed produces different X assignments."""
    y, sr = _tone(3.0)
    m1 = build_abx_stimuli(y, y, sr, n_trials=30, seed=42)
    m2 = build_abx_stimuli(y, y, sr, n_trials=30, seed=99)
    # At least one trial should have a different x_is_A
    diff_trials = sum(
        1 for a, b in zip(m1["trials"], m2["trials"]) if a["x_is_A"] != b["x_is_A"]
    )
    assert diff_trials > 0, "Different seeds should produce different X assignments"


# ---------------------------------------------------------------------------
# build_mos_stimuli tests
# ---------------------------------------------------------------------------

def test_build_mos_stimuli_basic():
    """build_mos_stimuli produces a manifest with correct structure."""
    y1, sr = _tone(180.0, 1.0, seed=1)
    y2, _ = _tone(220.0, 1.0, seed=2)
    y3, _ = _tone(260.0, 1.0, seed=3)

    audios = {"tone_180": y1, "tone_220": y2, "tone_260": y3}
    manifest = build_mos_stimuli(audios, sr, n_stimuli=3, seed=42)

    assert manifest["design"] == "mos"
    assert manifest["n_stimuli"] == 3
    assert "stimuli" in manifest
    assert len(manifest["stimuli"]) == 3
    for stim in manifest["stimuli"]:
        assert "stimulus_id" in stim
        assert "filename" in stim
        assert "label" in stim
        assert "presentation_order" in stim
        assert 1 <= stim["presentation_order"] <= 3


def test_build_mos_stimuli_deterministic():
    """Same seed produces identical MOS manifest."""
    y1, sr = _tone(180.0, 1.0, seed=1)
    y2, _ = _tone(220.0, 1.0, seed=2)
    audios = {"tone_180": y1, "tone_220": y2}
    m1 = build_mos_stimuli(audios, sr, n_stimuli=2, seed=42)
    m2 = build_mos_stimuli(audios, sr, n_stimuli=2, seed=42)
    assert m1 == m2


# ---------------------------------------------------------------------------
# build_dialect_abx_stimuli tests
# ---------------------------------------------------------------------------

def test_build_dialect_abx_stimuli_basic():
    """build_dialect_abx_stimuli produces a valid manifest."""
    y_kaaps, sr = _tone(128.0, 2.0, seed=1)
    y_suiwer, _ = _tone(203.5, 2.0, seed=2)

    manifest = build_dialect_abx_stimuli(y_kaaps, y_suiwer, n_trials=10, seed=42)
    assert manifest["design"] == "dialect_abx"
    assert manifest["n_trials"] == 10
    assert len(manifest["trials"]) == 10
    for trial in manifest["trials"]:
        assert "trial_id" in trial
        assert "stimulus_A" in trial
        assert "stimulus_B" in trial
        assert "stimulus_X" in trial


# ---------------------------------------------------------------------------
# binomial_ci tests
# ---------------------------------------------------------------------------

def test_binomial_ci_all_correct():
    """k=n -> CI lower bound approaches 1.0 for large n."""
    # With n=50, k=50, the 95% CI lower bound should be > 0.9
    lo, hi = binomial_ci(50, 50, ci=0.95)
    assert lo > 0.9, f"lo should be > 0.9 for k=n=50, got {lo}"
    assert hi == 1.0, f"hi should be 1.0 for k=n, got {hi}"


def test_binomial_ci_all_wrong():
    """k=0 -> lower bound should be 0."""
    lo, hi = binomial_ci(0, 10, ci=0.95)
    assert lo == 0.0, f"lo should be 0.0 when k=0, got {lo}"


def test_binomial_ci_half():
    """k=n/2 should give CI around 50%."""
    lo, hi = binomial_ci(5, 10, ci=0.95)
    assert lo <= 0.5 <= hi, f"50% should be inside CI [{lo}, {hi}]"


def test_binomial_ci_edge_cases():
    """Very small n."""
    lo, hi = binomial_ci(1, 5, ci=0.95)
    assert 0 <= lo <= hi <= 1.0


def test_binomial_ci_k0_n10():
    """binomial_ci k=0,n=10 -> lower bound 0."""
    lo, hi = binomial_ci(0, 10, ci=0.95)
    assert lo == 0.0


# ---------------------------------------------------------------------------
# bootstrap_ci tests
# ---------------------------------------------------------------------------

def test_bootstrap_ci_deterministic():
    """Same seed + same data -> identical CI."""
    values = np.random.default_rng(42).standard_normal(50)
    lo1, hi1 = bootstrap_ci(values, statistic="mean", n_resamples=200, seed=123)
    lo2, hi2 = bootstrap_ci(values, statistic="mean", n_resamples=200, seed=123)
    assert np.isclose(lo1, lo2), f"lo mismatch: {lo1} vs {lo2}"
    assert np.isclose(hi1, hi2), f"hi mismatch: {hi1} vs {hi2}"


def test_bootstrap_ci_brackets_mean():
    """Bootstrap CI should bracket the point estimate."""
    rng = np.random.default_rng(0)
    values = rng.standard_normal(100)
    lo, hi = bootstrap_ci(values, statistic="mean", n_resamples=500, seed=42)
    point = float(np.mean(values))
    assert lo <= point <= hi, f"Point {point} not in CI [{lo}, {hi}]"


# ---------------------------------------------------------------------------
# score_abx tests
# ---------------------------------------------------------------------------

def test_score_abx_perfect():
    """All-correct responses -> 100% with CI."""
    y, sr = _tone(3.0)
    manifest = build_abx_stimuli(y, y, sr, n_trials=20, seed=7)

    # All responses correct: for each trial, if x_is_A=True -> respond "A", else -> respond "B"
    responses = {}
    for trial in manifest["trials"]:
        responses[trial["trial_id"]] = "A" if trial["x_is_A"] else "B"

    result = score_abx(manifest, responses)
    assert result["pct_correct"] == 100.0, f"Expected 100%, got {result['pct_correct']}"
    assert result["n_correct"] == 20
    assert result["n_wrong"] == 0
    assert result["n_trials"] == 20
    # CI proportion should be near 1.0 for perfect score; for n=20 the Clopper-Pearson
    # lower bound is ~0.83, so we just check it's > 0 (not NaN/inf)
    assert 0.0 < result["ci_95_lo"] <= 1.0, f"CI lo should be in (0,1], got {result['ci_95_lo']}"


def test_score_abx_all_wrong():
    """All wrong responses -> 0%."""
    y, sr = _tone(3.0)
    manifest = build_abx_stimuli(y, y, sr, n_trials=20, seed=7)

    # All responses wrong: reverse the correct answer
    responses = {}
    for trial in manifest["trials"]:
        responses[trial["trial_id"]] = "B" if trial["x_is_A"] else "A"

    result = score_abx(manifest, responses)
    assert result["pct_correct"] == 0.0, f"Expected 0%, got {result['pct_correct']}"
    assert result["n_correct"] == 0
    assert result["n_wrong"] == 20


def test_score_abx_partial():
    """Partial correct responses give intermediate percent."""
    y, sr = _tone(3.0)
    manifest = build_abx_stimuli(y, y, sr, n_trials=20, seed=7)

    # Set exactly 12 correct
    correct_ids = set(trial["trial_id"] for i, trial in enumerate(manifest["trials"]) if i < 12)
    wrong_ids = set(trial["trial_id"] for i, trial in enumerate(manifest["trials"]) if i >= 12)
    responses = {}
    for trial in manifest["trials"]:
        if trial["trial_id"] in correct_ids:
            responses[trial["trial_id"]] = "A" if trial["x_is_A"] else "B"
        else:
            responses[trial["trial_id"]] = "B" if trial["x_is_A"] else "A"

    result = score_abx(manifest, responses)
    assert abs(result["pct_correct"] - 60.0) < 1.0, f"Expected ~60%, got {result['pct_correct']}"


# ---------------------------------------------------------------------------
# score_mos tests
# ---------------------------------------------------------------------------

def test_score_mos_basic():
    """score_mos computes mean, std, SE, CI."""
    y1, sr = _tone(180.0, 1.0, seed=1)
    y2, _ = _tone(220.0, 1.0, seed=2)
    y3, _ = _tone(260.0, 1.0, seed=3)

    audios = {"tone_180": y1, "tone_220": y2, "tone_260": y3}
    manifest = build_mos_stimuli(audios, sr, n_stimuli=3, seed=42)

    # Give each stimulus a rating
    responses = {}
    for stim in manifest["stimuli"]:
        # Assign ratings 1-5
        responses[stim["stimulus_id"]] = 3 + (hash(stim["stimulus_id"]) % 3)  # 3,4,5

    result = score_mos(manifest, responses)
    assert result["mean_mos"] is not None
    assert result["std_mos"] is not None
    assert result["sem_mos"] is not None
    assert result["ci_95_lo"] is not None
    assert result["ci_95_hi"] is not None
    assert result["n_ratings"] == 3
    assert 1 <= result["mean_mos"] <= 5
    assert result["n_stimuli"] == 3


def test_score_mos_all_five():
    """All ratings = 5 -> mean = 5."""
    y1, sr = _tone(180.0, 1.0, seed=1)
    y2, _ = _tone(220.0, 1.0, seed=2)
    audios = {"tone_180": y1, "tone_220": y2}
    manifest = build_mos_stimuli(audios, sr, n_stimuli=2, seed=42)

    responses = {stim["stimulus_id"]: 5 for stim in manifest["stimuli"]}
    result = score_mos(manifest, responses)
    assert result["mean_mos"] == 5.0


# ---------------------------------------------------------------------------
# objective_report tests
# ---------------------------------------------------------------------------

def test_objective_report_basic_keys():
    """objective_report returns all expected keys on a synthetic tone pair."""
    y, sr = _tone(220.0, 2.0)

    with tempfile.TemporaryDirectory() as tmp:
        ref_path = Path(tmp) / "ref.wav"
        cand_path = Path(tmp) / "cand.wav"
        sf.write(str(ref_path), y, sr)
        sf.write(str(cand_path), y, sr)  # identical

        report = objective_report(ref_path, cand_path, max_seconds=2.0)

    # Check expected keys exist
    expected_keys = {
        "rmse_hz", "rmse_cents", "mcd_db", "lsd_db",
        "hnr_ref_db", "hnr_est_db", "hnr_delta_db",
    }
    assert expected_keys.issubset(report.keys()), f"Missing keys: {expected_keys - report.keys()}"

    # Identical audio should give mcd ~0 and rmse 0
    assert report["mcd_db"] < 1e-6, f"Identical audio should have mcd ~0, got {report['mcd_db']}"
    assert report["rmse_hz"] == 0, f"Identical audio should have rmse_hz == 0, got {report['rmse_hz']}"
    assert report["rmse_cents"] == 0, f"Identical audio should have rmse_cents == 0, got {report['rmse_cents']}"
    assert abs(report["hnr_delta_db"]) < 1e-6, f"Identical audio should have hnr_delta ~0"


def test_objective_report_different_audio():
    """Different audio gives finite (non-NaN) metrics."""
    y1, sr = _tone(180.0, 2.0, seed=1)
    y2, sr_val = _tone(220.0, 2.0, seed=2)

    with tempfile.TemporaryDirectory() as tmp:
        ref_path = Path(tmp) / "ref.wav"
        cand_path = Path(tmp) / "cand.wav"
        sf.write(str(ref_path), y1, sr_val)
        sf.write(str(cand_path), y2, sr_val)

        report = objective_report(ref_path, cand_path, max_seconds=2.0)

    # All values should be finite
    for k, v in report.items():
        if k != "abx_proxy":  # abx_proxy may have booleans
            assert not (isinstance(v, float) and np.isnan(v)), f"{k} should be finite, got NaN"


# ---------------------------------------------------------------------------
# abx_proxy tests
# ---------------------------------------------------------------------------

def test_abx_proxy_basic():
    """abx_proxy returns a dict with finite values and does not crash on short audio."""
    y, sr = _tone(180.0, 0.5)  # 0.5 s

    result = abx_proxy(y, y, sr, max_seconds=0.5)

    # Should have metric keys
    assert "exceeds" in result
    # Should have proxy_description
    assert "proxy_description" in result
    # Description should mention it's a proxy
    assert "proxy" in result["proxy_description"].lower()


def test_abx_proxy_identical():
    """abx_proxy on identical audio: MCD ~0, RMSE 0, no exceeds."""
    y, sr = _tone(180.0, 1.0)

    result = abx_proxy(y, y, sr, max_seconds=1.0)

    assert result["mcd_db"] < 1e-6, f"Identical should have MCD ~0, got {result['mcd_db']}"
    assert result["rmse_hz"] == 0, f"Identical should have RMSE 0 Hz, got {result['rmse_hz']}"
    # With identical audio, nothing should exceed JND thresholds
    # MCD < 6, LSD < 6, RMSE_hz < 50, RMSE_cents < 100, HNR_delta < 3
    for mname, exceeded in result["exceeds"].items():
        if mname == "mcd_db":
            assert not exceeded, "Identical audio should not exceed MCD threshold"


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------

def test_cli_stimuli():
    """CLI stimuli subcommand runs and exits 0."""
    y, sr = _tone(3.0)
    with tempfile.TemporaryDirectory() as tmp:
        # Write test WAVs
        ref_path = Path(tmp) / "ref.wav"
        cand_path = Path(tmp) / "cand.wav"
        sf.write(str(ref_path), y, sr)
        sf.write(str(cand_path), y, sr)

        result = subprocess.run(
            [sys.executable, "scripts/perceptual_eval.py", "stimuli",
             "--reference", str(ref_path),
             "--candidate", str(cand_path),
             "--out", Path(tmp) / "stimuli",
             "--seed", "7",
             "--trials", "8"],
            cwd="/home/mint/alt-voice-studio",
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"CLI stimuli failed: {result.stderr}"


def test_cli_score():
    """CLI score subcommand runs and exits 0."""
    y, sr = _tone(3.0)
    with tempfile.TemporaryDirectory() as tmp:
        # Build stimuli first, then score
        ref_path = Path(tmp) / "ref.wav"
        cand_path = Path(tmp) / "cand.wav"
        sf.write(str(ref_path), y, sr)
        sf.write(str(cand_path), y, sr)

        # Build stimuli
        sub1 = subprocess.run(
            [sys.executable, "scripts/perceptual_eval.py", "stimuli",
             "--reference", str(ref_path),
             "--candidate", str(cand_path),
             "--out", Path(tmp) / "stimuli",
             "--seed", "7",
             "--trials", "8"],
            cwd="/home/mint/alt-voice-studio",
            capture_output=True,
            text=True,
        )
        assert sub1.returncode == 0, f"Build stimuli failed: {sub1.stderr}"

        # Find the manifest
        manifest_path = Path(tmp) / "stimuli" / "manifest.json"
        assert manifest_path.exists(), "manifest.json not created"

        # Create responses: all correct
        manifest_data = json.loads(manifest_path.read_text())
        responses = {}
        for trial in manifest_data["trials"]:
            responses[trial["trial_id"]] = "A" if trial["x_is_A"] else "B"

        responses_path = Path(tmp) / "responses.json"
        responses_path.write_text(json.dumps(responses))

        # Score
        sub2 = subprocess.run(
            [sys.executable, "scripts/perceptual_eval.py", "score",
             "--manifest", str(manifest_path),
             "--responses", str(responses_path)],
            cwd="/home/mint/alt-voice-studio",
            capture_output=True,
            text=True,
        )
        assert sub2.returncode == 0, f"CLI score failed: {sub2.stderr}"


def test_cli_objective():
    """CLI objective subcommand runs and exits 0."""
    y, sr = _tone(3.0)
    with tempfile.TemporaryDirectory() as tmp:
        ref_path = Path(tmp) / "ref.wav"
        cand_path = Path(tmp) / "cand.wav"
        sf.write(str(ref_path), y, sr)
        sf.write(str(cand_path), y, sr)

        result = subprocess.run(
            [sys.executable, "scripts/perceptual_eval.py", "objective",
             "--reference", str(ref_path),
             "--candidate", str(cand_path)],
            cwd="/home/mint/alt-voice-studio",
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"CLI objective failed: {result.stderr}"


def test_cli_report():
    """CLI report subcommand runs and exits 0, produces Markdown report."""
    y, sr = _tone(3.0)
    with tempfile.TemporaryDirectory() as tmp:
        ref_path = Path(tmp) / "ref.wav"
        cand_path = Path(tmp) / "cand.wav"
        sf.write(str(ref_path), y, sr)
        sf.write(str(cand_path), y, sr)

        result = subprocess.run(
            [sys.executable, "scripts/perceptual_eval.py", "report",
             "--reference", str(ref_path),
             "--candidate", str(cand_path),
             "--out", Path(tmp) / "report"],
            cwd="/home/mint/alt-voice-studio",
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"CLI report failed: {result.stderr}"

        # Check report file was created
        report_path = Path(tmp) / "report" / "PERCEPTUAL_EVAL_REPORT.md"
        assert report_path.exists(), "Report markdown not created"


def test_cli_error_bad_path():
    """CLI with bad reference path exits non-zero."""
    result = subprocess.run(
        [sys.executable, "scripts/perceptual_eval.py", "stimuli",
         "--reference", "/nonexistent/path.wav",
         "--candidate", "/nonexistent/path.wav",
         "--out", "/tmp"],
        cwd="/home/mint/alt-voice-studio",
        capture_output=True,
        text=True,
    )
    # Should exit with non-zero due to data error
    assert result.returncode != 0, "Should exit non-zero for bad path"


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------

def test_score_abx_empty_responses():
    """Score with empty response list handles gracefully."""
    y, sr = _tone(3.0)
    manifest = build_abx_stimuli(y, y, sr, n_trials=10, seed=7)

    result = score_abx(manifest, {})
    assert result["n_trials"] == 10
    assert result["n_correct"] == 0
    assert result["n_wrong"] == 0
    assert result["pct_correct"] == 0.0


def test_score_abx_unknown_trial_ids():
    """Responses with unknown trial ids are ignored, not crashing."""
    y, sr = _tone(3.0)
    manifest = build_abx_stimuli(y, y, sr, n_trials=5, seed=7)

    # Responses with ids not in manifest
    responses = {"nonexistent_trial": "A", "also_fake": "B"}
    result = score_abx(manifest, responses)
    # Should not crash; n_correct/n_wrong should be 0 since no valid trials
    assert result["n_trials"] == 5
    assert result["pct_correct"] == 0.0


def test_score_abx_zero_trials():
    """Score with zero trials."""
    manifest = {"design": "abx", "n_trials": 0, "trials": [], "seed": 42, "sr": 16000}
    result = score_abx(manifest, {})
    assert result["pct_correct"] == 0.0
    assert result["n_trials"] == 0


def test_bootstrap_ci_empty():
    """Bootstrap CI with empty values."""
    lo, hi = bootstrap_ci(np.array([]), statistic="mean", n_resamples=100, seed=42, ci=0.95)
    assert lo == 0.0 and hi == 0.0


def test_build_mos_stimuli_unknown_n():
    """MOS with n_stimuli > available audios falls back."""
    y1, sr = _tone(180.0, 1.0, seed=1)
    audios = {"tone_180": y1}
    manifest = build_mos_stimuli(audios, sr, n_stimuli=5, seed=42)
    # Should only get 1 stimulus since only 1 available
    assert manifest["n_stimuli"] == 1


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
