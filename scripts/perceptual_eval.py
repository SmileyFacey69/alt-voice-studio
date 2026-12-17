"""Perceptual evaluation harness for speech synthesis.

Implements ABX, MOS, and dialect discrimination panels with reproducible
stimuli, deterministic scoring, and bootstrap confidence intervals.

See also: docs/PERCEPTUAL_EVAL.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure the src package is importable when running as a script
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import soundfile as sf
from scipy.stats import binomtest

from speechscore import metrics

# ---------------------------------------------------------------------------
# Utility: content-derived filename hash
# ---------------------------------------------------------------------------


def _content_hash(y: np.ndarray, sr: int, length: int = 12) -> str:
    """Short deterministic hash of audio content for filenames."""
    seg = y[: min(len(y), sr // 4)]  # first 0.25 s
    h = hashlib.sha256()
    h.update(seg.astype(np.float32).tobytes())
    h.update(str(sr).encode())
    return h.hexdigest()[:length]


def _rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(y ** 2)))


# ---------------------------------------------------------------------------
# Loudness normalization: match RMS across a set of signals
# ---------------------------------------------------------------------------

def normalize_rms(
    signals: dict[str, np.ndarray], sr: int, target_rms: float | None = None
) -> dict[str, np.ndarray]:
    """Scale each signal so its RMS matches the common target (or mean RMS)."""
    rmses = {name: _rms(y) for name, y in signals.items()}
    if target_rms is None:
        target_rms = float(np.mean(list(rmses.values())))
    out = {}
    for name, y in signals.items():
        r = rmses[name]
        if r == 0:
            out[name] = y
        else:
            out[name] = y * (target_rms / r)
    return out


# ---------------------------------------------------------------------------
# Stimulus generation
# ---------------------------------------------------------------------------


def _write_wav(path: Path, y: np.ndarray, sr: int) -> None:
    """Write a float32 WAV file (mono, 16kHz)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y.astype(np.float32), sr, subtype="FLOAT")


# ---------------------------------------------------------------------------
# build_abx_stimuli
# ---------------------------------------------------------------------------


def build_abx_stimuli(
    reference: np.ndarray,
    candidate: np.ndarray,
    sr: int,
    *,
    n_trials: int = 24,
    seed: int | None = None,
    max_duration: float | None = None,
) -> dict:
    """Build an ABX discrimination stimulus set.

    Parameters
    ----------
    reference : np.ndarray
        Reference audio (float32, mono, sr Hz).
    candidate : np.ndarray
        Candidate audio (float32, mono, sr Hz).
    sr : int
        Sample rate.
    n_trials : int
        Number of ABX trials to generate.
    seed : int | None
        Random seed for reproducibility.

    Returns
    -------
    dict manifest with keys:
        - "design": "abx"
        - "sr": sample rate
        - "seed": the seed used
        - "n_trials": number of trials
        - "trials": list of trial dicts, each with:
            - "trial_id": str
            - "stimulus_A": path to WAV file (A = reference)
            - "stimulus_B": path to WAV file (B = candidate)
            - "stimulus_X": path to WAV file (X is A or B)
            - "x_is_A": bool (whether X equals A in this trial)
            - "rng_state": int captured seed for reproducibility
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    # Trim both to the same duration
    n_frames = min(len(reference), len(candidate))
    if max_duration is not None:
        n_frames = min(n_frames, int(max_duration * sr))
    ref = reference[:n_frames].astype(np.float32)
    cand = candidate[:n_frames].astype(np.float32)

    # Loudness-normalize both to the same RMS so the test isn't confounded by level
    ref, cand = normalize_rms({"ref": ref, "cand": cand}, sr).values()

    # Create deterministic filenames
    ref_hash = _content_hash(ref, sr)
    cand_hash = _content_hash(cand, sr)

    trials = []
    for t in range(n_trials):
        # Randomly decide whether X is A or B
        x_is_a = bool(rng.integers(0, 2))

        trial = {
            "trial_id": f"abx_{t:03d}",
            "stimulus_A": f"abx_ref_{ref_hash}.wav",
            "stimulus_B": f"abx_cand_{cand_hash}.wav",
            "stimulus_X": f"abx_X_{'A' if x_is_a else 'B'}_{t:03d}.wav",
            "x_is_A": x_is_a,
            "rng_state": int(seed) if seed is not None else "random",
        }
        trials.append(trial)

    manifest = {
        "design": "abx",
        "sr": sr,
        "seed": seed if seed is not None else "random",
        "n_trials": n_trials,
        "trials": trials,
    }
    return manifest


# ---------------------------------------------------------------------------
# build_mos_stimuli
# ---------------------------------------------------------------------------


def build_mos_stimuli(
    audios: dict[str, np.ndarray],
    sr: int,
    *,
    n_stimuli: int = 10,
    seed: int | None = None,
) -> dict:
    """Build MOS stimulus set from a dict of named audio signals.

    Parameters
    ----------
    audios : dict[str, np.ndarray]
        Mapping of label -> audio time series (float32, mono, sr Hz).
    sr : int
        Sample rate.
    n_stimuli : int
        Number of stimuli to present (selected randomly from ``audios``).
    seed : int | None
        Random seed for reproducibility.

    Returns
    -------
    dict manifest with keys:
        - "design": "mos"
        - "sr": sample rate
        - "seed": the seed used
        - "n_stimuli": number of stimuli
        - "stimuli": list of stimulus dicts, each with:
            - "stimulus_id": str
            - "filename": WAV filename (content-derived hash)
            - "label": the original label from ``audios``
            - "presentation_order": int (1 = first presented, etc.)
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    # Normalize all inputs to common RMS
    all_signals = normalize_rms(audios, sr)

    # Select n_stimuli unique labels
    labels = list(all_signals.keys())
    if n_stimuli > len(labels):
        n_stimuli = len(labels)
    selected = rng.choice(labels, size=n_stimuli, replace=False).tolist()

    stimulus_manifests = []
    for idx, label in enumerate(selected):
        y = all_signals[label]
        hash_str = _content_hash(y, sr)
        filename = f"mos_{label}_{hash_str}.wav"

        stimulus_manifests.append(
            {
                "stimulus_id": f"mos_{label}_{idx}",
                "filename": filename,
                "label": label,
                "presentation_order": idx + 1,
            }
        )

    # Shuffle presentation order using the seeded RNG
    presentation_order = list(range(n_stimuli))
    rng.shuffle(presentation_order)

    # Re-assign presentation_order based on shuffled indices
    reordered = [None] * n_stimuli
    for i, shuffled_idx in enumerate(presentation_order):
        reordered[shuffled_idx] = i + 1

    for i, stim in enumerate(stimulus_manifests):
        stim["presentation_order"] = reordered[i]

    manifest = {
        "design": "mos",
        "sr": sr,
        "seed": seed if seed is not None else "random",
        "n_stimuli": n_stimuli,
        "stimuli": stimulus_manifests,
    }
    return manifest


# ---------------------------------------------------------------------------
# build_dialect_abx_stimuli
# ---------------------------------------------------------------------------


def build_dialect_abx_stimuli(
    reference_kaaps: np.ndarray,
    reference_suiwer: np.ndarray,
    estimate_kaaps: np.ndarray | None = None,
    estimate_suiwer: np.ndarray | None = None,
    *,
    n_trials: int = 30,
    seed: int | None = None,
    max_duration: float | None = None,
) -> dict:
    """Build Kaaps-vs-Suiwer ABX discrimination stimuli.

    Parameters
    ----------
    reference_kaaps : np.ndarray
        Native Kaaps reference audio.
    reference_suiwer : np.ndarray
        Native Suiwer reference audio.
    estimate_kaaps : np.ndarray | None
        Synthesized Kaaps estimate (if available).
    estimate_suiwer : np.ndarray | None
        Synthesized Suiwer estimate (if available).
    n_trials : int
        Number of ABX trials.
    seed : int | None
        Random seed.

    Returns
    -------
    dict manifest with trials for dialect discrimination.
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    # Determine audio pairs to compare
    pairs = []
    if estimate_kaaps is not None and estimate_suiwer is not None:
        a = estimate_kaaps.astype(np.float32)
        b = estimate_suiwer.astype(np.float32)
        pairs.append(("estimate_kaaps", "estimate_suiwer", a, b))
        a2 = reference_kaaps.astype(np.float32)
        b2 = reference_suiwer.astype(np.float32)
        pairs.append(("reference_kaaps", "reference_suiwer", a2, b2))
    else:
        a = reference_kaaps.astype(np.float32)
        b = reference_suiwer.astype(np.float32)
        pairs = [("reference_kaaps", "reference_suiwer", a, b)]

    # Use the sample rate from the first pair
    sr = 16000  # default analysis sample rate

    # Trim all to same duration
    common_len = min(len(p[2]) for p in pairs)
    if max_duration is not None:
        common_len = min(common_len, int(max_duration * sr))

    # Normalize each pair to common RMS
    norm_pairs = []
    for tag, label, y_a, y_b in pairs:
        y_a = y_a[:common_len]
        y_b = y_b[:common_len]
        y_a, y_b = normalize_rms({"a": y_a, "b": y_b}, sr).values()
        norm_pairs.append((tag, label, y_a, y_b))

    # Build trials
    ref_hash = _content_hash(norm_pairs[0][2], sr)
    cand_hash = _content_hash(norm_pairs[0][3], sr)

    trials = []
    for t in range(n_trials):
        x_is_ref_kaaps = bool(rng.integers(0, 2))  # X is the kaaps-side stimulus

        trial = {
            "trial_id": f"dabx_{t:03d}",
            "stimulus_A": f"dabx_A_{norm_pairs[0][1]}_{ref_hash[:6]}.wav",
            "stimulus_B": f"dabx_B_{norm_pairs[0][1]}_{cand_hash[:6]}.wav",
            "stimulus_X": f"dabx_X_{'KAAPS' if x_is_ref_kaaps else 'SUIWER'}_{ref_hash[:6]}_{cand_hash[:6]}.wav",
            "x_is_A": x_is_ref_kaaps,  # whether X is from the Kaaps side,
            "rng_state": int(seed) if seed is not None else "random",
        }
        trials.append(trial)

    manifest = {
        "design": "dialect_abx",
        "sr": sr,
        "seed": seed if seed is not None else "random",
        "n_trials": n_trials,
        "trials": trials,
    }
    return manifest


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def binomial_ci(k: int, n: int, ci: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson (exact) binomial confidence interval.

    Uses scipy.stats.binomtest.proportion_ci() which gives the exact
    Clopper-Pearson interval based on the beta distribution.

    Parameters
    ----------
    k : int
        Number of successes.
    n : int
        Number of trials.
    ci : float
        Confidence level (default 0.95).

    Returns
    -------
    (lo, hi) : tuple[float, float]
        Confidence interval bounds in [0, 1].
    """
    if n == 0:
        return (0.0, 0.0)
    interval = binomtest(k, n, (1 - ci) / 2).proportion_ci()
    lo = float(interval.low)
    hi = float(interval.high)
    # Clamp to [0, 1] (numerical safety)
    lo = max(0.0, min(1.0, lo))
    hi = max(0.0, min(1.0, hi))
    return (lo, hi)


def score_abx(manifest: dict, responses: dict) -> dict:
    """Score an ABX discrimination test.

    Parameters
    ----------
    manifest : dict
        The stimulus manifest from build_abx_stimuli.
    responses : dict
        Mapping of trial_id -> "A" or "B" indicating which the listener
        judged X to be.

    Returns
    -------
    dict with keys:
        - "pct_correct": float (percentage correct, 0-100)
        - "ci_95_lo": float lower bound of 95% CI
        - "ci_95_hi": float upper bound of 95% CI
        - "n_trials": int
        - "n_correct": int
        - "n_wrong": int
        - "per_condition": dict breakdowns
    """
    trials = manifest["trials"]
    n_trials = len(trials)

    if n_trials == 0:
        return {
            "pct_correct": 0.0,
            "ci_95_lo": 0.0,
            "ci_95_hi": 0.0,
            "n_trials": 0,
            "n_correct": 0,
            "n_wrong": 0,
            "per_condition": {},
        }

    # Count correct responses
    n_correct = 0
    n_wrong = 0
    correct_trials = []
    wrong_trials = []

    for trial in trials:
        trial_id = trial["trial_id"]
        x_is_a = trial["x_is_A"]
        if trial_id not in responses:
            continue
        response = responses[trial_id]
        response_upper = response.strip().upper()
        if response_upper not in ("A", "B"):
            continue
        respondent_chose_A = response_upper == "A"
        # Correct if respondent chose A and X is A, OR respondent chose B and X is B
        is_correct = (respondent_chose_A == x_is_a)
        if is_correct:
            n_correct += 1
            correct_trials.append(trial_id)
        else:
            n_wrong += 1
            wrong_trials.append(trial_id)

    pct_correct = 100.0 * n_correct / n_trials if n_trials > 0 else 0.0
    ci_lo, ci_hi = binomial_ci(n_correct, n_trials, ci=0.95)

    # Per-condition breakdown: by whether X was A or B
    cond_correct = 0
    cond_total = 0
    for trial in trials:
        x_is_a = trial["x_is_A"]
        trial_id = trial["trial_id"]
        if trial_id not in responses:
            continue
        response = responses[trial_id].strip().upper()
        if response not in ("A", "B"):
            continue
        respondent_chose_A = response == "A"
        if (respondent_chose_A == x_is_a):
            cond_correct += 1
        cond_total += 1

    per_condition = {}
    if cond_total > 0:
        p_cond = 100.0 * cond_correct / cond_total
        ci_lo_c, ci_hi_c = binomial_ci(cond_correct, cond_total, ci=0.95)
        per_condition = {
            "pct_correct": p_cond,
            "ci_95_lo": ci_lo_c,
            "ci_95_hi": ci_hi_c,
            "n_correct": cond_correct,
            "n_total": cond_total,
        }

    return {
        "pct_correct": float(pct_correct),
        "ci_95_lo": float(ci_lo),
        "ci_95_hi": float(ci_hi),
        "n_trials": n_trials,
        "n_correct": int(n_correct),
        "n_wrong": int(n_wrong),
        "per_condition": per_condition,
    }


def score_mos(manifest: dict, responses: dict) -> dict:
    """Score an MOS test.

    Parameters
    ----------
    manifest : dict
        The stimulus manifest from build_mos_stimuli.
    responses : dict
        Mapping of stimulus_id -> int rating (1-5).

    Returns
    -------
    dict with keys:
        - "mean_mos": float
        - "std_mos": float
        - "sem_mos": float (standard error of the mean)
        - "ci_95_lo": float lower bound
        - "ci_95_hi": float upper bound
        - "n_stimuli": int
        - "n_ratings": int
    """
    stimuli = manifest["stimuli"]
    n_stimuli = len(stimuli)

    if n_stimuli == 0:
        return {
            "mean_mos": 0.0,
            "std_mos": 0.0,
            "sem_mos": 0.0,
            "ci_95_lo": 0.0,
            "ci_95_hi": 0.0,
            "n_stimuli": 0,
            "n_ratings": 0,
        }

    # Collect ratings; skip stimulus ids not in responses
    ratings = []
    for stim in stimuli:
        sid = stim["stimulus_id"]
        if sid in responses:
            r = responses[sid]
            if isinstance(r, int) and 1 <= r <= 5:
                ratings.append(r)

    n_ratings = len(ratings)
    if n_ratings == 0:
        return {
            "mean_mos": 0.0,
            "std_mos": 0.0,
            "sem_mos": 0.0,
            "ci_95_lo": 0.0,
            "ci_95_hi": 0.0,
            "n_stimuli": n_stimuli,
            "n_ratings": 0,
        }

    ratings = np.array(ratings, dtype=float)
    mean_mos = float(np.mean(ratings))
    std_mos = float(np.std(ratings, ddof=1)) if n_ratings > 1 else 0.0
    sem_mos = float(std_mos / math.sqrt(n_ratings)) if n_ratings > 0 else 0.0

    # 95% CI using t-distribution (small sample)
    from scipy.stats import t as t_dist

    df = n_ratings - 1
    t_val = float(t_dist.ppf(0.975, df))  # two-sided 95% CI
    ci_lo = mean_mos - t_val * sem_mos
    ci_hi = mean_mos + t_val * sem_mos

    # Clamp to [1, 5] scale
    ci_lo = max(1.0, min(5.0, ci_lo))
    ci_hi = max(1.0, min(5.0, ci_hi))

    return {
        "mean_mos": mean_mos,
        "std_mos": std_mos,
        "sem_mos": sem_mos,
        "ci_95_lo": ci_lo,
        "ci_95_hi": ci_hi,
        "n_stimuli": n_stimuli,
        "n_ratings": n_ratings,
    }


def bootstrap_ci(
    values: np.ndarray,
    statistic: str = "mean",
    n_resamples: int = 1000,
    seed: int | None = None,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Seeded bootstrap confidence interval for a statistic.

    Parameters
    ----------
    values : np.ndarray
        1-D array of numeric values.
    statistic : str
        Which statistic to compute: "mean", "median", "std".
    n_resamples : int
        Number of bootstrap resamples.
    seed : int | None
        Seeded RNG for reproducibility.
    ci : float
        Confidence level (default 0.95).

    Returns
    -------
    (lo, hi) : tuple[float, float]
        Bootstrap confidence interval bounds.
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    n = len(values)
    if n == 0:
        return (0.0, 0.0)

    # Collect statistic values over resamples
    stat_vals = np.empty(n_resamples, dtype=float)

    for i in range(n_resamples):
        resample = rng.choice(values, size=n, replace=True)
        if statistic == "mean":
            stat_vals[i] = float(np.mean(resample))
        elif statistic == "median":
            stat_vals[i] = float(np.median(resample))
        elif statistic == "std":
            stat_vals[i] = float(np.std(resample, ddof=1))
        else:
            raise ValueError(f"Unknown statistic: {statistic}")

    # Compute alpha/2 tails
    alpha = 1.0 - ci
    lo = float(np.percentile(stat_vals, (alpha / 2) * 100))
    hi = float(np.percentile(stat_vals, (1 - alpha / 2) * 100))
    return (float(lo), float(hi))


# ---------------------------------------------------------------------------
# Objective companion metrics
# ---------------------------------------------------------------------------


def objective_report(
    reference_wav: str | Path,
    candidate_wav: str | Path,
    sr: int = 16000,
    max_seconds: float = 60.0,
) -> dict[str, Any]:
    """Produce the full objective metric set for a reference vs candidate pair.

    Reuses :func:`speechscore.metrics.compare_reference` and adds an
    ``abx_proxy`` key that counts how many objective metrics exceed their
    "distinguishable" thresholds.

    Parameters
    ----------
    reference_wav : str | Path
        Reference audio WAV path.
    candidate_wav : str | Path
        Candidate audio WAV path.
    sr : int
        Sample rate (default 16000).
    max_seconds : float
        Maximum seconds to analyse.

    Returns
    -------
    dict with keys from compare_reference plus:
        - "abx_proxy": dict mapping metric name -> bool (exceeds threshold)
        - "pass_threshold": bool (whether all metrics are within just-noticeable-difference thresholds)
    """
    base = metrics.compare_reference(reference_wav, candidate_wav, max_seconds=max_seconds)

    # ABX proxy thresholds (just-noticeable-difference approximations from
    # literature; these are indicative, not absolute).
    thresholds = {
        "mcd_db": 6.0,
        "lsd_db": 6.0,
        "rmse_hz": 50.0,
        "rmse_cents": 100.0,
        "hnr_delta_db": 3.0,
    }

    abx_proxy = {}
    for mname, thresh in thresholds.items():
        if mname in base:
            val = base[mname]
            if math.isnan(val):
                abx_proxy[mname] = False
            else:
                abx_proxy[mname] = val > thresh
        else:
            abx_proxy[mname] = False

    # Overall: pass if NONE of the metrics exceed their threshold
    all_within = all(
        not abx_proxy[mname] for mname in thresholds if mname in base
    )
    base["abx_proxy"] = abx_proxy
    base["pass_threshold"] = all_within
    return base


# ---------------------------------------------------------------------------
# ABX proxy (objective only, no humans)
# ---------------------------------------------------------------------------


def abx_proxy(
    reference: np.ndarray,
    candidate: np.ndarray,
    sr: int = 16000,
    max_seconds: float = 60.0,
) -> dict[str, Any]:
    """Objective proxy for "is this pair distinguishable?".

    Computes the full objective metric set on the reference vs candidate
    pair and returns a dict indicating which metrics exceed JND thresholds.

    This is NOT a substitute for a human panel — it is only a proxy indicator.

    Parameters
    ----------
    reference : np.ndarray
        Reference audio (float32, mono, sr Hz).
    candidate : np.ndarray
        Candidate audio (float32, mono, sr Hz).
    sr : int
        Sample rate.
    max_seconds : float

    Returns
    -------
    dict with metric values and ``exceeds`` mapping.
    """
    # Write to temp files so compare_reference can load them
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as rf:
        sf.write(rf.name, reference.astype(np.float32), sr, subtype="FLOAT")
        ref_path = rf.name
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as cf:
        sf.write(cf.name, candidate.astype(np.float32), sr, subtype="FLOAT")
        cand_path = cf.name

    try:
        result = metrics.compare_reference(ref_path, cand_path, max_seconds=max_seconds)
    finally:
        try:
            os.unlink(ref_path)
        except OSError:
            pass
        try:
            os.unlink(cand_path)
        except OSError:
            pass

    # Thresholds same as objective_report
    thresholds = {
        "mcd_db": 6.0,
        "lsd_db": 6.0,
        "rmse_hz": 50.0,
        "rmse_cents": 100.0,
        "hnr_delta_db": 3.0,
    }

    exceeds = {}
    for mname, thresh in thresholds.items():
        if mname in result:
            val = result[mname]
            if math.isnan(val):
                exceeds[mname] = False
            else:
                exceeds[mname] = val > thresh
        else:
            exceeds[mname] = False

    result["exceeds"] = exceeds
    result["proxy_description"] = (
        "Objective proxy for human ABX discrimination.  Does NOT replace "
        "a perceptual panel; only flags when metrics cross approximate JND "
        "thresholds."
    )
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_responses(path: str | Path, n_trials: int | None = None) -> dict:
    """Parse a responses JSON file.

    Expected format:
        {
            "trial_id_0": "A",
            "trial_id_1": "B",
            ...
        }
    or for MOS:
        {
            "stimulus_id_0": 4,
            "stimulus_id_1": 3,
            ...
        }
    Unknown trial ids are ignored and reported on stderr.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    return data


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m speechscore.perceptual_eval`` or ``scripts/perceptual_eval.py``."""
    if argv is None:
        argv = sys.argv[1:]

    parser_sub = argparse.ArgumentParser(
        prog="perceptual_eval", description="Perceptual evaluation harness"
    )
    subparsers = parser_sub.add_subparsers(dest="command", required=True)

    # --- stimuli subcommand ---
    p_stim = subparsers.add_parser("stimuli", help="Build perceptual stimuli")
    p_stim.add_argument("--reference", required=True, help="Path to reference WAV")
    p_stim.add_argument("--candidate", required=True, help="Path to candidate WAV")
    p_stim.add_argument("--out", required=True, help="Output directory for stimuli")
    p_stim.add_argument("--seed", type=int, default=None, help="Random seed")
    p_stim.add_argument("--trials", type=int, default=24, help="Number of ABX trials")

    # --- score subcommand ---
    p_score = subparsers.add_parser("score", help="Score perceptual test results")
    p_score.add_argument("--manifest", required=True, help="Path to manifest JSON")
    p_score.add_argument("--responses", required=True, help="Path to responses JSON")

    # --- objective subcommand ---
    p_obj = subparsers.add_parser("objective", help="Compute objective metrics")
    p_obj.add_argument("--reference", required=True, help="Path to reference WAV")
    p_obj.add_argument("--candidate", required=True, help="Path to candidate WAV")
    p_obj.add_argument("--json", action="store_true", help="Output raw JSON (default: markdown-ish)")

    # --- report subcommand ---
    p_rep = subparsers.add_parser("report", help="Build stimuli + objective metrics + Markdown report")
    p_rep.add_argument("--reference", required=True, help="Path to reference WAV")
    p_rep.add_argument("--candidate", required=True, help="Path to candidate WAV")
    p_rep.add_argument("--out", required=True, help="Output directory")
    p_rep.add_argument("--seed", type=int, default=None, help="Random seed for stimuli")
    p_rep.add_argument("--trials", type=int, default=24, help="Number of ABX trials")

    args = parser_sub.parse_args(argv)

    # ---- stimuli ----
    if args.command == "stimuli":
        ref, sr_ref = sf.read(args.reference, dtype="float32", always_2d=False)
        if isinstance(ref, np.ndarray) and ref.ndim > 1:
            ref = ref.mean(axis=1)
        cand, sr_cand = sf.read(args.candidate, dtype="float32", always_2d=False)
        if isinstance(cand, np.ndarray) and cand.ndim > 1:
            cand = cand.mean(axis=1)

        if sr_ref != sr_cand:
            import librosa

            cand = librosa.resample(cand, orig_sr=sr_cand, target_sr=sr_ref)
            sr = sr_ref
        else:
            sr = sr_ref

        ref = ref.astype(np.float32)
        cand = cand.astype(np.float32)

        # Trim to common length
        n_frames = min(len(ref), len(cand))

        # Build ABX stimuli
        manifest = build_abx_stimuli(
            ref,
            cand,
            sr,
            n_trials=args.trials,
            seed=args.seed,
        )

        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Write base reference and candidate
        ref_path = out_dir / f"abx_ref_{_content_hash(ref, sr)[:12]}.wav"
        cand_path = out_dir / f"abx_cand_{_content_hash(cand, sr)[:12]}.wav"
        _write_wav(ref_path, ref, sr)
        _write_wav(cand_path, cand, sr)

        # For each trial, write X stimulus
        for trial in manifest["trials"]:
            x_is_a = trial["x_is_A"]
            x_audio = ref if x_is_a else cand
            x_label = "A" if x_is_a else "B"
            x_hash = _content_hash(x_audio, sr)
            x_filename = f"abx_X_{x_label}_{trial['trial_id']}_{x_hash[:6]}.wav"
            x_path = out_dir / x_filename
            _write_wav(x_path, x_audio, sr)

        # Write manifest
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        print(
            f"ABX stimuli built: {args.trials} trials, seed={manifest['seed']}, "
            f"output in {out_dir}"
        )
        print(f"  Manifest written to: {manifest_path}")
        for t in manifest["trials"]:
            print(
                f"  {t['trial_id']}: A={t['stimulus_A']}, B={t['stimulus_B']}, "
                f"X={t['stimulus_X']} (X is A={t['x_is_A']})"
            )

        return 0

    # --- score ----
    elif args.command == "score":
        manifest_path = Path(args.manifest)
        responses_path = Path(args.responses)

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        responses = _parse_responses(responses_path, manifest.get("n_trials", 0))

        result = score_abx(manifest, responses)

        # Write result to a JSON file next to the manifest
        result_path = manifest_path.parent / "abx_result.json"
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

        print(f"ABX scoring results:")
        print(f"  pct_correct: {result['pct_correct']:.1f}%")
        print(f"  95% CI: [{result['ci_95_lo']:.1f}%, {result['ci_95_hi']:.1f}%]")
        print(f"  n_trials: {result['n_trials']}")
        print(f"  n_correct: {result['n_correct']}")
        print(f"  n_wrong: {result['n_wrong']}")
        if result["per_condition"]:
            print(f"  per_condition: {result['per_condition']}")

        return 0

    # --- objective ----
    elif args.command == "objective":
        reference = Path(args.reference)
        candidate = Path(args.candidate)

        result = objective_report(reference, candidate)

        if args.json:
            out_path = Path(args.out) / "objective.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result, indent=2))
        else:
            print(f"Objective metrics ({reference} vs {candidate}):")
            for k, v in result.items():
                if k == "abx_proxy":
                    print(f"  {k}:")
                    for mk, mv in v.items():
                        print(f"    {mk}: {mv}")
                else:
                    print(f"  {k}: {v}")

        return 0

    # --- report ----
    elif args.command == "report":
        reference = Path(args.reference)
        candidate = Path(args.candidate)
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1) Objective metrics
        obj = objective_report(reference, candidate)

        # 2) Build stimuli
        ref, sr_ref = sf.read(str(reference), dtype="float32", always_2d=False)
        if isinstance(ref, np.ndarray) and ref.ndim > 1:
            ref = ref.mean(axis=1)
        cand, sr_cand = sf.read(str(candidate), dtype="float32", always_2d=False)
        if isinstance(cand, np.ndarray) and cand.ndim > 1:
            cand = cand.mean(axis=1)

        if sr_ref != sr_cand:
            import librosa

            cand = librosa.resample(cand, orig_sr=sr_cand, target_sr=sr_ref)
            sr = sr_ref
        else:
            sr = sr_ref

        ref = ref.astype(np.float32)
        cand = cand.astype(np.float32)
        n_frames = min(len(ref), len(cand))
        ref = ref[:n_frames]
        cand = cand[:n_frames]

        # Normalize RMS
        ref, cand = normalize_rms({"ref": ref, "cand": cand}, sr).values()

        # Build ABX stimuli
        stim_manifest = build_abx_stimuli(ref, cand, sr, n_trials=args.trials, seed=args.seed)

        stim_dir = out_dir / "stimuli"
        stim_dir.mkdir(parents=True, exist_ok=True)

        # Write base stimuli
        ref_path = stim_dir / f"abx_ref_{_content_hash(ref, sr)[:12]}.wav"
        cand_path = stim_dir / f"abx_cand_{_content_hash(cand, sr)[:12]}.wav"
        _write_wav(ref_path, ref, sr)
        _write_wav(cand_path, cand, sr)

        # Write X stimuli per trial
        for trial in stim_manifest["trials"]:
            x_is_a = trial["x_is_A"]
            x_audio = ref if x_is_a else cand
            x_label = "A" if x_is_a else "B"
            x_hash = _content_hash(x_audio, sr)
            x_filename = f"abx_X_{x_label}_{trial['trial_id']}_{x_hash[:6]}.wav"
            x_path = stim_dir / x_filename
            _write_wav(x_path, x_audio, sr)

        # Write stimulus manifest
        manifest_path = stim_dir / "manifest.json"
        stim_manifest_write = {
            "design": stim_manifest["design"],
            "sr": stim_manifest["sr"],
            "seed": stim_manifest["seed"],
            "n_trials": stim_manifest["n_trials"],
            "trials": stim_manifest["trials"],
        }
        manifest_path.write_text(json.dumps(stim_manifest_write, indent=2), encoding="utf-8")

        # 3) Write Markdown report
        report_path = out_dir / "PERCEPTUAL_EVAL_REPORT.md"

        # Build the exceeds table from abx_proxy
        abx_proxy = obj.get("abx_proxy", {})
        exceeds_lines = []
        for mname, exceeded in abx_proxy.items():
            status = "EXCEEDS JND" if exceeded else "within JND"
            exceeds_lines.append(f"  - **{mname}**: {status} (value={obj.get(mname, 'N/A')})")

        report_lines = [
            f"# Perceptual Evaluation Report",
            f"",
            f"## Stimuli & Panel",
            f"- **Design**: ABX discrimination",
            f"- **Trials**: {stim_manifest['n_trials']}",
            f"- **Reference**: {reference.name}",
            f"- **Candidate**: {candidate.name}",
            f"- **Seed**: {stim_manifest['seed']}",
            f"- **Sample rate**: {sr} Hz",
            f"",
            f"## Objective Metrics",
        ]

        # Objective metric values
        for key in ["mcd_db", "lsd_db", "rmse_hz", "rmse_cents", "hnr_delta_db"]:
            if key in obj:
                report_lines.append(f"- **{key}**: {obj[key]:.2f}")

        report_lines += [
            "",
            f"## ABX Proxy (objective)",
        ]
        if exceeds_lines:
            report_lines.append("The following metrics exceed approximate just-noticeable-difference thresholds:")
            report_lines.extend(exceeds_lines)
        else:
            report_lines.append("No metrics exceed approximate JND thresholds; the objective metrics suggest the pair is not clearly distinguishable.")
        report_lines += [
            "",
            f"## Stimuli",
            f"- Generated under seed `{stim_manifest['seed']}`",
            f"- {stim_manifest['n_trials']} ABX trials with content-derived filenames",
            f"- All stimuli RMS-normalized to equality",
            f"- Manifest: `stimuli/manifest.json`",
            "",
            f"## Scoring",
            f"- Run `python scripts/perceptual_eval.py score --manifest stimuli/manifest.json --responses responses.json` to score panel results.",
            f"- Use `python scripts/perceptual_eval.py mos ...` for MOS panels.",
            f"- Bootstrap CIs are seeded for reproducibility.",
            "",
            f"## Interpretation",
            f"- The human panel is the ground truth for naturalness; the objective "
            f"metrics are ablations (see `abx_proxy` and thresholds).",
            f"- If the panel yields <=25% correct ABX, the synthesis is not reliably "
            f"distinguishable from the reference (gate from BUILD_PLAN {u'\u00b7'} 7.4).",
            f"- Objective metrics above their JND thresholds suggest audible differences, "
            f"but human perception may differ (especially for F0 RMSE and MCD in pure DSP).",
        ]

        report_path.write_text("\n".join(report_lines), encoding="utf-8")

        print(f"Report written to: {report_path}")
        print(f"Objective metrics: {json.dumps(obj, indent=2)}")

        return 0

    print("Unknown command", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
