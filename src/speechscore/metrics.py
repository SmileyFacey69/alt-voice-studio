"""Objective acoustic metrics and comparison plots.

Implemented with classical DSP only:

* F0 RMSE on voiced frames (octave-jump tolerant)
* Mel-Cepstral Distortion (MCD) with DTW alignment
* HNR delta and log-spectral distance
* duration verification (>= 60 s gates)
* code-switch boundary glitch index, formant / F0 continuity (BUILD_PLAN §4.2)
* per-dialect vowel-space (F1/F2) analysis and distance (§3.5)
* side-by-side spectrogram / F0 comparison figures
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Basic I/O
# ---------------------------------------------------------------------------

def load_mono(path: str | Path, sr: int = 16000, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
    y, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if max_seconds is not None:
        y = y[: int(max_seconds * file_sr)]
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return np.ascontiguousarray(y, dtype=np.float32), sr


def audio_duration_s(path: str | Path) -> float:
    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def verify_min_duration(path: str | Path, min_s: float = 60.0) -> bool:
    return audio_duration_s(path) >= min_s


# ---------------------------------------------------------------------------
# F0
# ---------------------------------------------------------------------------

def extract_f0(y: np.ndarray, sr: int, hop_s: float = 0.02,
              pitch_floor: float = 60.0, pitch_ceiling: float = 800.0) -> np.ndarray:
    import parselmouth

    snd = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = snd.to_pitch_ac(time_step=hop_s, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
    return pitch.selected_array["frequency"].astype(np.float64)


def f0_rmse(ref_f0: np.ndarray, est_f0: np.ndarray, octave_tolerance: bool = True) -> dict[str, float]:
    """RMSE in Hz and cents over frames where both tracks are voiced."""
    n = min(len(ref_f0), len(est_f0))
    if n == 0:
        return {"rmse_hz": float("nan"), "rmse_cents": float("nan"), "voiced_frames": 0}
    a, b = ref_f0[:n], est_f0[:n]
    mask = (a > 0) & (b > 0)
    if not mask.any():
        return {"rmse_hz": float("nan"), "rmse_cents": float("nan"), "voiced_frames": 0}
    a, b = a[mask], b[mask]
    if octave_tolerance:
        ratio = b / a
        b = b / np.where(ratio > 1.8, 2.0, 1.0)
        b = b * np.where(ratio < 0.55, 2.0, 1.0)
    cents = 1200.0 * np.log2(b / a)
    return {
        "rmse_hz": float(np.sqrt(np.mean((a - b) ** 2))),
        "rmse_cents": float(np.sqrt(np.mean(cents ** 2))),
        "voiced_frames": int(mask.sum()),
    }


# ---------------------------------------------------------------------------
# Spectral
# ---------------------------------------------------------------------------

def _mfcc(y: np.ndarray, sr: int, n_mfcc: int = 13, hop: int = 512) -> np.ndarray:
    """Natural-log mel cepstrum (SPTK-consistent scale) for MCD."""
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=hop, n_mels=80, power=2.0)
    logS = np.log(np.maximum(S, 1e-10))
    # DCT-II ortho gives cepstral coefficients on a natural-log scale.
    from scipy.fftpack import dct

    m = dct(logS, type=2, axis=0, norm="ortho")[:n_mfcc]
    return m.T  # frames x coefficients


def mcd(ref: np.ndarray, est: np.ndarray, sr: int = 16000, n_mfcc: int = 13) -> float:
    """Mel-Cepstral Distortion in dB with DTW alignment.

    Uses natural-log mel cepstra (not librosa's dB-scaled MFCC) so the
    conventional (10/ln 10)*sqrt(2*sum(d_k^2)) formula yields dB-scale values.
    c0 is excluded (energy). Lower is closer; identical signals give 0.
    Note: pure-DSP formant synthesis vs real speech is expected to be much
    higher than neural-TTS-vs-real benchmarks (typical neural MCD ~5-8 dB).
    """
    hop = 256  # ~16 ms at 16 kHz for frame-level alignment
    a = _mfcc(ref, sr, n_mfcc, hop)
    b = _mfcc(est, sr, n_mfcc, hop)
    # cap DTW cost to keep memory bounded
    max_frames = 3000
    if len(a) > max_frames:
        a = a[:max_frames]
    if len(b) > max_frames:
        b = b[:max_frames]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    path = librosa.sequence.dtw(X=a.T, Y=b.T, metric="euclidean", subseq=False, backtrack=True)[1]
    diffs = a[path[:, 0]] - b[path[:, 1]]
    # standard MCD excludes c0 (frame energy) from the distortion sum
    m = np.sqrt(2.0 * np.sum(diffs[:, 1:] ** 2, axis=1))
    return float(np.mean(m) * (10.0 / np.log(10.0)))


def _match_level(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale two signals to a common RMS so spectral metrics are level-invariant."""
    ra = float(np.sqrt(np.mean(a ** 2))) + 1e-9
    rb = float(np.sqrt(np.mean(b ** 2))) + 1e-9
    target = 0.5 * (ra + rb)
    return a * (target / ra), b * (target / rb)


def log_spectral_distance(ref: np.ndarray, est: np.ndarray, sr: int = 16000, n_fft: int = 1024) -> float:
    ref, est = _match_level(ref, est)

    def _spec(x: np.ndarray) -> np.ndarray:
        S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=n_fft // 2))
        # average log-magnitude spectrum over frames
        return np.mean(20 * np.log10(np.maximum(S, 1e-5)), axis=1)

    a = _spec(ref)
    b = _spec(est)
    n = min(len(a), len(b))
    return float(np.sqrt(np.mean((a[:n] - b[:n]) ** 2)))


def hnr(y: np.ndarray, sr: int = 16000) -> float:
    import parselmouth

    snd = parselmouth.Sound(y, sampling_frequency=sr)
    harm = snd.to_harmonicity(time_step=0.02, minimum_pitch=60.0)
    vals = harm.values[harm.values > -200]
    return float(np.median(vals)) if len(vals) else float("nan")


def loudness_lufs(path: str | Path) -> float:
    import pyloudnorm as pyln

    y, sr = load_mono(path, sr=48000)
    meter = pyln.Meter(sr)
    return float(meter.integrated_loudness(y))


# ---------------------------------------------------------------------------
# Combined comparison
# ---------------------------------------------------------------------------

def compare_reference(reference: str | Path, estimate: str | Path, max_seconds: float = 60.0) -> dict[str, Any]:
    """Compute the full objective metric set between two WAV files."""
    ref, sr = load_mono(reference, sr=16000, max_seconds=max_seconds)
    est, _ = load_mono(estimate, sr=16000, max_seconds=max_seconds)
    n = min(len(ref), len(est), int(max_seconds * sr))
    ref, est = ref[:n], est[:n]
    ref, est = _match_level(ref, est)
    f0_ref = extract_f0(ref, sr)
    f0_est = extract_f0(est, sr)
    result = {
        **f0_rmse(f0_ref, f0_est),
        "mcd_db": mcd(ref, est, sr),
        "lsd_db": log_spectral_distance(ref, est, sr),
        "hnr_ref_db": hnr(ref, sr),
        "hnr_est_db": hnr(est, sr),
    }
    result["hnr_delta_db"] = result["hnr_est_db"] - result["hnr_ref_db"]
    return result


def compare_pair(reference: str | Path, pure_dsp: str | Path, humanised: str | Path) -> dict[str, Any]:
    return {
        "pure_dsp": compare_reference(reference, pure_dsp),
        "humanised": compare_reference(reference, humanised),
    }


# ---------------------------------------------------------------------------
# Code-switch boundary & prosody metrics (BUILD_PLAN 4.2 / 4.3 / 4.6)
# ---------------------------------------------------------------------------
#
# All of these are pure DSP and deterministic. They answer three questions the
# code-switching milestone asks:
#
#   * is a language-switch boundary audibly glitchy?          -> boundary_glitch_index
#   * do formants / F0 jump impossibly at the switch?         -> formant_continuity,
#                                                                f0_continuity
#   * how far apart are two dialects' vowel spaces?           -> vowel_space,
#                                                                dialect_vowel_distance
#
# `code_switch_report` aggregates the first two for the experiment runner.

#: boundary flux >= this multiple of the internal-transition baseline saturates
#: the glitch index at 1.0
GLITCH_SATURATION = 4.0
#: language-independent formant continuity limit (BUILD_PLAN 4.2 item 4).
#: Generous on purpose: fast real coarticulation reaches ~40 Hz/ms, a hard
#: splice of two vowels is far above it.
FORMANT_LIMIT_HZ_PER_MS = 50.0
#: F0 discontinuity limit at a switch, in cents
F0_JUMP_LIMIT_CENTS = 200.0
#: plausible steady-vowel F1 / F2 windows used to pick vowel frames out of a track
VOWEL_F1_RANGE_HZ = (200.0, 1000.0)
VOWEL_F2_RANGE_HZ = (600.0, 3200.0)


def _spectral_flux(y: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rectified spectral flux per STFT frame, frame times and frame energy.

    Flux is the RMS over frequency bins of the positive magnitude change, so it
    is in the same arbitrary units as the magnitude spectrum (ratios between
    fluxes are therefore level-invariant).
    """
    y = np.asarray(y, dtype=np.float32)
    n = len(y)
    if n < 16:
        z = np.zeros(0)
        return z, z.copy(), z.copy()
    n_fft = int(min(n_fft, 1 << int(np.ceil(np.log2(max(n, 16))))))
    n_fft = max(n_fft, 16)
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop, n_fft=n_fft)
    energy = np.sqrt(np.sum(S ** 2, axis=0))
    if S.shape[1] < 2:
        return np.zeros(S.shape[1]), times, energy
    diff = np.diff(S, axis=1)
    flux = np.sqrt(np.mean(np.maximum(diff, 0.0) ** 2, axis=0))
    flux = np.concatenate(([0.0], flux))
    return flux, times, energy


def _active_frames(energy: np.ndarray, rel_db: float = -40.0) -> np.ndarray:
    """Frames loud enough to count as speech (relative to the loudest frame)."""
    if len(energy) == 0:
        return np.zeros(0, dtype=bool)
    e = np.maximum(energy, 1e-12)
    return 20.0 * np.log10(e / float(e.max())) > rel_db


def _window_max(flux: np.ndarray, times: np.ndarray, half: int) -> tuple[np.ndarray, np.ndarray]:
    """Sliding maximum of `flux` over +/- `half` frames, with the centre times."""
    width = 2 * half + 1
    if half <= 0 or len(flux) < width:
        return flux.copy(), times.copy()
    from numpy.lib.stride_tricks import sliding_window_view

    win = sliding_window_view(flux, width).max(axis=1)
    return win, times[half: len(flux) - half]


def _boundary_positions(times: np.ndarray, boundaries_s: Sequence[float],
                        tolerance_s: float) -> list[int]:
    """Nearest window index for each boundary time (skipping out-of-range ones)."""
    idx: list[int] = []
    if len(times) == 0:
        return idx
    for t in boundaries_s:
        t = float(t)
        if not np.isfinite(t) or t < 0:
            log.warning("ignoring non-finite/negative boundary %.6g", t)
            continue
        j = int(np.argmin(np.abs(times - t)))
        if abs(times[j] - t) > tolerance_s:
            log.warning("boundary %.4f s is outside the analysed audio (%.4f s)", t, times[-1])
            continue
        idx.append(j)
    return idx


def _boundary_glitch_detail(y: np.ndarray, sr: int, boundaries_s: Sequence[float],
                            window_s: float = 0.02, exclude_s: float = 0.06,
                            n_fft: int = 1024, hop: int = 256,
                            saturation: float = GLITCH_SATURATION) -> dict[str, Any]:
    """Full per-boundary glitch breakdown (see :func:`boundary_glitch_index`)."""
    out: dict[str, Any] = {
        "index": 0.0,
        "n_boundaries": 0,
        "n_internal": 0,
        "baseline_flux": float("nan"),
        "p95_internal_flux": float("nan"),
        "per_boundary": [],
    }
    flux, times, energy = _spectral_flux(y, sr, n_fft=n_fft, hop=hop)
    if len(flux) == 0:
        out["index"] = float("nan")
        return out

    hop_s = hop / float(sr)
    half = max(round(window_s / hop_s), 0)
    win, win_times = _window_max(flux, times, half)
    # the sliding max drops `half` frames at each end; keep the gate aligned with it
    offset = (len(flux) - len(win)) // 2
    active = _active_frames(energy)[offset: offset + len(win)]

    bounds = [float(b) for b in boundaries_s if np.isfinite(float(b))]
    positions = _boundary_positions(win_times, bounds, tolerance_s=max(window_s, 4 * hop_s))
    out["n_boundaries"] = len(positions)
    if not positions:
        if bounds:
            out["index"] = float("nan")
        return out

    near = np.zeros(len(win), dtype=bool)
    for b in bounds:
        near |= np.abs(win_times - b) <= exclude_s
    internal = (~near) & active
    if int(internal.sum()) < 8:  # degenerate: fall back to every window
        internal = active if int(active.sum()) >= 8 else np.ones(len(win), dtype=bool)
    pool = win[internal]
    baseline = float(np.median(pool)) if len(pool) else 0.0
    p95 = float(np.percentile(pool, 95)) if len(pool) else 0.0
    out["baseline_flux"] = baseline
    out["p95_internal_flux"] = p95
    out["n_internal"] = int(internal.sum())

    denom = max(saturation - 1.0, 1e-9)
    base = max(baseline, 1e-12)
    p95_safe = max(p95, 1e-12)
    per: list[dict[str, Any]] = []
    for j in positions:
        f = float(win[j])
        ratio = f / base
        excess = (ratio - 1.0) / denom
        per.append({
            "time_s": float(win_times[j]),
            "flux": f,
            "flux_ratio_baseline": ratio,
            "flux_ratio_p95": f / p95_safe,
            "index": float(np.clip(excess, 0.0, 1.0)),
        })
    out["per_boundary"] = per
    out["index"] = float(np.mean([p["index"] for p in per])) if per else 0.0
    return out


def boundary_glitch_index(y: np.ndarray, sr: int, boundaries_s: Sequence[float],
                          window_s: float = 0.02, exclude_s: float = 0.06,
                          saturation: float = GLITCH_SATURATION) -> float:
    """How glitchy the code-switch boundaries are, in [0, 1].

    At every boundary the local spectral flux (max over a +/-`window_s` window)
    is compared against the distribution of the *same* statistic measured over
    within-speech transitions -- i.e. every window that is not next to a
    boundary and is loud enough to be speech.

    * 0.0 -- the boundary is no worse than a typical internal transition
      (its flux is at or below the internal median): smooth.
    * 1.0 -- the boundary is as bad as (or worse than) `saturation` times that
      typical transition: a hard discontinuity.

    The index is a ratio, so it is invariant to signal level. The raw
    BUILD_PLAN 4.2 criterion ("spectral flux at boundaries <= 95th percentile
    of within-language transitions") is reported separately by
    :func:`code_switch_report` as ``flux_ratio_p95`` per boundary.

    Returns 0.0 when `boundaries_s` is empty and NaN when boundaries were given
    but none of them fall inside the audio.
    """
    return float(_boundary_glitch_detail(y, sr, boundaries_s, window_s=window_s,
                                         exclude_s=exclude_s, saturation=saturation)["index"])


def _f0_track(y: np.ndarray, sr: int, hop_s: float = 0.01) -> np.ndarray:
    """F0 track that degrades to "no voiced frames" instead of raising.

    parselmouth refuses to analyse sounds shorter than a few pitch periods, and
    the boundary metrics must survive short/empty clips.
    """
    if len(y) < int(0.1 * sr):
        return np.zeros(0)
    try:
        return extract_f0(y, sr, hop_s=hop_s)
    except Exception as exc:  # PraatError on degenerate input
        log.warning("F0 extraction failed (%s); treating as unvoiced", exc)
        return np.zeros(0)


def _formant_track(y: np.ndarray, sr: int, t0: float, t1: float, n_formants: int = 2,
                   time_step: float = 0.005, max_formant: float = 5000.0
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Burg formant estimates (parselmouth, as in :mod:`voice_analyzer`) for [t0, t1).

    Returns ``(times_s, formants)`` where `formants` is ``(n_formants, n_frames)``
    with NaN for frames Praat could not estimate.
    """
    i0 = max(0, int(t0 * sr))
    i1 = min(len(y), int(t1 * sr))
    seg = np.asarray(y[i0:i1], dtype=np.float64)
    empty = (np.zeros(0), np.full((n_formants, 0), np.nan))
    if len(seg) < 512:
        return empty
    import parselmouth

    snd = parselmouth.Sound(seg, sampling_frequency=sr)
    # Praat's Burg solver needs spare formants to resolve the first ones
    # reliably (max_number_of_formants=2 degenerates), so ask for extra.
    n_asked = max(n_formants + 2, 5)
    form = snd.to_formant_burg(max_number_of_formants=n_asked, maximum_formant=max_formant,
                               time_step=time_step)
    n_frames = int(form.n_frames)
    if n_frames == 0:
        return empty
    rel = np.arange(n_frames) * form.dt + form.x1
    times = rel + t0
    vals = np.full((n_formants, n_frames), np.nan)
    for k in range(1, n_formants + 1):
        for i in range(n_frames):
            v = form.get_value_at_time(k, rel[i])
            if v is None:
                continue
            v = float(v)
            if np.isfinite(v) and 20.0 < v <= max_formant:
                vals[k - 1, i] = v
    return times, vals


def _resample_track(src_t: np.ndarray, src_v: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
    """Linear resampling that ignores NaN samples in the source track."""
    out = np.full(len(dst_t), np.nan)
    ok = np.isfinite(src_v)
    if ok.sum() == 0 or len(dst_t) == 0:
        return out
    out[:] = np.interp(dst_t, src_t[ok], src_v[ok])
    return out


def _window_median(track: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """NaN-safe median along the frame axis for the selected frames."""
    if not sel.any():
        return np.full(track.shape[0], np.nan)
    return np.array([np.nanmedian(track[k, sel]) if np.isfinite(track[k, sel]).any() else np.nan
                     for k in range(track.shape[0])])


def formant_continuity(y: np.ndarray, sr: int, boundaries_s: Sequence[float],
                       window_s: float = 0.03, context_s: float = 0.08,
                       n_formants: int = 2, time_step: float = 0.005,
                       limit_hz_per_ms: float = FORMANT_LIMIT_HZ_PER_MS) -> dict[str, Any]:
    """Formant-trajectory continuity across every switch boundary (BUILD_PLAN 4.2).

    For each boundary the Burg formant track is estimated over a short context
    either side; the median F1..Fn in the `window_s` before the boundary is
    compared with the median in the `window_s` after it. The reported
    ``hz_per_ms`` is that change divided by the window length, i.e. the mean
    formant velocity the synthesiser would have had to produce.

    Returns a dict with:

    * ``per_boundary`` -- one entry per boundary with ``f<k>_before_hz``,
      ``f<k>_after_hz``, ``delta_f<k>_hz``, ``f<k>_hz_per_ms``,
      ``max_jump_hz`` and ``max_hz_per_ms``
    * ``max_hz_per_ms`` / ``median_hz_per_ms`` -- worst / typical observed rate
    * ``max_jump_hz`` -- worst absolute formant jump at any boundary
    * ``within_limit`` -- whether every boundary stays under `limit_hz_per_ms`
    """
    bounds = sorted({float(b) for b in boundaries_s if np.isfinite(float(b))})
    per: list[dict[str, Any]] = []
    rate_ms: list[float] = []
    jump_hz: list[float] = []
    for b in bounds:
        if b - context_s < 0.0 or b + context_s > len(y) / float(sr):
            log.warning("boundary %.4f s lacks %.0f ms of context; skipped", b, context_s * 1000)
            continue
        times, track = _formant_track(y, sr, b - context_s, b + context_s,
                                      n_formants=n_formants, time_step=time_step)
        rel = times - b
        before = _window_median(track, (rel < 0.0) & (rel >= -window_s))
        after = _window_median(track, (rel >= 0.0) & (rel <= window_s))
        entry: dict[str, Any] = {"time_s": b}
        deltas: list[float] = []
        rates: list[float] = []
        for k in range(track.shape[0]):
            entry[f"f{k + 1}_before_hz"] = float(before[k]) if np.isfinite(before[k]) else float("nan")
            entry[f"f{k + 1}_after_hz"] = float(after[k]) if np.isfinite(after[k]) else float("nan")
            d = entry[f"f{k + 1}_after_hz"] - entry[f"f{k + 1}_before_hz"]
            entry[f"delta_f{k + 1}_hz"] = float(d)
            entry[f"f{k + 1}_hz_per_ms"] = float(d / (window_s * 1000.0))
            if np.isfinite(d):
                deltas.append(abs(d))
                rates.append(abs(d) / (window_s * 1000.0))
        entry["max_jump_hz"] = float(max(deltas)) if deltas else float("nan")
        entry["max_hz_per_ms"] = float(max(rates)) if rates else float("nan")
        if deltas:
            jump_hz.append(entry["max_jump_hz"])
            rate_ms.append(entry["max_hz_per_ms"])
        per.append(entry)

    result: dict[str, Any] = {
        "per_boundary": per,
        "n_boundaries": len(per),
        "window_s": float(window_s),
        "max_hz_per_ms": float(max(rate_ms)) if rate_ms else float("nan"),
        "median_hz_per_ms": float(np.median(rate_ms)) if rate_ms else float("nan"),
        "max_jump_hz": float(max(jump_hz)) if jump_hz else float("nan"),
        "limit_hz_per_ms": float(limit_hz_per_ms),
        "within_limit": bool(all(r <= limit_hz_per_ms for r in rate_ms)) if rate_ms else True,
    }
    return result


def f0_continuity(y: np.ndarray, sr: int, boundaries_s: Sequence[float],
                  window_s: float = 0.05, hop_s: float = 0.01,
                  limit_cents: float = F0_JUMP_LIMIT_CENTS) -> dict[str, Any]:
    """F0 continuity across every switch boundary (BUILD_PLAN 4.2 / 4.3).

    The median F0 in `window_s` before and after each boundary is compared in
    cents; the largest single-frame step across the boundary is reported too, so
    an octave-looking jump is visible even when the medians agree.
    """
    f0 = _f0_track(y, sr, hop_s=hop_s)
    times = np.arange(len(f0)) * hop_s
    per: list[dict[str, Any]] = []
    cents: list[float] = []
    for b in sorted({float(t) for t in boundaries_s if np.isfinite(float(t))}):
        pre = (times <= b) & (times >= b - window_s) & (f0 > 0)
        post = (times >= b) & (times <= b + window_s) & (f0 > 0)
        entry: dict[str, Any] = {"time_s": b, "f0_before_hz": float("nan"),
                                 "f0_after_hz": float("nan"), "jump_hz": float("nan"),
                                 "jump_cents": float("nan"), "max_frame_step_cents": float("nan")}
        if pre.any():
            entry["f0_before_hz"] = float(np.median(f0[pre]))
        if post.any():
            entry["f0_after_hz"] = float(np.median(f0[post]))
        if np.isfinite(entry["f0_before_hz"]) and np.isfinite(entry["f0_after_hz"]) \
                and entry["f0_before_hz"] > 0 and entry["f0_after_hz"] > 0:
            entry["jump_hz"] = entry["f0_after_hz"] - entry["f0_before_hz"]
            entry["jump_cents"] = float(1200.0 * np.log2(entry["f0_after_hz"] / entry["f0_before_hz"]))
            cents.append(abs(entry["jump_cents"]))
        if len(times) == 0:
            per.append(entry)
            continue
        i = int(np.argmin(np.abs(times - b)))
        if 0 < i < len(f0) and f0[i] > 0 and f0[i - 1] > 0:
            entry["max_frame_step_cents"] = float(abs(1200.0 * np.log2(f0[i] / f0[i - 1])))
        per.append(entry)
    return {
        "per_boundary": per,
        "n_boundaries": len(per),
        "window_s": float(window_s),
        "max_jump_cents": float(max(cents)) if cents else float("nan"),
        "median_jump_cents": float(np.median(cents)) if cents else float("nan"),
        "limit_cents": float(limit_cents),
        "within_limit": bool(all(c <= limit_cents for c in cents)) if cents else True,
    }


def _energy_jump_db(y: np.ndarray, sr: int, boundaries_s: Sequence[float],
                    window_s: float = 0.02, n_fft: int = 1024, hop: int = 256
                    ) -> list[dict[str, Any]]:
    """Per-boundary RMS change (dB) between the windows either side."""
    _, times, energy = _spectral_flux(y, sr, n_fft=n_fft, hop=hop)
    out: list[dict[str, Any]] = []
    if len(times) == 0:
        return out
    e = np.maximum(energy, 1e-12)
    for b in sorted({float(t) for t in boundaries_s if np.isfinite(float(t))}):
        pre = (times <= b) & (times >= b - window_s)
        post = (times >= b) & (times <= b + window_s)
        jump = float("nan")
        if pre.any() and post.any():
            pre_db = 20.0 * np.log10(float(np.sqrt(np.mean(e[pre] ** 2))))
            post_db = 20.0 * np.log10(float(np.sqrt(np.mean(e[post] ** 2))))
            jump = post_db - pre_db
        out.append({"time_s": b, "energy_jump_db": jump})
    return out


# ---------------------------------------------------------------------------
# Dialect vowel spaces (BUILD_PLAN 3.2 / 3.5)
# ---------------------------------------------------------------------------

def _hull_area(points: np.ndarray) -> float:
    """Area of the convex hull of 2-D points; 0.0 when it is degenerate."""
    if len(points) < 3:
        return 0.0
    from scipy.spatial import ConvexHull

    try:
        return float(ConvexHull(points).volume)  # 2-D hull: .volume is the area
    except Exception:  # qhull raises on collinear / duplicate points
        return 0.0


def vowel_space(y: np.ndarray, sr: int, k: int = 5, max_seconds: float = 60.0,
                hop_s: float = 0.01, time_step: float = 0.01,
                f1_range: tuple[float, float] = VOWEL_F1_RANGE_HZ,
                f2_range: tuple[float, float] = VOWEL_F2_RANGE_HZ,
                max_slide_hz: float = 120.0, slide_window_s: float = 0.03,
                random_state: int = 0) -> dict[str, Any]:
    """F1/F2 vowel-space summary of one recording (BUILD_PLAN 3.5).

    Voiced frames are extracted with parselmouth pitch + Burg formants, filtered
    to plausible steady vowels (F1/F2 inside the vowel ranges and not sliding
    faster than `max_slide_hz` over +/-`slide_window_s`, which rejects
    coarticulation transitions), then clustered on the F1/F2 plane with k-means.

    Returns a dict with:

    * ``points_hz`` -- per-vowel median (F1, F2), one entry per cluster
    * ``sizes`` -- frames per cluster
    * ``f1_range_hz`` / ``f2_range_hz`` -- observed extents
    * ``hull_area_hz2`` -- area of the convex hull of the vowel points
    * ``n_vowel_frames`` / ``n_voiced_frames`` / ``n_clusters``

    ``max_slide_hz`` is the largest F1/F2 movement (Hz) allowed over
    `slide_window_s` for a frame to still count as a steady vowel.

    Used to compare dialect vowel spaces (e.g. Kaaps vs Suiwer) with
    :func:`dialect_vowel_distance`.
    """
    result: dict[str, Any] = {
        "sr": int(sr), "k": int(k), "n_voiced_frames": 0, "n_vowel_frames": 0,
        "n_clusters": 0, "points_hz": [], "sizes": [],
        "f1_range_hz": [float("nan"), float("nan")], "f2_range_hz": [float("nan"), float("nan")],
        "hull_area_hz2": 0.0, "max_slide_hz": float(max_slide_hz),
    }
    n = min(len(y), int(max_seconds * sr))
    if n < int(0.2 * sr):
        log.warning("vowel_space: signal too short (%.3f s)", n / float(sr))
        return result
    y = np.asarray(y[:n], dtype=np.float32)

    f0 = _f0_track(y, sr, hop_s=hop_s)
    f0_times = np.arange(len(f0)) * hop_s
    voiced = f0 > 0
    result["n_voiced_frames"] = int(voiced.sum())

    form_t, form = _formant_track(y, sr, 0.0, n / float(sr), n_formants=2, time_step=time_step)
    if form.shape[1] == 0:
        return result
    f1 = _resample_track(form_t, form[0], f0_times)
    f2 = _resample_track(form_t, form[1], f0_times)

    ok = voiced & np.isfinite(f1) & np.isfinite(f2)
    ok &= (f1 >= f1_range[0]) & (f1 <= f1_range[1])
    ok &= (f2 >= f2_range[0]) & (f2 <= f2_range[1])
    ok &= (f2 - f1) > 100.0  # vowels have a resolved F2 above F1

    # steady-state filter: drop coarticulation transitions
    if ok.any():
        slide1 = np.abs(np.gradient(f1, hop_s)) * slide_window_s
        slide2 = np.abs(np.gradient(f2, hop_s)) * slide_window_s
        ok &= (slide1 <= max_slide_hz) & (slide2 <= max_slide_hz)

    result["n_vowel_frames"] = int(ok.sum())
    if not ok.any():
        return result
    pts = np.column_stack([f1[ok], f2[ok]])

    n_clusters = int(max(1, min(k, len(pts))))
    if n_clusters < 2 or len(pts) < 2 * n_clusters:
        # too few vowel frames to justify k-means: report them as one cluster
        labels = np.zeros(len(pts), dtype=int)
        n_clusters = 1
    else:
        from sklearn.cluster import KMeans

        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
        labels = km.fit_predict(pts)

    centroids: list[list[float]] = []
    sizes: list[int] = []
    for c in range(int(labels.max()) + 1):
        sel = labels == c
        if not sel.any():
            continue
        centroids.append([float(np.median(pts[sel, 0])), float(np.median(pts[sel, 1]))])
        sizes.append(int(sel.sum()))
    points = np.array(centroids, dtype=float).reshape(-1, 2)

    result.update({
        "n_clusters": len(centroids),
        "points_hz": centroids,
        "sizes": sizes,
        "f1_range_hz": [float(pts[:, 0].min()), float(pts[:, 0].max())],
        "f2_range_hz": [float(pts[:, 1].min()), float(pts[:, 1].max())],
        "hull_area_hz2": _hull_area(points),
    })
    return result


def dialect_vowel_distance(a: dict[str, Any], b: dict[str, Any],
                           max_match_hz: float = 1500.0,
                           hull_tolerance: float = 0.15) -> dict[str, Any]:
    """Distance between two :func:`vowel_space` summaries (BUILD_PLAN 3.5).

    Every vowel point of `a` is matched to its nearest point in `b` (Euclidean
    distance in the F1/F2 plane, rejected beyond `max_match_hz`). Reports the
    mean/median/max Hz distance of the matched pairs plus the signed F1/F2
    shifts, and whether the two vowel-space areas differ -- a relative-area
    comparison (outside +/-`hull_tolerance`), not a statistical test, since only
    two summaries are available.
    """
    pa = np.array(a.get("points_hz") or [], dtype=float).reshape(-1, 2)
    pb = np.array(b.get("points_hz") or [], dtype=float).reshape(-1, 2)
    area_a = float(a.get("hull_area_hz2", 0.0) or 0.0)
    area_b = float(b.get("hull_area_hz2", 0.0) or 0.0)
    if area_a > 0 and area_b > 0:
        ratio = area_b / area_a
        areas_differ = bool(abs(ratio - 1.0) > hull_tolerance)
    else:
        ratio = float("nan")
        areas_differ = bool(abs(area_a - area_b) > 1e-6)

    result: dict[str, Any] = {
        "n_a": len(pa), "n_b": len(pb), "n_matched": 0,
        "mean_hz": float("nan"), "median_hz": float("nan"),
        "max_hz": float("nan"), "rmse_hz": float("nan"),
        "mean_delta_f1_hz": float("nan"), "mean_delta_f2_hz": float("nan"),
        "hull_area_a_hz2": area_a, "hull_area_b_hz2": area_b,
        "hull_area_diff_hz2": area_b - area_a, "hull_area_ratio": ratio,
        "hull_areas_differ": areas_differ, "hull_tolerance": float(hull_tolerance),
        "max_match_hz": float(max_match_hz),
    }
    if len(pa) == 0 or len(pb) == 0:
        return result

    dists: list[float] = []
    d1: list[float] = []
    d2: list[float] = []
    for q in pa:
        d = np.sqrt(np.sum((pb - q) ** 2, axis=1))
        j = int(np.argmin(d))
        if d[j] <= max_match_hz:
            dists.append(float(d[j]))
            d1.append(float(pb[j, 0] - q[0]))
            d2.append(float(pb[j, 1] - q[1]))
    if not dists:
        return result
    arr = np.array(dists)
    result.update({
        "n_matched": len(dists),
        "mean_hz": float(arr.mean()),
        "median_hz": float(np.median(arr)),
        "max_hz": float(arr.max()),
        "rmse_hz": float(np.sqrt(np.mean(arr ** 2))),
        "mean_delta_f1_hz": float(np.mean(d1)),
        "mean_delta_f2_hz": float(np.mean(d2)),
    })
    return result


def code_switch_report(reference_wav: str | Path, estimate_wav: str | Path,
                       sr: int = 16000, boundaries_s: Sequence[float] = (),
                       max_seconds: float = 60.0,
                       glitch_saturation: float = GLITCH_SATURATION,
                       formant_limit_hz_per_ms: float = FORMANT_LIMIT_HZ_PER_MS,
                       f0_limit_cents: float = F0_JUMP_LIMIT_CENTS) -> dict[str, Any]:
    """Boundary + prosody report for a code-switch render (BUILD_PLAN 4.2/4.6).

    Loads the reference and the estimate, level-matches them (so the comparison
    is level-invariant) and evaluates every switch boundary in `boundaries_s`
    for spectral-flux glitches, formant-velocity jumps and F0 jumps. The
    reference is scored with the same glitch metric so a render can be compared
    against the recorded baseline instead of an absolute threshold.

    Returns the flat keys ``boundary_glitch_index``, ``formant_continuity``,
    ``f0_continuity``, plus ``per_boundary`` rows and boolean gates
    (``glitch_pass`` uses the literal BUILD_PLAN 4.2 rule: boundary spectral
    flux <= the 95th percentile of within-language transitions).
    """
    ref, sr = load_mono(reference_wav, sr=sr, max_seconds=max_seconds)
    est, _ = load_mono(estimate_wav, sr=sr, max_seconds=max_seconds)
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    ref, est = _match_level(ref, est)

    dur = n / float(sr)
    bounds = sorted({float(b) for b in boundaries_s
                     if np.isfinite(float(b)) and 0.0 <= b <= dur})
    glitch = _boundary_glitch_detail(est, sr, bounds, saturation=glitch_saturation)
    glitch_ref = _boundary_glitch_detail(ref, sr, bounds, saturation=glitch_saturation)
    form = formant_continuity(est, sr, bounds, limit_hz_per_ms=formant_limit_hz_per_ms)
    f0 = f0_continuity(est, sr, bounds, limit_cents=f0_limit_cents)
    energy = _energy_jump_db(est, sr, bounds)

    rows: list[dict[str, Any]] = []
    for i, b in enumerate(bounds):
        row: dict[str, Any] = {"time_s": b}
        if i < len(glitch["per_boundary"]):
            row["glitch_index"] = glitch["per_boundary"][i]["index"]
            row["glitch_flux_ratio_p95"] = glitch["per_boundary"][i]["flux_ratio_p95"]
            row["glitch_flux_ratio_baseline"] = glitch["per_boundary"][i]["flux_ratio_baseline"]
        if i < len(form["per_boundary"]):
            row.update(form["per_boundary"][i])
        if i < len(f0["per_boundary"]):
            row["f0_jump_cents"] = f0["per_boundary"][i]["jump_cents"]
            row["f0_max_frame_step_cents"] = f0["per_boundary"][i]["max_frame_step_cents"]
        if i < len(energy):
            row["energy_jump_db"] = energy[i]["energy_jump_db"]
        rows.append(row)

    flux_ratios = [r.get("glitch_flux_ratio_p95", float("nan")) for r in rows]
    glitch_pass = bool(all(r <= 1.0 for r in flux_ratios if np.isfinite(r))) if flux_ratios else True
    acceptance = bool(glitch_pass and form["within_limit"] and f0["within_limit"])
    return {
        "sr": int(sr),
        "duration_s": float(n) / float(sr),
        "n_boundaries": len(rows),
        "boundary_glitch_index": glitch["index"],
        "reference_boundary_glitch_index": glitch_ref["index"],
        "glitch_baseline_flux": glitch["baseline_flux"],
        "glitch_p95_internal_flux": glitch["p95_internal_flux"],
        "formant_continuity": form,
        "f0_continuity": f0,
        "per_boundary": rows,
        "glitch_pass": glitch_pass,
        "formant_pass": bool(form["within_limit"]),
        "f0_pass": bool(f0["within_limit"]),
        "acceptance_pass": acceptance,
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _spec(y: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)), ref=np.max)
    return S


def spectrogram_comparison(
    signals: dict[str, np.ndarray],
    sr: int,
    path: str | Path,
    title: str = "Spectrogram comparison",
    max_seconds: float = 60.0,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = min(len(next(iter(signals.values()))), int(max_seconds * sr))
    fig, axes = plt.subplots(len(signals), 1, figsize=(13, 2.2 * len(signals) + 0.8), sharex=True)
    if len(signals) == 1:
        axes = [axes]
    for ax, (label, y) in zip(axes, signals.items()):
        S = _spec(y[:n], sr)
        ax.imshow(S, origin="lower", aspect="auto", cmap="magma",
                  extent=[0, n / sr, 0, sr / 2 / 1000])
        ax.set_title(label, fontsize=9, loc="left")
        ax.set_ylabel("kHz")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def f0_comparison_plot(
    tracks: dict[str, np.ndarray],
    sr: int,
    path: str | Path,
    title: str = "F0 comparison",
    max_seconds: float = 60.0,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 3.2))
    for label, f0 in tracks.items():
        t = np.arange(len(f0)) * 0.02
        mask = (f0 > 0) & (t <= max_seconds)
        ax.plot(t[mask], f0[mask], linewidth=0.8, label=label, alpha=0.85)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("F0 (Hz)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
