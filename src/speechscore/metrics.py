"""Objective acoustic metrics and comparison plots.

Implemented with classical DSP only:

* F0 RMSE on voiced frames (octave-jump tolerant)
* Mel-Cepstral Distortion (MCD) with DTW alignment
* HNR delta and log-spectral distance
* duration verification (>= 60 s gates)
* side-by-side spectrogram / F0 comparison figures
"""

from __future__ import annotations

import logging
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
