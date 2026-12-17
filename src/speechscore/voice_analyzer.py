"""Pure-DSP voice analysis: clean-segment selection, voice presets and tracks.

Everything here uses classical signal processing (parselmouth/Praat algorithms,
librosa spectral features, autocorrelation) -- no learned speaker embeddings.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .models import VoicePreset

log = logging.getLogger(__name__)

ANALYSIS_SR = 16000
LTAS_CENTERS = [125, 375, 750, 1500, 3000, 5000, 7000, 11000]


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CleanSegment:
    """A validated, silence-trimmed speech segment."""

    start_s: float
    end_s: float
    duration_s: float
    stats: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.duration_s < 0:
            raise ValueError("negative segment duration")


@dataclass
class AnalysisTrack:
    """Frame-aligned acoustic analysis of a speech segment."""

    sr: int
    hop_ms: float
    start_s: float
    duration_s: float
    f0_hz: np.ndarray
    intensity_db: np.ndarray
    voiced: np.ndarray
    formants_hz: np.ndarray  # (n_formants, n_frames)
    centroid_hz: np.ndarray
    breath_pauses: list[tuple[float, float]] = field(default_factory=list)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            sr=self.sr, hop_ms=self.hop_ms, start_s=self.start_s, duration_s=self.duration_s,
            f0_hz=self.f0_hz, intensity_db=self.intensity_db, voiced=self.voiced,
            formants_hz=self.formants_hz, centroid_hz=self.centroid_hz,
            breath_pauses=np.array(self.breath_pauses, dtype=float).reshape(-1, 2),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "AnalysisTrack":
        d = np.load(path, allow_pickle=False)
        return cls(
            sr=int(d["sr"]), hop_ms=float(d["hop_ms"]), start_s=float(d["start_s"]),
            duration_s=float(d["duration_s"]), f0_hz=d["f0_hz"], intensity_db=d["intensity_db"],
            voiced=d["voiced"].astype(bool), formants_hz=d["formants_hz"],
            centroid_hz=d["centroid_hz"],
            breath_pauses=[tuple(map(float, row)) for row in d["breath_pauses"]],
        )


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------

class VoiceAnalyzer:
    """Extracts presets and frame tracks from reference recordings."""

    def __init__(self, analysis_sr: int = ANALYSIS_SR) -> None:
        self.analysis_sr = analysis_sr

    # -- loading ---------------------------------------------------------
    def load(self, path: str | Path, sr: int | None = None,
             offset: float = 0.0, duration: float | None = None) -> tuple[np.ndarray, int]:
        y, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if offset:
            y = y[int(offset * file_sr):]
        if duration is not None:
            y = y[: int(duration * file_sr)]
        target = sr or self.analysis_sr
        if file_sr != target:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=target)
        return np.ascontiguousarray(y, dtype=np.float32), target

    # -- quality gate ----------------------------------------------------
    def select_clean_segment(
        self,
        path: str | Path,
        min_duration_s: float = 60.0,
        max_duration_s: float = 75.0,
        min_hnr_db: float = 4.0,
    ) -> CleanSegment:
        """Find the cleanest continuous speech window using VAD + HNR checks."""
        y, sr = self.load(path, sr=self.analysis_sr)
        if len(y) < int(min_duration_s * sr):
            raise ValueError(f"file too short ({len(y)/sr:.1f}s) for {min_duration_s}s window")
        hop = 160  # 10 ms
        frame = 400
        rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
        db = librosa.amplitude_to_db(rms + 1e-9, ref=np.max)
        flat = librosa.feature.spectral_flatness(y=y, n_fft=512, hop_length=hop)[0]
        floor = float(np.percentile(db, 15))
        threshold = max(-42.0, floor + 10.0)
        speech = (db > threshold).astype(float)
        frame_s = hop / sr
        win = int(min_duration_s / frame_s)
        step = max(int(2.5 / frame_s), 1)
        best: list[tuple[float, int]] = []
        for start in range(0, len(speech) - win + 1, step):
            sl = slice(start, start + win)
            frac = float(np.mean(speech[sl]))
            fl = float(np.median(flat[sl]))
            level = float(np.median(db[sl][speech[sl] > 0])) if np.any(speech[sl] > 0) else -60.0
            score = frac - 2.0 * fl + 0.02 * (level + 40.0)
            best.append((score, start))
        if not best:
            raise ValueError("no candidate window")
        best.sort(reverse=True)
        candidates = best[:3]

        chosen: CleanSegment | None = None
        for score, start in candidates:
            s0 = start * frame_s
            s1 = min(s0 + min_duration_s, len(y) / sr)
            hnr, voiced_ratio, f0_med = self._probe_quality(y, sr, s0, s1)
            stats = {
                "window_score": float(score),
                "hnr_db": hnr,
                "voiced_ratio": voiced_ratio,
                "f0_median_hz": f0_med,
                "snr_db": self._estimate_snr(y, sr, s0, s1),
                "speech_fraction": float(np.mean(speech[slice(start, start + win)])),
                "spectral_flatness": float(np.median(flat[slice(start, start + win)])),
            }
            seg = CleanSegment(start_s=float(s0), end_s=float(s1), duration_s=float(s1 - s0), stats=stats)
            if chosen is None or hnr > chosen.stats["hnr_db"]:
                chosen = seg
        assert chosen is not None
        if chosen.stats["hnr_db"] < min_hnr_db:
            log.warning("best HNR %.1f dB is below the %.1f dB target for %s",
                        chosen.stats["hnr_db"], min_hnr_db, path)
        # trim edges to the nearest speech activity inside the window
        chosen = self._trim_to_speech(y, sr, chosen, min_duration_s)
        return chosen

    def _probe_quality(self, y: np.ndarray, sr: int, s0: float, s1: float) -> tuple[float, float, float]:
        import parselmouth

        seg = y[int(s0 * sr): int(s1 * sr)]
        if len(seg) < sr:
            return 0.0, 0.0, 0.0
        snd = parselmouth.Sound(seg, sampling_frequency=sr)
        pitch = snd.to_pitch_ac(time_step=0.02, pitch_floor=60.0, pitch_ceiling=500.0)
        f0 = pitch.selected_array["frequency"]
        voiced = f0 > 0
        harm = snd.to_harmonicity(time_step=0.02, minimum_pitch=60.0)
        vals = harm.values[harm.values > -200]
        hnr = float(np.median(vals)) if len(vals) else 0.0
        f0_med = float(np.median(f0[voiced])) if voiced.any() else 0.0
        return hnr, float(voiced.mean()), f0_med

    def _estimate_snr(self, y: np.ndarray, sr: int, s0: float, s1: float) -> float:
        seg = y[int(s0 * sr): int(s1 * sr)]
        hop = 160
        rms = librosa.feature.rms(y=seg, frame_length=400, hop_length=hop)[0] + 1e-9
        db = 20 * np.log10(rms)
        noise = float(np.percentile(db, 10))
        speech = float(np.percentile(db, 80))
        return float(max(speech - noise, 0.0))

    def _trim_to_speech(self, y: np.ndarray, sr: int, seg: CleanSegment, min_duration_s: float = 60.0) -> CleanSegment:
        hop = 160
        s0 = int(seg.start_s * sr)
        s1 = int(seg.end_s * sr)
        rms = librosa.feature.rms(y=y[s0:s1], frame_length=400, hop_length=hop)[0]
        db = librosa.amplitude_to_db(rms + 1e-9, ref=np.max)
        active = np.where(db > -35)[0]
        if len(active) < 2:
            return seg
        start = seg.start_s + active[0] * hop / sr
        end = seg.start_s + (active[-1] + 1) * hop / sr
        if end - start < min_duration_s or end - start < seg.duration_s * 0.8:
            return seg
        return CleanSegment(start_s=start, end_s=end, duration_s=end - start, stats=seg.stats)

    # -- preset ----------------------------------------------------------
    def extract_preset(
        self,
        path: str | Path,
        segment: CleanSegment,
        speaker_id: str = "voice",
        name: str | None = None,
        lang: str = "af-ZA",
        dialect: str | None = None,
        source_url: str | None = None,
        license: str | None = None,
    ) -> VoicePreset:
        y, sr = self.load(path, sr=self.analysis_sr, offset=segment.start_s, duration=segment.duration_s)
        import parselmouth

        snd = parselmouth.Sound(y, sampling_frequency=sr)
        pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=60.0, pitch_ceiling=500.0)
        f0 = pitch.selected_array["frequency"]
        voiced = f0 > 0
        f0v = f0[voiced] if voiced.any() else np.array([120.0])
        f0_med = float(np.median(f0v))
        f0_lo = float(np.percentile(f0v, 5))
        f0_hi = float(np.percentile(f0v, 95))

        harm = snd.to_harmonicity(time_step=0.01, minimum_pitch=60.0)
        hv = harm.values[harm.values > -200]
        hnr = float(np.median(hv)) if len(hv) else 5.0

        formant = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=5000.0, time_step=0.01)
        times = np.arange(formant.n_frames) * formant.dt + formant.x1
        fs = {k: [] for k in range(1, 5)}
        for t in times:
            if not voiced[min(int(t / 0.01), len(voiced) - 1)]:
                continue
            for k in range(1, 5):
                v = formant.get_value_at_time(k, t)
                if v and v > 50 and not np.isnan(v):
                    fs[k].append(v)
        f_med = {k: float(np.median(v)) if v else 500.0 * k for k, v in fs.items()}

        # tract scale: formant multiplier relative to neutral adult-male targets
        scale = float(np.clip(
            0.5 * (f_med[4] / 3300.0) + 0.3 * (f_med[3] / 2500.0) + 0.2 * (f_med[2] / 1500.0),
            0.75, 1.35,
        ))

        jitter = shimmer = 0.0
        try:
            from parselmouth.praat import call

            pp = call(snd, "To PointProcess (periodic, cc)", 60, 500)
            jitter = float(np.clip(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100.0, 0.0, 5.0))
            shimmer = float(np.clip(call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100.0, 0.0, 15.0))
        except Exception:
            pass

        freqs, psd = self._psd(y, sr)
        psd_db = 10 * np.log10(psd + 1e-12)
        band_vals = []
        ref = self._band(psd_db, freqs, 500, 1000)
        for lo, hi in [(0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000), (8000, 16000)]:
            band_vals.append(float(np.clip(self._band(psd_db, freqs, lo, hi) - ref, -24, 24)))
        m = (freqs > 100) & (freqs < sr / 2 - 100)
        slope = float(np.polyfit(np.log2(freqs[m]), psd_db[m], 1)[0]) if m.sum() > 10 else -10.0

        speaking_rate = self._speaking_rate(y, sr, segment.duration_s)

        return VoicePreset(
            id=speaker_id,
            name=name or speaker_id,
            lang=lang,
            dialect=dialect,
            source_url=source_url,
            license=license,
            f0_median_hz=f0_med,
            f0_min_hz=f0_lo,
            f0_max_hz=f0_hi,
            vocal_tract_scale=scale,
            open_quotient=float(np.clip(0.5 + (18.0 - hnr) / 80.0, 0.4, 0.8)),
            spectral_tilt_db=float(np.clip(slope * 0.6, -16.0, 0.0)),
            jitter_pct=jitter,
            shimmer_pct=shimmer,
            hnr_db=hnr,
            breathiness=float(np.clip((18.0 - hnr) / 20.0, 0.0, 1.0)),
            nasality=0.12,
            ltas_bands_db=band_vals,
            speaking_rate_sps=speaking_rate,
            metadata={
                "formants_hz": [f_med[k] for k in range(1, 5)],
                "segment": {"start_s": segment.start_s, "end_s": segment.end_s},
                "analysis_sr": sr,
            },
        )

    @staticmethod
    def _psd(y: np.ndarray, sr: int):
        from scipy.signal import welch

        return welch(y, fs=sr, nperseg=2048)

    @staticmethod
    def _band(psd_db: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(np.mean(psd_db[m])) if m.any() else 0.0

    def _speaking_rate(self, y: np.ndarray, sr: int, duration_s: float) -> float:
        onsets = librosa.onset.onset_detect(y=y, sr=sr, hop_length=160, units="time", backtrack=False)
        return float(np.clip(len(onsets) / max(duration_s, 1e-6), 0.5, 10.0))

    # -- full track ------------------------------------------------------
    def analyze_track(
        self,
        path: str | Path,
        segment: CleanSegment,
        max_duration_s: float | None = 60.0,
    ) -> AnalysisTrack:
        dur = segment.duration_s if max_duration_s is None else min(segment.duration_s, max_duration_s)
        y, sr = self.load(path, sr=self.analysis_sr, offset=segment.start_s, duration=dur)
        import parselmouth

        snd = parselmouth.Sound(y, sampling_frequency=sr)
        hop_s = 0.02
        pitch = snd.to_pitch_ac(time_step=hop_s, pitch_floor=60.0, pitch_ceiling=500.0)
        f0 = pitch.selected_array["frequency"]
        intensity = snd.to_intensity(time_step=hop_s, minimum_pitch=60.0)
        int_db = intensity.values[0]
        int_times = np.arange(len(int_db)) * hop_s + intensity.x1
        n_frames = len(f0)
        idx = np.clip((np.arange(n_frames) * hop_s - intensity.x1) / hop_s, 0, len(int_db) - 1).astype(int)
        int_aligned = int_db[idx]

        formant = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=5000.0, time_step=hop_s)
        formants = np.full((4, n_frames), np.nan)
        for i in range(n_frames):
            t = i * hop_s + 0.01
            for k in range(1, 5):
                v = formant.get_value_at_time(k, t)
                if v and not np.isnan(v):
                    formants[k - 1, i] = v

        centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=int(hop_s * sr), n_fft=512)[0]
        centroid = np.interp(np.arange(n_frames), np.linspace(0, n_frames - 1, len(centroid)), centroid)
        voiced = f0 > 0

        # breath pauses: low intensity stretches >= 120 ms
        pauses: list[tuple[float, float]] = []
        thr = float(np.percentile(int_aligned, 20)) + 6.0
        quiet = int_aligned < thr
        i = 0
        while i < len(quiet):
            if quiet[i]:
                j = i
                while j < len(quiet) and quiet[j]:
                    j += 1
                if (j - i) * hop_s >= 0.12:
                    pauses.append((i * hop_s, j * hop_s))
                i = j
            else:
                i += 1

        return AnalysisTrack(
            sr=sr,
            hop_ms=hop_s * 1000.0,
            start_s=segment.start_s,
            duration_s=dur,
            f0_hz=f0.astype(np.float32),
            intensity_db=int_aligned.astype(np.float32),
            voiced=voiced,
            formants_hz=formants.astype(np.float32),
            centroid_hz=centroid.astype(np.float32),
            breath_pauses=pauses,
        )


def load_reference_48k(path: str | Path, start_s: float = 0.0, duration_s: float | None = None) -> tuple[np.ndarray, int]:
    """Load a reference at its native rate (for metrics / humaniser fitting)."""
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y[int(start_s * sr):]
    if duration_s is not None:
        y = y[: int(duration_s * sr)]
    return y, sr
