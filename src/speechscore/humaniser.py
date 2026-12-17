"""The Unified 26-parameter :class:`HumaniserFilter`.

One inspectable parameter vector in three stages:

1. **Compiled 1-pass FIR linear stage (10)** -- chest resonance, nasal dip and
   peak, presence, air shelf, spectral tilt, room size, room damping, early
   reflections and de-essing are compiled into a *single* FIR impulse response
   and applied with exactly one convolution pass.
2. **Vocal-fold micro-texture stage (8)** -- micro-jitter rate/depth, shimmer,
   slow pitch drift, even-harmonic warmth, glottal-closure softness, creak
   threshold and aspiration floor.
3. **Biological skin stage (8)** -- phrase-aware inhale breaths, exhale tails,
   breath fatigue, lip/tongue micro-clicks, fricative turbulence roughness,
   plosive crispness, micro-timing slop and breath-noise colour.

:class:`BypassHumaniser` is the zero-effect counterpart used for the pure-DSP
condition of every experiment.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np
from pydantic import BaseModel, Field
from scipy.signal import butter, fftconvolve, lfilter, welch

EPS = 1e-12


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

class HumaniserParams(BaseModel):
    """The 26 humaniser parameters (10 + 8 + 8)."""

    model_config = {"extra": "forbid"}

    # -- 1..10: compiled 1-pass FIR linear stage -------------------------
    chest_resonance_db: float = Field(2.0, ge=-12, le=12)
    nasal_dip_db: float = Field(-1.5, ge=-12, le=6)
    nasal_peak_db: float = Field(1.0, ge=-6, le=9)
    presence_db: float = Field(1.5, ge=-9, le=9)
    air_shelf_db: float = Field(1.0, ge=-12, le=12)
    spectral_tilt_db: float = Field(-1.0, ge=-6, le=6)
    room_size: float = Field(0.25, ge=0.0, le=1.0)
    room_damping: float = Field(0.45, ge=0.0, le=1.0)
    early_reflection_level: float = Field(0.12, ge=0.0, le=1.0)
    deess_db: float = Field(-2.0, ge=-12, le=3)

    # -- 11..18: vocal fold micro-texture --------------------------------
    micro_jitter_rate_hz: float = Field(5.0, ge=0.1, le=40.0)
    micro_jitter_depth_pct: float = Field(0.25, ge=0.0, le=3.0)
    shimmer_pct: float = Field(1.5, ge=0.0, le=15.0)
    slow_pitch_drift_cents: float = Field(6.0, ge=0.0, le=60.0)
    even_harmonic_warmth: float = Field(0.2, ge=0.0, le=1.0)
    glottal_closure_softness: float = Field(0.3, ge=0.0, le=1.0)
    creak_threshold_hz: float = Field(65.0, ge=30.0, le=120.0)
    aspiration_floor_db: float = Field(-52.0, ge=-90.0, le=-20.0)

    # -- 19..26: biological skin ----------------------------------------
    breath_in_gain_db: float = Field(-26.0, ge=-60.0, le=-6.0)
    exhale_tail: float = Field(0.3, ge=0.0, le=1.0)
    breath_fatigue: float = Field(0.2, ge=0.0, le=1.0)
    lip_micro_click_rate_per_min: float = Field(25.0, ge=0.0, le=240.0)
    fricative_roughness: float = Field(0.25, ge=0.0, le=1.0)
    plosive_crispness: float = Field(0.3, ge=0.0, le=1.0)
    micro_timing_slop_ms: float = Field(6.0, ge=0.0, le=40.0)
    breath_noise_color: float = Field(0.5, ge=0.0, le=1.0)

    # -- vector helpers --------------------------------------------------
    @classmethod
    def param_names(cls) -> list[str]:
        return list(cls.model_fields.keys())

    def as_vector(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in self.param_names()], dtype=np.float64)

    @classmethod
    def from_vector(cls, vec: Sequence[float]) -> "HumaniserParams":
        if len(vec) != len(cls.model_fields):
            raise ValueError(f"expected {len(cls.model_fields)} values, got {len(vec)}")
        return cls(**dict(zip(cls.param_names(), map(float, vec))))

    @classmethod
    def groups(cls) -> dict[str, list[str]]:
        names = cls.param_names()
        return {"fir_linear": names[:10], "vocal_fold": names[10:18], "biological": names[18:26]}

    def describe(self) -> str:
        lines = [f"HumaniserParams ({len(self.param_names())} parameters)"]
        for group, names in self.groups().items():
            lines.append(f"  [{group}]")
            for nm in names:
                lines.append(f"    {nm:32s} {getattr(self, nm):8.3f}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

PRESETS: dict[str, dict[str, float]] = {
    "neutral": {},
    "intimate": {
        "chest_resonance_db": 3.0, "presence_db": 1.0, "air_shelf_db": -1.0,
        "room_size": 0.12, "early_reflection_level": 0.06, "breath_in_gain_db": -30.0,
        "shimmer_pct": 2.2, "glottal_closure_softness": 0.45, "aspiration_floor_db": -55.0,
    },
    "broadcast": {
        "chest_resonance_db": 1.2, "presence_db": 3.5, "air_shelf_db": 1.8,
        "deess_db": -3.5, "room_size": 0.08, "early_reflection_level": 0.04,
        "breath_in_gain_db": -34.0, "micro_timing_slop_ms": 2.0, "plosive_crispness": 0.5,
    },
    "vintage_radio": {
        "chest_resonance_db": 4.0, "presence_db": -2.0, "air_shelf_db": -8.0,
        "spectral_tilt_db": -3.0, "room_size": 0.3, "room_damping": 0.6,
        "even_harmonic_warmth": 0.55, "aspiration_floor_db": -46.0, "fricative_roughness": 0.5,
    },
    "creaky_elder": {
        "creak_threshold_hz": 85.0, "shimmer_pct": 4.0, "micro_jitter_depth_pct": 0.6,
        "slow_pitch_drift_cents": 14.0, "breath_fatigue": 0.5, "breath_in_gain_db": -33.0,
        "glottal_closure_softness": 0.5,
    },
    "bright_stage": {
        "chest_resonance_db": 0.5, "presence_db": 4.5, "air_shelf_db": 3.0,
        "room_size": 0.55, "room_damping": 0.35, "early_reflection_level": 0.22,
        "breath_in_gain_db": -28.0,
    },
}


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------

class HumaniserFilter:
    """Applies the 26-parameter humanisation to a mono (or stereo) signal."""

    def __init__(self, params: HumaniserParams | None = None, preset: str | None = None) -> None:
        if preset is not None:
            if preset not in PRESETS:
                raise KeyError(f"unknown preset {preset!r}; available: {sorted(PRESETS)}")
            base = HumaniserParams()
            params = base.model_copy(update=PRESETS[preset])
        self.params = params or HumaniserParams()
        self._rng = np.random.default_rng(1234)

    # -- public ----------------------------------------------------------
    def param_vector(self) -> np.ndarray:
        return self.params.as_vector()

    def set_param_vector(self, vec: Sequence[float]) -> None:
        self.params = HumaniserParams.from_vector(vec)

    def describe(self) -> str:
        return self.params.describe()

    def process(
        self,
        x: np.ndarray,
        sr: int,
        *,
        phrase_boundaries: Iterable[tuple[float, float]] | None = None,
        phoneme_segments: Iterable[tuple[float, float]] | None = None,
    ) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 2:
            return np.stack([self.process(ch, sr, phrase_boundaries=phrase_boundaries,
                                          phoneme_segments=phoneme_segments) for ch in x.T], axis=1)
        if len(x) == 0:
            return x.copy()
        spans = list(phrase_boundaries or [])
        segs = list(phoneme_segments or [])
        rng = np.random.default_rng(2024 + len(x) % 97)

        y = self._micro_timing(x, sr, rng)
        y = self._fir_stage(y, sr)
        y = self._micro_texture(y, sr, rng)
        y = self._biological_skin(y, sr, rng, spans, segs)
        return y

    # -- stage 0: micro timing -------------------------------------------
    def _micro_timing(self, x: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
        """Sub-perceptual timing wobble (fractional delay), max ~slop ms."""
        slop = self.params.micro_timing_slop_ms
        if slop <= 0:
            return x
        n = len(x)
        t = np.arange(n) / sr
        wobble = (np.sin(2 * np.pi * 0.7 * t + 0.3 * np.sin(2 * np.pi * 0.19 * t))
                  + 0.5 * np.sin(2 * np.pi * 1.3 * t + 1.7))
        wobble /= (np.max(np.abs(wobble)) + EPS)
        delay = (slop / 1000.0 * sr) * (0.5 + 0.5 * wobble)
        return self._fractional_delay(x, delay)

    # -- stage 1: FIR ----------------------------------------------------
    def _fir_stage(self, x: np.ndarray, sr: int, n_fft: int = 2048) -> np.ndarray:
        p = self.params
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        logf = np.log2(np.maximum(freqs, 20.0))

        def shelf(fc: float, gain: float, high: bool, slope: float = 6.0) -> np.ndarray:
            w = 1.0 / (1.0 + np.exp(-(logf - math.log2(fc)) * slope))
            return gain * (w if high else (1.0 - w))

        def peak(fc: float, gain: float, width_oct: float = 0.8) -> np.ndarray:
            return gain * np.exp(-0.5 * ((logf - math.log2(fc)) / (width_oct / 2.0)) ** 2)

        mag_db = np.zeros_like(freqs)
        mag_db += shelf(180.0, p.chest_resonance_db, high=False)
        mag_db += peak(280.0, p.nasal_peak_db, 0.7)
        mag_db += peak(900.0, p.nasal_dip_db, 0.9)
        mag_db += peak(3200.0, p.presence_db, 1.1)
        mag_db += peak(6500.0, p.deess_db, 0.6)
        mag_db += shelf(9000.0, p.air_shelf_db, high=True)
        mag_db += p.spectral_tilt_db * np.clip(logf - math.log2(1000.0), -3.0, 3.0)

        ir = np.fft.irfft(np.power(10.0, mag_db / 20.0), n_fft)
        ir = np.roll(ir, n_fft // 2) * np.hanning(n_fft)

        # early reflections baked into the same impulse response
        base = 0.008 + 0.018 * p.room_size
        for k in range(4):
            tap = int((base * (1.0 + 0.55 * k)) * sr)
            if tap < len(ir):
                ir[tap] += p.early_reflection_level * math.exp(-p.room_damping * 2.2 * k)
        ir /= (np.sum(np.abs(ir)) + EPS)
        return fftconvolve(x, ir, mode="same")

    # -- stage 2: micro texture -----------------------------------------
    def _micro_texture(self, x: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
        p = self.params
        n = len(x)
        t = np.arange(n) / sr

        # jitter + slow drift as a fractional-delay modulation
        rate = max(p.micro_jitter_rate_hz, 0.1)
        jitter = np.sin(2 * np.pi * rate * t + 0.7 * np.sin(2 * np.pi * 0.31 * t))
        drift = np.sin(2 * np.pi * 0.13 * t + 1.1)
        depth_ms = 0.02 * p.micro_jitter_depth_pct + 0.003 * p.slow_pitch_drift_cents
        delay = depth_ms / 1000.0 * sr * (0.6 * jitter + 0.4 * drift)
        y = self._fractional_delay(x, delay)

        # shimmer
        if p.shimmer_pct > 0:
            sh = self._lowpass_noise(n, sr, 12.0, rng)
            sh = sh / (np.std(sh) + EPS)
            y *= 1.0 + p.shimmer_pct / 100.0 * sh

        # even-harmonic warmth (asymmetric soft saturation)
        if p.even_harmonic_warmth > 0:
            w = p.even_harmonic_warmth
            bias = 0.08 * w
            y = np.tanh((y + bias) * (1.0 + 0.4 * w)) - math.tanh(bias * (1.0 + 0.4 * w))

        # glottal closure softness: blend toward a slightly low-passed copy
        if p.glottal_closure_softness > 0:
            s = p.glottal_closure_softness
            b, a = butter(1, min(0.45, 0.25 - 0.15 * s))
            y = (1.0 - 0.5 * s) * y + 0.5 * s * lfilter(b, a, y)

        # creak: amplitude irregularity in low-energy regions
        env = self._envelope(y, sr)
        f0_frames = self._estimate_f0_frames(y, sr)
        if len(f0_frames):
            frame_hz = np.repeat(f0_frames, int(np.ceil(n / len(f0_frames))))[:n]
        else:
            frame_hz = np.full(n, 120.0)
        creak = np.clip((p.creak_threshold_hz - frame_hz) / p.creak_threshold_hz, 0.0, 1.0)
        if np.any(creak > 0.05):
            am = 1.0 - 0.35 * creak * (0.5 + 0.5 * np.sin(2 * np.pi * 27.0 * t + 3.0 * np.sin(2 * np.pi * 6.0 * t)))
            y *= am

        # aspiration floor
        floor = 10.0 ** (p.aspiration_floor_db / 20.0)
        if floor > 0:
            asp = self._lowpass_noise(n, sr, 4000.0, rng)
            asp = lfilter([1.0, -0.9], [1.0], asp)
            y = y + asp * floor * np.clip(env / (np.max(env) + EPS), 0, 1)
        return y

    # -- stage 3: biological skin ---------------------------------------
    def _biological_skin(
        self,
        x: np.ndarray,
        sr: int,
        rng: np.random.Generator,
        spans: list[tuple[float, float]],
        segs: list[tuple[float, float]],
    ) -> np.ndarray:
        p = self.params
        n = len(x)
        y = x.copy()
        duration_s = n / sr

        # breaths at phrase boundaries (inhale before, exhale tail after)
        for k, (start_ms, end_ms) in enumerate(spans):
            fatigue = 1.0 - p.breath_fatigue * min(1.0, (k / max(len(spans), 1)))
            pre = int(0.33 * sr)
            i0 = int(start_ms / 1000.0 * sr) - pre
            if i0 > -pre and i0 < n:
                m = min(pre, n - max(i0, 0))
                if m > 0:
                    breath = self._breath_noise(m, sr, p.breath_noise_color, rng)
                    env = np.hanning(m)
                    gain = 10.0 ** (p.breath_in_gain_db / 20.0) * fatigue
                    y[max(i0, 0):max(i0, 0) + m] += breath * env * gain
            if p.exhale_tail > 0:
                j0 = int(end_ms / 1000.0 * sr)
                m = min(int(0.25 * sr * p.exhale_tail), n - j0)
                if m > 0:
                    breath = self._breath_noise(m, sr, p.breath_noise_color * 0.7, rng)
                    env = np.exp(-np.arange(m) / (0.35 * m)) * np.hanning(m)
                    y[j0:j0 + m] += breath * env * 10.0 ** ((p.breath_in_gain_db - 8) / 20.0) * fatigue

        # lip/tongue micro clicks at phoneme boundaries
        if p.lip_micro_click_rate_per_min > 0 and n > sr * 0.2:
            expected = p.lip_micro_click_rate_per_min / 60.0 * duration_s
            count = rng.poisson(expected)
            anchors = segs or [(i * duration_s * 1000.0 / max(count, 1), 0.0) for i in range(count)]
            for _ in range(count):
                a = anchors[int(rng.integers(0, len(anchors)))] if anchors else (0, 0)
                idx = int(a[0] / 1000.0 * sr) + int(rng.integers(-int(0.03 * sr), int(0.03 * sr) + 1))
                idx = int(np.clip(idx, 0, n - 1))
                m = int(0.004 * sr)
                if idx + m < n:
                    tt = np.arange(m) / sr
                    f = rng.uniform(2000, 5000)
                    click = np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.0008)
                    y[idx:idx + m] += click * 0.02 * rng.uniform(0.3, 1.0)

        # fricative turbulence roughness: modulate the HF band
        if p.fricative_roughness > 0:
            b, a = butter(2, min(0.95, 3000.0 / (sr / 2)), btype="high")
            hf = lfilter(b, a, y)
            mod = 1.0 + p.fricative_roughness * self._lowpass_noise(n, sr, 30.0, rng) * 0.6
            y = y + 0.35 * hf * (mod - 1.0)

        # plosive crispness: boost fast positive envelope transients
        if p.plosive_crispness > 0:
            env = self._envelope(y, sr)
            d = np.diff(env, prepend=env[0])
            onset = np.clip(d, 0, None)
            onset /= (np.max(onset) + EPS)
            emphasis = 1.0 + 1.5 * p.plosive_crispness * onset
            y = y * emphasis

        return y

    # -- utilities -------------------------------------------------------
    def _fractional_delay(self, x: np.ndarray, delay: np.ndarray) -> np.ndarray:
        n = len(x)
        idx = np.arange(n) - delay
        return np.interp(idx, np.arange(n), x, left=0.0, right=0.0)

    def _lowpass_noise(self, n: int, sr: int, cutoff: float, rng: np.random.Generator) -> np.ndarray:
        noise = rng.standard_normal(n)
        b, a = butter(2, min(0.99, cutoff / (sr / 2)))
        return lfilter(b, a, noise)

    def _envelope(self, x: np.ndarray, sr: int) -> np.ndarray:
        from scipy.ndimage import uniform_filter1d

        rect = np.abs(x)
        width = max(1, int(0.01 * sr))
        return uniform_filter1d(rect, size=width, mode="nearest")

    def _estimate_f0_frames(self, x: np.ndarray, sr: int, frame_ms: float = 40.0) -> np.ndarray:
        """Cheap autocorrelation pitch proxy on a decimated signal (for creak)."""
        dec = 4
        xd = np.asarray(x[::dec], dtype=np.float64)
        srd = sr / dec
        frame = max(int(frame_ms / 1000.0 * srd), 32)
        hop = frame * 2
        lo = max(int(srd / 400), 2)
        out = []
        for start in range(0, len(xd) - frame, hop):
            seg = xd[start:start + frame]
            if np.sqrt(np.mean(seg ** 2)) < 1e-4:
                out.append(120.0)
                continue
            seg = seg - np.mean(seg)
            corr = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
            hi = min(int(srd / 50), len(corr) - 1)
            if hi <= lo:
                out.append(120.0)
                continue
            lag = lo + int(np.argmax(corr[lo:hi]))
            out.append(srd / lag if lag else 120.0)
        return np.asarray(out, dtype=float)

    def _breath_noise(self, n: int, sr: int, color: float, rng: np.random.Generator) -> np.ndarray:
        noise = rng.standard_normal(n)
        cutoff = 900.0 + 5000.0 * float(np.clip(color, 0, 1))
        b, a = butter(2, min(0.99, cutoff / (sr / 2)))
        noise = lfilter(b, a, noise)
        noise = lfilter([1.0, -0.7], [1.0], noise)
        return noise / (np.max(np.abs(noise)) + EPS)

    # -- auto-fitting -----------------------------------------------------
    @classmethod
    def fit_from_reference(cls, reference: np.ndarray, sr: int) -> HumaniserParams:
        """Estimate best-fit parameters from a reference WAV (purely DSP)."""
        x = np.asarray(reference, dtype=np.float64)
        if x.ndim == 2:
            x = x.mean(axis=1)
        x = x[: int(30 * sr)]
        if len(x) < sr // 2:
            return HumaniserParams()
        freqs, psd = welch(x, fs=sr, nperseg=2048)
        psd_db = 10 * np.log10(psd + EPS)
        band = lambda lo, hi: float(np.mean(psd_db[(freqs >= lo) & (freqs < hi)])) if np.any((freqs >= lo) & (freqs < hi)) else 0.0
        ref = band(500, 1000)
        chest = np.clip(band(80, 200) - ref, -3, 4)
        nasal_peak = np.clip(band(220, 350) - ref, -2, 3)
        nasal_dip = np.clip(band(750, 1100) - ref, -4, 1)
        presence = np.clip(band(2500, 4500) - ref, -3, 3)
        air = np.clip(band(8000, 14000) - ref, -4, 3)
        deess = np.clip(-0.5 * (band(5500, 7500) - ref), -4, 1)
        # spectral tilt from log-log regression
        m = (freqs > 100) & (freqs < sr / 2 - 100)
        if m.sum() > 10:
            slope = float(np.polyfit(np.log2(freqs[m]), psd_db[m], 1)[0])
        else:
            slope = 0.0
        tilt = float(np.clip((slope + 6.0) * 0.5, -4, 4))

        # jitter/shimmer/HNR via parselmouth when available
        jitter, shimmer, hnr = 0.3, 1.8, 14.0
        try:
            import parselmouth
            from parselmouth.praat import call

            snd = parselmouth.Sound(x, sampling_frequency=sr)
            pp = call(snd, "To PointProcess (periodic, cc)", 60, 500)
            jitter = float(np.clip(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100.0, 0.0, 2.0))
            shimmer = float(np.clip(call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100.0, 0.0, 8.0))
            harm = snd.to_harmonicity()
            vals = harm.values[harm.values > -200]
            if len(vals):
                hnr = float(np.median(vals))
        except Exception:
            pass
        breathiness = float(np.clip((18.0 - hnr) / 18.0, 0.0, 1.0))
        room = float(np.clip((20.0 - hnr) / 25.0, 0.05, 0.8))
        return HumaniserParams(
            chest_resonance_db=float(chest),
            nasal_dip_db=float(nasal_dip),
            nasal_peak_db=float(nasal_peak),
            presence_db=float(presence),
            air_shelf_db=float(air),
            spectral_tilt_db=float(tilt),
            room_size=room,
            room_damping=float(np.clip(0.3 + room * 0.4, 0, 1)),
            early_reflection_level=float(np.clip(room * 0.4, 0, 0.4)),
            deess_db=float(deess),
            micro_jitter_rate_hz=5.0,
            micro_jitter_depth_pct=float(np.clip(jitter * 0.5, 0, 2)),
            shimmer_pct=float(np.clip(shimmer, 0, 10)),
            slow_pitch_drift_cents=float(np.clip(4 + jitter * 4, 0, 40)),
            even_harmonic_warmth=float(np.clip(0.1 + breathiness * 0.5, 0, 1)),
            glottal_closure_softness=float(np.clip(0.2 + breathiness * 0.6, 0, 1)),
            creak_threshold_hz=60.0,
            aspiration_floor_db=float(np.clip(-60 + breathiness * 15, -80, -30)),
            breath_in_gain_db=float(np.clip(-38 + breathiness * 10, -55, -20)),
            exhale_tail=0.3,
            breath_fatigue=float(np.clip(room * 0.6, 0, 1)),
            lip_micro_click_rate_per_min=20.0,
            fricative_roughness=float(np.clip(0.1 + breathiness * 0.5, 0, 1)),
            plosive_crispness=0.35,
            micro_timing_slop_ms=float(np.clip(2 + room * 12, 0, 25)),
            breath_noise_color=float(np.clip(0.3 + breathiness * 0.5, 0, 1)),
        )


class BypassHumaniser:
    """Zero-effect humaniser: returns the pure-DSP signal untouched."""

    params: HumaniserParams | None = None

    def param_vector(self) -> np.ndarray:
        return np.zeros(26, dtype=np.float64)

    def process(self, x: np.ndarray, sr: int, **kwargs: Any) -> np.ndarray:
        return np.array(x, dtype=np.float64, copy=True)

    def describe(self) -> str:
        return "BypassHumaniser (0 effect)"
