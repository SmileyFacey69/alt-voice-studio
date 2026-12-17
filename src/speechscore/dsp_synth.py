"""Pure-DSP source-filter speech & singing synthesizer.

Pipeline per speaker:

    glottal pulse train (Rosenberg/LF-style)  ─┐
    fricative noise                           ├─> time-varying 5-formant
    breath air noise                          ─┤   cascade resonator bank
    transient bursts / clicks (post-filter)    ─┘
                                              -> lip radiation
                                              -> LTAS speaker EQ
                                              -> stereo N-speaker mixer

No neural networks and no sampled speech are involved: every sample is
computed from the score's phonemes, formant targets and automation lanes.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Iterable, Literal

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import fftconvolve, lfilter, lfilter_zi

from .languages import LanguageRegistry, default_registry
from .models import (
    ArticulationMode,
    AutomationLane,
    LANE_DEFAULTS,
    LaneName,
    Phoneme,
    Phrase,
    Score,
    Speaker,
    VoicePreset,
)

log = logging.getLogger(__name__)

EPS = 1e-12


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def midi_to_hz(midi: np.ndarray | float) -> np.ndarray | float:
    return 440.0 * np.power(2.0, (np.asarray(midi, dtype=float) - 69.0) / 12.0)


def hz_to_midi(hz: np.ndarray | float) -> np.ndarray | float:
    return 69.0 + 12.0 * np.log2(np.maximum(np.asarray(hz, dtype=float), EPS) / 440.0)


def _resonator(freq_hz: float, bw_hz: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Two-pole resonator normalised to unity peak gain."""
    freq_hz = float(np.clip(freq_hz, 20.0, sr * 0.45))
    bw_hz = float(np.clip(bw_hz, 8.0, 4000.0))
    r = math.exp(-math.pi * bw_hz / sr)
    theta = 2.0 * math.pi * freq_hz / sr
    a = np.array([1.0, -2.0 * r * math.cos(theta), r * r])
    peak = (1.0 - r) * math.sqrt(max(1.0 - 2.0 * r * math.cos(2.0 * theta) + r * r, EPS))
    b = np.array([peak])
    return b, a


def _antiresonator(freq_hz: float, bw_hz: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    freq_hz = float(np.clip(freq_hz, 20.0, sr * 0.45))
    r = math.exp(-math.pi * max(bw_hz, 8.0) / sr)
    theta = 2.0 * math.pi * freq_hz / sr
    b = np.array([1.0, -2.0 * r * math.cos(theta), r * r])
    a = np.array([1.0, -r])
    return b, a


def _smooth_1p(x: np.ndarray, sr: int, tau_ms: float) -> np.ndarray:
    return _one_pole_lfilter(x, sr, tau_ms)


def _one_pole_lfilter(x: np.ndarray, sr: int, tau_ms: float) -> np.ndarray:
    if tau_ms <= 0 or len(x) == 0:
        return x
    alpha = math.exp(-1.0 / max(sr * tau_ms / 1000.0, 1e-9))
    return lfilter([1 - alpha], [1, -alpha], x)


def _moving_average(x: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or len(x) == 0:
        return x
    from scipy.ndimage import uniform_filter1d

    return uniform_filter1d(x, size=width, mode="nearest")


def _fill_nan(x: np.ndarray, value: float = 0.0) -> np.ndarray:
    x = x.copy()
    bad = np.isnan(x)
    if bad.all():
        x[:] = value
    elif bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def _soft_limit(x: np.ndarray, ceiling: float = 0.95) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > ceiling:
        x = np.tanh(x / peak * 1.15) * ceiling
    return x


@dataclass
class SynthConfig:
    sample_rate: int = 48000
    block_size: int = 256
    seed: int = 7
    pitch_mode: Literal["auto", "speech", "musical_midi"] = "auto"
    portamento_ms: float = 70.0
    creak_hz: float = 70.0
    tail_ms: float = 350.0
    nasal_pole_hz: float = 270.0
    max_formants: int = 5


@dataclass
class _Controls:
    n: int
    f0: np.ndarray
    voice: np.ndarray
    noise: np.ndarray
    breath: np.ndarray
    tension: np.ndarray
    breathiness: np.ndarray
    nasality: np.ndarray
    formants: np.ndarray  # (5, n)
    bandwidths: np.ndarray  # (5, n)
    loud_gain: np.ndarray
    transients: list[tuple[int, str, list[float], float]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Synthesizer
# ---------------------------------------------------------------------------

class SpeechSynthesizer:
    """Renders a :class:`~speechscore.models.Score` with pure DSP."""

    def __init__(
        self,
        score: Score,
        registry: LanguageRegistry | None = None,
        config: SynthConfig | None = None,
    ) -> None:
        self.score = score
        self.registry = registry or default_registry()
        self.config = config or SynthConfig(sample_rate=score.sample_rate)
        self.sr = self.config.sample_rate
        if score.sample_rate != self.sr:
            raise ValueError(
                f"score sample_rate {score.sample_rate} != synth sample_rate {self.sr}"
            )
        self.n = int(math.ceil((score.duration_ms + self.config.tail_ms) / 1000.0 * self.sr))
        self.n = max(self.n, int(0.5 * self.sr))
        self._rng = np.random.default_rng(self.config.seed)

    # -- public API ------------------------------------------------------
    def render(self, humaniser=None) -> np.ndarray:
        """Render the full score to a stereo float32 array ``(n, 2)``.

        ``humaniser`` may be any object with ``process(x, sr, ...)`` such as
        :class:`~speechscore.humaniser.HumaniserFilter` or
        :class:`~speechscore.humaniser.BypassHumaniser`.
        """
        stereo = np.zeros((self.n, 2), dtype=np.float64)
        spans_by_speaker: dict[str, list[tuple[float, float]]] = {}
        segs_by_speaker: dict[str, list[tuple[float, float]]] = {}
        for start, end, sp in self.score.phrase_spans():
            spans_by_speaker.setdefault(sp, []).append((start, end))
        for sp, ph, start, end in self.score.iter_phonemes():
            segs_by_speaker.setdefault(sp, []).append((start, end))

        for speaker in self.score.speakers:
            if speaker.mute:
                continue
            mono = self._render_speaker(speaker)
            if humaniser is not None:
                mono = humaniser.process(
                    mono,
                    self.sr,
                    phrase_boundaries=spans_by_speaker.get(speaker.id, []),
                    phoneme_segments=segs_by_speaker.get(speaker.id, []),
                )
            gain = 10.0 ** (speaker.gain_db / 20.0) / (1.0 + 0.6 * speaker.distance_m)
            pan = float(np.clip(speaker.pan, -1.0, 1.0))
            theta = (pan + 1.0) * math.pi / 4.0
            gl, gr = math.cos(theta), math.sin(theta)
            delay = int((0.006 + 0.004 * speaker.distance_m) * self.sr)
            if delay > 0 and delay < len(mono):
                early = np.zeros_like(mono)
                early[delay:] = mono[:-delay] * (0.22 / (1.0 + speaker.distance_m))
                mono = mono + early
            stereo[:, 0] += gl * gain * mono
            stereo[:, 1] += gr * gain * mono

        stereo = _soft_limit(stereo, 0.92)
        return stereo.astype(np.float32)

    def render_mono(self, speaker_id: str | None = None) -> np.ndarray:
        """Render one speaker (or the sum) as mono, useful for tests."""
        if speaker_id is None:
            return self.render().mean(axis=1)
        return self._render_speaker(self.score.speaker(speaker_id))

    # -- speaker rendering ----------------------------------------------
    def _render_speaker(self, speaker: Speaker) -> np.ndarray:
        ctrl = self._build_controls(speaker)
        y = self._excite_and_filter(ctrl, speaker)
        # transient bursts (plosives / clicks) after the formant filter
        for idx, kind, burst_freq, amp in ctrl.transients:
            burst = self._make_transient(kind, burst_freq, amp)
            end = min(idx + len(burst), len(y))
            if end > idx:
                y[idx:end] += burst[: end - idx]
        # lip radiation
        y = lfilter([1.0, -0.97], [1.0], y)
        # spectral tilt from the preset
        tilt = float(np.clip(-speaker.preset.spectral_tilt_db / 22.0, 0.0, 0.85)) if speaker.preset else 0.3
        if tilt > 0.01:
            y = lfilter([1.0 - tilt], [1.0, -tilt], y)
        # LTAS EQ overlay
        if speaker.preset and len(speaker.preset.ltas_bands_db) == 8:
            fir = self._ltas_fir(speaker.preset.ltas_bands_db)
            y = fftconvolve(y, fir, mode="same")
        # normalise the speaker track, preserving its internal dynamics
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 1e-6:
            y *= 0.8 / peak
        return y

    # -- controls --------------------------------------------------------
    def _speaker_phrases(self, speaker: Speaker) -> list[Phrase]:
        return [p for p in self.score.phrases if p.speaker == speaker.id]

    def _lane_array(self, name: str | LaneName, speaker: Speaker) -> np.ndarray:
        name = LaneName(name).value if not isinstance(name, LaneName) else name.value
        default = LANE_DEFAULTS[name]
        t = np.arange(self.n) / self.sr * 1000.0
        out = np.full(self.n, default, dtype=np.float64)

        def eval_lane(lane: AutomationLane, mask: np.ndarray | None = None) -> None:
            pts = lane.points
            xs = np.array([p.t_ms for p in pts], dtype=float)
            ys = np.array([p.value for p in pts], dtype=float)
            # de-duplicate x
            keep = np.concatenate([[True], np.diff(xs) > 1e-9])
            xs, ys = xs[keep], ys[keep]
            tt = t if mask is None else t[mask]
            if len(xs) == 1:
                vals = np.full_like(tt, ys[0])
            elif lane.interpolation.value == "linear":
                vals = np.interp(tt, xs, ys)
            elif lane.interpolation.value == "step":
                idx = np.searchsorted(xs, tt, side="right") - 1
                vals = ys[np.clip(idx, 0, len(ys) - 1)]
            else:
                interp = PchipInterpolator(xs, ys, extrapolate=True)
                vals = interp(tt)
            if mask is None:
                out[:] = vals
            else:
                out[mask] = vals

        for lane in self.score.lanes:
            if lane.name.value == name and lane.speaker in (None, speaker.id):
                eval_lane(lane)
        for phrase in self._speaker_phrases(speaker):
            mask = (t >= phrase.start_ms) & (t <= phrase.end_ms)
            if not mask.any():
                continue
            for lane in phrase.lanes:
                if lane.name.value == name and lane.speaker in (None, speaker.id):
                    # pitch_midi starts as NaN outside the phrase (speech mode)
                    eval_lane(lane, mask)
        return out

    def _build_controls(self, speaker: Speaker) -> _Controls:
        n, sr = self.n, self.sr
        preset = speaker.preset or VoicePreset()
        f_sum = np.zeros((5, n))
        bw_sum = np.zeros((5, n))
        w_sum = np.zeros(n)
        voice = np.zeros(n)
        noise = np.zeros(n)
        breath = np.zeros(n)
        tension = np.zeros(n)
        breathiness = np.zeros(n)
        nasality = np.zeros(n)
        stress = np.zeros(n)
        tone = np.zeros(n)
        transients: list[tuple[int, str, list[float], float]] = []

        for phrase in self._speaker_phrases(speaker):
            t = phrase.start_ms
            for word in phrase.words:
                wt = t
                prev: Phoneme | None = None
                for ph in word.phonemes:
                    overlap = 0.0 if prev is None else min(prev.overlap_out_ms, ph.overlap_in_ms)
                    start = wt if prev is None else wt - overlap
                    end = start + ph.duration_ms
                    self._fill_phoneme(
                        ph, start, end, speaker, preset,
                        f_sum, bw_sum, w_sum, voice, noise, breath,
                        tension, breathiness, nasality, stress, tone, transients,
                    )
                    wt = end
                    prev = ph
                t += word.duration_ms

        # normalise formant accumulation
        good = w_sum > 1e-6
        f_mean = np.zeros((5, n))
        bw_mean = np.zeros((5, n))
        for k in range(5):
            f_mean[k] = _fill_nan(np.where(good, f_sum[k] / np.maximum(w_sum, EPS), np.nan), 500.0 + 1000.0 * k)
            bw_mean[k] = _fill_nan(np.where(good, bw_sum[k] / np.maximum(w_sum, EPS), np.nan), 100.0 + 40.0 * k)
            f_mean[k] = _moving_average(f_mean[k], max(3, int(0.006 * sr)))
            bw_mean[k] = _moving_average(bw_mean[k], max(3, int(0.006 * sr)))
        # clip formants into a safe range
        for k in range(5):
            f_mean[k] = np.clip(f_mean[k], 80.0, sr * 0.42)
            bw_mean[k] = np.clip(bw_mean[k], 20.0, 2000.0)

        for arr in (voice, noise, breath, tension, breathiness, nasality, stress, tone):
            np.clip(arr, 0.0, 2.0, out=arr)

        # add global articulation lanes
        lane_breath = self._lane_array("breathiness", speaker)
        lane_tension = self._lane_array("tension", speaker)
        lane_nasality = self._lane_array("nasality", speaker)
        breathiness = np.clip(breathiness + 0.6 * lane_breath, 0, 1.5)
        tension = np.clip(tension * 0.5 + 0.5 * lane_tension, 0, 1.0)
        nasality = np.clip(nasality + 0.5 * lane_nasality, 0, 1.0)

        # ---- F0 ---------------------------------------------------------
        pitch_st = self._lane_array("pitch_semitones_rel", speaker)
        midi = self._lane_array("pitch_midi", speaker)
        if self.config.pitch_mode == "musical_midi" and np.isnan(midi).all():
            log.warning("pitch_mode='musical_midi' but the score has no pitch_midi lane")
        base = float(preset.f0_median_hz)
        f0 = base * np.power(2.0, pitch_st / 12.0)

        t_ms = np.arange(n) / sr * 1000.0
        # Phrases with an explicit pitch lane are "pitch-locked": do not add
        # declination or stress lifts on top of an externally supplied contour
        # (used by analysis-driven reconstruction).
        pitch_locked = np.zeros(n, dtype=bool)
        for phrase in self._speaker_phrases(speaker):
            if any(l.name.value == LaneName.pitch_semitones_rel.value for l in phrase.lanes):
                pitch_locked |= (t_ms >= phrase.start_ms) & (t_ms <= phrase.end_ms)
        for phrase in self._speaker_phrases(speaker):
            mask = (t_ms >= phrase.start_ms) & (t_ms <= phrase.end_ms) & ~pitch_locked
            if not mask.any():
                continue
            dur = max(phrase.duration_ms, 1.0)
            progress = np.clip((t_ms[mask] - phrase.start_ms) / dur, 0.0, 1.0)
            decl = float(self.registry.get(
                str(phrase.tags.get("lang", "af-ZA")) if str(phrase.tags.get("lang", "af-ZA")) in self.registry.codes() else "af-ZA"
            ).prosody.get("declination_st", -2.0))
            f0[mask] *= np.power(2.0, decl * progress / 12.0)
            if phrase.tags.get("question"):
                rise = 5.0 * np.clip((progress - 0.75) / 0.25, 0, 1) ** 2
                f0[mask] *= np.power(2.0, rise / 12.0)

        # stress and tone lifts (smoothed keypoint arrays already)
        lift = float(self.registry.get("af-ZA").prosody.get("stressed_pitch_lift_st", 2.5))
        f0 *= np.power(2.0, (stress * lift + tone * 2.0) * (~pitch_locked) / 12.0)

        # musical MIDI overrides speech intonation where defined
        valid = ~np.isnan(midi)
        if valid.any():
            f_midi = np.asarray(midi_to_hz(np.where(valid, midi, 69.0)), dtype=float)
            f_smooth = _one_pole_lfilter(f_midi, sr, self.config.portamento_ms)
            f0[valid] = f_smooth[valid]

        # vibrato (applies to speech and singing alike)
        vib_rate = self._lane_array("vibrato_rate_hz", speaker)
        vib_depth = self._lane_array("vibrato_depth_cents", speaker)
        if np.max(vib_depth) > 0.5:
            rate = np.maximum(vib_rate, 0.5)
            vib_phase = 2 * np.pi * np.cumsum(rate) / sr
            f0 *= np.power(2.0, (vib_depth * np.sin(vib_phase)) / 1200.0)

        # jitter: low-passed random walk
        if preset.jitter_pct > 0:
            rng = np.random.default_rng(self.config.seed + 11)
            j = _one_pole_lfilter(rng.standard_normal(n), sr, 8.0)
            j /= (np.std(j) + EPS)
            f0 *= 1.0 + (preset.jitter_pct / 100.0) * j

        f0 = np.clip(f0, 40.0, sr * 0.4)
        f0 = _moving_average(f0, max(3, int(0.005 * sr)))

        # loudness automation
        loud = self._lane_array("loudness_db", speaker)
        loud_gain = np.power(10.0, loud / 20.0)

        # shimmer on voiced amplitude
        if preset.shimmer_pct > 0:
            rng = np.random.default_rng(self.config.seed + 23)
            sh = _one_pole_lfilter(rng.standard_normal(n), sr, 15.0)
            sh /= (np.std(sh) + EPS)
            voice = voice * (1.0 + preset.shimmer_pct / 100.0 * sh)

        return _Controls(
            n=n, f0=f0, voice=voice, noise=noise, breath=breath,
            tension=tension, breathiness=breathiness, nasality=nasality,
            formants=f_mean, bandwidths=bw_mean, loud_gain=loud_gain,
            transients=transients,
        )

    def _fill_phoneme(
        self,
        ph: Phoneme,
        start_ms: float,
        end_ms: float,
        speaker: Speaker,
        preset: VoicePreset,
        f_sum: np.ndarray,
        bw_sum: np.ndarray,
        w_sum: np.ndarray,
        voice: np.ndarray,
        noise: np.ndarray,
        breath: np.ndarray,
        tension: np.ndarray,
        breathiness: np.ndarray,
        nasality: np.ndarray,
        stress: np.ndarray,
        tone: np.ndarray,
        transients: list[tuple[int, str, list[float], float]],
    ) -> None:
        sr = self.sr
        s0 = int(round(start_ms / 1000.0 * sr))
        s1 = int(round(end_ms / 1000.0 * sr))
        s0, s1 = max(0, s0), min(self.n, s1)
        if s1 - s0 < 2:
            return
        seg_len = s1 - s0

        try:
            pack = self.registry.get(ph.lang or "af-ZA")
        except KeyError:
            pack = self.registry.get("af-ZA")
        spec = pack.phoneme_spec(ph.ipa)
        ptype = str(spec.get("type", "consonant"))

        formants = ph.formants_hz or spec.get("formants") or [500, 1500, 2500, 3300, 4200]
        bandwidths = ph.bandwidths_hz or spec.get("bandwidths") or [90, 110, 160, 220, 280]
        formants = list(formants) + [500 + 900 * k for k in range(len(formants), 5)]
        bandwidths = list(bandwidths) + [120 + 60 * k for k in range(len(bandwidths), 5)]
        if not ph.tags.get("formants_absolute"):
            formants = [f * preset.vocal_tract_scale for f in formants[:5]]

        # articulation-dependent excitation
        mode = ph.articulation
        vgain, ngain, bgain = self._excitation_gains(ptype, spec, mode)
        if ph.tags.get("silent"):
            vgain = ngain = bgain = 0.0
        tgain = 0.5
        ngain_nasal = 0.12 if spec.get("nasal") else 0.0

        # envelope: raised-cosine ramps honouring coarticulation windows
        ramp_in = int(np.clip(ph.overlap_in_ms, 2, max(seg_len / 2, 2)) / 1000.0 * sr)
        ramp_out = int(np.clip(ph.overlap_out_ms, 2, max(seg_len / 2, 2)) / 1000.0 * sr)
        w = np.ones(seg_len)
        if ramp_in > 1:
            w[:ramp_in] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp_in))
        if ramp_out > 1:
            w[-ramp_out:] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, ramp_out))

        # trill amplitude modulation
        if ptype in {"trill"}:
            tt = np.arange(seg_len) / sr
            w *= 0.55 + 0.45 * np.cos(2 * np.pi * 26.0 * tt)

        # plosive: closure then burst
        if ptype == "plosive":
            closure_ms = float(spec.get("closure_ms", 40))
            closure_n = int(min(seg_len * 0.8, closure_ms / 1000.0 * sr))
            w[:closure_n] *= 0.03 if spec.get("voiced") else 0.0
            burst_idx = s0 + closure_n
            formants_burst = [float(f) for f in formants[:3]]
            transients.append((burst_idx, "ejective" if mode == ArticulationMode.ejective else "plosive",
                               formants_burst, 0.55 if mode != ArticulationMode.ejective else 0.9))
        # clicks: closure then short burst with place-appropriate transient, aspiration after
        if ptype == "click" or mode == ArticulationMode.click:
            click_kind = "click_nasal" if spec.get("nasal") else ("click_voiced" if spec.get("voiced") else "click")
            # Model closure: silence at the start of the click segment
            closure_ms = float(spec.get("closure_ms", 55))
            closure_n = int(min(seg_len, closure_ms / 1000.0 * sr))
            w[:closure_n] *= 0.01  # effectively silence during closure
            # Place-specific burst frequency (not oral formants, to avoid vowel resonance leaking)
            click_kw = spec.get("click_kind", "alveolar")
            if click_kw == "dental":
                burst_freq = 5500.0
            elif click_kw == "lateral":
                burst_freq = 2500.0
            elif click_kw == "palatal":
                burst_freq = 2200.0
            else:  # alveolar
                burst_freq = 3000.0
            # Transient at start of click segment; _make_transient will prepend closure silence
            click_idx = s0
            transients.append((click_idx, click_kind, burst_freq, 0.85))

        # accumulate
        idx = slice(s0, s1)
        w_sum[idx] += w
        for k in range(5):
            f_sum[k, idx] += w * formants[k]
            bw_sum[k, idx] += w * bandwidths[k]
        voice[idx] = np.maximum(voice[idx], w * vgain)
        noise[idx] = np.maximum(noise[idx], w * ngain)
        breath[idx] = np.maximum(breath[idx], w * bgain)
        tension[idx] = np.maximum(tension[idx], w * tgain)
        breathiness[idx] = np.maximum(breathiness[idx], w * (0.5 if mode == ArticulationMode.breathy else 0.1))
        nasality[idx] = np.maximum(nasality[idx], w * ngain_nasal)
        stress[idx] = np.maximum(stress[idx], w * ph.stress)
        tone_val = 1.0 if ph.tone == "H" else (-0.6 if ph.tone == "L" else 0.0)
        tone[idx] = np.maximum(tone[idx], w * tone_val)

    @staticmethod
    def _excitation_gains(ptype: str, spec: dict, mode: ArticulationMode) -> tuple[float, float, float]:
        v, nz, br = 0.0, 0.0, 0.02
        if ptype in {"vowel", "diphthong"}:
            v, nz, br = 1.0, 0.02, 0.03
        elif ptype == "nasal":
            v, nz, br = 0.85, 0.0, 0.02
        elif ptype in {"approximant", "liquid", "tap", "trill"}:
            v, nz, br = 0.8, 0.02, 0.03
        elif ptype in {"fricative", "affricate"}:
            if spec.get("voiced"):
                v, nz, br = 0.35, 0.65, 0.04
            else:
                v, nz, br = 0.0, 1.0, 0.05
        elif ptype == "plosive":
            v = 0.25 if spec.get("voiced") else 0.05
            nz = 0.15
        elif ptype == "click":
            v = 0.15 if spec.get("voiced") else 0.0
            nz = 0.35
        if mode == ArticulationMode.whisper:
            v, nz, br = 0.0, 0.35, 1.0
        elif mode == ArticulationMode.breathy:
            v, br = v * 0.8, br + 0.55
        elif mode == ArticulationMode.creaky:
            v = max(v, 0.7)
        elif mode == ArticulationMode.pressed:
            v, br = v * 1.1, 0.0
        elif mode == ArticulationMode.ejective:
            v, nz = v * 0.6, nz + 0.4
        return v, nz, br

    def _stable_seed(self, speaker_id: str) -> int:
        import zlib

        return (self.config.seed + zlib.crc32(speaker_id.encode("utf-8"))) % (2**31)

    # -- excitation + filtering -----------------------------------------
    def _excite_and_filter(self, ctrl: _Controls, speaker: Speaker) -> np.ndarray:
        n, sr = ctrl.n, self.sr
        preset = speaker.preset or VoicePreset()
        rng = np.random.default_rng(self._stable_seed(speaker.id))

        # --- glottal source ---------------------------------------------
        phase = np.cumsum(ctrl.f0) / sr
        phase = np.mod(phase, 1.0)
        oq = np.clip(
            preset.open_quotient - 0.12 * (ctrl.tension - 0.5) + 0.06 * (ctrl.breathiness - 0.4),
            0.35,
            0.82,
        )
        tp = oq * 0.62
        tn = oq * 0.38
        rising = 0.5 * (1.0 - np.cos(np.pi * np.clip(phase / tp, 0, 1)))
        falling = 0.5 * (1.0 + np.cos(np.pi * np.clip((phase - tp) / tn, 0, 1)))
        flow = np.where(phase < tp, rising, np.where(phase < oq, falling, 0.0))
        glottal = np.diff(flow, prepend=0.0)
        glottal /= (np.std(glottal[ctrl.voice > 0.02]) + EPS) if np.any(ctrl.voice > 0.02) else 1.0

        # creak: period doubling + irregularity below the threshold
        creak = np.clip((self.config.creak_hz - ctrl.f0) / self.config.creak_hz, 0.0, 1.0)
        if np.any(creak > 0.01):
            mod = 1.0 - 0.45 * creak * (0.5 + 0.5 * np.cos(np.pi * phase))
            glottal *= mod
            glottal += 0.06 * creak * rng.standard_normal(n)

        # aspiration
        aspiration = _one_pole_lfilter(rng.standard_normal(n), sr, 0.4)
        aspiration = lfilter([1.0, -0.95], [1.0], aspiration)  # high-pass
        aspiration *= ctrl.breathiness * 0.5

        voiced_exc = glottal * ctrl.voice + aspiration * ctrl.voice

        # --- noise source ----------------------------------------------
        noise = rng.standard_normal(n)
        noise = lfilter([1.0, -0.85], [1.0], noise)  # brighten
        noise_exc = noise * ctrl.noise

        # --- breath source ---------------------------------------------
        breath = _one_pole_lfilter(rng.standard_normal(n), sr, 0.25)
        breath = lfilter([1.0, -0.8], [1.0], breath)
        breath_exc = breath * ctrl.breath

        # --- time-varying formant filtering ----------------------------
        # Voiced excitation goes through the cascade (harmonics sit in the
        # formant bands).  Noise/breath go through a parallel bank, because a
        # narrow cascade would annihilate broadband aperiodic energy.
        y_voice = self._tv_cascade(voiced_exc * ctrl.loud_gain, ctrl.formants, ctrl.bandwidths, ctrl.nasality)
        y_noise = self._tv_parallel((noise_exc * 0.35 + breath_exc * 0.22) * ctrl.loud_gain,
                                   ctrl.formants, ctrl.bandwidths)

        def active_rms(sig: np.ndarray, env: np.ndarray) -> float:
            m = env > 0.05
            if not m.any():
                return 1.0
            return float(np.sqrt(np.mean(sig[m] ** 2))) + EPS

        # Equalise the two paths, then gate aperiodic energy by voicing: weak
        # aspiration during phonation, dominant in unvoiced/whispered sounds.
        y_voice /= active_rms(y_voice, ctrl.voice)
        y_noise /= active_rms(y_noise, ctrl.noise + ctrl.breath)
        balance = np.clip(0.03 + 0.97 * (1.0 - np.clip(ctrl.voice, 0.0, 1.0)), 0.03, 1.0)
        return 0.6 * y_voice + 0.6 * y_noise * balance

    def _tv_cascade(
        self,
        x: np.ndarray,
        formants: np.ndarray,
        bandwidths: np.ndarray,
        nasality: np.ndarray,
    ) -> np.ndarray:
        n, sr = len(x), self.sr
        block = self.config.block_size
        y = x.copy()
        states = [np.zeros(2) for _ in range(6)]
        nasal_f = self.config.nasal_pole_hz
        for start in range(0, n, block):
            end = min(start + block, n)
            for k in range(5):
                f = float(np.mean(formants[k, start:end]))
                bw = float(np.mean(bandwidths[k, start:end]))
                b, a = _resonator(f, bw, sr)
                y[start:end], states[k] = lfilter(b, a, y[start:end], zi=states[k])
            # nasal pole: bandwidth widens when nasality is low
            nas = float(np.mean(nasality[start:end]))
            b, a = _resonator(nasal_f, 160.0 + (1.0 - min(nas, 1.0)) * 900.0, sr)
            y[start:end], states[5] = lfilter(b, a, y[start:end], zi=states[5])
        return y

    def _tv_parallel(
        self,
        x: np.ndarray,
        formants: np.ndarray,
        bandwidths: np.ndarray,
    ) -> np.ndarray:
        """Parallel formant bank for aperiodic (noise/breath) excitation."""
        n, sr = len(x), self.sr
        block = self.config.block_size
        y = np.zeros(n)
        states = [np.zeros(2) for _ in range(3)]
        weights = (1.0, 0.6, 0.35)
        for start in range(0, n, block):
            end = min(start + block, n)
            for k in range(3):
                f = float(np.mean(formants[k, start:end]))
                bw = float(np.mean(bandwidths[k, start:end])) * 1.6 + 60.0
                b, a = _resonator(f, bw, sr)
                out, states[k] = lfilter(b, a, x[start:end], zi=states[k])
                y[start:end] += weights[k] * out
        return y * 0.55

    def _make_transient(self, kind: str, formants_or_freq: list[float] | float, amp: float) -> np.ndarray:
        """Generate a transient (click, plosive burst, or ejective).

        ``formants_or_freq`` can be either:
        - A list of formants [f1, f2, f3] for plosive/ejective bursts (original API)
        - A single float burst_freq in Hz for click place-specific transients (new API)
        """
        sr = self.sr

        # Determine if we got a list or a scalar
        if isinstance(formants_or_freq, (list, tuple)):
            formants = list(formants_or_freq)
            # Plosive / ejective burst path
            if kind == "ejective":
                m = int(0.02 * sr)
                t = np.arange(m) / sr
                sig = np.random.default_rng(self.config.seed + 6).standard_normal(m) * np.exp(-t / 0.004)
                for f in formants[:2]:
                    b, a = _resonator(f, 220.0, sr)
                    sig = lfilter(b, a, sig)
            else:  # plosive burst
                m = int(0.01 * sr)
                t = np.arange(m) / sr
                sig = np.random.default_rng(self.config.seed + 7).standard_normal(m) * np.exp(-t / 0.0025)
                for f in formants[:2]:
                    b, a = _resonator(f, 260.0, sr)
                    sig = lfilter(b, a, sig)
        else:
            # Click-specific path: formants_or_freq is a float burst_freq in Hz
            burst_freq = float(formants_or_freq)
            # Burst duration: very short, 10-30 ms
            dur = 0.025 if kind == "click" else 0.015
            m = int(dur * sr)
            t = np.arange(m) / sr
            # Place-appropriate transient: high-frequency ring + shaped noise
            ring = np.sin(2 * np.pi * burst_freq * t) * np.exp(-t / 0.003)
            noise = np.random.default_rng(self.config.seed + 5).standard_normal(m) * np.exp(-t / 0.0015)
            sig = 0.7 * ring + 0.3 * noise
            # Aspiration/air after the burst, especially for voiced clicks
            if kind == "click_voiced":
                aspire_n = int(0.025 * sr)
                aspire = np.random.default_rng(self.config.seed + 5).standard_normal(aspire_n) * np.exp(-np.arange(aspire_n) / 1000.0 / sr)
                sig = np.concatenate([sig, aspire])
                sig *= 0.7
            elif kind == "click_nasal":
                # Nasal clicks get a small trailing noise tail
                aspire_n = int(0.015 * sr)
                aspire = np.random.default_rng(self.config.seed + 5).standard_normal(aspire_n) * np.exp(-np.arange(aspire_n) / 1000.0 / sr)
                sig = np.concatenate([sig, aspire])
            # Prepend closure silence: the closure was already zeroed in _fill_phoneme
            # via w[:closure_n] *= 0.01, so the burst starts after the silent closure.
            # To make the transient self-contained, prepend a silence segment of
            # nominal closure duration (will be overlapped by the window zeroing effect).
            closure_n = int(0.055 * sr)  # ~55 ms default closure
            silent = np.zeros(closure_n)
            sig = np.concatenate([silent, sig])

        sig /= (np.max(np.abs(sig)) + EPS)
        return sig * amp

    def _ltas_fir(self, bands_db: list[float], n_fft: int = 1024) -> np.ndarray:
        sr = self.sr
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        centers = [125, 375, 750, 1500, 3000, 5000, 7000, 11000]
        mag_db = np.interp(freqs, centers, bands_db)
        mag = np.power(10.0, mag_db / 20.0)
        fir = np.fft.irfft(mag, n_fft)
        fir = np.roll(fir, n_fft // 2) * np.hanning(n_fft)
        fir /= (np.sum(np.abs(fir)) + EPS)
        return fir


def synthesize(
    score: Score,
    humaniser=None,
    registry: LanguageRegistry | None = None,
    config: SynthConfig | None = None,
) -> np.ndarray:
    """Convenience one-shot renderer returning stereo float32 ``(n, 2)``."""
    return SpeechSynthesizer(score, registry=registry, config=config).render(humaniser=humaniser)
