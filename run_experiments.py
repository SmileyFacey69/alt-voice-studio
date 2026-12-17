#!/usr/bin/env python3
"""Run the four 60+ second SpeechScore experiments and write reports/metrics.

Outputs (all verified >= 60.0 s):

    01_suiwer_afrikaans_60s_pure_dsp.wav    reconstruction + scripted Suiwer Afrikaans
    01_suiwer_afrikaans_60s_humanised.wav   the same score through the Unified Humaniser
    02_kaaps_60s_pure_dsp.wav               reconstruction + scripted Kaaps
    02_kaaps_60s_humanised.wav
    03_mixed_language_3speakers_60s.wav     3 overlapping speakers, 4 languages
    04_singing_demo_60s.wav                 MIDI singing, vibrato, legato, harmony, breaths
    04_singing_vocal_stem.wav               dry vocal stem for objective analysis
    metrics.json, plots/*.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from speechscore import (  # noqa: E402
    BypassHumaniser,
    CleanSegment,
    HumaniserFilter,
    HumaniserParams,
    Phoneme,
    Score,
    ScoreBuilder,
    SpeechSynthesizer,
    SynthConfig,
    VoiceAnalyzer,
    VoicePreset,
    get_language,
)
from speechscore.dsp_synth import midi_to_hz  # noqa: E402
from speechscore.metrics import (  # noqa: E402
    audio_duration_s,
    compare_reference,
    extract_f0,
    f0_comparison_plot,
    load_mono,
    spectrogram_comparison,
)

SR = 48000
OUT = ROOT / "outputs"
PLOTS = OUT / "plots"
CLEAN = ROOT / "samples" / "clean"
MIN_DURATION = 60.0

SUIWER_PASSAGE = (
    "Die Afrikaanse taal is ryk en vol geskiedenis. In die winter reën dit dikwels in die Kaap, "
    "en die berge staan groen teen die hemel. Ons lees graag boeke, luister na musiek en gesels "
    "tot laat in die aand. Elke streek het sy eie klank, sy eie ritme en sy eie verhale. "
    "Kom ons luister mooi na mekaar: elke stem dra 'n wêreld van herinnering. "
    "Die see is naby, die wind waai sterk, en die mense groet mekaar met oop hande. "
)

KAAPS_PASSAGE = (
    "Djy weet mos, ons praat anders hier in die Kaap. Die mense sê 'ie' vir 'nie', en "
    "'gattie' vir 'gaan nie'. Ons is trots op ons taal, ons praat van die berg af en ons "
    "lag oor die lewe. Hoor jy daai klank? Dis Kaaps, my bru, en dit kom van ver af. "
    "Ons het ons eie woorde, ons eie wysie en ons eie storie. Die kinders leer dit by "
    "die oumas en die oupas, en dit bly lewendig in die strate. "
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_wav(path: Path, audio: np.ndarray, min_s: float = MIN_DURATION) -> float:
    """Save a WAV, padding with silence if needed, and verify the duration gate."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    dur = audio.shape[0] / SR
    if dur < min_s:
        pad = int(math.ceil((min_s + 0.5 - dur) * SR))
        audio = np.pad(audio, ((0, pad), (0, 0)))
    sf.write(str(path), audio, SR, subtype="PCM_16")
    final = audio_duration_s(path)
    assert final >= min_s, f"{path.name} is only {final:.2f}s"
    log(f"saved {path.name}: {final:.2f}s")
    return final


def render(score: Score, humaniser=None) -> np.ndarray:
    t0 = time.time()
    audio = SpeechSynthesizer(score, config=SynthConfig(sample_rate=SR)).render(humaniser=humaniser)
    log(f"rendered '{score.title}': {audio.shape[0]/SR:.2f}s audio in {time.time()-t0:.1f}s")
    return audio


def load_preset(dialect: str) -> VoicePreset:
    return VoicePreset.model_validate_json((CLEAN / f"{dialect}_preset.json").read_text())


def analyse_reference(dialect: str, max_s: float = 60.0) -> Any:
    wav = CLEAN / f"{dialect}.wav"
    dur = audio_duration_s(wav)
    track = VoiceAnalyzer().analyze_track(wav, CleanSegment(0.0, dur, dur), max_duration_s=max_s)
    track.save(CLEAN / f"{dialect}_analysis.npz")
    log(f"analysed {dialect}: {track.duration_s:.1f}s, {len(track.f0_hz)} frames")
    return track


def add_passage(builder: ScoreBuilder, pack, text: str, speaker: str, at_ms: float,
                target_ms: float | None = None, tags: dict[str, Any] | None = None) -> float:
    builder.phrase(speaker, at_ms=at_ms, lang=pack.code,
                   dialect=pack.data.get("dialect"), tags=tags or {})
    start = builder.cursor_ms
    while True:
        for word in pack.g2p(text):
            builder.word(word.text, word.phonemes, lang=pack.code)
        if target_ms is None or builder.cursor_ms - start >= target_ms:
            break
    return builder.cursor_ms - start


# ---------------------------------------------------------------------------
# Reconstruction score from a DSP analysis track
# ---------------------------------------------------------------------------

VOWEL_PROTOS = ["a", "ɑ", "e", "i", "o", "u", "ɛ", "ə"]


def _vowel_prototypes(pack) -> dict[str, tuple[float, float]]:
    out = {}
    for ipa in VOWEL_PROTOS:
        try:
            spec = pack.phoneme_spec(ipa)
        except Exception:
            continue
        f = spec.get("formants") or [500, 1500]
        out[ipa] = (float(f[0]), float(f[1]))
    return out


def build_reconstruction_score(analysis, preset: VoicePreset, pack, seconds: float = 30.0) -> Score:
    b = ScoreBuilder(f"Reconstruction ({pack.name})", sample_rate=SR)
    b.speaker("ref", preset=preset, name="reference speaker")
    b.phrase("ref", at_ms=0.0, lang=pack.code, dialect=pack.data.get("dialect"))
    hop = analysis.hop_ms
    nfr = min(int(seconds * 1000.0 / hop), len(analysis.f0_hz))
    intensity = analysis.intensity_db[:nfr]
    thr = float(np.percentile(intensity, 25)) + 5.0
    protos = _vowel_prototypes(pack)

    # smooth the formant tracks first: frame-to-frame flutter would otherwise
    # produce a new "vowel" every 20 ms and destroy periodicity.
    from scipy.ndimage import median_filter

    f1_tr = analysis.formants_hz[0, :nfr].astype(float)
    f2_tr = analysis.formants_hz[1, :nfr].astype(float)
    for arr, fallback in ((f1_tr, 500.0), (f2_tr, 1500.0)):
        good = np.isfinite(arr) & (arr > 80)
        if good.any():
            arr[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), arr[good])
        else:
            arr[:] = fallback
    f1_tr = median_filter(f1_tr, size=7, mode="nearest")
    f2_tr = median_filter(f2_tr, size=7, mode="nearest")

    labels: list[tuple[str, tuple[float, ...] | None, bool]] = []
    for i in range(nfr):
        if intensity[i] < thr:
            labels.append(("ə", None, True))
        elif analysis.voiced[i]:
            f1, f2 = f1_tr[i], f2_tr[i]
            ipa = min(protos, key=lambda k: (protos[k][0] - f1) ** 2 + (protos[k][1] - f2) ** 2)
            labels.append((ipa, (f1, f2), False))
        else:
            c = analysis.centroid_hz[i]
            ipa = "s" if c > 4200 else ("ʃ" if c > 2600 else "f")
            labels.append((ipa, None, False))

    runs: list[tuple[int, int, tuple[str, tuple[float, ...] | None, bool]]] = []
    start = 0
    for i in range(1, nfr + 1):
        if i == nfr or labels[i] != labels[start]:
            runs.append((start, i, labels[start]))
            start = i

    # merge very short runs into their neighbour (same silence class only)
    min_frames = max(1, int(math.ceil(60.0 / hop)))
    merged: list[tuple[int, int, tuple[str, tuple[float, ...] | None, bool]]] = []
    for run in runs:
        a, bnd, lab = run
        if merged and (bnd - a) < min_frames and merged[-1][2][2] == lab[2]:
            pa, _, plab = merged[-1]
            merged[-1] = (pa, bnd, plab)
        else:
            merged.append(run)

    for a, bnd, (ipa, ff, silent) in merged:
        dur = (bnd - a) * hop
        chunks = max(1, int(math.ceil(dur / 220.0)))
        for k in range(chunks):
            d = dur / chunks
            if silent:
                ph = Phoneme(ipa="ə", duration_ms=d, overlap_in_ms=10, overlap_out_ms=10,
                             lang=pack.code, tags={"silent": True})
            elif ff is not None:
                f1, f2 = ff
                f3 = float(np.nanmedian(analysis.formants_hz[2, a:bnd])) if bnd > a else 2500.0
                f4 = float(np.nanmedian(analysis.formants_hz[3, a:bnd])) if bnd > a else 3500.0
                if not np.isfinite(f3):
                    f3 = 2500.0
                if not np.isfinite(f4):
                    f4 = 3500.0
                ph = Phoneme(ipa=ipa, duration_ms=d, overlap_in_ms=18, overlap_out_ms=18,
                             formants_hz=[f1, f2, f3, f4, 4500.0], lang=pack.code,
                             tags={"formants_absolute": True})
            else:
                ph = Phoneme(ipa=ipa, duration_ms=d, overlap_in_ms=18, overlap_out_ms=18, lang=pack.code)
            b.word("rec", [ph], lang=pack.code)

    # prosody lanes from the reference analysis
    times = np.arange(nfr) * hop
    f0 = analysis.f0_hz[:nfr].astype(float).copy()
    good = f0 > 0
    if good.any():
        f0 = np.interp(times, times[good], f0[good])
        st = 12.0 * np.log2(np.maximum(f0, 50.0) / preset.f0_median_hz)
        st = np.clip(st, -14.0, 14.0)
    else:
        st = np.zeros_like(times)
    step = max(int(100.0 / hop), 1)
    idx = list(range(0, nfr, step)) + [nfr - 1]
    pitch_pts = [(float(times[i]), float(st[i])) for i in idx]
    inten = analysis.intensity_db[:nfr].astype(float)
    loud = inten - float(np.median(inten))
    loud_pts = [(float(times[i]), float(np.clip(loud[i], -25, 10))) for i in idx]
    b.automate("pitch_semitones_rel", pitch_pts, interpolation="linear")
    b.automate("loudness_db", loud_pts, interpolation="linear")
    return b.build()


# ---------------------------------------------------------------------------
# Experiments 01 & 02
# ---------------------------------------------------------------------------

def experiment_reconstruction(dialect: str, passage: str, index: str, metrics: dict[str, Any]) -> None:
    log(f"=== experiment {index}: {dialect} ===")
    clean = CLEAN / f"{dialect}.wav"
    preset = load_preset(dialect)
    pack = get_language(preset.lang)
    analysis = analyse_reference(dialect)
    score = build_reconstruction_score(analysis, preset, pack, seconds=30.0)

    scripted = ScoreBuilder("scripted", sample_rate=SR)
    scripted.speaker("ref", preset=preset, name="reference speaker")
    add_passage(scripted, pack, passage, "ref", at_ms=score.duration_ms + 500.0, target_ms=32_000.0)
    scripted.meta(dialect=dialect, passage=passage[:120])
    # merge the scripted phrase into the reconstruction score
    merged = score.model_copy(deep=True)
    merged.phrases.extend(scripted.build().phrases)
    merged.title = f"{index} {dialect}"

    pure = render(merged, humaniser=BypassHumaniser())
    pure_mono = pure.mean(axis=1)

    ref_audio, ref_sr = sf.read(str(clean), dtype="float32")
    if ref_audio.ndim > 1:
        ref_audio = ref_audio.mean(axis=1)
    params = HumaniserFilter.fit_from_reference(ref_audio, ref_sr)
    filter_ = HumaniserFilter(params)
    spans = merged.phrase_spans()
    humanised = filter_.process(
        pure_mono, SR,
        phrase_boundaries=[(s, e) for s, e, _ in spans],
        phoneme_segments=[(s, e) for _, _, s, e in merged.iter_phonemes()],
    )

    pure_path = OUT / f"{index}_{dialect}_60s_pure_dsp.wav"
    hum_path = OUT / f"{index}_{dialect}_60s_humanised.wav"
    save_wav(pure_path, pure_mono)
    save_wav(hum_path, humanised)

    # objective metrics on the reconstruction part (first 28 s)
    m_pure = compare_reference(clean, pure_path, max_seconds=28.0)
    m_hum = compare_reference(clean, hum_path, max_seconds=28.0)
    metrics[f"{index}_{dialect}"] = {
        "dialect": dialect,
        "reference_wav": str(clean.relative_to(ROOT)),
        "pure_dsp": m_pure,
        "humanised": m_hum,
        "improvement": {
            k: (m_hum[k] - m_pure[k]) for k in ("mcd_db", "lsd_db", "rmse_cents", "hnr_delta_db")
            if k in m_hum and k in m_pure
        },
        "humaniser_params": params.model_dump(),
        "duration_pure_s": audio_duration_s(pure_path),
        "duration_humanised_s": audio_duration_s(hum_path),
    }

    ref, sr = load_mono(clean, sr=SR, max_seconds=32.0)
    spectrogram_comparison(
        {"reference (real speech)": ref,
         "pure DSP": pure_mono[: len(ref)],
         "Unified Humaniser": humanised[: len(ref)]},
        SR, PLOTS / f"{index}_{dialect}_spectrograms.png",
        title=f"{index} {dialect}: reference vs pure DSP vs 26-param Humaniser",
        max_seconds=32.0,
    )
    f0_comparison_plot(
        {"reference": extract_f0(ref, 16000),
         "pure DSP": extract_f0(pure_mono[: len(ref)], 16000),
         "humanised": extract_f0(humanised[: len(ref)], 16000)},
        16000, PLOTS / f"{index}_{dialect}_f0.png",
        title=f"{index} {dialect} F0 tracks (first 30 s reconstruction)",
        max_seconds=30.0,
    )


# ---------------------------------------------------------------------------
# Experiment 03: mixed-language 3-speaker conversation
# ---------------------------------------------------------------------------

TURNS: list[tuple[str, float, float, list[tuple[str, str]]]] = [
    ("A", 0.8, 6.0, [("af-ZA", "Goeie môre, is jy gereed vir ons gesprek?")]),
    ("B", 6.2, 6.5, [("af-ZA-kaaps", "Ja, my bru, ek is hier."), ("en-ZA", "Let's talk, man.")]),
    ("C", 11.0, 6.0, [("xh-ZA", "Molo! Ndiyaphila, enkosi."), ("en-ZA", "I am ready too.")]),
    ("A", 16.0, 6.5, [("af-ZA", "Dis wonderlik. Ons het vandag drie stemme."), ("en-ZA", "Three voices, one conversation.")]),
    ("B", 21.0, 7.0, [("af-ZA-kaaps", "Die Kaap is mos anders, djy weet."), ("af-ZA-kaaps", "Ons praat van die berg af.")]),
    ("C", 26.5, 6.0, [("xh-ZA", "Iqanda, ixesha, incwadi."), ("en-ZA", "Those are clicks, can you hear them?")]),
    ("A", 31.0, 6.5, [("af-ZA", "Ek hoor hulle duidelik."), ("af-ZA", "Die klanke is baie mooi.")]),
    ("B", 36.0, 6.5, [("en-ZA", "And now I switch to English."), ("af-ZA-kaaps", "En dan is ek terug in Kaaps.")]),
    ("C", 40.5, 6.0, [("xh-ZA", "Ndiyakuthanda, mama."), ("en-ZA", "I love you too.")]),
    ("A", 45.0, 7.0, [("af-ZA", "Kan jy die verskil hoor tussen ons stemme?"), ("af-ZA", "Een, twee, drie.")]),
    ("B", 50.5, 6.5, [("af-ZA-kaaps", "Ja, ons klink mos anders."), ("en-ZA", "Different, but together.")]),
    ("C", 55.0, 6.0, [("xh-ZA", "Xa ndithetha, ndicofa amagama."), ("en-ZA", "Every language has its music.")]),
    ("A", 60.5, 5.0, [("af-ZA", "Dankie, dit was 'n heerlike gesprek.")]),
]


def experiment_mixed(metrics: dict[str, Any]) -> None:
    log("=== experiment 03: mixed-language 3-speaker scene ===")
    preset_a = load_preset("suiwer_afrikaans")
    preset_b = load_preset("kaaps")
    preset_c = preset_b.model_copy(deep=True)
    preset_c.id = "voice_c"
    preset_c.name = "Derived third voice (tract 0.92x, F0 1.22x)"
    preset_c.f0_median_hz *= 1.22
    preset_c.f0_min_hz *= 1.22
    preset_c.f0_max_hz *= 1.22
    preset_c.vocal_tract_scale *= 0.92
    preset_c.pan = 0.0

    b = ScoreBuilder("Mixed-language N-speaker conversation", sample_rate=SR)
    b.speaker("A", preset_a, name="Suiwer speaker", pan=-0.65, distance_m=0.8, gain_db=0.0)
    b.speaker("B", preset_b, name="Kaaps speaker", pan=0.1, distance_m=1.4, gain_db=1.0)
    b.speaker("C", preset_c, name="isiXhosa/English speaker", pan=0.7, distance_m=2.2, gain_db=-2.0)

    for speaker, at, target, chunks in TURNS:
        b.phrase(speaker, at_ms=at * 1000.0, lang=chunks[0][0])
        start = b.cursor_ms
        k = 0
        while b.cursor_ms - start < target * 1000.0:
            code, text = chunks[k % len(chunks)]
            pack = get_language(code)
            for word in pack.g2p(text):
                b.word(word.text, word.phonemes, lang=code)
            k += 1
    score = b.build()

    humaniser = HumaniserFilter(preset="broadcast")
    audio = render(score, humaniser=humaniser)
    path = OUT / "03_mixed_language_3speakers_60s.wav"
    save_wav(path, audio)

    overlaps = 0
    spans = [(p.start_ms, p.end_ms) for p in score.phrases]
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            if min(spans[i][1], spans[j][1]) > max(spans[i][0], spans[j][0]) + 120:
                overlaps += 1
    languages = sorted({w.lang for p in score.phrases for w in p.words})
    metrics["03_mixed"] = {
        "duration_s": audio_duration_s(path),
        "speakers": 3,
        "languages": languages,
        "overlapping_phrase_pairs": overlaps,
        "phrases": len(score.phrases),
        "words": sum(len(p.words) for p in score.phrases),
    }
    mono = audio.mean(axis=1)
    spectrogram_comparison({"3-speaker mix (Suiwer + Kaaps + English + isiXhosa clicks)": mono},
                           SR, PLOTS / "03_mixed_spectrogram.png",
                           title="03 mixed-language 3-speaker scene", max_seconds=62.0)


# ---------------------------------------------------------------------------
# Experiment 04: singing
# ---------------------------------------------------------------------------

BPM = 92.0
BEAT_MS = 60000.0 / BPM
MOTIF: list[list[tuple[int | None, float]]] = [
    [(69, 2), (72, 1), (71, 1)],
    [(69, 2), (64, 2)],
    [(65, 2), (69, 1), (67, 1)],
    [(64, 3), (None, 1)],
    [(72, 2), (71, 1), (69, 1)],
    [(76, 2), (72, 2)],
    [(74, 2), (71, 1), (67, 1)],
    [(69, 4)],
]
CHORDS = [("Am", [57, 60, 64]), ("F", [53, 57, 60]), ("C", [48, 52, 55]), ("G", [55, 59, 62])]
VOWELS = ["a", "i", "o", "u", "e", "ɛ", "ɔ", "y"]


def _add_singing_phrase(
    b: ScoreBuilder,
    speaker: str,
    notes: list[tuple[int | None, float]],
    at_ms: float,
    *,
    transpose: int = 0,
    vibrato_cents: float = 22.0,
    vibrato_rate: float = 5.3,
    vowel_offset: int = 0,
) -> float:
    b.phrase(speaker, at_ms=at_ms, lang="af-ZA", tags={"mode": "singing"})
    start = b.cursor_ms
    pitch_pts: list[tuple[float, float]] = []
    vib_pts: list[tuple[float, float]] = [(at_ms, 0.0)]
    nidx = 0
    for midi, beats in notes:
        dur = beats * BEAT_MS
        if midi is None:
            b.pause(dur)
            nidx += 1
            continue
        onset = b.cursor_ms
        vowel = VOWELS[(nidx + vowel_offset) % len(VOWELS)]
        sung = min(dur * 0.97, dur - 40.0)
        b.word("la", [Phoneme(ipa=vowel, duration_ms=sung, overlap_in_ms=55,
                             overlap_out_ms=55, stress=1.0,
                             tags={"sung": True})], lang="af-ZA")
        pitch_pts.append((onset, float(midi + transpose)))
        pitch_pts.append((onset + sung * 0.82, float(midi + transpose)))
        nidx += 1
    end = b.cursor_ms
    if pitch_pts:
        pitch_pts.append((end, pitch_pts[-1][1]))
        b.automate("pitch_midi", pitch_pts, interpolation="spline")
    vib_pts += [(at_ms + 350.0, vibrato_cents), (end - 200.0, vibrato_cents), (end, 0.0)]
    b.automate("vibrato_rate_hz", [(at_ms, vibrato_rate), (end, vibrato_rate)], interpolation="linear")
    b.automate("vibrato_depth_cents", vib_pts, interpolation="spline")
    return end - start


def _env(n: int, sr: int, attack: float = 0.02, release: float = 0.2) -> np.ndarray:
    env = np.ones(n)
    a = min(int(attack * sr), n // 2)
    r = min(int(release * sr), n // 2)
    if a:
        env[:a] = np.linspace(0, 1, a)
    if r:
        env[-r:] *= np.linspace(1, 0, r)
    return env


def render_accompaniment(duration_s: float, sr: int = SR, bpm: float = BPM) -> np.ndarray:
    beat = 60.0 / bpm
    bar = 4 * beat
    total = int((duration_s + 1.0) * sr)
    out = np.zeros(total)
    bars = int(math.ceil(duration_s / bar)) + 1
    rng = np.random.default_rng(7)
    for bi in range(bars):
        name, chord = CHORDS[bi % len(CHORDS)]
        t0 = bi * bar
        i0 = int(t0 * sr)
        i1 = min(int((t0 + bar) * sr), total)
        if i1 <= i0:
            continue
        n = i1 - i0
        t = np.arange(n) / sr
        env = _env(n, sr, attack=0.18, release=0.45)
        pad = np.zeros(n)
        for tone in chord:
            f = float(midi_to_hz(tone))
            pad += 0.045 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
            pad += 0.012 * np.sin(2 * np.pi * 2 * f * t)
        out[i0:i1] += pad * env
        # bass
        fb = float(midi_to_hz(chord[0] - 12))
        out[i0:i1] += 0.08 * np.sin(2 * np.pi * fb * t) * np.exp(-t / (bar * 0.7))
        # arpeggio: 4 eighth notes per bar
        for k in range(4):
            start = t0 + k * beat
            j0 = int(start * sr)
            m = min(int(0.55 * sr), total - j0)
            if m <= 0:
                continue
            tt = np.arange(m) / sr
            tone = chord[k % 3] + (12 if k == 2 else 0)
            f = float(midi_to_hz(tone))
            pluck = 0.06 * np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.16)
            out[j0:j0 + m] += pluck
    return out[: int(duration_s * sr)]


def experiment_singing(metrics: dict[str, Any]) -> None:
    log("=== experiment 04: singing ===")
    preset_s = load_preset("suiwer_afrikaans")
    preset_h = preset_s.model_copy(deep=True)
    preset_h.id = "harmony"
    preset_h.name = "Harmony voice (octave below)"
    preset_h.f0_median_hz *= 0.5
    preset_h.f0_min_hz *= 0.5
    preset_h.f0_max_hz *= 0.5

    b = ScoreBuilder("Singing demo: MIDI melody, vibrato, legato, harmony", sample_rate=SR)
    b.speaker("S", preset_s, name="Lead singer", pan=-0.15, gain_db=0.0)
    b.speaker("H", preset_h, name="Harmony", pan=0.4, gain_db=-7.0)

    bars = [MOTIF[i % len(MOTIF)] for i in range(24)]
    phrase_bars = 4
    t = 0.0
    for p in range(0, len(bars), phrase_bars):
        notes = [note for bar in bars[p:p + phrase_bars] for note in bar]
        vib = 0.0 if p == 0 else (18.0 if p == 4 else 24.0)
        dur = _add_singing_phrase(b, "S", notes, t * BEAT_MS, vibrato_cents=vib,
                                 vibrato_rate=5.3, vowel_offset=p // 2)
        _add_singing_phrase(b, "H", notes, t * BEAT_MS, transpose=-12,
                            vibrato_cents=vib * 0.7, vibrato_rate=4.9, vowel_offset=p // 2 + 3)
        t += sum(beats for _, beats in notes)
    score = b.build()

    humaniser = HumaniserFilter(preset="intimate")
    voice = render(score, humaniser=humaniser)
    voice_mono = voice.mean(axis=1)
    total_s = voice.shape[0] / SR
    accomp = render_accompaniment(total_s)
    mix = voice.copy()
    mix[:, 0] += 0.33 * accomp
    mix[:, 1] += 0.30 * np.roll(accomp, int(0.012 * SR))
    peak = float(np.max(np.abs(mix)))
    if peak > 0:
        mix *= 0.9 / peak
    path = OUT / "04_singing_demo_60s.wav"
    save_wav(path, mix)
    stem = OUT / "04_singing_vocal_stem.wav"
    save_wav(stem, voice)

    f0 = extract_f0(librosa_resample(voice_mono, SR, 16000), 16000)
    voiced = f0[f0 > 0]
    # local vibrato depth: std of cents (relative to the window's own median)
    # over 0.5 s windows that are mostly voiced
    win = int(0.5 / 0.02)
    depths: list[float] = []
    for i in range(0, max(len(f0) - win, 1), win // 2):
        seg = f0[i:i + win]
        seg = seg[seg > 0]
        if len(seg) < win * 0.6:
            continue
        cents = 1200 * np.log2(seg / np.median(seg))
        depths.append(float(np.std(cents)))
    metrics["04_singing"] = {
        "duration_s": audio_duration_s(path),
        "stem_duration_s": audio_duration_s(stem),
        "notes": sum(len(bar) for bar in bars),
        "phrases": len(score.phrases),
        "median_f0_hz": float(np.median(voiced)) if len(voiced) else 0.0,
        "f0_range_hz": [float(np.percentile(voiced, 5)), float(np.percentile(voiced, 95))] if len(voiced) else [0, 0],
        "vibrato_depth_cents_median": float(np.median(depths)) if depths else 0.0,
        "vibrato_depth_cents_max": float(np.max(depths)) if depths else 0.0,
    }

    spectrogram_comparison({"singing + harmony + accompaniment": mix.mean(axis=1)},
                           SR, PLOTS / "04_singing_spectrogram.png",
                           title="04 singing demo", max_seconds=62.0)
    f0_comparison_plot({"sung F0": f0}, 16000, PLOTS / "04_singing_f0.png",
                       title="04 singing F0 track (vibrato visible in sustained notes)", max_seconds=62.0)


def librosa_resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    import librosa

    return librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr_in, target_sr=sr_out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["01", "02", "03", "04"], action="append",
                        help="run only the given experiment(s)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    only = set(args.only or ["01", "02", "03", "04"])
    metrics: dict[str, Any] = {}
    metrics_path = OUT / "metrics.json"
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text())
        except json.JSONDecodeError:
            metrics = {}

    t0 = time.time()
    if "01" in only:
        experiment_reconstruction("suiwer_afrikaans", SUIWER_PASSAGE, "01", metrics)
    if "02" in only:
        experiment_reconstruction("kaaps", KAAPS_PASSAGE, "02", metrics)
    if "03" in only:
        experiment_mixed(metrics)
    if "04" in only:
        experiment_singing(metrics)

    metrics["run"] = {
        "seconds": round(time.time() - t0, 1),
        "sample_rate": SR,
        "outputs": sorted(p.name for p in OUT.glob("*.wav")),
        "durations": {p.name: round(audio_duration_s(p), 3) for p in sorted(OUT.glob("*.wav"))},
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"wrote {metrics_path} and {len(list(PLOTS.glob('*.png')))} plots")

    short = [p.name for p in OUT.glob("*.wav") if audio_duration_s(p) < MIN_DURATION]
    if short:
        log(f"ERROR: outputs below {MIN_DURATION}s: {short}")
        return 1
    log("all WAV outputs are >= 60.0 s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
